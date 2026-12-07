//! Persistent worker pool.
//!
//! Every kernel used to spawn a fresh `std::thread::scope`, and a scoped thread is still a
//! real thread: 20-50 us to create and tear down. A forward pass runs 126 convs plus a few
//! hundred elementwise ops, so that alone was tens of milliseconds, and it dominated the
//! small layers — a 300x256 GEMM measured ~2 ms against 0.13 ms of arithmetic.
//!
//! Workers are created once. Tasks are claimed from a packed `(generation, index)` word
//! with a compare-exchange: a worker still holding an older job can never advance the
//! counter of the current one, which a plain fetch-add would let it do — and a destroyed
//! token means the caller waits forever for work nobody will do.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};

const IDX_BITS: u32 = 32;
const IDX_MASK: u64 = (1 << IDX_BITS) - 1;

/// The pool runs one generation at a time. A second concurrent (or nested) caller would
/// republish the job under the feet of the first, so it falls back to running serially.
static BUSY: AtomicBool = AtomicBool::new(false);

struct BusyGuard;

impl BusyGuard {
    fn acquire() -> Option<Self> {
        if BUSY.swap(true, Ordering::AcqRel) {
            None
        } else {
            Some(BusyGuard)
        }
    }
}

impl Drop for BusyGuard {
    fn drop(&mut self) {
        BUSY.store(false, Ordering::Release);
    }
}

#[derive(Clone, Copy)]
struct Job {
    d: *const (),
    v: *const (),
    gen: u64,
    n: usize,
}

// The closure borrows the caller's stack frame; `run` only returns once every index has
// reported completion, so a worker can never be inside it afterwards.
unsafe impl Send for Job {}
unsafe impl Sync for Job {}

struct Shared {
    /// `gen << 32 | next index`
    cursor: AtomicU64,
    job: Mutex<Option<Job>>,
    done: AtomicUsize,
    cv_work: Condvar,
    cv_done: Condvar,
}

static SHARED: OnceLock<&'static Shared> = OnceLock::new();
static STARTED: OnceLock<()> = OnceLock::new();
static THREADS: OnceLock<usize> = OnceLock::new();

/// Instrumentation for `PPDL_POOL_PROF`: total wall time inside `run`, call count, worst
/// single call, and the time the caller spent waiting for workers rather than working.
pub static PROF_NS: AtomicU64 = AtomicU64::new(0);
pub static PROF_CALLS: AtomicU64 = AtomicU64::new(0);
pub static PROF_MAX: AtomicU64 = AtomicU64::new(0);
pub static PROF_WAIT: AtomicU64 = AtomicU64::new(0);

pub fn prof_on() -> bool {
    std::env::var_os("PPDL_POOL_PROF").is_some()
}

fn shared() -> &'static Shared {
    SHARED.get_or_init(|| {
        Box::leak(Box::new(Shared {
            cursor: AtomicU64::new(0),
            job: Mutex::new(None),
            done: AtomicUsize::new(0),
            cv_work: Condvar::new(),
            cv_done: Condvar::new(),
        }))
    })
}

/// Total threads including the calling one.
///
/// Three quarters of the logical count: on an SMT machine the second thread per core adds
/// a little throughput to the FMA-bound convs but costs more than it gives on the
/// bandwidth-bound copies and concatenations, and the pool spends most of the graph in
/// the latter.
pub fn threads() -> usize {
    *THREADS.get_or_init(|| {
        std::env::var("PPDL_CPU_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|v| *v > 0)
            .unwrap_or_else(|| {
                let n = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(8);
                if n >= 8 { n / 4 * 3 } else { n }
            })
    })
}

/// Takes the next index of `gen`, or `None` when the generation moved on or ran dry.
fn claim(sh: &Shared, gen: u64, n: usize) -> Option<usize> {
    let mut cur = sh.cursor.load(Ordering::Relaxed);
    loop {
        if cur >> IDX_BITS != gen {
            return None;
        }
        let idx = (cur & IDX_MASK) as usize;
        if idx >= n {
            return None;
        }
        match sh.cursor.compare_exchange_weak(cur, cur + 1, Ordering::AcqRel, Ordering::Relaxed) {
            Ok(_) => return Some(idx),
            Err(c) => cur = c,
        }
    }
}

#[inline]
fn report(sh: &'static Shared, n: usize) {
    if sh.done.fetch_add(1, Ordering::AcqRel) + 1 >= n {
        // take the lock so a waiter that already checked `done` cannot miss the wakeup
        let _g = sh.job.lock().unwrap();
        sh.cv_done.notify_all();
    }
}

/// Idle policy. A parked thread costs about a millisecond to come back on Windows — one
/// scheduler tick — and a forward pass makes ~250 pool calls, so parking on every op is
/// fatal. Workers instead spin briefly, then yield for a couple of milliseconds, and only
/// park once the graph has actually gone quiet.
const SPIN_PAUSE: u32 = 20_000;
const YIELD_WINDOW: std::time::Duration = std::time::Duration::from_millis(2);

fn worker(sh: &'static Shared) {
    let mut seen = 0u64;
    loop {
        let mut spins = 0u32;
        let mut deadline: Option<std::time::Instant> = None;
        loop {
            if sh.cursor.load(Ordering::Acquire) >> IDX_BITS != seen {
                break;
            }
            if spins < SPIN_PAUSE {
                std::hint::spin_loop();
                spins += 1;
                continue;
            }
            let d = *deadline.get_or_insert_with(|| std::time::Instant::now() + YIELD_WINDOW);
            if std::time::Instant::now() < d {
                std::thread::yield_now();
                continue;
            }
            // re-check under the lock the publisher holds when it stores the cursor, so a
            // wakeup cannot be lost between the check and the park
            let guard = sh.job.lock().unwrap();
            if sh.cursor.load(Ordering::Acquire) >> IDX_BITS != seen {
                drop(guard);
                break;
            }
            let (guard, _) = sh.cv_work.wait_timeout(guard, std::time::Duration::from_millis(250)).unwrap();
            drop(guard);
            spins = 0;
            deadline = None;
        }
        seen = sh.cursor.load(Ordering::Acquire) >> IDX_BITS;
        let job = match *sh.job.lock().unwrap() {
            Some(j) => j,
            None => continue,
        };
        let f: &(dyn Fn(usize) + Sync) = unsafe { std::mem::transmute((job.d, job.v)) };
        while let Some(i) = claim(sh, job.gen, job.n) {
            f(i);
            report(sh, job.n);
        }
    }
}

pub fn start() {
    STARTED.get_or_init(|| {
        let sh = shared();
        // a couple of spare workers so an occasional wider call never queues behind them
        for _ in 0..threads().saturating_sub(1) {
            std::thread::Builder::new()
                .stack_size(1 << 19)
                .spawn(move || worker(sh))
                .expect("spawn worker");
        }
    });
}

/// Splits `0..n` into about one band per thread and runs `f(lo, hi)` on each. Threads walk
/// a contiguous range so whatever the callee streams (weights, a filter bank) is reused
/// across the whole band instead of once per element.
pub fn run_chunked<F>(n: usize, f: F)
where
    F: Fn(usize, usize) + Sync,
{
    if n == 0 {
        return;
    }
    // Four bands per thread instead of one: a band's cost varies with the boundary
    // handling and with where its rows land in the cache, and one slow band sets the
    // wall time for the whole call.
    let grain = n.div_ceil(threads() * bands()).max(1);
    run(n.div_ceil(grain), |t| {
        let lo = t * grain;
        f(lo, (lo + grain).min(n));
    });
}

fn bands() -> usize {
    static B: OnceLock<usize> = OnceLock::new();
    *B.get_or_init(|| {
        std::env::var("PPDL_BANDS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|v| *v > 0)
            .unwrap_or(4)
    })
}

/// How many independent tasks a kernel should aim for: enough to cover every worker a few
/// times over, so a task that lands on a slow cache slice cannot set the wall time.
pub fn ideal_tasks() -> usize {
    threads() * bands()
}

/// Runs `f(0..n)` across the pool. The calling thread takes work too.
pub fn run<F>(n: usize, f: F)
where
    F: Fn(usize) + Sync,
{
    if n == 0 {
        return;
    }
    // one or two slices are cheaper inline than paying for a wakeup
    let busy = if n <= 2 || threads() <= 1 {
        None
    } else {
        BusyGuard::acquire()
    };
    let _busy = match busy {
        Some(g) => g,
        None => {
            for i in 0..n {
                f(i);
            }
            return;
        }
    };
    let prof = prof_on();
    let t0 = if prof { Some(std::time::Instant::now()) } else { None };
    start();
    let sh = shared();
    let fr: &(dyn Fn(usize) + Sync) = &f;
    let (d, v): (*const (), *const ()) = unsafe { std::mem::transmute(fr) };
    let gen = {
        let mut job = sh.job.lock().unwrap();
        let gen = (sh.cursor.load(Ordering::Relaxed) >> IDX_BITS) + 1;
        sh.done.store(0, Ordering::Relaxed);
        *job = Some(Job { d, v, gen, n });
        sh.cursor.store(gen << IDX_BITS, Ordering::Release);
        sh.cv_work.notify_all();
        gen
    };
    while let Some(i) = claim(sh, gen, n) {
        f(i);
        report(sh, n);
    }
    let wait0 = if prof { Some(std::time::Instant::now()) } else { None };
    if sh.done.load(Ordering::Acquire) < n {
        let mut guard = sh.job.lock().unwrap();
        let mut spins = 0u32;
        while sh.done.load(Ordering::Acquire) < n {
            if spins < 100_000 {
                drop(guard);
                std::hint::spin_loop();
                spins += 1;
                guard = sh.job.lock().unwrap();
            } else {
                guard = sh.cv_done.wait(guard).unwrap();
            }
        }
    }
    if let (Some(t0), Some(w0)) = (t0, wait0) {
        let ns = t0.elapsed().as_nanos() as u64;
        PROF_NS.fetch_add(ns, Ordering::Relaxed);
        PROF_CALLS.fetch_add(1, Ordering::Relaxed);
        PROF_WAIT.fetch_add(w0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        PROF_MAX.fetch_max(ns, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize as A;

    #[test]
    fn covers_every_index_once() {
        for n in [1usize, 2, 3, 7, 64, 1000] {
            let hits: Vec<A> = (0..n).map(|_| A::new(0)).collect();
            run(n, |i| {
                hits[i].fetch_add(1, Ordering::Relaxed);
            });
            for (i, h) in hits.iter().enumerate() {
                assert_eq!(h.load(Ordering::Relaxed), 1, "n={n} index {i}");
            }
        }
    }

    #[test]
    fn bench_dispatch() {
        start();
        for _ in 0..8 {
            run(16, |_| {});
        }
        let n = 2000;
        let t = std::time::Instant::now();
        for _ in 0..n {
            run(16, |_| {});
        }
        let us = t.elapsed().as_secs_f64() * 1e6 / n as f64;
        println!("empty run(16)      {us:8.1} us");

        let t = std::time::Instant::now();
        for _ in 0..n {
            run_chunked(300, |_, _| {});
        }
        let us = t.elapsed().as_secs_f64() * 1e6 / n as f64;
        println!("empty chunked(300) {us:8.1} us");

        let t = std::time::Instant::now();
        for _ in 0..n {
            run(1, |_| {});
        }
        let us = t.elapsed().as_secs_f64() * 1e6 / n as f64;
        println!("inline run(1)      {us:8.1} us");
    }

    #[test]
    fn back_to_back_runs() {
        for r in 0..300 {
            let a = A::new(0);
            let b2 = A::new(0);
            run(32, |_| {
                a.fetch_add(1, Ordering::Relaxed);
            });
            run(32, |_| {
                b2.fetch_add(1, Ordering::Relaxed);
            });
            let (x, y) = (a.load(Ordering::Relaxed), b2.load(Ordering::Relaxed));
            assert!(x == 32 && y == 32, "round {r}: a={x} b={y}");
        }
    }
}
