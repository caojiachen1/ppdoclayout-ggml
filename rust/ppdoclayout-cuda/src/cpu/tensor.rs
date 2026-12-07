//! Dense NHWC tensor ops for the CPU executor.
//!
//! Everything is f32 and channel-last so conv kernels, concat and the residual adds
//! all stream over `data` linearly. Scalar for now; the conv layer is the only place
//! where a hand-written SIMD kernel pays off at these sizes, and it already has one.

#[derive(Debug)]
pub struct Tensor {
    pub h: usize,
    pub w: usize,
    pub c: usize,
    pub data: Vec<f32>,
}

/// Buffers whose contents are fully overwritten by the producer skip the zero fill;
/// a fresh 50 MB `vec![0.0; n]` otherwise costs a page fault per 4 KB before the copy.
fn uninit(n: usize) -> Vec<f32> {
    let mut v = Vec::with_capacity(n);
    unsafe { v.set_len(n) };
    v
}

/// Per-op accounting so the non-conv half of the graph can be ranked the same way the
/// conv layers are. Dormant unless `PPDL_CPU_PROF` is set.
pub mod oprof {
    use std::sync::atomic::{AtomicU8, Ordering};
    use std::sync::Mutex;

    static ON: AtomicU8 = AtomicU8::new(2);
    static STATS: Mutex<Vec<(&'static str, u64, u64)>> = Mutex::new(Vec::new());

    pub fn on() -> bool {
        match ON.load(Ordering::Relaxed) {
            0 => false,
            1 => true,
            _ => {
                let v = u8::from(std::env::var("PPDL_CPU_PROF").is_ok());
                ON.store(v, Ordering::Relaxed);
                v == 1
            }
        }
    }

    pub fn record(name: &'static str, ns: u64) {
        let mut g = match STATS.lock() {
            Ok(g) => g,
            Err(e) => e.into_inner(),
        };
        match g.iter_mut().find(|e| e.0 == name) {
            Some(e) => {
                e.1 += 1;
                e.2 += ns;
            }
            None => g.push((name, 1, ns)),
        }
    }

    pub fn take() -> Vec<(&'static str, u64, u64)> {
        let mut g = match STATS.lock() {
            Ok(g) => g,
            Err(e) => e.into_inner(),
        };
        std::mem::take(&mut *g)
    }
}

/// Times one call of an op into the `oprof` table; free when profiling is off.
pub struct OpTimer(Option<(&'static str, std::time::Instant)>);

impl OpTimer {
    #[inline]
    pub fn new(name: &'static str) -> Self {
        if oprof::on() {
            OpTimer(Some((name, std::time::Instant::now())))
        } else {
            OpTimer(None)
        }
    }
}

impl Drop for OpTimer {
    #[inline]
    fn drop(&mut self) {
        if let Some((n, t)) = self.0 {
            oprof::record(n, t.elapsed().as_nanos() as u64);
        }
    }
}

/// Ranked dump of the non-conv ops, mirroring `conv_report`.
pub fn op_report() {
    let mut v = oprof::take();
    if v.is_empty() {
        return;
    }
    v.sort_by(|a, b| b.2.cmp(&a.2));
    let total: u64 = v.iter().map(|e| e.2).sum();
    eprintln!("[ops] {} kinds  {:.1} ms total", v.len(), total as f64 / 1e6);
    for (name, calls, ns) in v.iter().take(16) {
        eprintln!("  {:<14} {:>5}x {:7.2} ms", name, calls, *ns as f64 / 1e6);
    }
}

impl Clone for Tensor {
    fn clone(&self) -> Self {
        let _p = OpTimer::new("clone");
        let n = self.data.len();
        if n < (1 << 16) {
            return Tensor { h: self.h, w: self.w, c: self.c, data: self.data.clone() };
        }
        let mut out = uninit(n);
        let src = self.data.as_ptr() as usize;
        let dst = out.as_mut_ptr() as usize;
        super::pool::run_chunked(n, |e0, e1| unsafe {
            let s = std::slice::from_raw_parts(src as *const f32, n);
            let d = std::slice::from_raw_parts_mut(dst as *mut f32, n);
            d[e0..e1].copy_from_slice(&s[e0..e1]);
        });
        Tensor { h: self.h, w: self.w, c: self.c, data: out }
    }
}

impl Tensor {
    pub fn zeros(h: usize, w: usize, c: usize) -> Self {
        Self { h, w, c, data: vec![0.0; h * w * c] }
    }

    pub fn from_vec(h: usize, w: usize, c: usize, data: Vec<f32>) -> Self {
        assert_eq!(data.len(), h * w * c);
        Self { h, w, c, data }
    }

    #[inline]
    pub fn rows(&self) -> usize {
        self.h * self.w
    }

    /// The 2-D view used by the transformer side: one row per token.
    pub fn as_rows(&self) -> (usize, usize) {
        (self.h * self.w, self.c)
    }

    pub fn add_inplace(&mut self, other: &Tensor) {
        let _p = OpTimer::new("add_inplace");
        assert_eq!(self.data.len(), other.data.len());
        let n = self.data.len();
        let a = self.data.as_mut_ptr() as usize;
        let b = other.data.as_ptr() as usize;
        let chunks = n.div_ceil(1 << 15);
        super::pool::run(chunks, |i| unsafe {
            let o = i * (1 << 15);
            let e = (o + (1 << 15)).min(n);
            add_block(a as *mut f32, b as *const f32, o, e);
        });
    }

    /// `out = a + b`, `a` and `b` sharing shape.
    pub fn add(a: &Tensor, b: &Tensor) -> Tensor {
        let _p = OpTimer::new("add");
        assert_eq!(a.data.len(), b.data.len());
        let n = a.data.len();
        let mut out = uninit(n);
        let (pa, pb) = (a.data.as_ptr() as usize, b.data.as_ptr() as usize);
        let dst = out.as_mut_ptr() as usize;
        let chunks = n.div_ceil(1 << 15);
        super::pool::run(chunks, |i| unsafe {
            let o = i * (1 << 15);
            let e = (o + (1 << 15)).min(n);
            add_to(dst as *mut f32, pa as *const f32, pb as *const f32, o, e);
        });
        Tensor { h: a.h, w: a.w, c: a.c, data: out }
    }

    pub fn scale_inplace(&mut self, s: f32) {
        let _p = OpTimer::new("scale");
        let n = self.data.len();
        let p = self.data.as_mut_ptr() as usize;
        let chunks = n.div_ceil(1 << 15);
        super::pool::run(chunks, |i| unsafe {
            use std::arch::x86_64::*;
            let o = i * (1 << 15);
            let e = (o + (1 << 15)).min(n);
            let sv = _mm512_set1_ps(s);
            let mut j = o;
            while j + 16 <= e {
                let d = p as *mut f32;
                _mm512_storeu_ps(d.add(j), _mm512_mul_ps(_mm512_loadu_ps(d.add(j)), sv));
                j += 16;
            }
            while j < e {
                *(p as *mut f32).add(j) *= s;
                j += 1;
            }
        });
    }

    pub fn silu_inplace(&mut self) {
        let _p = OpTimer::new("silu");
        let n = self.data.len();
        let p = self.data.as_mut_ptr() as usize;
        let chunks = n.div_ceil(1 << 14);
        super::pool::run(chunks, |i| unsafe {
            let o = i * (1 << 14);
            let e = (o + (1 << 14)).min(n);
            silu_block((p as *mut f32).add(o), e - o);
        });
    }

    pub fn relu_inplace(&mut self) {
        let _p = OpTimer::new("relu");
        let n = self.data.len();
        let p = self.data.as_mut_ptr() as usize;
        let chunks = n.div_ceil(1 << 15);
        super::pool::run(chunks, |i| unsafe {
            use std::arch::x86_64::*;
            let o = i * (1 << 15);
            let e = (o + (1 << 15)).min(n);
            let zero = _mm512_setzero_ps();
            let d = p as *mut f32;
            let mut j = o;
            while j + 16 <= e {
                _mm512_storeu_ps(d.add(j), _mm512_max_ps(_mm512_loadu_ps(d.add(j)), zero));
                j += 16;
            }
            while j < e {
                if *d.add(j) < 0.0 {
                    *d.add(j) = 0.0;
                }
                j += 1;
            }
        });
    }

    /// Exact (erf) GELU, matching Paddle's `nn.GELU` default.
    pub fn gelu_inplace(&mut self) {
        let _p = OpTimer::new("gelu");
        let n = self.data.len();
        let p = self.data.as_mut_ptr() as usize;
        let chunks = n.div_ceil(1 << 15);
        super::pool::run(chunks, |i| unsafe {
            use std::arch::x86_64::*;
            let o = i * (1 << 15);
            let e = (o + (1 << 15)).min(n);
            let d = p as *mut f32;
            let half = _mm512_set1_ps(0.5);
            let one = _mm512_set1_ps(1.0);
            let rcp = _mm512_set1_ps(std::f32::consts::FRAC_1_SQRT_2);
            let mut j = o;
            while j + 16 <= e {
                let x = _mm512_loadu_ps(d.add(j));
                let g = _mm512_mul_ps(
                    _mm512_mul_ps(half, x),
                    _mm512_add_ps(one, erf512(_mm512_mul_ps(x, rcp))),
                );
                _mm512_storeu_ps(d.add(j), g);
                j += 16;
            }
            while j < e {
                let x = *d.add(j);
                *d.add(j) = 0.5 * x * (1.0 + erf(x * std::f32::consts::FRAC_1_SQRT_2));
                j += 1;
            }
        });
    }

    pub fn sigmoid_inplace(&mut self) {
        let _p = OpTimer::new("sigmoid");
        let n = self.data.len();
        let p = self.data.as_mut_ptr() as usize;
        let chunks = n.div_ceil(1 << 15);
        super::pool::run(chunks, |i| unsafe {
            use std::arch::x86_64::*;
            let o = i * (1 << 15);
            let e = (o + (1 << 15)).min(n);
            let d = p as *mut f32;
            let one = _mm512_set1_ps(1.0);
            let zero = _mm512_setzero_ps();
            let mut j = o;
            while j + 16 <= e {
                let x = _mm512_loadu_ps(d.add(j));
                let s = _mm512_div_ps(one, _mm512_add_ps(one, exp512(_mm512_sub_ps(zero, x))));
                _mm512_storeu_ps(d.add(j), s);
                j += 16;
            }
            while j < e {
                let v = *d.add(j);
                *d.add(j) = 1.0 / (1.0 + (-v).exp());
                j += 1;
            }
        });
    }

    /// Channel-wise concat of tensors that share h and w.
    pub fn concat(parts: &[&Tensor]) -> Tensor {
        let _p = OpTimer::new("concat");
        let h = parts[0].h;
        let w = parts[0].w;
        let rows = h * w;
        let total: usize = parts.iter().map(|p| p.c).sum();
        let mut data = uninit(rows * total);
        let mut desc: Vec<(usize, usize, usize)> = Vec::with_capacity(parts.len());
        let mut base = 0usize;
        for p in parts {
            desc.push((p.data.as_ptr() as usize, p.c, base));
            base += p.c;
        }
        let addr = data.as_mut_ptr() as usize;
        let d = &desc;
        super::pool::run_chunked(rows, |r0, r1| unsafe {
            let o = std::slice::from_raw_parts_mut(addr as *mut f32, rows * total);
            for r in r0..r1 {
                for &(p, c, b) in d {
                    let src = std::slice::from_raw_parts((p as *const f32).add(r * c), c);
                    o[r * total + b..r * total + b + c].copy_from_slice(src);
                }
            }
        });
        Tensor { h, w, c: total, data }
    }

    /// Nearest-neighbour 2x upsample.
    pub fn upsample2(&self) -> Tensor {
        let _p = OpTimer::new("upsample2");
        let (h2, w2) = (self.h * 2, self.w * 2);
        let c = self.c;
        let mut out = uninit(h2 * w2 * c);
        let src = self.data.as_ptr() as usize;
        let dst = out.as_mut_ptr() as usize;
        super::pool::run_chunked(h2, |y0, y1| unsafe {
            let s = std::slice::from_raw_parts(src as *const f32, self.h * self.w * c);
            let d = std::slice::from_raw_parts_mut(dst as *mut f32, h2 * w2 * c);
            for y in y0..y1 {
                let sy = y / 2;
                let row = &s[sy * self.w * c..(sy + 1) * self.w * c];
                let orow = &mut d[y * w2 * c..(y + 1) * w2 * c];
                for x in 0..self.w {
                    let px = &row[x * c..x * c + c];
                    orow[2 * x * c..2 * x * c + c].copy_from_slice(px);
                    orow[(2 * x + 1) * c..(2 * x + 1) * c + c].copy_from_slice(px);
                }
            }
        });
        Tensor { h: h2, w: w2, c, data: out }
    }

    /// 2x bilinear upsample with the ggml coordinate convention: source
    /// `(i + 0.5) / 2 - 0.5`, floor, then *clamp the floor index* (so the first
    /// row/column blends pixels 0 and 1 instead of repeating pixel 0).
    pub fn upsample2_bilinear(&self) -> Tensor {
        let _p = OpTimer::new("upsample2_bilinear");
        let (h, w, c) = (self.h, self.w, self.c);
        let (h2, w2) = (h * 2, w * 2);
        let mut out = uninit(h2 * w2 * c);
        let src = self.data.as_ptr() as usize;
        let dst = out.as_mut_ptr() as usize;
        // precompute per-axis taps
        let axis = |n: usize, on: usize| -> Vec<(usize, usize, f32)> {
            (0..on)
                .map(|i| {
                    let f = (i as f32 + 0.5) * 0.5 - 0.5;
                    let f0 = f.floor();
                    // indices clamp independently from the unclamped floor, matching ggml:
                    // at the border both taps collapse onto the edge sample.
                    let i0 = (f0 as isize).clamp(0, n as isize - 1) as usize;
                    let i1 = ((f0 as isize + 1).clamp(0, n as isize - 1)) as usize;
                    let t = (f - f0).clamp(0.0, 1.0);
                    (i0, i1, t)
                })
                .collect()
        };
        let ya = axis(h, h2);
        let xa = axis(w, w2);
        super::pool::run_chunked(h2, |y0, y1| unsafe {
            let s = std::slice::from_raw_parts(src as *const f32, h * w * c);
            let d = std::slice::from_raw_parts_mut(dst as *mut f32, h2 * w2 * c);
            for y in y0..y1 {
                let (ya0, ya1, ty) = ya[y];
                for x in 0..w2 {
                    let (xa0, xa1, tx) = xa[x];
                    let p00 = (ya0 * w + xa0) * c;
                    let p01 = (ya0 * w + xa1) * c;
                    let p10 = (ya1 * w + xa0) * c;
                    let p11 = (ya1 * w + xa1) * c;
                    let o = (y * w2 + x) * c;
                    for k in 0..c {
                        let top = s[p00 + k] * (1.0 - tx) + s[p01 + k] * tx;
                        let bot = s[p10 + k] * (1.0 - tx) + s[p11 + k] * tx;
                        d[o + k] = top * (1.0 - ty) + bot * ty;
                    }
                }
            }
        });
        Tensor { h: h2, w: w2, c, data: out }
    }

    /// 2x2 max pool with stride 2, padding the bottom/right when odd.
    pub fn maxpool2(&self) -> Tensor {
        let _p = OpTimer::new("maxpool2");
        let h2 = self.h.div_ceil(2);
        let w2 = self.w.div_ceil(2);
        let c = self.c;
        let mut out = uninit(h2 * w2 * c);
        let src = self.data.as_ptr() as usize;
        let dst = out.as_mut_ptr() as usize;
        let (ih, iw) = (self.h, self.w);
        super::pool::run_chunked(h2, |y0, y1| unsafe {
            let s = std::slice::from_raw_parts(src as *const f32, ih * iw * c);
            let d = std::slice::from_raw_parts_mut(dst as *mut f32, h2 * w2 * c);
            let mut v = vec![0f32; c];
            let mut t = vec![0f32; c];
            for dy in y0..y1 {
                for dx in 0..w2 {
                    let (y0i, y1i) = (2 * dy, (2 * dy + 1).min(ih - 1));
                    let (x0i, x1i) = (2 * dx, (2 * dx + 1).min(iw - 1));
                    let a = (y0i * iw + x0i) * c;
                    let b = (y0i * iw + x1i) * c;
                    let e = (y1i * iw + x0i) * c;
                    let f = (y1i * iw + x1i) * c;
                    v.copy_from_slice(&s[a..a + c]);
                    for src_i in [b, e, f] {
                        t.copy_from_slice(&s[src_i..src_i + c]);
                        for ch in 0..c {
                            if t[ch] > v[ch] {
                                v[ch] = t[ch];
                            }
                        }
                    }
                    let o = (dy * w2 + dx) * c;
                    d[o..o + c].copy_from_slice(&v);
                }
            }
        });
        Tensor { h: h2, w: w2, c, data: out }
    }

    /// Layer norm over the channel axis, per row.
    pub fn layer_norm_inplace(&mut self, gamma: &[f32], beta: &[f32], eps: f32) {
        let _p = OpTimer::new("layer_norm");
        let c = self.c;
        let rows = self.rows();
        if c == 0 || rows == 0 {
            return;
        }
        let p = self.data.as_mut_ptr() as usize;
        let (gp, bp) = (gamma.as_ptr() as usize, beta.as_ptr() as usize);
        super::pool::run_chunked(rows, |r0, r1| unsafe {
            let d = p as *mut f32;
            for r in r0..r1 {
                let row = std::slice::from_raw_parts_mut(d.add(r * c), c);
                layer_norm_row(row, gp as *const f32, bp as *const f32, eps);
            }
        });
    }

    /// Softmax over the channel axis, per row.
    pub fn softmax_inplace(&mut self) {
        let _p = OpTimer::new("softmax");
        let c = self.c;
        let rows = self.rows();
        if c == 0 || rows == 0 {
            return;
        }
        let p = self.data.as_mut_ptr() as usize;
        super::pool::run_chunked(rows, |r0, r1| unsafe {
            let d = p as *mut f32;
            for r in r0..r1 {
                let row = std::slice::from_raw_parts_mut(d.add(r * c), c);
                softmax_row(row);
            }
        });
    }

    /// `out = x @ w + b` with `w` laid out `[ic][oc]`.
    ///
    /// 4 rows x 64 columns per register block: 16 accumulators, 4 broadcasts and 4 weight
    /// loads per input channel, the same shape as the conv hot loop.
    pub fn linear(&self, w: &[f32], b: &[f32], oc: usize) -> Tensor {
        let _p = OpTimer::new("linear");
        let rows = self.rows();
        let ic = self.c;
        let ocb = oc.div_ceil(64);
        assert_eq!(w.len(), ic * ocb * 64, "w must be padded to 64-wide rows");
        assert!(b.len() >= ocb * 64, "b must be padded to 64-wide rows");
        let mut out = uninit(rows * oc);
        let dst = out.as_mut_ptr() as usize;
        let (xp, wp, bp) = (
            self.data.as_ptr() as usize,
            w.as_ptr() as usize,
            b.as_ptr() as usize,
        );
        // Split by output-channel block first: a thread that owns one 64-column strip
        // reads `ic x 64` weights (64 KB at 256 channels) and then streams its rows, so
        // the whole call touches each weight once. Splitting by rows only made every
        // thread stream the entire matrix, which is what made the decoder's 300-row
        // projections cost twenty times their arithmetic.
        let bands = (super::pool::threads() / ocb).max(1).min((rows / 8).max(1));
        super::pool::run(bands * ocb, |t| unsafe {
            let ob = t % ocb;
            let band = t / ocb;
            let r0 = band * rows / bands;
            let r1 = (band + 1) * rows / bands;
            if r0 >= r1 {
                return;
            }
            let o = std::slice::from_raw_parts_mut(dst as *mut f32, rows * oc);
            gemm_ob(
                xp as *const f32,
                wp as *const f32,
                bp as *const f32,
                ic,
                oc,
                ob,
                o,
                r0,
                r1,
            );
        });
        Tensor { h: self.h, w: self.w, c: oc, data: out }
    }

    /// NCHW -> NHWC, as the network's input conversion.
    pub fn from_chw(chw: &[f32], h: usize, w: usize, c: usize) -> Tensor {
        let _p = OpTimer::new("from_chw");
        let mut out = uninit(h * w * c);
        let dst = out.as_mut_ptr() as usize;
        let src = chw.as_ptr() as usize;
        super::pool::run_chunked(h, |y0, y1| unsafe {
            let s = std::slice::from_raw_parts(src as *const f32, h * w * c);
            let d = std::slice::from_raw_parts_mut(dst as *mut f32, h * w * c);
            for y in y0..y1 {
                for ch in 0..c {
                    let plane = &s[ch * h * w + y * w..ch * h * w + y * w + w];
                    let row = &mut d[y * w * c..(y + 1) * w * c];
                    for x in 0..w {
                        row[x * c + ch] = plane[x];
                    }
                }
            }
        });
        Tensor { h, w, c, data: out }
    }

    /// Cuts a channel range out of a tensor (used by the SPP-like split).
    pub fn slice_channels(&self, start: usize, len: usize) -> Tensor {
        let _p = OpTimer::new("slice");
        let rows = self.rows();
        let c = self.c;
        let mut out = uninit(rows * len);
        let src = self.data.as_ptr() as usize;
        let dst = out.as_mut_ptr() as usize;
        super::pool::run_chunked(rows, |r0, r1| unsafe {
            let s = std::slice::from_raw_parts(src as *const f32, rows * c);
            let d = std::slice::from_raw_parts_mut(dst as *mut f32, rows * len);
            for r in r0..r1 {
                d[r * len..(r + 1) * len].copy_from_slice(&s[r * c + start..r * c + start + len]);
            }
        });
        Tensor { h: self.h, w: self.w, c: len, data: out }
    }
}

/// `out[r0..r1, ob*64..] = x @ w + b` for one 64-wide output-channel block.
/// `w` is padded to `[ic][ceil(oc/64)*64]` and `b` likewise so the 512-bit loads
/// never run past the end of a row.
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_ob(
    x: *const f32,
    w: *const f32,
    b: *const f32,
    ic: usize,
    oc: usize,
    ob: usize,
    out: &mut [f32],
    r0: usize,
    r1: usize,
) {
    use std::arch::x86_64::*;
    let ws = oc.div_ceil(64) * 64;
    let mut q = r0;
    // Six rows per pass through the weights: 24 accumulators still fit in the 32 zmm
    // registers next to the four weight vectors, and a deeper accumulator block hides more
    // of the FMA latency than four rows does. The 4-row and 1-row steps only handle the
    // tail of a band.
    while q + 6 <= r1 {
        gemm_rows::<6>(x, w, b, ic, oc, ws, ob, out, q);
        q += 6;
    }
    while q + 4 <= r1 {
        gemm_rows::<4>(x, w, b, ic, oc, ws, ob, out, q);
        q += 4;
    }
    while q < r1 {
        gemm_rows::<1>(x, w, b, ic, oc, ws, ob, out, q);
        q += 1;
    }
}

/// `R` rows x 64 output channels, `4R` accumulators.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn gemm_rows<const R: usize>(
    x: *const f32,
    w: *const f32,
    b: *const f32,
    ic: usize,
    oc: usize,
    ws: usize,
    ob: usize,
    out: &mut [f32],
    q: usize,
) {
    use std::arch::x86_64::*;
    let mut a = [[_mm512_setzero_ps(); 4]; R];
    for i in 0..ic {
        let wp = w.add(i * ws + ob * 64);
        let w0 = _mm512_loadu_ps(wp);
        let w1 = _mm512_loadu_ps(wp.add(16));
        let w2 = _mm512_loadu_ps(wp.add(32));
        let w3 = _mm512_loadu_ps(wp.add(48));
        for j in 0..R {
            let xv = _mm512_set1_ps(*x.add((q + j) * ic + i));
            a[j][0] = _mm512_fmadd_ps(xv, w0, a[j][0]);
            a[j][1] = _mm512_fmadd_ps(xv, w1, a[j][1]);
            a[j][2] = _mm512_fmadd_ps(xv, w2, a[j][2]);
            a[j][3] = _mm512_fmadd_ps(xv, w3, a[j][3]);
        }
    }
    for j in 0..R {
        for k in 0..4 {
            let base = ob * 64 + k * 16;
            if base >= oc {
                continue;
            }
            let v = _mm512_add_ps(a[j][k], _mm512_loadu_ps(b.add(base)));
            let dst = out.as_mut_ptr().add((q + j) * oc + base);
            let rem = oc - base;
            if rem >= 16 {
                _mm512_storeu_ps(dst, v);
            } else {
                let mut tmp = [0f32; 16];
                _mm512_storeu_ps(tmp.as_mut_ptr(), v);
                std::ptr::copy_nonoverlapping(tmp.as_ptr(), dst, rem);
            }
        }
    }
}

/// Per-row layer norm, vectorised over the channel axis. The only deviation from the
/// scalar version is f32 rounding in the order of the reductions.
unsafe fn layer_norm_row(row: &mut [f32], gamma: *const f32, beta: *const f32, eps: f32) {
    use std::arch::x86_64::*;
    let c = row.len();
    let mut sum = _mm512_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= c {
        sum = _mm512_add_ps(sum, _mm512_loadu_ps(row.as_ptr().add(i)));
        i += 16;
    }
    let mut mean: f32 = reduce_lanes(sum);
    while i < c {
        mean += row[i];
        i += 1;
    }
    mean /= c as f32;
    let mv = _mm512_set1_ps(mean);
    let mut vs = _mm512_setzero_ps();
    i = 0;
    while i + 16 <= c {
        let d = _mm512_sub_ps(_mm512_loadu_ps(row.as_ptr().add(i)), mv);
        vs = _mm512_fmadd_ps(d, d, vs);
        i += 16;
    }
    let mut var: f32 = reduce_lanes(vs);
    while i < c {
        let d = row[i] - mean;
        var += d * d;
        i += 1;
    }
    var /= c as f32;
    let inv = 1.0 / (var + eps).sqrt();
    let iv = _mm512_set1_ps(inv);
    i = 0;
    while i + 16 <= c {
        let d = _mm512_sub_ps(_mm512_loadu_ps(row.as_ptr().add(i)), mv);
        let g = _mm512_loadu_ps(gamma.add(i));
        let bb = _mm512_loadu_ps(beta.add(i));
        let y = _mm512_fmadd_ps(_mm512_mul_ps(d, iv), g, bb);
        _mm512_storeu_ps(row.as_mut_ptr().add(i), y);
        i += 16;
    }
    while i < c {
        row[i] = (row[i] - mean) * inv * *gamma.add(i) + *beta.add(i);
        i += 1;
    }
}

#[inline(always)]
unsafe fn reduce_lanes(v: std::arch::x86_64::__m512) -> f32 {
    use std::arch::x86_64::*;
    let h = _mm256_add_ps(_mm512_castps512_ps256(v), _mm512_extractf32x8_ps(v, 1));
    let q = _mm_add_ps(_mm256_castps256_ps128(h), _mm256_extractf128_ps(h, 1));
    let q = _mm_hadd_ps(q, q);
    _mm_cvtss_f32(_mm_hadd_ps(q, q))
}

unsafe fn softmax_row(row: &mut [f32]) {
    use std::arch::x86_64::*;
    let c = row.len();
    let mut mx = _mm512_set1_ps(f32::NEG_INFINITY);
    let mut i = 0usize;
    while i + 16 <= c {
        mx = _mm512_max_ps(mx, _mm512_loadu_ps(row.as_ptr().add(i)));
        i += 16;
    }
    let mut m = reduce_lanes(mx);
    while i < c {
        if row[i] > m {
            m = row[i];
        }
        i += 1;
    }
    let mv = _mm512_set1_ps(m);
    let mut acc = _mm512_setzero_ps();
    i = 0;
    while i + 16 <= c {
        let e = exp512(_mm512_sub_ps(_mm512_loadu_ps(row.as_ptr().add(i)), mv));
        _mm512_storeu_ps(row.as_mut_ptr().add(i), e);
        acc = _mm512_add_ps(acc, e);
        i += 16;
    }
    let mut sum = reduce_lanes(acc);
    while i < c {
        row[i] = (row[i] - m).exp();
        sum += row[i];
        i += 1;
    }
    let inv = 1.0 / sum;
    let iv = _mm512_set1_ps(inv);
    i = 0;
    while i + 16 <= c {
        _mm512_storeu_ps(
            row.as_mut_ptr().add(i),
            _mm512_mul_ps(_mm512_loadu_ps(row.as_ptr().add(i)), iv),
        );
        i += 16;
    }
    while i < c {
        row[i] *= inv;
        i += 1;
    }
}

/// `dst[o..e] = a[o..e] + b[o..e]`.
#[allow(clippy::too_many_arguments)]
unsafe fn add_to(dst: *mut f32, a: *const f32, b: *const f32, o: usize, e: usize) {
    use std::arch::x86_64::*;
    let mut i = o;
    while i + 16 <= e {
        let x = _mm512_add_ps(_mm512_loadu_ps(a.add(i)), _mm512_loadu_ps(b.add(i)));
        _mm512_storeu_ps(dst.add(i), x);
        i += 16;
    }
    while i < e {
        *dst.add(i) = *a.add(i) + *b.add(i);
        i += 1;
    }
}

/// `dst[o..e] += src[o..e]`.
unsafe fn add_block(dst: *mut f32, src: *const f32, o: usize, e: usize) {
    use std::arch::x86_64::*;
    let mut i = o;
    while i + 16 <= e {
        let x = _mm512_add_ps(_mm512_loadu_ps(dst.add(i)), _mm512_loadu_ps(src.add(i)));
        _mm512_storeu_ps(dst.add(i), x);
        i += 16;
    }
    while i < e {
        *dst.add(i) += *src.add(i);
        i += 1;
    }
}

/// `x * sigmoid(x)` over a block, exp evaluated as 2^(x*log2e).
unsafe fn silu_block(p: *mut f32, n: usize) {    use std::arch::x86_64::*;
    let one = _mm512_set1_ps(1.0);
    let zero = _mm512_setzero_ps();
    let vec = n / 16 * 16;
    let mut i = 0usize;
    while i < vec {
        let x = _mm512_loadu_ps(p.add(i));
        let e = exp512(_mm512_sub_ps(zero, x));
        let d = _mm512_div_ps(x, _mm512_add_ps(one, e));
        _mm512_storeu_ps(p.add(i), d);
        i += 16;
    }
    while i < n {
        let v = *p.add(i);
        *p.add(i) = v / (1.0 + (-v).exp());
        i += 1;
    }
}

/// exp(x) as 2^(x*log2e); polynomial on the fractional part, ~1e-7 relative error.
#[inline(always)]
pub(super) unsafe fn exp512(x: std::arch::x86_64::__m512) -> std::arch::x86_64::__m512 {
    use std::arch::x86_64::*;
    let t = _mm512_mul_ps(x, _mm512_set1_ps(std::f32::consts::LOG2_E));
    let n = _mm512_roundscale_ps(t, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    let f = _mm512_sub_ps(t, n);
    let mut p = _mm512_set1_ps(0.000_215_241_24);
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(0.001_335_144_1));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(0.009_618_129));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(0.055_504_11));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(0.240_226_5));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(0.693_147_18));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(1.0));
    _mm512_scalef_ps(p, n)
}

/// Vectorised Abramowitz & Stegun 7.1.26, the same polynomial as the scalar `erf` below.
#[inline(always)]
unsafe fn erf512(x: std::arch::x86_64::__m512) -> std::arch::x86_64::__m512 {
    use std::arch::x86_64::*;
    let zero = _mm512_setzero_ps();
    let one = _mm512_set1_ps(1.0);
    let neg = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(x, zero);
    let ax = _mm512_mask_sub_ps(x, neg, zero, x);
    let t = _mm512_div_ps(one, _mm512_fmadd_ps(_mm512_set1_ps(0.327_591_1), ax, one));
    let mut p = _mm512_set1_ps(1.061_405_4);
    p = _mm512_fmadd_ps(p, t, _mm512_set1_ps(-1.453_152_1));
    p = _mm512_fmadd_ps(p, t, _mm512_set1_ps(1.421_413_8));
    p = _mm512_fmadd_ps(p, t, _mm512_set1_ps(-0.284_496_72));
    p = _mm512_fmadd_ps(p, t, _mm512_set1_ps(0.254_829_59));
    p = _mm512_mul_ps(p, t);
    p = _mm512_mul_ps(p, exp512(_mm512_sub_ps(zero, _mm512_mul_ps(ax, ax))));
    let y = _mm512_sub_ps(one, p);
    _mm512_mask_sub_ps(y, neg, zero, y)
}

/// Abramowitz & Stegun 7.1.26; |error| < 1.5e-7, enough for f32 activations.
pub fn erf(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * x);
    let y = 1.0
        - (((((1.061_405_4 * t - 1.453_152_1) * t + 1.421_413_8) * t - 0.284_496_72) * t
            + 0.254_829_59)
            * t
            * (-x * x).exp());
    sign * y
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bench_alloc() {
        for mb in [0.3f64, 2.5, 10.0] {
            let n = (mb * 1024.0 * 1024.0 / 4.0) as usize;
            let iters = 500;
            let t = std::time::Instant::now();
            for _ in 0..iters {
                let mut v = Vec::<f32>::with_capacity(n);
                unsafe { v.set_len(n) };
                v[0] = 1.0;
                v[n - 1] = 2.0;
                std::hint::black_box(&v);
            }
            let fresh = t.elapsed().as_secs_f64() * 1e6 / iters as f64;

            let mut v = Vec::<f32>::with_capacity(n);
            unsafe { v.set_len(n) };
            let t = std::time::Instant::now();
            for _ in 0..iters {
                v[0] = 1.0;
                v[n - 1] = 2.0;
                std::hint::black_box(&v);
            }
            let reuse = t.elapsed().as_secs_f64() * 1e6 / iters as f64;
            println!("{mb:5.1} MB  fresh alloc+touch {fresh:8.1} us   reuse {reuse:8.1} us");
        }
    }

    #[test]
    fn concat_and_slice_roundtrip() {
        let a = Tensor::from_vec(1, 2, 2, vec![1., 2., 3., 4.]);
        let b = Tensor::from_vec(1, 2, 3, vec![5., 6., 7., 8., 9., 10.]);
        let c = Tensor::concat(&[&a, &b]);
        assert_eq!((c.h, c.w, c.c), (1, 2, 5));
        assert_eq!(c.data, vec![1., 2., 5., 6., 7., 3., 4., 8., 9., 10.]);
        let s = c.slice_channels(2, 3);
        assert_eq!(s.data, vec![5., 6., 7., 8., 9., 10.]);
    }

    #[test]
    fn upsample_and_pool() {
        let t = Tensor::from_vec(2, 2, 1, vec![1., 2., 3., 4.]);
        let u = t.upsample2();
        assert_eq!((u.h, u.w), (4, 4));
        assert_eq!(u.data, vec![1., 1., 2., 2., 1., 1., 2., 2., 3., 3., 4., 4., 3., 3., 4., 4.]);
        let p = u.maxpool2();
        assert_eq!(p.data, vec![1., 2., 3., 4.]);
    }

    #[test]
    fn layer_norm_normalises() {
        let mut t = Tensor::from_vec(1, 1, 4, vec![1., 2., 3., 4.]);
        t.layer_norm_inplace(&[1.0; 4], &[0.0; 4], 1e-5);
        let mean: f32 = t.data.iter().sum::<f32>() / 4.0;
        let var: f32 = t.data.iter().map(|v| v * v).sum::<f32>() / 4.0;
        assert!(mean.abs() < 1e-5, "mean {mean}");
        assert!((var - 1.0).abs() < 1e-3, "var {var}");
    }

    #[test]
    fn linear_matches_reference() {
        let x = Tensor::from_vec(1, 2, 3, vec![1., 2., 3., 4., 5., 6.]);
        // rows padded to 64 wide, as the loader does
        let mut w = vec![0f32; 3 * 64];
        for i in 0..3 {
            w[i * 64] = i as f32;
            w[i * 64 + 1] = i as f32 + 0.5;
        }
        let mut b = vec![0f32; 64];
        b[0] = 0.1;
        b[1] = -0.1;
        let y = x.linear(&w, &b, 2);
        // row 0: [1,2,3] @ [[0,0.5],[1,1.5],[2,2.5]] = [8, 11]
        assert!((y.data[0] - 8.1).abs() < 1e-5);
        assert!((y.data[1] - 10.9).abs() < 1e-5);
    }

    #[test]
    fn gelu_matches_reference_values() {
        let mut t = Tensor::from_vec(1, 1, 3, vec![0.0, 1.0, -1.0]);
        t.gelu_inplace();
        assert!((t.data[0]).abs() < 1e-6);
        assert!((t.data[1] - 0.841_344_7).abs() < 1e-5);
        assert!((t.data[2] + 0.158_655_3).abs() < 1e-5);
    }

    #[test]
    fn softmax_sums_to_one() {
        let mut t = Tensor::from_vec(1, 2, 3, vec![1., 2., 3., -1., 0., 1.]);
        t.softmax_inplace();
        for r in t.data.chunks(3) {
            let s: f32 = r.iter().sum();
            assert!((s - 1.0).abs() < 1e-5);
        }
    }
}
