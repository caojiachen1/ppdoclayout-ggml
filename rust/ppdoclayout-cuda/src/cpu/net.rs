//! V4 network on the CPU executor: weight loading and the full forward pass.
//!
//! Layer order, shapes and activations mirror `model::Net::forward`, which is the graph
//! already validated against the ORT reference on the CUDA side.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{bail, Result};

use std::arch::x86_64::{_mm512_add_ps, _mm512_fmadd_ps, _mm512_loadu_ps, _mm512_mul_ps, _mm512_set1_ps, _mm512_setzero_ps, _mm512_storeu_ps};

use crate::cpu::conv::{Act, PackedConv};
use crate::cpu::dw::PackedDw;
use crate::cpu::tensor::Tensor;
use crate::weights::Weights;

pub const IMG: usize = 800;
pub const DM: usize = 256;
pub const NQ: usize = 300;
pub const NC: usize = 25;
pub const NTOK: usize = 13125;
const NHEAD: usize = 8;
const HDIM: usize = 32;
const LN_EPS: f32 = 1e-5;

// ---------------------------------------------------------------- conv statistics
//
// Printing one line per conv from inside the timed region distorts the numbers badly
// (a redirected stderr write costs milliseconds here), so timings are accumulated and
// reported once at the end of a forward pass.

macro_rules! prof {
    ($($arg:tt)*) => {
        prof_push(format!($($arg)*))
    };
}

static PROF_BUF: std::sync::Mutex<String> = std::sync::Mutex::new(String::new());

pub fn prof_push(s: String) {
    let mut g = match PROF_BUF.lock() {
        Ok(g) => g,
        Err(e) => e.into_inner(),
    };
    g.push_str(&s);
    g.push('\n');
}

pub fn prof_flush() {
    let s = {
        let mut g = match PROF_BUF.lock() {
            Ok(g) => g,
            Err(e) => e.into_inner(),
        };
        std::mem::take(&mut *g)
    };
    if !s.is_empty() {
        eprint!("{s}");
    }
}

static CONV_STATS: std::sync::Mutex<Option<HashMap<String, ConvStat>>> = std::sync::Mutex::new(None);

#[derive(Clone, Copy)]
struct ConvStat {
    ns: u64,
    calls: u32,
    shape: (usize, usize, usize, usize, usize, usize),
}

fn conv_stat(name: &str, i: (usize, usize, usize), o: (usize, usize, usize), ns: u64) {
    let mut g = match CONV_STATS.lock() {
        Ok(g) => g,
        Err(e) => e.into_inner(),
    };
    let m = g.get_or_insert_with(HashMap::new);
    let e = m.entry(name.to_string()).or_insert(ConvStat {
        ns: 0,
        calls: 0,
        shape: (i.0, i.1, i.2, o.0, o.1, o.2),
    });
    e.ns += ns;
    e.calls += 1;
}

pub fn conv_ns() -> u64 {
    let g = match CONV_STATS.lock() {
        Ok(g) => g,
        Err(e) => e.into_inner(),
    };
    g.as_ref().map_or(0, |m| m.values().map(|s| s.ns).sum())
}

pub fn conv_report() {    let m = {
        let mut g = match CONV_STATS.lock() {
            Ok(g) => g,
            Err(e) => e.into_inner(),
        };
        g.take()
    };
    let Some(m) = m else { return };
    let mut v: Vec<(&String, ConvStat)> = m.iter().map(|(k, s)| (k, *s)).collect();
    v.sort_by(|a, b| b.1.ns.cmp(&a.1.ns));
    let total: u64 = v.iter().map(|(_, s)| s.ns).sum();
    prof!("[conv] {} layers  {:.1} ms total", v.len(), total as f64 / 1e6);
    for (name, s) in v.iter().take(28) {
        let (ih, iw, ic, oh, ow, oc) = s.shape;
        prof!(
            "  {:<22} {:>3}x{:<3}x{:<4} -> {:>3}x{:<3}x{:<4} {:>4}x {:7.2} ms",
            name,
            ih,
            iw,
            ic,
            oh,
            ow,
            oc,
            s.calls,
            s.ns as f64 / 1e6
        );
    }
}

pub struct Backbone {
    pub st1: Tensor,
    pub st2: Tensor,
    pub st3: Tensor,
    pub stem4: Tensor,
    pub st0: Tensor,
}

pub struct Outputs {
    pub logits: Vec<f32>,
    pub boxes: Vec<f32>,
    pub rel: Vec<f32>,
    pub roor: Vec<f32>,
    pub warp: Vec<f32>,
}

pub struct CpuNet {
    convs: HashMap<String, PackedConv>,
    dws: HashMap<String, PackedDw>,
    lins: HashMap<String, (Vec<f32>, Vec<f32>, usize)>,
    lns: HashMap<String, (Vec<f32>, Vec<f32>)>,
    pos: Vec<f32>,
    valid: Vec<f32>,
    anchor: Vec<f32>,
    coord: Vec<f32>,
    pub warp_centers: Vec<f32>,
    pub s2r_a: f32,
    pub version: i32,
}

/// name, kernel, stride, pad, dilation, activation
type Spec = (String, usize, usize, usize, usize, Act);

fn specs() -> Vec<Spec> {
    let mut v: Vec<Spec> = Vec::new();
    macro_rules! push {
        ($n:expr, $k:expr, $s:expr, $p:expr, $d:expr, $a:expr) => {
            v.push(($n.to_string(), $k, $s, $p, $d, $a))
        };
    }

    push!("stem1", 3, 2, 1, 1, Act::Relu);
    push!("stem2a", 2, 1, 0, 1, Act::Relu);
    push!("stem2b", 2, 1, 0, 1, Act::Relu);
    push!("stem3", 3, 2, 1, 1, Act::Relu);
    push!("stem4", 1, 1, 0, 1, Act::Relu);

    for pfx in ["st0.b0", "st1.b0"] {
        for l in 0..6 {
            push!(format!("{pfx}.l{l}"), 3, 1, 1, 1, Act::Relu);
        }
        push!(format!("{pfx}.agg0"), 1, 1, 0, 1, Act::Relu);
        push!(format!("{pfx}.agg1"), 1, 1, 0, 1, Act::Relu);
    }
    push!("st1.ds", 3, 2, 1, 1, Act::None);

    for (pfx, n) in [("st2", 3usize), ("st3", 1usize)] {
        push!(format!("{pfx}.ds"), 3, 2, 1, 1, Act::None);
        for b in 0..n {
            for l in 0..6 {
                push!(format!("{pfx}.b{b}.l{l}.c1"), 1, 1, 0, 1, Act::None);
                push!(format!("{pfx}.b{b}.l{l}.c2"), 5, 1, 2, 1, Act::Relu);
            }
            push!(format!("{pfx}.b{b}.agg0"), 1, 1, 0, 1, Act::Relu);
            push!(format!("{pfx}.b{b}.agg1"), 1, 1, 0, 1, Act::Relu);
        }
    }

    push!("enc_in0", 1, 1, 0, 1, Act::None);
    push!("enc_in1", 1, 1, 0, 1, Act::None);
    push!("enc_in2", 1, 1, 0, 1, Act::None);
    push!("lat0", 1, 1, 0, 1, Act::Silu);
    push!("lat1", 1, 1, 0, 1, Act::Silu);
    for p in ["fpn0", "fpn1", "pan0", "pan1"] {
        push!(format!("{p}.c1"), 1, 1, 0, 1, Act::Silu);
        push!(format!("{p}.c2"), 1, 1, 0, 1, Act::Silu);
        for b in 0..3 {
            push!(format!("{p}.bn{b}.c1"), 3, 1, 1, 1, Act::None);
            push!(format!("{p}.bn{b}.c2"), 1, 1, 0, 1, Act::None);
        }
    }
    push!("pand0", 3, 2, 1, 1, Act::Silu);
    push!("pand1", 3, 2, 1, 1, Act::Silu);
    push!("dec_in0", 1, 1, 0, 1, Act::None);
    push!("dec_in1", 1, 1, 0, 1, Act::None);
    push!("dec_in2", 1, 1, 0, 1, Act::None);
    push!("dfm.0", 3, 1, 1, 1, Act::Relu);
    push!("dfm.2", 3, 1, 2, 2, Act::Relu);
    push!("dfm.4", 3, 1, 4, 4, Act::Relu);
    push!("dfm.6", 1, 1, 0, 1, Act::None);
    // V3 mask feature head (absent from V4 checkpoints, skipped when missing)
    for p in ["mh0.0", "mh1.0", "mh2.0", "mh2.2", "mh.out", "mlat", "mout.base"] {
        push!(p, 3, 1, 1, 1, Act::Silu);
    }
    push!("mout.conv", 1, 1, 0, 1, Act::None);
    v
}

impl CpuNet {
    pub fn load(path: &Path) -> Result<Self> {
        // The kernels are written with AVX-512 intrinsics. A build that does not
        // enable those features still runs, but rustc cannot inline the intrinsics
        // and the whole graph lands ~25x slower, so say it out loud instead of
        // leaving a silently degraded binary in place.
        #[cfg(not(target_feature = "avx512f"))]
        eprintln!(
            "[ppdl] warning: built without AVX-512; the CPU executor will be ~25x slower. \
             Build with RUSTFLAGS=\"-C target-cpu=native\"."
        );
        let g = Weights::open(path)?;
        if g.version != 3 && g.version != 4 {
            bail!("CPU engine supports V3 and V4 (gguf says v{})", g.version);
        }
        let v3 = g.version == 3;

        let mut convs = HashMap::new();
        let mut dws = HashMap::new();
        for (name, k, st, pad, dil, act) in specs() {
            let wn = format!("{name}.weight");
            let dims = match g.shape(&wn) {
                Ok(d) => d,
                Err(_) => continue,
            };
            if dims.len() != 4 {
                continue;
            }
            let (ic, oc) = (dims[2], dims[3]);
            let w = g.f32(&wn)?;
            let b = g.f32(&format!("{name}.bias"))?;
            if ic == 1 && oc > 1 {
                dws.insert(name.clone(), PackedDw::pack(w, b, oc, k, st, pad, act));
            } else {
                convs.insert(
                    name.clone(),
                    PackedConv::pack(w, b, ic, oc, k, st, pad, dil, act),
                );
            }
        }

        // 2-D weights are linear layers stored [out][in]; transpose to [in][out]
        let mut lins = HashMap::new();
        for t in &g.tensors {
            if !t.name.ends_with(".weight") || t.dims.len() != 2 {
                continue;
            }
            let name = t.name.trim_end_matches(".weight").to_string();
            // gguf stores dims least-significant first: dims = [in, out], memory [out][in]
            let (i, o) = (t.dims[0], t.dims[1]);
            let src = g.f32(&t.name)?;
            // pad the output width to 64 so the SIMD kernel never reads past a row
            let os = o.div_ceil(64) * 64;
            let mut w = vec![0f32; i * os];
            for oo in 0..o {
                for ii in 0..i {
                    w[ii * os + oo] = src[oo * i + ii];
                }
            }
            let mut bias = g.f32(&format!("{name}.bias"))?.to_vec();
            bias.resize(os, 0.0);
            lins.insert(name.clone(), (w, bias, o));
        }

        let mut lns = HashMap::new();
        for t in &g.tensors {
            if !t.name.ends_with(".weight") || t.dims.len() != 1 {
                continue;
            }
            let name = t.name.trim_end_matches(".weight");
            if !name.contains(".ln") && !name.ends_with("_norm") {
                continue;
            }
            lns.insert(
                name.to_string(),
                (g.f32(&t.name)?.to_vec(), g.f32(&format!("{name}.bias"))?.to_vec()),
            );
        }

        // positional embedding 25x25: [sin_h 64 | cos_h 64 | sin_w 64 | cos_w 64]
        let mut pos = vec![0.0f32; DM * 625];
        {
            let mut omega = [0.0f64; 64];
            for (i, o) in omega.iter_mut().enumerate() {
                *o = 1.0 / 10000f64.powf(i as f64 / 64.0);
            }
            for h in 0..25 {
                for w in 0..25 {
                    let p = &mut pos[(h * 25 + w) * DM..(h * 25 + w + 1) * DM];
                    for i in 0..64 {
                        p[i] = (h as f64 * omega[i]).sin() as f32;
                        p[64 + i] = (h as f64 * omega[i]).cos() as f32;
                        p[128 + i] = (w as f64 * omega[i]).sin() as f32;
                        p[192 + i] = (w as f64 * omega[i]).cos() as f32;
                    }
                }
            }
        }

        let mut valid = vec![0.0f32; NTOK];
        let mut anchor = vec![0.0f32; NTOK * 10];
        {
            let eps = 1e-2f32;
            let mut t = 0usize;
            for l in 0..3 {
                let (w, h) = (100usize >> l, 100usize >> l);
                let wh = 0.05f32 * 2f32.powi(l as i32);
                let half = wh * 0.5;
                let (lo, hi) = (0.5 - half, 0.5 + half);
                for y in 0..h {
                    for x in 0..w {
                        let cx = (x as f32 + 0.5) / w as f32;
                        let cy = (y as f32 + 0.5) / h as f32;
                        valid[t] = if cx > eps && cx < 1.0 - eps && cy > eps && cy < 1.0 - eps {
                            1.0
                        } else {
                            0.0
                        };
                        let v = [cx, cy, lo, lo, hi, lo, hi, hi, lo, hi];
                        for k in 0..10 {
                            anchor[t * 10 + k] = if v[k] > eps && v[k] < 1.0 - eps {
                                (v[k] / (1.0 - v[k])).ln()
                            } else {
                                f32::INFINITY
                            };
                        }
                        t += 1;
                    }
                }
            }
        }

        let mut coord = vec![0.0f32; 2 * 50 * 50];
        for y in 0..50 {
            for x in 0..50 {
                coord[(y * 50 + x) * 2] = 2.0 * (x as f32 + 0.5) / 50.0 - 1.0;
                coord[(y * 50 + x) * 2 + 1] = 2.0 * (y as f32 + 0.5) / 50.0 - 1.0;
            }
        }

        Ok(CpuNet {
            convs,
            dws,
            lins,
            lns,
            pos,
            valid,
            anchor,
            coord,
            warp_centers: if v3 { Vec::new() } else { g.f32("dfm.bin_centers")?.to_vec() },
            s2r_a: g.s2r_a,
            version: g.version,
        })
    }

    fn threads(&self) -> usize {
        static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *N.get_or_init(|| {
            std::env::var("PPDL_CPU_THREADS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or_else(|| std::thread::available_parallelism().map(|v| v.get()).unwrap_or(8))
        })
    }

    fn prof(&self) -> bool {
        static P: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *P.get_or_init(|| std::env::var_os("PPDL_CPU_PROF").is_some())
    }

    // ---------------------------------------------------------------- primitives

    fn conv(&self, name: &str, x: &Tensor) -> Result<Tensor> {
        if !self.prof() {
            return self.conv_inner(name, x);
        }
        let t = std::time::Instant::now();
        let out = self.conv_inner(name, x)?;
        conv_stat(
            name,
            (x.h, x.w, x.c),
            (out.h, out.w, out.c),
            t.elapsed().as_nanos() as u64,
        );
        Ok(out)
    }

    fn conv_inner(&self, name: &str, x: &Tensor) -> Result<Tensor> {
        let n = self.threads();
        if let Some(d) = self.dws.get(name) {
            if d.c != x.c {
                bail!("{name}: input {} channels, depthwise expects {}", x.c, d.c);
            }
            let (oh, ow) = d.out_hw(x.h, x.w);
            let mut out = uninit_vec(oh * ow * d.c);
            d.forward(&x.data, x.h, x.w, &mut out, n);
            return Ok(Tensor { h: oh, w: ow, c: d.c, data: out });
        }
        let pc = self
            .convs
            .get(name)
            .ok_or_else(|| anyhow::anyhow!("missing conv {name}"))?;
        if pc.ic != x.c {
            bail!("{name}: input {} channels, weights expect {}", x.c, pc.ic);
        }
        let (oh, ow) = pc.out_hw(x.h, x.w);
        let mut out = uninit_vec(oh * ow * pc.oc);
        pc.forward(&x.data, x.h, x.w, &mut out, n);
        Ok(Tensor { h: oh, w: ow, c: pc.oc, data: out })
    }

    fn is_1x1(&self, name: &str) -> bool {
        self.convs
            .get(name)
            .is_some_and(|c| c.k == 1 && c.stride == 1 && c.pad == 0)
    }

    /// A 1x1 conv over several channel ranges that are never concatenated on the heap.
    fn conv_parts(&self, parts: &[&Tensor], name: &str) -> Result<Tensor> {
        let pc = self
            .convs
            .get(name)
            .ok_or_else(|| anyhow::anyhow!("missing conv {name}"))?;
        if !self.is_1x1(name) {
            let joined = Tensor::concat(parts);
            return self.conv(name, &joined);
        }
        let (h, w) = (parts[0].h, parts[0].w);
        let total: usize = parts.iter().map(|t| t.c).sum();
        if total != pc.ic {
            bail!("{name}: parts hold {total} channels, weights expect {}", pc.ic);
        }
        let list: Vec<(&[f32], usize)> = parts.iter().map(|t| (&t.data[..], t.c)).collect();
        let mut out = uninit_vec(h * w * pc.oc);
        let t = if self.prof() { Some(std::time::Instant::now()) } else { None };
        pc.forward_parts(&list, h, w, &mut out);
        if let Some(t) = t {
            conv_stat(name, (h, w, total), (h, w, pc.oc), t.elapsed().as_nanos() as u64);
        }
        Ok(Tensor { h, w, c: pc.oc, data: out })
    }

    fn linear(&self, x: &Tensor, name: &str, act: Act) -> Result<Tensor> {
        if !self.prof() {
            return self.linear_inner(x, name, act);
        }
        let t = std::time::Instant::now();
        let out = self.linear_inner(x, name, act)?;
        conv_stat(
            name,
            (x.h, x.w, x.c),
            (out.h, out.w, out.c),
            t.elapsed().as_nanos() as u64,
        );
        Ok(out)
    }

    fn linear_inner(&self, x: &Tensor, name: &str, act: Act) -> Result<Tensor> {
        let (w, b, oc) = self
            .lins
            .get(name)
            .ok_or_else(|| anyhow::anyhow!("missing linear {name}"))?;
        let ic = w.len() / (oc.div_ceil(64) * 64);
        if x.c != ic {
            bail!("{name}: input {} channels, weights expect {}", x.c, ic);
        }
        let mut t = x.linear(w, b, *oc);
        match act {
            Act::None => {}
            Act::Relu => t.relu_inplace(),
            Act::Silu => t.silu_inplace(),
        }
        Ok(t)
    }

    fn mlp3(&self, x: &Tensor, pfx: &str) -> Result<Tensor> {
        let a = self.linear(x, &format!("{pfx}.0"), Act::Relu)?;
        let b = self.linear(&a, &format!("{pfx}.1"), Act::Relu)?;
        self.linear(&b, &format!("{pfx}.2"), Act::None)
    }

    fn ln_inplace(&self, x: &mut Tensor, name: &str) -> Result<()> {
        let (g, b) = self
            .lns
            .get(name)
            .ok_or_else(|| anyhow::anyhow!("missing ln {name}"))?;
        x.layer_norm_inplace(g, b, LN_EPS);
        Ok(())
    }

    fn seq(&self, h: usize, c: usize, data: Vec<f32>) -> Tensor {
        Tensor::from_vec(h, 1, c, data)
    }

    // ---------------------------------------------------------------- backbone

    pub fn backbone(&self, img_chw: &[f32]) -> Result<Backbone> {
        let prof = self.prof();
        let mut t = std::time::Instant::now();
        let mut c0 = conv_ns();
        macro_rules! bb {
            ($tag:expr) => {
                if prof {
                    let c = conv_ns();
                    prof!(
                        "[b] {:<10} {:7.1} ms   conv {:6.1}  other {:6.1}",
                        $tag,
                        t.elapsed().as_secs_f64() * 1e3,
                        (c - c0) as f64 / 1e6,
                        (t.elapsed().as_nanos() as u64 - (c - c0)) as f64 / 1e6
                    );
                    t = std::time::Instant::now();
                    c0 = c;
                }
            };
        }
        let img = Tensor::from_chw(img_chw, IMG, IMG, 3);
        bb!("from_chw");

        let stem1 = self.conv("stem1", &img)?;
        dump_tensor("stem1", &stem1);
        let s1p = pad_rb(&stem1);
        bb!("stem1");
        let a2a = self.conv("stem2a", &s1p)?;
        let a2ap = pad_rb(&a2a);
        let a2b = self.conv("stem2b", &a2ap)?;
        let pl = pool2_s1(&s1p);
        let s1c = Tensor::concat(&[&pl, &a2b]);
        bb!("stem2");
        let s3 = self.conv("stem3", &s1c)?;
        let x0 = self.conv("stem4", &s3)?;
        dump_tensor("stem4", &x0);
        bb!("stem3+4");

        let st0 = self.hg_block(&x0, "st0.b0", false)?;
        dump_tensor("st0", &st0);
        bb!("st0");
        let ds1 = self.conv("st1.ds", &st0)?;
        let st1 = self.hg_block(&ds1, "st1.b0", false)?;
        dump_tensor("st1", &st1);
        bb!("st1");

        let ds2 = self.conv("st2.ds", &st1)?;
        let b0 = self.hg_block(&ds2, "st2.b0", true)?;
        let b1 = self.hg_block(&b0, "st2.b1", true)?;
        let mut st2 = b0;
        st2.add_inplace(&b1);
        let b2 = self.hg_block(&st2, "st2.b2", true)?;
        let mut st2b = st2;
        st2b.add_inplace(&b2);
        dump_tensor("st2", &st2b);
        bb!("st2");

        let ds3 = self.conv("st3.ds", &st2b)?;
        let st3 = self.hg_block(&ds3, "st3.b0", true)?;
        dump_tensor("st3", &st3);
        bb!("st3");
        Ok(Backbone { st1, st2: st2b, st3, stem4: x0, st0 })
    }

    fn hg_block(&self, x: &Tensor, pfx: &str, light: bool) -> Result<Tensor> {
        let prof = self.prof();
        let mut t = std::time::Instant::now();
        macro_rules! hb {
            ($tag:expr) => {
                if prof {
                    prof!("[h] {pfx:<10} {:<8} {:6.1} ms", $tag, t.elapsed().as_secs_f64() * 1e3);
                    t = std::time::Instant::now();
                }
            };
        }
        // x itself is the first tap, so it never gets copied: the joined map is fed straight
        // to the aggregating 1x1 conv, which only reads its inputs.
        let mut owned: Vec<Tensor> = Vec::with_capacity(6);
        let mut cur = if light {
            let a = self.conv(&format!("{pfx}.l0.c1"), x)?;
            self.conv(&format!("{pfx}.l0.c2"), &a)?
        } else {
            self.conv(&format!("{pfx}.l0"), x)?
        };
        owned.push(cur);
        for i in 1..6 {
            let it = std::time::Instant::now();
            cur = if light {
                let a = self.conv(&format!("{pfx}.l{i}.c1"), owned.last().unwrap())?;
                self.conv(&format!("{pfx}.l{i}.c2"), &a)?
            } else {
                self.conv(&format!("{pfx}.l{i}"), owned.last().unwrap())?
            };
            owned.push(cur);
            if prof {
                prof!("[i] {pfx:<10} l{i} {:6.2} ms", it.elapsed().as_secs_f64() * 1e3);
            }
        }
        hb!("layers");
        let mut refs: Vec<&Tensor> = Vec::with_capacity(7);
        refs.push(x);
        refs.extend(owned.iter());
        let agg = self.conv_parts(&refs, &format!("{pfx}.agg0"))?;
        hb!("agg0");
        let out = self.conv(&format!("{pfx}.agg1"), &agg);
        hb!("agg1");
        out
    }

    // ---------------------------------------------------------------- encoder

    fn repvgg(&self, x: &Tensor, pfx: &str) -> Result<Tensor> {
        // Two separate kernels: fusing the 1x1 branch into the 3x3 body measured 30% slower
        // on this shape — the extra weight bank pushes the accumulator block out of registers.
        let c1 = self.conv(&format!("{pfx}.c1"), x)?;
        let c2 = self.conv(&format!("{pfx}.c2"), x)?;
        let mut sum = c1;
        sum.add_inplace(&c2);
        sum.silu_inplace();
        Ok(sum)
    }

    fn csp(&self, parts: &[&Tensor], pfx: &str) -> Result<Tensor> {
        // both taps are 1x1 in every HGNet variant here, so the joined map never exists
        let joined = if self.is_1x1(&format!("{pfx}.c1")) && self.is_1x1(&format!("{pfx}.c2")) {
            None
        } else {
            Some(Tensor::concat(parts))
        };
        let mut cur = match &joined {
            None => self.conv_parts(parts, &format!("{pfx}.c1"))?,
            Some(j) => self.conv(&format!("{pfx}.c1"), j)?,
        };
        for i in 0..3 {
            cur = self.repvgg(&cur, &format!("{pfx}.bn{i}"))?;
        }
        let b = match &joined {
            None => self.conv_parts(parts, &format!("{pfx}.c2"))?,
            Some(j) => self.conv(&format!("{pfx}.c2"), j)?,
        };
        let mut out = cur;
        out.add_inplace(&b);
        Ok(out)
    }

    fn mha(&self, qk: &Tensor, v: &Tensor, t: usize, pfx: &str) -> Result<Tensor> {
        let q = self.linear(qk, &format!("{pfx}.q"), Act::None)?;
        let k = self.linear(qk, &format!("{pfx}.k"), Act::None)?;
        let vv = self.linear(v, &format!("{pfx}.v"), Act::None)?;
        let o = self.attn(&q, &k, &vv, t);
        self.linear(&o, &format!("{pfx}.o"), Act::None)
    }

    fn attn(&self, q: &Tensor, k: &Tensor, v: &Tensor, t: usize) -> Tensor {
        let scale = 1.0f32 / (HDIM as f32).sqrt();
        let mut out = uninit_vec(t * DM);
        let addr = out.as_mut_ptr() as usize;
        let nk = k.data.len() / DM;
        // Head-major packing. In the token-major layout one head's key row is 32 floats
        // out of a 256-float stride, so every score reads a fresh cache line and the whole
        // key matrix is re-streamed once per query. Packed, one head's keys are 38 KB at
        // 300 tokens and stay resident for the entire score map.
        let pk = pack_heads(&k.data, nk);
        let pv = pack_heads(&v.data, nk);
        let pq = pack_heads(&q.data, t);
        let (qip, kip, vip) = (
            pq.as_ptr() as usize,
            pk.as_ptr() as usize,
            pv.as_ptr() as usize,
        );
        // Keys beyond a few thousand are the cross-attention case (13125
        // tokens); split those over query blocks so all cores stay busy. The self-attention
        // side is only eight heads, so it needs three blocks just to fill twelve threads.
        let nblk = if nk >= 4096 { 2 } else { 3 };
        let per = t.div_ceil(nblk);
        super::pool::run(NHEAD * nblk, |task| unsafe {
            let hh = task / nblk;
            let bi = task % nblk;
            let o = std::slice::from_raw_parts_mut(addr as *mut f32, t * DM);
            let (qp, kp, vp) = (
                (qip as *const f32).add(hh * t * HDIM),
                (kip as *const f32).add(hh * nk * HDIM),
                (vip as *const f32).add(hh * nk * HDIM),
            );
            let mut sc = vec![0f32; nk];
            let off = hh * HDIM;
            let i0 = bi * per;
            let i1 = (i0 + per).min(t);
            for i in i0..i1 {
                let qv = qp.add(i * HDIM);
                let mut mx = f32::NEG_INFINITY;
                // four independent dependency chains so the horizontal reductions of
                // consecutive keys overlap instead of serialising
                let mut j = 0usize;
                while j + 4 <= nk {
                    let d0 = dot32(qv, kp.add((j) * HDIM)) * scale;
                    let d1 = dot32(qv, kp.add((j + 1) * HDIM)) * scale;
                    let d2 = dot32(qv, kp.add((j + 2) * HDIM)) * scale;
                    let d3 = dot32(qv, kp.add((j + 3) * HDIM)) * scale;
                    sc[j] = d0;
                    sc[j + 1] = d1;
                    sc[j + 2] = d2;
                    sc[j + 3] = d3;
                    let m4 = d0.max(d1).max(d2).max(d3);
                    if m4 > mx {
                        mx = m4;
                    }
                    j += 4;
                }
                while j < nk {
                    let d = dot32(qv, kp.add(j * HDIM)) * scale;
                    sc[j] = d;
                    if d > mx {
                        mx = d;
                    }
                    j += 1;
                }
                let mut sum = 0f32;
                {
                    // The softmax exponentials are the bulk of the self-attention work at
                    // 300 keys (90k libm calls per layer); sixteen lanes at a time instead.
                    use std::arch::x86_64::*;
                    let mxv = _mm512_set1_ps(mx);
                    let sp = sc.as_mut_ptr();
                    let mut acc = _mm512_setzero_ps();
                    let mut j = 0usize;
                    while j + 16 <= nk {
                        let e = super::tensor::exp512(_mm512_sub_ps(
                            _mm512_loadu_ps(sp.add(j)),
                            mxv,
                        ));
                        _mm512_storeu_ps(sp.add(j), e);
                        acc = _mm512_add_ps(acc, e);
                        j += 16;
                    }
                    sum = hsum512(acc);
                    while j < nk {
                        let e = (*sp.add(j) - mx).exp();
                        *sp.add(j) = e;
                        sum += e;
                        j += 1;
                    }
                }
                let inv = 1.0 / sum;
                let dst = o.as_mut_ptr().add(i * DM + off);
                let mut acc0 = _mm512_setzero_ps();
                let mut acc1 = _mm512_setzero_ps();
                for (j, sj) in sc.iter().enumerate() {
                    let w = _mm512_set1_ps(*sj * inv);
                    let vv = vp.add(j * HDIM);
                    acc0 = _mm512_fmadd_ps(w, _mm512_loadu_ps(vv), acc0);
                    acc1 = _mm512_fmadd_ps(w, _mm512_loadu_ps(vv.add(16)), acc1);
                }
                _mm512_storeu_ps(dst, acc0);
                _mm512_storeu_ps(dst.add(16), acc1);
            }
        });
        Tensor::from_vec(t, 1, DM, out)
    }

    unsafe fn deform(&self, val: &Tensor, off: &Tensor, aw: &Tensor, r: &Tensor, rd: usize) -> Tensor {
        const LVL_W: [usize; 3] = [100, 50, 25];
        const LVL_START: [usize; 3] = [0, 10000, 12500];
        let mut out = vec![0f32; NQ * DM];
        let quad = |rq: &[f32], base: usize| -> f32 {
            let a = rq[base] - 0.5;
            let b = rq[base + 2] - 0.5;
            let c = rq[base + 4] - 0.5;
            let d = rq[base + 6] - 0.5;
            a.max(b).max(c).max(d) - a.min(b).min(c).min(d)
        };
        let op = out.as_mut_ptr() as usize;
        super::pool::run_chunked(NQ, |q0, q1| unsafe {
            let out = std::slice::from_raw_parts_mut(op as *mut f32, NQ * DM);
            for q in q0..q1 {
            let rq = &r.data[q * rd..q * rd + rd];
            let (cx, cy) = (rq[0], rq[1]);
            let (w, hh) = if rd == 4 { (rq[2], rq[3]) } else { (quad(rq, 2), quad(rq, 3)) };
            for h in 0..NHEAD {
                let a = &aw.data[q * 96 + h * 12..q * 96 + h * 12 + 12];
                let amax = a.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut wv = [0f32; 12];
                let mut wsum = 0f32;
                for i in 0..12 {
                    let e = (a[i] - amax).exp();
                    wv[i] = e;
                    wsum += e;
                }
                for v in wv.iter_mut() {
                    *v /= wsum;
                }
                let mut a0 = _mm512_setzero_ps();
                let mut a1 = _mm512_setzero_ps();
                for l in 0..3 {
                    let (lw, lh) = (LVL_W[l], LVL_W[l]);
                    for p in 0..4 {
                        let o = ((h * 3 + l) * 4 + p) * 2;
                        let ox = off.data[q * 192 + o];
                        let oy = off.data[q * 192 + o + 1];
                        let lx = cx + ox * 0.25 * w * 0.5;
                        let ly = cy + oy * 0.25 * hh * 0.5;
                        let fx = lx * lw as f32 - 0.5;
                        let fy = ly * lh as f32 - 0.5;
                        let x0 = fx.floor() as isize;
                        let y0 = fy.floor() as isize;
                        let tx = fx - x0 as f32;
                        let ty = fy - y0 as f32;
                        let wt = wv[l * 4 + p];
                        let cw = [(1.0 - tx) * (1.0 - ty), tx * (1.0 - ty), (1.0 - tx) * ty, tx * ty];
                        let xs = [x0, x0 + 1, x0, x0 + 1];
                        let ys = [y0, y0, y0 + 1, y0 + 1];
                        for kk in 0..4 {
                            let (xx, yy) = (xs[kk], ys[kk]);
                            if xx < 0 || xx >= lw as isize || yy < 0 || yy >= lh as isize || cw[kk] == 0.0 {
                                continue;
                            }
                            let row = LVL_START[l] + yy as usize * lw + xx as usize;
                            let src = val.data.as_ptr().add(row * DM + h * HDIM);
                            let c = _mm512_set1_ps(wt * cw[kk]);
                            a0 = _mm512_fmadd_ps(c, _mm512_loadu_ps(src), a0);
                            a1 = _mm512_fmadd_ps(c, _mm512_loadu_ps(src.add(16)), a1);
                        }
                    }
                }
                let dst = out.as_mut_ptr().add(q * DM + h * HDIM);
                _mm512_storeu_ps(dst, a0);
                _mm512_storeu_ps(dst.add(16), a1);
            }
            }
        });
        Tensor::from_vec(NQ, 1, DM, out)
    }

    fn topk(&self, logits: &[f32]) -> Vec<usize> {
        let mut scored: Vec<(f32, usize)> = (0..NTOK)
            .map(|t| {
                let row = &logits[t * NC..t * NC + NC];
                (row.iter().cloned().fold(f32::NEG_INFINITY, f32::max), t)
            })
            .collect();
        scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal).then(a.1.cmp(&b.1)));
        scored.iter().take(NQ).map(|v| v.1).collect()
    }

    // ---------------------------------------------------------------- forward

    pub fn forward(&self, img_chw: &[f32]) -> Result<Outputs> {
        let v3 = self.version == 3;
        let prof = self.prof();
        let mut lap = std::time::Instant::now();
        let mut conv_lap = conv_ns();
        macro_rules! lap {
            ($tag:expr) => {
                if prof {
                    let c = conv_ns();
                    prof!(
                        "[t] {:<14} {:7.1} ms   conv {:6.1}  other {:6.1}",
                        $tag,
                        lap.elapsed().as_secs_f64() * 1e3,
                        (c - conv_lap) as f64 / 1e6,
                        (lap.elapsed().as_nanos() as u64 - (c - conv_lap)) as f64 / 1e6
                    );
                    lap = std::time::Instant::now();
                    conv_lap = c;
                }
            };
        }
        let bb = self.backbone(img_chw)?;
        lap!("backbone");

        let p8 = self.conv("enc_in0", &bb.st1)?;
        dump_tensor("p8", &p8);
        let p16 = self.conv("enc_in1", &bb.st2)?;
        dump_tensor("p16", &p16);
        let p32 = self.conv("enc_in2", &bb.st3)?;
        dump_tensor("p32_in", &p32);
        lap!("enc_in");

        // AIFI over the 25x25 grid
        let mut qk = vec![0f32; 625 * DM];
        for i in 0..625 * DM {
            qk[i] = p32.data[i] + self.pos[i];
        }
        let qk = Tensor::from_vec(625, 1, DM, qk);
        let at = self.mha(&qk, &p32_as_seq(&p32), 625, "aifi")?;
        // The residual is the pre-position input, not the position-added query.
        let mut x1 = Tensor::add(&p32, &at);
        self.ln_inplace(&mut x1, "aifi.ln1")?;
        let f1 = self.linear(&x1, "aifi.fc1", Act::None)?;
        let mut f1 = f1;
        f1.gelu_inplace();
        let f2 = self.linear(&f1, "aifi.fc2", Act::None)?;
        let mut p32seq = Tensor::add(&x1, &f2);
        self.ln_inplace(&mut p32seq, "aifi.ln2")?;
        lap!("aifi");
        let p32 = Tensor::from_vec(25, 25, DM, p32seq.data.clone());
        dump_tensor("p32", &p32);

        // FPN + PAN
        let lat0 = self.conv("lat0", &p32)?;
        dump_tensor("lat0", &lat0);
        let up0 = lat0.upsample2();
        lap!("  lat0+up");
        let f16 = self.csp(&[&up0, &p16], "fpn0")?;
        dump_tensor("f16", &f16);
        lap!("  fpn0");
        let lat1 = self.conv("lat1", &f16)?;
        dump_tensor("lat1", &lat1);
        let up1 = lat1.upsample2();
        lap!("  lat1+up");
        let f8 = self.csp(&[&up1, &p8], "fpn1")?;
        dump_tensor("f8", &f8);
        lap!("  fpn1");

        let d16 = self.conv("pand0", &f8)?;
        dump_tensor("d16", &d16);
        let n16 = self.csp(&[&d16, &lat1], "pan0")?;
        dump_tensor("n16", &n16);
        lap!("  pan0");
        let d32 = self.conv("pand1", &n16)?;
        let n32 = self.csp(&[&d32, &lat0], "pan1")?;
        dump_tensor("n32", &n32);
        lap!("  pan1");
        lap!("fpn_pan");

        // V3 mask feature head: fuse [f8, n16, n32] with the stage-0 feature
        let mut mfeat: Option<Tensor> = None;
        if v3 {
            let h0 = self.conv("mh0.0", &f8)?;
            let h1 = self.conv("mh1.0", &n16)?.upsample2_bilinear();
            let h2 = self.conv("mh2.0", &n32)?.upsample2_bilinear();
            let h2 = self.conv("mh2.2", &h2)?.upsample2_bilinear();
            let mf = Tensor::add(&Tensor::add(&h0, &h1), &h2);
            let mf = self.conv("mh.out", &mf)?.upsample2_bilinear();
            let mlat = self.conv("mlat", &bb.st0)?;
            let mf = Tensor::add(&mf, &mlat);
            let mf = self.conv("mout.base", &mf)?;
            let mf = self.conv("mout.conv", &mf)?;
            dump_tensor("mask_feat", &mf);
            mfeat = Some(mf);
            lap!("mfeat");
        }

        // decoder input sequence
        let d0 = self.conv("dec_in0", &f8)?;
        let d1 = self.conv("dec_in1", &n16)?;
        let d2 = self.conv("dec_in2", &n32)?;
        let mut source = Vec::with_capacity(NTOK * DM);
        source.extend_from_slice(&d0.data);
        source.extend_from_slice(&d1.data);
        source.extend_from_slice(&d2.data);
        // `source` stays unmasked: cross-attention reads it as-is, exactly like the
        // CUDA graph. Only the encoder input below is masked.
        let source = Tensor::from_vec(NTOK, 1, DM, source);
        dump_tensor("source", &source);
        let mut memory = source.data.clone();
        for (t, v) in self.valid.iter().enumerate() {
            if *v == 0.0 {
                let row = &mut memory[t * DM..t * DM + DM];
                row.fill(0.0);
            }
        }
        let memory = Tensor::from_vec(NTOK, 1, DM, memory);
        lap!("dec_in");

        let mut om = self.linear(&memory, "enc_out.l", Act::None)?;
        self.ln_inplace(&mut om, "enc_out.ln")?;
        dump_tensor("om", &om);
        let ecls = self.linear(&om, "score_head", Act::None)?;
        dump_tensor("ecls", &ecls);
        let idx = self.topk(&ecls.data);
        lap!("enc_out");

        let mut target = vec![0f32; NQ * DM];
        let mut anch = vec![0f32; NQ * 10];
        for (r, &t) in idx.iter().enumerate() {
            target[r * DM..(r + 1) * DM].copy_from_slice(&om.data[t * DM..(t + 1) * DM]);
            anch[r * 10..(r + 1) * 10].copy_from_slice(&self.anchor[t * 10..(t + 1) * 10]);
        }
        let target = Tensor::from_vec(NQ, 1, DM, target);
        let mut refr;
        if v3 {
            // reference from the mask head: mq over dec_norm(target), boxes from mask_feat
            let mut outq0 = Tensor::from_vec(NQ, 1, DM, target.data.clone());
            self.ln_inplace(&mut outq0, "dec_norm")?;
            let mq0 = self.mlp3(&outq0, "mq")?;
            dump_tensor("mq0", &mq0);
            let feat = mfeat.as_ref().expect("mask_feat for V3");
            let refu = mask_box(feat, &mq0.data);
            dump_tensor("init_ref_unact", &Tensor::from_vec(NQ, 1, 4, refu.clone()));
            refr = refu.iter().map(|v| 1.0 / (1.0 + (-v).exp())).collect::<Vec<f32>>();
            dump_tensor("ref0", &Tensor::from_vec(NQ, 1, 4, refr.clone()));
        } else {
            let eref0 = self.mlp3(&target, "ebbox")?;
            dump_tensor("eref0", &eref0);
            dump_tensor("anch", &Tensor::from_vec(NQ, 1, 10, anch.clone()));
            refr = vec![0f32; NQ * 10];
            for i in 0..NQ * 10 {
                let v = eref0.data[i] + anch[i];
                refr[i] = 1.0 / (1.0 + (-v).exp());
            }
            dump_tensor("ref0", &Tensor::from_vec(NQ, 1, 10, refr.clone()));
        }
        let refw = if v3 { 4 } else { 10 };

        // decoder
        let mut x = target;
        dump_tensor("target", &x);
        let mut acc = [0f64; 9];
        let mut tm = std::time::Instant::now();
        macro_rules! mark {
            ($i:expr) => {
                if prof {
                    acc[$i] += tm.elapsed().as_secs_f64() * 1e3;
                    tm = std::time::Instant::now();
                }
            };
        }
        for i in 0..6 {
            let dp = format!("dec{i}");
            let q0 = self.linear(&refr_tensor(&refr), "qpos.0", Act::Relu)?;
            let qpos = self.linear(&q0, "qpos.1", Act::None)?;
            let qk = Tensor::add(&x, &qpos);
            mark!(0);
            let sa = self.mha(&qk, &x, NQ, &format!("{dp}.sa"))?;
            mark!(1);
            if i == 0 {
                dump_tensor("sa0", &sa);
            }
            let mut xx = Tensor::add(&x, &sa);
            self.ln_inplace(&mut xx, &format!("{dp}.ln1"))?;
            x = xx;

            let z = Tensor::add(&x, &qpos);
            let value = self.linear(&source, &format!("{dp}.ca.vp"), Act::None)?;
            mark!(2);
            let offs = self.linear(&z, &format!("{dp}.ca.so"), Act::None)?;
            let aw = self.linear(&z, &format!("{dp}.ca.aw"), Act::None)?;
            let rt = refr_tensor(&refr);
            mark!(3);
            let ca0 = unsafe { self.deform(&value, &offs, &aw, &rt, refw) };
            mark!(4);
            let ca = self.linear(&ca0, &format!("{dp}.ca.op"), Act::None)?;
            mark!(5);
            if i == 0 {
                dump_tensor("ca00", &ca0);
            }
            let mut x2 = Tensor::add(&x, &ca);
            self.ln_inplace(&mut x2, &format!("{dp}.ln2"))?;
            x = x2;

            let f1 = self.linear(&x, &format!("{dp}.fc1"), Act::Relu)?;
            let f2 = self.linear(&f1, &format!("{dp}.fc2"), Act::None)?;
            mark!(6);
            let mut x3 = Tensor::add(&x, &f2);
            self.ln_inplace(&mut x3, &format!("{dp}.ln3"))?;
            x = x3;

            let delta = if v3 {
                self.mlp3(&x, "bbox_head")?
            } else {
                self.mlp3(&x, &format!("dbbox{i}"))?
            };
            ref_update(&mut refr, &delta.data);
            mark!(7);
            dump_tensor(&format!("dec{i}"), &x);
        }
        if prof {
            let names = ["qpos", "sa", "ca.vp", "ca.so/aw", "deform", "ca.op", "ffn", "dbbox"];
            for (n, v) in names.iter().zip(acc.iter()) {
                prof!("[d] {n:<10} {v:7.1} ms");
            }
        }

        lap!("decoder");
        let (logits, dir, rel, roor, warp) = if v3 {
            let mut outq = Tensor::from_vec(NQ, 1, DM, x.data.clone());
            self.ln_inplace(&mut outq, "dec_norm")?;
            let logits = self.linear(&outq, "score_head", Act::None)?;
            // single 128-wide global pointer, split into q/k halves
            let oh = self.linear(&x, "order5", Act::None)?;
            let gp = self.linear(&oh, "gp", Act::None)?;
            let (mut qv, mut kv) = (vec![0f32; NQ * 64], vec![0f32; NQ * 64]);
            for t in 0..NQ {
                qv[t * 64..t * 64 + 64].copy_from_slice(&gp.data[t * 128..t * 128 + 64]);
                kv[t * 64..t * 64 + 64].copy_from_slice(&gp.data[t * 128 + 64..t * 128 + 128]);
            }
            let mut order = outer(&qv, &kv, 64);
            for v in order.iter_mut() {
                *v *= 0.125;
            }
            let dir = sub_transpose(&order);
            lap!("order_heads");
            (logits, dir, order, Vec::new(), Vec::new())
        } else {
            let logits = self.linear(&x, "dcls5", Act::None)?;
            // order heads
            let oh = self.linear(&x, "ord5", Act::None)?;
            let q = self.linear(&oh, "gp.q", Act::None)?;
            let k = self.linear(&oh, "gp.k", Act::None)?;
            let rel_raw = outer(&q.data, &k.data, 64);
            let mut raw = rel_raw.clone();
            for v in raw.iter_mut() {
                *v *= 0.125;
            }
            let dir = sub_transpose(&raw);

            let roh = self.linear(&x, "roor5", Act::None)?;
            let rq = self.linear(&roh, "rgp.q", Act::None)?;
            let rk = self.linear(&roh, "rgp.k", Act::None)?;
            let rr = outer(&rq.data, &rk.data, 64);
            let mut roor = rr;
            for i in 0..NQ {
                for j in 0..NQ {
                    roor[i * NQ + j] = roor[i * NQ + j] * 0.125 - if i == j { 1e4 } else { 0.0 };
                }
            }
            let adj = normalize_adj(&roor);
            let a2 = matmul(&adj, &adj);
            let a3 = matmul(&a2, &adj);
            let rel = finalize_rel(&dir, &adj, &a2, &a3, self.s2r_a);
            lap!("order_heads");
            // warp head
            let coord = Tensor { h: 50, w: 50, c: 2, data: self.coord.clone() };
            let dc = Tensor::concat(&[&n16, &coord]);
            let w0 = self.conv("dfm.0", &dc)?;
            let w1 = self.conv("dfm.2", &w0)?;
            let w2 = self.conv("dfm.4", &w1)?;
            let warp = self.conv("dfm.6", &w2)?;
            lap!("warp");
            (logits, dir, rel, roor, warp.data)
        };
        let _ = dir;
        if super::pool::prof_on() {
            let calls = super::pool::PROF_CALLS.load(std::sync::atomic::Ordering::Relaxed);
            let ns = super::pool::PROF_NS.load(std::sync::atomic::Ordering::Relaxed);
            let max = super::pool::PROF_MAX.load(std::sync::atomic::Ordering::Relaxed);
            let wait = super::pool::PROF_WAIT.load(std::sync::atomic::Ordering::Relaxed);
            prof!(
                "[p] {} calls  {:.1} ms total  {:.2} ms avg  {:.2} ms max  {:.1} ms waiting",
                calls,
                ns as f64 / 1e6,
                ns as f64 / 1e6 / calls.max(1) as f64,
                max as f64 / 1e6,
                wait as f64 / 1e6
            );
            super::pool::PROF_CALLS.store(0, std::sync::atomic::Ordering::Relaxed);
            super::pool::PROF_NS.store(0, std::sync::atomic::Ordering::Relaxed);
            super::pool::PROF_MAX.store(0, std::sync::atomic::Ordering::Relaxed);
            super::pool::PROF_WAIT.store(0, std::sync::atomic::Ordering::Relaxed);
        }
        dump_tensor("logits", &Tensor::from_vec(NQ, 1, NC, logits.data.clone()));
        if !v3 {
            dump_tensor("warp", &Tensor { h: 50, w: 50, c: warp.len() / 2500, data: warp.clone() });
        }
        if self.prof() {
            conv_report();
            super::tensor::op_report();
            prof_flush();
        }
        Ok(Outputs {
            logits: logits.data,
            boxes: refr,
            rel,
            roor,
            warp,
        })
    }
}

/// Output buffers are fully overwritten by the kernels, so skip the zero fill: a fresh
/// 10 MB `vec![0.0; n]` costs a page fault per 4 KB on first touch.
fn uninit_vec(n: usize) -> Vec<f32> {
    let mut v = Vec::with_capacity(n);
    unsafe { v.set_len(n) };
    v
}

/// Dot product of two 32-wide head vectors, one 512-bit lane pair at a time.
#[inline(always)]
unsafe fn dot32(a: *const f32, b: *const f32) -> f32 {
    use std::arch::x86_64::*;
    let x = _mm512_mul_ps(_mm512_loadu_ps(a), _mm512_loadu_ps(b));
    let y = _mm512_mul_ps(_mm512_loadu_ps(a.add(16)), _mm512_loadu_ps(b.add(16)));
    // tree reduction; the previous store-then-scalar-sum serialised 16 dependent adds and
    // a store-forwarding stall into every single dot of every attention map
    hsum512(_mm512_add_ps(x, y))
}

#[inline(always)]
unsafe fn hsum512(v: std::arch::x86_64::__m512) -> f32 {
    use std::arch::x86_64::*;
    let h = _mm256_add_ps(_mm512_castps512_ps256(v), _mm512_extractf32x8_ps(v, 1));
    let q = _mm_add_ps(_mm256_castps256_ps128(h), _mm256_extractf128_ps(h, 1));
    let q = _mm_hadd_ps(q, q);
    _mm_cvtss_f32(_mm_hadd_ps(q, q))
}

fn p32_as_seq(t: &Tensor) -> Tensor {
    Tensor::from_vec(625, 1, DM, t.data.clone())
}

/// Write one NHWC tensor to `$PPDL_CPU_DUMP/<name>.bin` when dumping is on.
/// The lookup is cached so the tens-of-calls-per-forward cost is a single load.
fn dump_tensor(name: &str, t: &Tensor) {
    static DIR: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    let Some(dir) = DIR.get_or_init(|| std::env::var("PPDL_CPU_DUMP").ok()).as_deref() else {
        return;
    };
    std::fs::create_dir_all(dir).ok();
    let mut bytes = Vec::with_capacity(t.data.len() * 4);
    for x in &t.data {
        bytes.extend_from_slice(&x.to_le_bytes());
    }
    std::fs::write(std::path::Path::new(dir).join(format!("{name}.bin")), bytes).ok();
}

fn refr_tensor(r: &[f32]) -> Tensor {
    let c = r.len() / NQ;
    Tensor::from_vec(NQ, 1, c, r.to_vec())
}

/// V3 mask head: mask_feat [200,200,32] x mq [300,32] -> cxcywh [300,4] (pre sigmoid).
fn mask_box(feat: &Tensor, mq: &[f32]) -> Vec<f32> {
    const HW: usize = 200;
    const PIX: usize = HW * HW;
    let mut out = vec![0f32; NQ * 4];
    let fp = feat.data.as_ptr() as usize;
    let op = out.as_mut_ptr() as usize;
    super::pool::run_chunked(NQ, |q0, q1| unsafe {
        let f = std::slice::from_raw_parts(fp as *const f32, PIX * 32);
        let d = std::slice::from_raw_parts_mut(op as *mut f32, NQ * 4);
        let inv = 1.0f32 / HW as f32;
        for q in q0..q1 {
            let qv = &mq[q * 32..q * 32 + 32];
            let (mut lx0, mut ly0, mut lx1, mut ly1) = (HW, HW, 0usize, 0usize);
            let mut any = false;
            for p in 0..PIX {
                let base = p * 32;
                let mut s = 0f32;
                for c in 0..32 {
                    s += f[base + c] * qv[c];
                }
                if s > 0.0 {
                    any = true;
                    let y = p / HW;
                    let x = p % HW;
                    lx0 = lx0.min(x);
                    lx1 = lx1.max(x);
                    ly0 = ly0.min(y);
                    ly1 = ly1.max(y);
                }
            }
            let (bx0, by0, bx1, by1) = if !any {
                (0.0f32, 0.0f32, 0.0f32, 0.0f32)
            } else {
                (
                    lx0 as f32 * inv,
                    ly0 as f32 * inv,
                    (lx1 as f32 + 1.0) * inv,
                    (ly1 as f32 + 1.0) * inv,
                )
            };
            let invsig = |v: f32| {
                // matches the reference: clamp to [0,1], then floor each side at 1e-5
                let x = v.clamp(0.0, 1.0);
                (x.max(1e-5) / (1.0 - x).max(1e-5)).ln()
            };
            d[q * 4] = invsig((bx0 + bx1) * 0.5);
            d[q * 4 + 1] = invsig((by0 + by1) * 0.5);
            d[q * 4 + 2] = invsig(bx1 - bx0);
            d[q * 4 + 3] = invsig(by1 - by0);
        }
    });
    out
}

/// `[seq][NHEAD*HDIM]` -> `[head][seq][HDIM]`, in parallel over the sequence.
fn pack_heads(data: &[f32], seq: usize) -> Vec<f32> {
    let mut out = vec![0f32; NHEAD * seq * HDIM];
    let sp = data.as_ptr() as usize;
    let op = out.as_mut_ptr() as usize;
    super::pool::run_chunked(seq, |s0, s1| unsafe {
        let s = std::slice::from_raw_parts(sp as *const f32, seq * DM);
        let d = std::slice::from_raw_parts_mut(op as *mut f32, NHEAD * seq * HDIM);
        for i in s0..s1 {
            for h in 0..NHEAD {
                let src = &s[i * DM + h * HDIM..i * DM + h * HDIM + HDIM];
                d[h * seq * HDIM + i * HDIM..h * seq * HDIM + i * HDIM + HDIM]
                    .copy_from_slice(src);
            }
        }
    });
    out
}

fn ref_update(reference: &mut [f32], delta: &[f32]) {
    for (r, d) in reference.iter_mut().zip(delta) {
        let x = r.clamp(1e-6, 1.0 - 1e-6);
        let v = d + (x / (1.0 - x)).ln();
        *r = 1.0 / (1.0 + (-v).exp());
    }
}

fn outer(a: &[f32], b: &[f32], k: usize) -> Vec<f32> {
    let mut out = vec![0f32; NQ * NQ];
    let addr = out.as_mut_ptr() as usize;
    let (ap, bp) = (a.as_ptr() as usize, b.as_ptr() as usize);
    super::pool::run_chunked(NQ, |i0, i1| unsafe {
        let o = std::slice::from_raw_parts_mut(addr as *mut f32, NQ * NQ);
        let (a, b) = (
            std::slice::from_raw_parts(ap as *const f32, NQ * k),
            std::slice::from_raw_parts(bp as *const f32, NQ * k),
        );
        for i in i0..i1 {
            let ai = &a[i * k..i * k + k];
            for j in 0..NQ {
                let bj = &b[j * k..j * k + k];
                let mut acc = 0f32;
                for d in 0..k {
                    acc += ai[d] * bj[d];
                }
                o[i * NQ + j] = acc;
            }
        }
    });
    out
}

fn sub_transpose(m: &[f32]) -> Vec<f32> {
    let mut out = vec![0f32; NQ * NQ];
    let addr = out.as_mut_ptr() as usize;
    let mp = m.as_ptr() as usize;
    super::pool::run_chunked(NQ, |i0, i1| unsafe {
        let o = std::slice::from_raw_parts_mut(addr as *mut f32, NQ * NQ);
        let m = std::slice::from_raw_parts(mp as *const f32, NQ * NQ);
        for i in i0..i1 {
            for j in 0..NQ {
                o[i * NQ + j] = m[i * NQ + j] - m[j * NQ + i];
            }
        }
    });
    out
}

fn normalize_adj(roor: &[f32]) -> Vec<f32> {
    let mut adj = vec![0f32; NQ * NQ];
    let addr = adj.as_mut_ptr() as usize;
    let rp = roor.as_ptr() as usize;
    super::pool::run_chunked(NQ, |i0, i1| unsafe {
        let a = std::slice::from_raw_parts_mut(addr as *mut f32, NQ * NQ);
        let roor = std::slice::from_raw_parts(rp as *const f32, NQ * NQ);
        for i in i0..i1 {
            let mut s = 0f32;
            for j in 0..NQ {
                let v = 1.0 / (1.0 + (-roor[i * NQ + j]).exp());
                a[i * NQ + j] = v;
                s += v;
            }
            let inv = 1.0 / s.max(1.0);
            for j in 0..NQ {
                a[i * NQ + j] *= inv;
            }
        }
    });
    adj
}

fn matmul(a: &[f32], b: &[f32]) -> Vec<f32> {
    let mut out = vec![0f32; NQ * NQ];
    let addr = out.as_mut_ptr() as usize;
    let (ap, bp) = (a.as_ptr() as usize, b.as_ptr() as usize);
    super::pool::run_chunked(NQ, |i0, i1| unsafe {
        let o = std::slice::from_raw_parts_mut(addr as *mut f32, NQ * NQ);
        let a = std::slice::from_raw_parts(ap as *const f32, NQ * NQ);
        let b = std::slice::from_raw_parts(bp as *const f32, NQ * NQ);
        for i in i0..i1 {
            let orow = &mut o[i * NQ..(i + 1) * NQ];
            for k in 0..NQ {
                let aik = a[i * NQ + k];
                if aik == 0.0 {
                    continue;
                }
                let brow = &b[k * NQ..(k + 1) * NQ];
                for j in 0..NQ {
                    orow[j] += aik * brow[j];
                }
            }
        }
    });
    out
}

fn finalize_rel(dir: &[f32], adj: &[f32], a2: &[f32], a3: &[f32], a: f32) -> Vec<f32> {
    let mut rel = vec![0f32; NQ * NQ];
    let addr = rel.as_mut_ptr() as usize;
    let (dp, ap, bp, cp) = (
        dir.as_ptr() as usize,
        adj.as_ptr() as usize,
        a2.as_ptr() as usize,
        a3.as_ptr() as usize,
    );
    super::pool::run_chunked(NQ, |i0, i1| unsafe {
        let rel = std::slice::from_raw_parts_mut(addr as *mut f32, NQ * NQ);
        let dir = std::slice::from_raw_parts(dp as *const f32, NQ * NQ);
        let adj = std::slice::from_raw_parts(ap as *const f32, NQ * NQ);
        let a2 = std::slice::from_raw_parts(bp as *const f32, NQ * NQ);
        let a3 = std::slice::from_raw_parts(cp as *const f32, NQ * NQ);
        for i in i0..i1 {
            for j in 0..NQ {
                let c = adj[i * NQ + j] + 0.5 * a2[i * NQ + j] + 0.25 * a3[i * NQ + j];
                let ct = adj[j * NQ + i] + 0.5 * a2[j * NQ + i] + 0.25 * a3[j * NQ + i];
                rel[i * NQ + j] = a * (c - ct) + dir[i * NQ + j];
            }
        }
    });
    rel
}

/// Bottom/right zero pad by one, matching `pad_rb` in the CUDA path.
fn pad_rb(x: &Tensor) -> Tensor {
    let (h, w, c) = (x.h + 1, x.w + 1, x.c);
    let (ih, iw) = (x.h, x.w);
    let mut out = uninit_vec(h * w * c);
    let addr = out.as_mut_ptr() as usize;
    let src = x.data.as_ptr() as usize;
    super::pool::run_chunked(h, |y0, y1| unsafe {
        let o = std::slice::from_raw_parts_mut(addr as *mut f32, h * w * c);
        let s = std::slice::from_raw_parts(src as *const f32, ih * iw * c);
        for y in y0..y1 {
            if y < ih {
                o[y * w * c..y * w * c + iw * c].copy_from_slice(&s[y * iw * c..(y + 1) * iw * c]);
                o[y * w * c + iw * c..(y + 1) * w * c].fill(0.0);
            } else {
                o[y * w * c..(y + 1) * w * c].fill(0.0);
            }
        }
    });
    Tensor { h, w, c, data: out }
}

/// 2x2 max pool with stride 1 (the pool feeding `stem3`).
fn pool2_s1(x: &Tensor) -> Tensor {
    let (h, w, c) = (x.h - 1, x.w - 1, x.c);
    let mut out = uninit_vec(h * w * c);
    let addr = out.as_mut_ptr() as usize;
    let src = x.data.as_ptr() as usize;
    let iw = x.w;
    super::pool::run_chunked(h, |y0, y1| unsafe {
        let o = std::slice::from_raw_parts_mut(addr as *mut f32, h * w * c);
        pool_rows(src as *const f32, iw, w, c, o, y0, y1);
    });
    Tensor { h, w, c, data: out }
}

#[allow(clippy::too_many_arguments)]
unsafe fn pool_rows(src: *const f32, iw: usize, ow: usize, c: usize, out: &mut [f32], y0: usize, y1: usize) {
    use std::arch::x86_64::{_mm512_loadu_ps, _mm512_max_ps, _mm512_storeu_ps};
    let vec = c / 16 * 16;
    for y in y0..y1 {
        for x in 0..ow {
            let d = (y * ow + x) * c;
            let a = src.add((y * iw + x) * c);
            let b = src.add(((y + 1) * iw + x) * c);
            let dst = out.as_mut_ptr().add(d);
            let mut ch = 0usize;
            while ch + 16 <= vec {
                let p0 = _mm512_loadu_ps(a.add(ch));
                let p1 = _mm512_loadu_ps(a.add(ch + c));
                let p2 = _mm512_loadu_ps(b.add(ch));
                let p3 = _mm512_loadu_ps(b.add(ch + c));
                let m = _mm512_max_ps(_mm512_max_ps(p0, p1), _mm512_max_ps(p2, p3));
                _mm512_storeu_ps(dst.add(ch), m);
                ch += 16;
            }
            while ch < c {
                let mut m = f32::NEG_INFINITY;
                for (base, off) in [(a, 0), (a, c), (b, 0), (b, c)] {
                    let v = *base.add(off + ch);
                    if v > m {
                        m = v;
                    }
                }
                *dst.add(ch) = m;
                ch += 1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model() -> Option<CpuNet> {
        let p = crate::test_weights("PP-DocLayoutV4-f32.gguf");
        if !p.exists() {
            return None;
        }
        Some(CpuNet::load(&p).expect("load"))
    }

    /// The numeric oracle: the outputs of the shipped graph on a pinned input, reduced to
    /// eight sampled values per tensor plus the L1 mass.
    ///
    /// The reference is what the CUDA backend produced for the same input
    /// (`bench/inputs/formula_proof_p0.bin`). Against it the f32 executor sits at 1e-5
    /// relative on the sampled values, so the tolerance is 4e-4 relative with a 1e-4
    /// absolute floor: wide enough for f32 reassociation, narrow enough that a
    /// lower-precision kernel fails loudly — the bf16 path moves `logits` by 0.5, four
    /// orders of magnitude past this gate.
    #[test]
    fn matches_the_cuda_oracle() {
        let Some(net) = model() else { return };
        // the fixtures live at the repository root, two levels above this crate
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let p = root.join("../../bench/inputs/formula_proof_p0.bin");
        let Ok(raw) = std::fs::read(&p) else {
            println!("skip: {} not readable", p.display());
            return;
        };
        let img: Vec<f32> = raw
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        assert_eq!(img.len(), 3 * IMG * IMG, "oracle input is 3x800x800 f32");
        let o = net.forward(&img).expect("forward");

        // (name, tensor, sample indices, reference at those indices, reference L1 mass)
        let cases: [(&str, &[f32], [usize; 8], [f64; 8], f64); 5] = [
            (
                "logits",
                &o.logits,
                [0, 1071, 2143, 3214, 4285, 5356, 6428, 7499],
                [
                    -7.845684052e+00, -6.493299007e+00, -5.985077858e+00, -5.290229797e+00,
                    -7.942577362e+00, -7.131295204e+00, -8.154199600e+00, -8.337473869e+00,
                ],
                5.216098287e+04,
            ),
            (
                "boxes",
                &o.boxes,
                [0, 428, 857, 1285, 1714, 2142, 2571, 2999],
                [
                    4.928124249e-01, 4.917146564e-01, 8.820268512e-01, 1.134804487e-01,
                    9.690338373e-01, 3.279059827e-01, 3.274391592e-01, 8.820201755e-01,
                ],
                1.469695690e+03,
            ),
            (
                "rel",
                &o.rel,
                [0, 12857, 25714, 38571, 51428, 64285, 77142, 89999],
                [
                    0.000000000e+00, -6.629464149e+00, 1.135359192e+01, -1.067010045e+00,
                    1.067010045e+00, -1.135359192e+01, 6.629464149e+00, 0.000000000e+00,
                ],
                5.520064185e+05,
            ),
            (
                "roor",
                &o.roor,
                [0, 12857, 25714, 38571, 51428, 64285, 77142, 89999],
                [
                    -9.998724609e+03, -4.152310848e+00, 2.626466990e+00, 1.374586344e+00,
                    1.505464077e+00, -2.921326876e+00, -5.857594311e-02, -9.998818359e+03,
                ],
                3.150896163e+06,
            ),
            (
                "warp",
                &o.warp,
                [0, 31786, 63571, 95357, 127142, 158928, 190713, 222499],
                [
                    -4.638192177e+00, -1.365402699e+00, 1.146380186e+00, 1.385134220e+00,
                    -6.276595592e+00, 2.769032001e+00, 3.172358036e+00, 1.999165535e+00,
                ],
                9.771457832e+05,
            ),
        ];

        let mut bad = Vec::new();
        for (name, got, idx, want, want_l1) in cases {
            assert_eq!(got.len(), idx[7] + 1, "{name}: tensor size");
            for (k, (i, w)) in idx.iter().zip(want).enumerate() {
                let g = got[*i] as f64;
                let tol = 4e-4 * w.abs() + 1e-4;
                if (g - w).abs() > tol {
                    bad.push(format!("{name}[{i}] sample{k}: {g:.6e} vs {w:.6e}"));
                }
            }
            let l1: f64 = got.iter().map(|v| (*v as f64).abs()).sum();
            if (l1 - want_l1).abs() > 4e-4 * want_l1 {
                bad.push(format!("{name} l1: {l1:.6e} vs {want_l1:.6e}"));
            }
        }
        assert!(bad.is_empty(), "numeric oracle mismatch:\n  {}", bad.join("\n  "));
    }

    #[test]
    fn pool_and_pad_shapes() {
        let t = Tensor::from_vec(2, 2, 1, vec![1., 2., 3., 4.]);
        let p = pad_rb(&t);
        assert_eq!((p.h, p.w), (3, 3));
        assert_eq!(p.data, vec![1., 2., 0., 3., 4., 0., 0., 0., 0.]);
        let m = pool2_s1(&p);
        assert_eq!((m.h, m.w), (2, 2));
        assert_eq!(m.data, vec![4., 4., 4., 4.]);
    }

    #[test]
    fn dumps_layer_names() {
        let Some(net) = model() else { return };
        if std::env::var_os("PPDL_CPU_NAMES").is_none() {
            return;
        }
        let g = Weights::open(&crate::test_weights("PP-DocLayoutV4-f32.gguf")).unwrap();
        for t in &g.tensors {
            if t.name.contains("st2.b0.l0") || t.name.starts_with("dfm") {
                println!("{} {:?}", t.name, t.dims);
            }
        }
        let _ = net;
    }

    #[test]
    fn loads_real_weights() {
        let Some(net) = model() else { return };
        let s = &net.convs["stem1"];
        assert_eq!((s.ic, s.oc, s.k, s.stride, s.pad), (3, 32, 3, 2, 1));
        assert!(net.convs.contains_key("st2.b0.l0.c1"));
        assert!(net.dws.contains_key("st2.b0.l0.c2"));
        assert!(net.convs.contains_key("dfm.4"));
    }

    #[test]
    fn backbone_runs() {
        let Some(net) = model() else { return };
        let img: Vec<f32> = (0..3 * IMG * IMG).map(|i| ((i * 7) % 101) as f32 / 101.0).collect();
        let t = std::time::Instant::now();
        let bb = net.backbone(&img).expect("backbone");
        println!("backbone {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
        for (n, x) in [("stem4", &bb.stem4), ("st1", &bb.st1), ("st2", &bb.st2), ("st3", &bb.st3)] {
            println!("  {n}: {}x{}x{}", x.h, x.w, x.c);
        }
    }

    #[test]
    fn full_forward_runs() {
        let Some(net) = model() else { return };
        let img: Vec<f32> = (0..3 * IMG * IMG).map(|i| ((i * 7) % 101) as f32 / 101.0).collect();
        let _ = net.forward(&img).expect("warmup");
        let _ = net.forward(&img).expect("warmup");
        let mut times = Vec::new();
        let mut o = net.forward(&img).expect("forward");
        for _ in 0..9 {
            let t = std::time::Instant::now();
            o = net.forward(&img).expect("forward");
            times.push(t.elapsed().as_secs_f64() * 1e3);
        }
        times.sort_by(|a, b| a.total_cmp(b));
        println!(
            "forward {:.0} ms min / {:.0} ms median (10 runs)",
            times[0],
            times[times.len() / 2]
        );
        // Decode on top of the graph, so the number is comparable with an end-to-end
        // baseline that also pays for its own postprocess.
        let centers = vec![0.5f32; 64];
        let mut post = Vec::new();
        for _ in 0..5 {
            let t = std::time::Instant::now();
            let _ = crate::post::run_data(
                &o.logits,
                &o.boxes,
                &o.rel,
                &o.roor,
                &o.warp,
                &centers,
                std::path::Path::new("."),
                IMG,
                IMG,
                0.02,
                false,
            )
            .expect("post");
            post.push(t.elapsed().as_secs_f64() * 1e3);
        }
        post.sort_by(|a, b| a.total_cmp(b));
        println!("post {:.1} ms min / {:.1} ms median (5 runs)", post[0], post[post.len() / 2]);
        println!("  logits {} boxes {} rel {} warp {}", o.logits.len(), o.boxes.len(), o.rel.len(), o.warp.len());
    }
}
