//! Weight loading and the PP-DocLayout V4 forward pass.

use std::collections::HashMap;

use anyhow::{anyhow, bail, Result};
use cudarc::driver::{CudaSlice, DevicePtr, PushKernelArg};

use crate::weights::Weights;
use crate::gpu::{Engine, ACT_GELU, ACT_NONE, ACT_RELU, ACT_SILU};
use crate::klaunch;

pub const IMG: usize = 800;
pub const DM: usize = 256;
pub const NQ: usize = 300;
pub const NC: usize = 25;
pub const NTOK: usize = 13125;

#[derive(Clone)]
pub struct ConvW {
    pub p: u64,
    pub b: u64,
    pub k: usize,
    pub s: usize,
    pub pad: usize,
    pub dil: usize,
    pub ic: usize,
    pub oc: usize,
    pub dw: bool,
}

#[derive(Clone, Copy)]
pub struct LnW {
    pub w: u64,
    pub b: u64,
}

#[derive(Default, Clone, Copy)]
pub struct Outputs {
    pub logits: usize,
    pub boxes: usize,
    pub rel: usize,
    pub roor: usize,
    pub warp: usize,
}

pub struct Net {
    pub eng: Engine,
    pub convs: HashMap<String, ConvW>,
    pub lns: HashMap<String, LnW>,
    keep: Vec<CudaSlice<f32>>,
    pub version: i32,
    pub s2r_a: f32,
    pub pos: u64,
    pub valid: u64,
    pub anchor: u64,
    pub coord: u64,
    pub warp_centers: Vec<f32>,
    pub input: CudaSlice<f32>,
    scratch_dt: usize,
    scratch_yt: usize,
    dt_cap: usize,
    yt_cap: usize,
    arena_base: usize,
    pub last: Outputs,
    pub dump: bool,
    pub prof: bool,
    pub graph: Option<cudarc::driver::CudaGraph>,
    pub skip_upload: bool,
    pub stop: Option<String>,
    pub stopped: bool,
    pub prof_items: Vec<(String, f64)>,
    prof_t: std::time::Instant,
    pub dumps: Vec<(String, usize, [usize; 3])>,
}

fn up_tensor(keep: &mut Vec<CudaSlice<f32>>, eng: &Engine, v: &[f32]) -> Result<u64> {
    let d = eng.upload(v)?;
    let p = {
        let (p, g) = d.device_ptr(&eng.stream);
        drop(g);
        p
    };
    keep.push(d);
    Ok(p)
}

impl Net {
    pub fn new(model_path: &std::path::Path, arena_floats: usize) -> Result<Self> {
        let g = Weights::open(model_path)?;
        if g.version != 3 && g.version != 4 {
            bail!("unsupported model revision {}", g.version);
        }
        let v3 = g.version == 3;
        let mut eng = Engine::new(arena_floats)?;
        let mut keep: Vec<CudaSlice<f32>> = Vec::new();
        let mut convs: HashMap<String, ConvW> = HashMap::new();
        let mut lns: HashMap<String, LnW> = HashMap::new();

        // conv specs: name, k, stride, pad, dilation
        let mut specs: Vec<(String, usize, usize, usize, usize)> = Vec::new();
        let mut s = |n: &str, k: usize, st: usize, p: usize, d: usize| {
            specs.push((n.to_string(), k, st, p, d))
        };
        s("stem1", 3, 2, 1, 1);
        s("stem2a", 2, 1, 0, 1);
        s("stem2b", 2, 1, 0, 1);
        s("stem3", 3, 2, 1, 1);
        s("stem4", 1, 1, 0, 1);
        for l in 0..6 { s(&format!("st0.b0.l{l}"), 3, 1, 1, 1); }
        s("st0.b0.agg0", 1, 1, 0, 1);
        s("st0.b0.agg1", 1, 1, 0, 1);
        s("st1.ds", 3, 2, 1, 1);
        for l in 0..6 { s(&format!("st1.b0.l{l}"), 3, 1, 1, 1); }
        s("st1.b0.agg0", 1, 1, 0, 1);
        s("st1.b0.agg1", 1, 1, 0, 1);
        s("st2.ds", 3, 2, 1, 1);
        for b in 0..3 {
            for l in 0..6 {
                s(&format!("st2.b{b}.l{l}.c1"), 1, 1, 0, 1);
                s(&format!("st2.b{b}.l{l}.c2"), 5, 1, 2, 1);
            }
            s(&format!("st2.b{b}.agg0"), 1, 1, 0, 1);
            s(&format!("st2.b{b}.agg1"), 1, 1, 0, 1);
        }
        s("st3.ds", 3, 2, 1, 1);
        for l in 0..6 {
            s(&format!("st3.b0.l{l}.c1"), 1, 1, 0, 1);
            s(&format!("st3.b0.l{l}.c2"), 5, 1, 2, 1);
        }
        s("st3.b0.agg0", 1, 1, 0, 1);
        s("st3.b0.agg1", 1, 1, 0, 1);
        s("enc_in0", 1, 1, 0, 1);
        s("enc_in1", 1, 1, 0, 1);
        s("enc_in2", 1, 1, 0, 1);
        s("lat0", 1, 1, 0, 1);
        s("lat1", 1, 1, 0, 1);
        for p in ["fpn0", "fpn1", "pan0", "pan1"] {
            s(&format!("{p}.c1"), 1, 1, 0, 1);
            s(&format!("{p}.c2"), 1, 1, 0, 1);
            for b in 0..3 {
                s(&format!("{p}.bn{b}.c1"), 3, 1, 1, 1);
                s(&format!("{p}.bn{b}.c2"), 1, 1, 0, 1);
            }
        }
        s("pand0", 3, 2, 1, 1);
        s("pand1", 3, 2, 1, 1);
        s("dec_in0", 1, 1, 0, 1);
        s("dec_in1", 1, 1, 0, 1);
        s("dec_in2", 1, 1, 0, 1);
        if v3 {
            // mask feature head (V3 only): three pyramid taps -> 100x100x64
            s("mh0.0", 3, 1, 1, 1);
            s("mh1.0", 3, 1, 1, 1);
            s("mh2.0", 3, 1, 1, 1);
            s("mh2.2", 3, 1, 1, 1);
            s("mh.out", 3, 1, 1, 1);
            s("mlat", 3, 1, 1, 1);
            s("mout.base", 3, 1, 1, 1);
            s("mout.conv", 1, 1, 0, 1);
        } else {
            s("dfm.0", 3, 1, 1, 1);
            s("dfm.2", 3, 1, 2, 2);
            s("dfm.4", 3, 1, 4, 4);
            s("dfm.6", 1, 1, 0, 1);
        }

        for (name, k, st, pad, dil) in &specs {
            let wn = format!("{name}.weight");
            let dims = g.shape(&wn)?;
            if dims.len() != 4 {
                bail!("{wn} is not 4d");
            }
            let (ic, oc) = (dims[2], dims[3]);
            let src = g.f32(&wn)?;
            let dw = ic == 1 && oc > 1;
            let mut dst;
            if dw {
                dst = vec![0.0f32; k * k * oc];
                for o in 0..oc {
                    for t in 0..k * k {
                        dst[t * oc + o] = src[o * k * k + t];
                    }
                }
            } else if *k == 3 && *st == 1 && *pad == 1 {
                const G: [[f32; 3]; 6] = [
                    [-0.019582119, -0.133662105, -0.912340343],
                    [0.650278211, 0.720138848, 0.797504783],
                    [-0.947692990, 0.466171294, -0.229310215],
                    [0.060792211, -0.344588995, 1.953236461],
                    [0.647394836, 0.272543609, 0.114736818],
                    [-0.911203325, 0.880876958, -0.851559937],
                ];
                dst = vec![0.0f32; 36 * ic * oc];
                for u in 0..6 {
                    for v in 0..6 {
                        for i in 0..ic {
                            for o in 0..oc {
                                let mut sum = 0.0f32;
                                for a in 0..3 {
                                    for b in 0..3 {
                                        let sidx = ((o * ic + i) * 3 + a) * 3 + b;
                                        sum += G[u][a] * G[v][b] * src[sidx];
                                    }
                                }
                                dst[((u * 6 + v) * ic + i) * oc + o] = sum;
                            }
                        }
                    }
                }
            } else if *k == 1 {
                dst = vec![0.0f32; ic * oc];
                for o in 0..oc {
                    for i in 0..ic {
                        dst[i * oc + o] = src[o * ic + i];
                    }
                }
            } else {
                dst = vec![0.0f32; k * k * ic * oc];
                for o in 0..oc {
                    for i in 0..ic {
                        for t in 0..k * k {
                            dst[(t * ic + i) * oc + o] = src[(o * ic + i) * k * k + t];
                        }
                    }
                }
            }
            let p = up_tensor(&mut keep, &eng, &dst)?;
            let b = up_tensor(&mut keep, &eng, g.f32(&format!("{name}.bias"))?)?;
            convs.insert(name.clone(), ConvW { p, b, k: *k, s: *st, pad: *pad, dil: *dil, ic, oc, dw });
        }

        // 2-D weights are linear layers stored [out][in] -> transpose to [in][out]
        for t in &g.tensors {
            if !t.name.ends_with(".weight") || t.dims.len() != 2 {
                continue;
            }
            let name = t.name.trim_end_matches(".weight");
            let (i, o) = (t.dims[0], t.dims[1]);
            let src = g.f32(&t.name)?;
            let mut dst = vec![0.0f32; i * o];
            for oo in 0..o {
                for ii in 0..i {
                    dst[ii * o + oo] = src[oo * i + ii];
                }
            }
            let p = up_tensor(&mut keep, &eng, &dst)?;
            let b = up_tensor(&mut keep, &eng, g.f32(&format!("{name}.bias"))?)?;
            convs.insert(name.to_string(), ConvW { p, b, k: 1, s: 1, pad: 0, dil: 1, ic: i, oc: o, dw: false });
        }

        // layer norms
        for t in &g.tensors {
            if !t.name.ends_with(".weight") || t.dims.len() != 1 {
                continue;
            }
            let name = t.name.trim_end_matches(".weight");
            if !(name.contains(".ln") || name.ends_with("_norm")) {
                continue;
            }
            let w = up_tensor(&mut keep, &eng, g.f32(&t.name)?)?;
            let b = up_tensor(&mut keep, &eng, g.f32(&format!("{name}.bias"))?)?;
            lns.insert(name.to_string(), LnW { w, b });
        }

        // positional embedding 25x25: [sin_h 64 | cos_h 64 | sin_w 64 | cos_w 64]
        let mut pos = vec![0.0f32; DM * 625];
        {
            let mut omega = [0.0f64; 64];
            for i in 0..64 {
                omega[i] = 1.0 / 10000f64.powf(i as f64 / 64.0);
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
        let pos_p = up_tensor(&mut keep, &eng, &pos)?;

        let mut valid = vec![0.0f32; NTOK];
        let mut anchor = vec![0.0f32; NTOK * 10];
        {
            let lvl_w = [100usize, 50, 25];
            let lvl_h = [100usize, 50, 25];
            let eps = 1e-2f32;
            let mut t = 0usize;
            for l in 0..3 {
                let (w, h) = (lvl_w[l], lvl_h[l]);
                let wh = 0.05f32 * 2f32.powi(l as i32);
                let half = wh * 0.5;
                let (lo, hi) = (0.5 - half, 0.5 + half);
                for y in 0..h {
                    for x in 0..w {
                        let cx = (x as f32 + 0.5) / w as f32;
                        let cy = (y as f32 + 0.5) / h as f32;
                        valid[t] = if cx > eps && cx < 1.0 - eps && cy > eps && cy < 1.0 - eps
                            && wh > eps && wh < 1.0 - eps { 1.0 } else { 0.0 };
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
        let valid_p = up_tensor(&mut keep, &eng, &valid)?;
        let anchor_p = up_tensor(&mut keep, &eng, &anchor)?;

        let mut coord = vec![0.0f32; 2 * 50 * 50];
        for y in 0..50 {
            for x in 0..50 {
                coord[(y * 50 + x) * 2] = 2.0 * (x as f32 + 0.5) / 50.0 - 1.0;
                coord[(y * 50 + x) * 2 + 1] = 2.0 * (y as f32 + 0.5) / 50.0 - 1.0;
            }
        }
        let coord_p = up_tensor(&mut keep, &eng, &coord)?;

        let warp_centers = if v3 { Vec::new() } else { g.f32("dfm.bin_centers")?.to_vec() };
        let input = eng.stream.alloc_zeros::<f32>(3 * IMG * IMG)?;

        let wg_ch = convs.values().filter(|w| w.k == 3 && w.s == 1 && w.pad == 1).map(|w| w.ic.max(w.oc)).max().unwrap_or(64).clamp(64, 512);
        let wg_n = 36 * 2500 * wg_ch;
        let scratch_dt = eng.alloc(wg_n);
        let scratch_yt = eng.alloc(wg_n);
        let (dt_cap, yt_cap) = (wg_n, wg_n);
        let arena_base = eng.used;

        Ok(Net {
            eng, convs, lns, keep, version: g.version, s2r_a: g.s2r_a, pos: pos_p, valid: valid_p,
            anchor: anchor_p, coord: coord_p, warp_centers, input, scratch_dt, scratch_yt,
            dt_cap, yt_cap,
            arena_base, last: Outputs::default(),
            dump: std::env::var("PPDL_RS_DUMP").is_ok(),
            prof: std::env::var("PPDL_RS_PROF").is_ok(),
            prof_items: Vec::new(), prof_t: std::time::Instant::now(), dumps: Vec::new(),
            graph: None, skip_upload: false, stop: None, stopped: false,
        })
    }

    #[inline]
    fn a(&mut self, n: usize) -> usize {
        self.eng.alloc(n)
    }
    #[inline]
    fn p(&self, off: usize) -> u64 {
        self.eng.ptr(off)
    }

    fn cw(&self, name: &str) -> Result<ConvW> {
        self.convs.get(name).cloned().ok_or_else(|| anyhow!("no conv {name}"))
    }

    fn rec(&mut self, name: &str, off: usize, h: usize, w: usize, c: usize) {
        if self.dump {
            self.dumps.push((name.to_string(), off, [h, w, c]));
        }
    }

    /// Download every tensor recorded by `rec` into `dir` as raw f32 files.
    pub fn dump_all(&mut self, dir: &std::path::Path) -> Result<()> {
        std::fs::create_dir_all(dir)?;
        for (name, off, [h, w, c]) in self.dumps.clone() {
            let n = h * w * c;
            let v = self.eng.arena_view(off, n)?;
            let mut buf = vec![0f32; n];
            self.eng.download_view(&v, &mut buf)?;
            let mut bytes = Vec::with_capacity(n * 4);
            for x in &buf {
                bytes.extend_from_slice(&x.to_le_bytes());
            }
            std::fs::write(dir.join(format!("{name}.bin")), bytes)?;
        }
        Ok(())
    }

    // ------------------------------------------------------------------ ops

    fn bias_act_ptr(&self, ptr: u64, rows: usize, c: usize, b: u64, act: i32) -> Result<()> {
        let n = rows * c;
        let blocks = ((n + 255) / 256).min(4096) as u32;
        klaunch!(self.eng, "k_bias_act", (blocks, 1, 1), (256, 1, 1), 0, ptr, b, rows as i32, c as i32, act)
    }

    fn bias_act(&self, off: usize, rows: usize, c: usize, b: u64, act: i32) -> Result<()> {
        self.bias_act_ptr(self.p(off), rows, c, b, act)
    }

    fn add_inplace(&self, dst: usize, src: usize, n: usize) -> Result<()> {
        let blocks = ((n + 255) / 256).min(4096) as u32;
        klaunch!(self.eng, "k_add_inplace", (blocks, 1, 1), (256, 1, 1), 0, self.p(dst), self.p(src), n as u64)
    }

    fn add_out(&mut self, a: usize, b: usize, n: usize) -> Result<usize> {
        self.add_out_ptr(a, self.p(b), n)
    }

    fn add_out_ptr(&mut self, a: usize, b: u64, n: usize) -> Result<usize> {
        let o = self.a(n);
        let blocks = ((n + 255) / 256).min(4096) as u32;
        klaunch!(self.eng, "k_add_out", (blocks, 1, 1), (256, 1, 1), 0, self.p(o), self.p(a), b, n as u64)?;
        Ok(o)
    }

    fn act_inplace(&self, off: usize, n: usize, act: i32) -> Result<()> {
        let blocks = ((n + 255) / 256).min(4096) as u32;
        klaunch!(self.eng, "k_act", (blocks, 1, 1), (256, 1, 1), 0, self.p(off), n as u64, act)
    }

    fn ln_inplace(&self, off: usize, rows: usize, name: &str) -> Result<()> {
        let l = self.lns.get(name).ok_or_else(|| anyhow!("no ln {name}"))?;
        let (w, b) = (l.w, l.b);
        klaunch!(self.eng, "k_ln", (rows as u32, 1, 1), (128, 1, 1), 0, self.p(off), w, b, rows as i32, DM as i32)
    }

    fn linear(&mut self, x: usize, name: &str, m: usize, act: i32) -> Result<usize> {
        let w = self.cw(name)?;
        let out = self.a(m * w.oc);
        self.eng.gemm_rn(m as i32, w.oc as i32, w.ic as i32, self.p(x), w.p, self.p(out), 0.0)?;
        self.mark(&format!("g:{name}"));
        self.bias_act(out, m, w.oc, w.b, act)?;
        Ok(out)
    }

    /// 1x1 conv over concatenated channel parts, accumulate into one output + one bias/act pass.
    fn conv_cat(&mut self, parts: &[(usize, usize)], name: &str, rows: usize, act: i32) -> Result<usize> {
        let w = self.cw(name)?;
        let out = self.a(rows * w.oc);
        let mut coff = 0usize;
        for (i, (off, ic)) in parts.iter().enumerate() {
            let wp = w.p + (coff as u64) * (w.oc as u64) * 4;
            self.eng.gemm_rn(rows as i32, w.oc as i32, *ic as i32, self.p(*off), wp, self.p(out), if i == 0 { 0.0 } else { 1.0 })?;
            coff += *ic;
        }
        assert_eq!(coff, w.ic, "conv_cat {name} channel mismatch");
        self.bias_act(out, rows, w.oc, w.b, act)?;
        Ok(out)
    }

    fn direct_kernel(&self, k: usize, s: usize, pad: usize, dil: usize, act: i32) -> Result<&'static str> {
        Ok(match (k, s, pad, dil, act) {
            (3, 2, 1, 1, ACT_RELU) => "k_cv3s2p1_relu",
            (3, 2, 1, 1, ACT_SILU) => "k_cv3s2p1_silu",
            (2, 1, 0, 1, ACT_RELU) => "k_cv2s1p0_relu",
            (3, 1, 1, 2, ACT_RELU) => "k_cv3s1p1_d2_relu",
            (3, 1, 1, 4, ACT_RELU) => "k_cv3s1p1_d4_relu",
            (3, 1, 1, 1, ACT_NONE) => "k_cv3s1p1_d1_none",
            other => bail!("no direct conv kernel for {other:?}"),
        })
    }

    /// Winograd scratch is sized in `load()` from the widest 3x3/s1/p1
    /// convolution in the model. It must never grow here: re-allocating from the
    /// arena after the graph is captured would move the buffers the recorded
    /// kernels point at, so an undersized request is a load-time bug.
    fn wg_scratch(&mut self, need_dt: usize, need_yt: usize) -> Result<(usize, usize)> {
        if need_dt > self.dt_cap || need_yt > self.yt_cap {
            anyhow::bail!(
                "winograd scratch is {}/{} floats but this layer needs {need_dt}/{need_yt}",
                self.dt_cap,
                self.yt_cap
            );
        }
        Ok((self.scratch_dt, self.scratch_yt))
    }

    fn winograd(&mut self, x: usize, w: &ConvW, ow: usize, oh: usize, act: i32) -> Result<usize> {
        let tw = (ow + 3) / 4;
        let th = (oh + 3) / 4;
        let t = tw * th;
        let (dt, yt) = self.wg_scratch(36 * t * w.ic, 36 * t * w.oc)?;
        klaunch!(self.eng, "k_wg_input", (((t * w.ic + 255) / 256) as u32, 1, 1), (256, 1, 1), 0,
                 self.p(x), self.p(dt), ow as i32, oh as i32, w.ic as i32, tw as i32, th as i32)?;
        self.eng.gemm_planes(
            36, t as i32, w.oc as i32, w.ic as i32,
            w.p, (w.ic * w.oc) as i64, self.p(dt), (t * w.ic) as i64,
            self.p(yt), (t * w.oc) as i64, 0.0,
        )?;
        let out = self.a(ow * oh * w.oc);
        klaunch!(self.eng, "k_wg_output", (((t * w.oc + 255) / 256) as u32, 1, 1), (256, 1, 1), 0,
                 self.p(yt), w.b, self.p(out), t as i32, tw as i32, w.oc as i32, ow as i32, oh as i32, act)?;
        Ok(out)
    }

    fn conv_im2col(&mut self, name: &str, w: &ConvW, x: usize, iw: usize, ih: usize, act: i32, is_s2: bool) -> Result<usize> {
        let s = if is_s2 { 2 } else { 1 };
        let ow = (iw + 2 - 3) / s + 1;
        let oh = (ih + 2 - 3) / s + 1;
        let out = self.a(ow * oh * w.oc);
        let kk_ic = 9 * w.ic;
        let budget = 8_000_000usize;
        let mut rows = (budget / (ow * kk_ic)).max(1).min(oh);
        if rows > 64 { rows = 64; }
        while oh % rows != 0 && rows > 1 { rows -= 1; }
        let scratch = self.a(rows * ow * kk_ic);
        let kn = if is_s2 { "k_im2col_s2" } else { "k_im2col_s1" };
        let mut y0 = 0;
        while y0 < oh {
            let r = rows.min(oh - y0);
            let n = r * ow * kk_ic;
            klaunch!(self.eng, kn, (((n + 255) / 256) as u32, 1, 1), (256, 1, 1), 0,
                     self.p(x), self.p(scratch), iw as i32, ih as i32, w.ic as i32, ow as i32,
                     r as i32, y0 as i32)?;
            let dst = self.p(out) + (y0 * ow * w.oc * 4) as u64;
            self.eng.gemm_rn((r * ow) as i32, w.oc as i32, kk_ic as i32,
                             self.p(scratch), w.p, dst, 0.0)?;
            y0 += r;
        }
        self.bias_act(out, ow * oh, w.oc, w.b, act)?;
        Ok(out)
    }

    fn conv_im2col_d(&mut self, name: &str, w: &ConvW, x: usize, iw: usize, ih: usize, act: i32) -> Result<usize> {
        let eff = (w.k - 1) * w.dil + 1;
        let ow = iw + 2 * w.pad - eff + 1;
        let oh = ih + 2 * w.pad - eff + 1;
        let out = self.a(ow * oh * w.oc);
        let kk_ic = 9 * w.ic;
        let budget = 8_000_000usize;
        let mut rows = (budget / (ow * kk_ic)).max(1).min(oh);
        if rows > 64 { rows = 64; }
        while oh % rows != 0 && rows > 1 { rows -= 1; }
        let scratch = self.a(rows * ow * kk_ic);
        let mut y0 = 0;
        while y0 < oh {
            let r = rows.min(oh - y0);
            let n = r * ow * kk_ic;
            klaunch!(self.eng, "k_im2col_d", (((n + 255) / 256) as u32, 1, 1), (256, 1, 1), 0,
                     self.p(x), self.p(scratch), iw as i32, ih as i32, w.ic as i32, ow as i32,
                     r as i32, y0 as i32, w.dil as i32)?;
            let dst = self.p(out) + (y0 * ow * w.oc * 4) as u64;
            self.eng.gemm_rn((r * ow) as i32, w.oc as i32, kk_ic as i32,
                             self.p(scratch), w.p, dst, 0.0)?;
            y0 += r;
        }
        self.bias_act(out, ow * oh, w.oc, w.b, act)?;
        Ok(out)
    }

    fn conv_s2_gemm(&mut self, name: &str, w: &ConvW, x: usize, iw: usize, ih: usize, act: i32) -> Result<usize> {
        let ow = (iw + 2 - 3) / 2 + 1;
        let oh = (ih + 2 - 3) / 2 + 1;
        let out = self.a(ow * oh * w.oc);
        let kk_ic = 9 * w.ic;
        let budget = 8_000_000usize;
        let mut rows = (budget / (ow * kk_ic)).max(1).min(oh);
        if rows > 64 { rows = 64; }
        while oh % rows != 0 && rows > 1 { rows -= 1; }
        let scratch = self.a(rows * ow * kk_ic);
        let mut y0 = 0;
        while y0 < oh {
            let r = rows.min(oh - y0);
            let n = r * ow * kk_ic;
            klaunch!(self.eng, "k_im2col_s2", (((n + 255) / 256) as u32, 1, 1), (256, 1, 1), 0,
                     self.p(x), self.p(scratch), iw as i32, ih as i32, w.ic as i32, ow as i32,
                     r as i32, y0 as i32)?;
            let dst = self.p(out) + (y0 * ow * w.oc * 4) as u64;
            self.eng.gemm_rn((r * ow) as i32, w.oc as i32, kk_ic as i32,
                             self.p(scratch), w.p, dst, 0.0)?;
            y0 += r;
        }
        self.bias_act(out, ow * oh, w.oc, w.b, act)?;
        Ok(out)
    }

    fn conv(&mut self, name: &str, x: usize, iw: usize, ih: usize, act: i32) -> Result<usize> {
        let w = self.cw(name)?;
        let eff = (w.k - 1) * w.dil + 1;
        let ow = (iw + 2 * w.pad - eff) / w.s + 1;
        let oh = (ih + 2 * w.pad - eff) / w.s + 1;
        if name.starts_with("dfm") && std::env::var("PPDL_RS_PROF").is_ok() {
            eprintln!(
                "[dfm] {name} k{} s{} pad{} dil{} : in {iw}x{ih} -> out {ow}x{oh} oc {}",
                w.k, w.s, w.pad, w.dil, w.oc
            );
        }
        if w.dw {
            let out = self.a(ow * oh * w.oc);
            let n = ow * oh * w.oc;
            let name_k = match (w.k, w.s, w.pad, w.dil, act) {
                (3, 2, 1, 1, ACT_NONE) => "k_dw3s2p1_none",
                (5, 1, 2, 1, ACT_RELU) => "k_dw5s1p2_relu",
                other => bail!("no dw kernel {other:?}"),
            };
            if w.k == 5 && w.s == 1 && w.pad == 2 && w.dil == 1 && act == ACT_RELU
                && w.oc % 4 == 0 && self.p(x) % 16 == 0 && self.p(out) % 16 == 0 && w.p % 16 == 0 {
                klaunch!(self.eng, "k_dw5v", (((n / 4 + 255) / 256) as u32, 1, 1), (256, 1, 1), 0,
                         self.p(x), w.p, w.b, self.p(out), iw as i32, ih as i32, w.oc as i32,
                         ow as i32, oh as i32)?;
                return Ok(out);
            }
            klaunch!(self.eng, name_k, (((n + 255) / 256) as u32, 1, 1), (256, 1, 1), 0,
                     self.p(x), w.p, w.b, self.p(out), iw as i32, ih as i32, w.oc as i32, ow as i32, oh as i32)?;
            return Ok(out);
        }
        if w.k == 1 {
            return self.linear(x, name, ow * oh, act);
        }
        if w.k == 3 && w.s == 1 && w.pad == 1 && w.dil == 1 {
            return self.winograd(x, &w, ow, oh, act);
        }
        if w.k == 3 && w.s == 2 && w.pad == 1 && w.dil == 1 && w.ic >= 16 {
            return self.conv_s2_gemm(name, &w, x, iw, ih, act);
        }
        if w.k == 3 && w.s == 1 && w.dil > 1 && w.ic >= 16 {
            return self.conv_im2col_d(name, &w, x, iw, ih, act);
        }
        let kn = self.direct_kernel(w.k, w.s, w.pad, w.dil, act)?;
        let out = self.a(ow * oh * w.oc);
        let op = ow * oh;
        let block = if w.oc >= 128 { 128 } else { ((w.oc + 31) / 32) * 32 };
        let grid = (((op + 7) / 8) as u32, ((w.oc + block - 1) / block) as u32, 1);
        klaunch!(self.eng, kn, grid, (block as u32, 1, 1), 0,
                 self.p(x), w.p, w.b, self.p(out), iw as i32, ih as i32, w.ic as i32, ow as i32, oh as i32, w.oc as i32)?;
        Ok(out)
    }

    fn pad_rb(&mut self, x: usize, h: usize, wdt: usize, c: usize) -> Result<usize> {
        let o = self.a((h + 1) * (wdt + 1) * c);
        let n = (h + 1) * (wdt + 1) * c;
        klaunch!(self.eng, "k_pad_rb", (((n + 255) / 256) as u32, 1, 1), (256, 1, 1), 0,
                 self.p(x), self.p(o), h as i32, wdt as i32, c as i32)?;
        Ok(o)
    }

    fn concat2(&mut self, a: usize, b: usize, hw: usize, ca: usize, cb: usize) -> Result<usize> {
        self.concat2p(a, self.p(b), hw, ca, cb)
    }

    fn concat2p(&mut self, a: usize, b: u64, hw: usize, ca: usize, cb: usize) -> Result<usize> {
        let o = self.a(hw * (ca + cb));
        let n = hw * (ca + cb);
        klaunch!(self.eng, "k_concat2", (((n + 255) / 256) as u32, 1, 1), (256, 1, 1), 0,
                 self.p(a), b, self.p(o), hw as i32, ca as i32, cb as i32)?;
        Ok(o)
    }

    fn upsample2(&mut self, x: usize, h: usize, w: usize, c: usize) -> Result<usize> {
        let o = self.a((h * 2) * (w * 2) * c);
        let n = h * 2 * w * 2 * c;
        klaunch!(self.eng, "k_upsample2", (((n + 255) / 256) as u32, 1, 1), (256, 1, 1), 0,
                 self.p(x), self.p(o), h as i32, w as i32, c as i32)?;
        Ok(o)
    }

    fn up_bilinear2(&mut self, x: usize, h: usize, w: usize, c: usize) -> Result<usize> {
        let o = self.a((h * 2) * (w * 2) * c);
        let n = h * 2 * w * 2 * c;
        klaunch!(self.eng, "k_up_bilinear", (((n + 255) / 256) as u32, 1, 1), (256, 1, 1), 0,
                 self.p(x), self.p(o), h as i32, w as i32, c as i32)?;
        Ok(o)
    }

    fn dup(&mut self, x: usize, n: usize) -> Result<usize> {
        let o = self.a(n);
        klaunch!(self.eng, "k_copy", (((n + 255) / 256) as u32, 1, 1), (256, 1, 1), 0,
                 self.p(x), self.p(o), n as u64)?;
        Ok(o)
    }

    /// V3 mask logits -> box: one block per query, fused gemm over the 200x200 grid.
    fn mask_box(&mut self, mfeat: usize, mq: usize) -> Result<usize> {
        let o = self.a(NQ * 4);
        klaunch!(self.eng, "k_mask_box", (NQ as u32, 1, 1), (256, 1, 1), 0,
                 self.p(mfeat), self.p(mq), self.p(o), NQ as i32)?;
        Ok(o)
    }

    fn mlp3(&mut self, x: usize, pfx: &str, m: usize) -> Result<usize> {
        let a = self.linear(x, &format!("{pfx}.0"), m, ACT_RELU)?;
        let b = self.linear(a, &format!("{pfx}.1"), m, ACT_RELU)?;
        self.linear(b, &format!("{pfx}.2"), m, ACT_NONE)
    }

    // ------------------------------------------------------------------ blocks

    fn hg_block(&mut self, x: usize, pfx: &str, w: usize, h: usize, light: bool) -> Result<usize> {
        let agg0 = self.cw(&format!("{pfx}.agg0"))?;
        let bname = if light { format!("{pfx}.l0.c1") } else { format!("{pfx}.l0") };
        let branch_oc = self.cw(&bname)?.oc;
        let input_c = agg0.ic - 6 * branch_oc;
        let mut parts: Vec<(usize, usize)> = vec![(x, input_c)];
        let mut cur = x;
        for i in 0..6 {
            let lp = format!("{pfx}.l{i}");
            cur = if light {
                let a = self.conv(&format!("{lp}.c1"), cur, w, h, ACT_NONE)?;
                self.conv(&format!("{lp}.c2"), a, w, h, ACT_RELU)?
            } else {
                self.conv(&lp, cur, w, h, ACT_RELU)?
            };
            if i == 0 && pfx == "st0.b0" {
                let oc = self.cw(&lp)?.oc;
                self.rec("st0_l0", cur, h, w, oc);
            }
            parts.push((cur, branch_oc));
            self.mark(&format!("{pfx}.b{i}"));
        }
        let agg = self.conv_cat(&parts, &format!("{pfx}.agg0"), w * h, ACT_RELU)?;
        self.mark(&format!("{pfx}.agg0"));
        let r = self.conv(&format!("{pfx}.agg1"), agg, w, h, ACT_RELU);
        self.mark(&format!("{pfx}.agg1"));
        r
    }

    fn repvgg(&mut self, x: usize, pfx: &str, w: usize, h: usize) -> Result<usize> {
        let c1 = self.conv(&format!("{pfx}.c1"), x, w, h, ACT_NONE)?;
        let c2 = self.linear(x, &format!("{pfx}.c2"), w * h, ACT_NONE)?;
        let oc = self.cw(&format!("{pfx}.c1"))?.oc;
        let sum = self.add_out(c1, c2, w * h * oc)?;
        self.act_inplace(sum, w * h * oc, ACT_SILU)?;
        Ok(sum)
    }

    fn csp(&mut self, parts: &[(usize, usize)], pfx: &str, w: usize, h: usize) -> Result<usize> {
        let mut cur = self.conv_cat(parts, &format!("{pfx}.c1"), w * h, ACT_SILU)?;
        self.mark(&format!("{pfx}.c1"));
        for i in 0..3 {
            cur = self.repvgg(cur, &format!("{pfx}.bn{i}"), w, h)?;
            self.mark(&format!("{pfx}.bn{i}"));
        }
        let b = self.conv_cat(parts, &format!("{pfx}.c2"), w * h, ACT_SILU)?;
        self.mark(&format!("{pfx}.c2"));
        let oc = self.cw(&format!("{pfx}.c1"))?.oc;
        self.add_out(cur, b, w * h * oc)
    }

    fn mha(&mut self, qk_in: usize, v_in: usize, t: usize, pfx: &str) -> Result<usize> {
        let q = self.linear(qk_in, &format!("{pfx}.q"), t, ACT_NONE)?;
        let k = self.linear(qk_in, &format!("{pfx}.k"), t, ACT_NONE)?;
        let v = self.linear(v_in, &format!("{pfx}.v"), t, ACT_NONE)?;
        let o = self.a(t * DM);
        let scale = 1.0f32 / (32.0f32).sqrt();
        let shmem = (4 * t * 4) as u32;
        let _ = shmem;
        klaunch!(self.eng, "k_attn2", (((t + 31) / 32) as u32, 8u32, 1), (256, 1, 1), 0,
                 self.p(q), self.p(k), self.p(v), self.p(o), t as i32, 8i32, scale)?;
        self.linear(o, &format!("{pfx}.o"), t, ACT_NONE)
    }

    fn dec_in(&mut self, x: usize, name: &str, m: usize, source: usize, row0: usize) -> Result<()> {
        let w = self.cw(name)?;
        let dst = self.p(source) + (row0 * DM * 4) as u64;
        self.eng.gemm_rn(m as i32, DM as i32, DM as i32, self.p(x), w.p, dst, 0.0)?;
        self.bias_act_ptr(dst, m, DM, w.b, ACT_NONE)
    }

    // ------------------------------------------------------------------ forward

    fn mark(&mut self, tag: &str) -> bool {
        self.eng.mark(tag);
        let hit = self.stop.as_deref() == Some(tag);
        if hit { self.stopped = true; }
        hit
    }

    pub fn bench_op(&mut self, name: &str, w: usize, h: usize, iters: usize) -> Result<(f64, usize, usize, usize)> {
        let base = self.arena_base;
        self.eng.used = base;
        let kw = self.cw(name)?;
        let (ic, oc, k) = (kw.ic, kw.oc, kw.k);
        let x = self.a(w * h * ic);
        let top = self.eng.used;
        let act = if kw.dw && k == 3 { ACT_NONE } else { ACT_RELU };
        for _ in 0..3 {
            self.eng.used = top;
            let _ = self.conv(name, x, w, h, act)?;
        }
        self.eng.sync()?;
        let t = std::time::Instant::now();
        for _ in 0..iters {
            self.eng.used = top;
            let _ = self.conv(name, x, w, h, act)?;
        }
        self.eng.sync()?;
        let ms = t.elapsed().as_secs_f64() * 1000.0 / iters as f64;
        self.eng.used = base;
        Ok((ms, ic, oc, k))
    }

    pub fn set_input(&mut self, img: &[f32]) -> Result<()> {
        self.eng.stream.memcpy_htod(img, &mut self.input)?;
        self.eng.sync()
    }

    pub fn capture_graph(&mut self, img: &[f32]) -> Result<()> {
        self.stopped = false;
        self.set_input(img)?;
        self.forward(img)?;
        self.eng.sync()?;
        self.skip_upload = true;
        self.eng.stream.begin_capture(
            cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
        let r = self.forward(img);
        let g = self.eng.stream.end_capture(cudarc::driver::sys::CUgraphInstantiate_flags(0));
        r?;
        let g = g.map_err(|e| anyhow!("end_capture: {e:?}"))?
            .ok_or_else(|| anyhow!("graph capture produced no graph"))?;
        g.upload().ok();
        self.graph = Some(g);
        self.eng.sync()
    }

    pub fn replay(&self) -> Result<()> {
        self.graph.as_ref().ok_or_else(|| anyhow!("no graph"))?
            .launch().map_err(|e| anyhow!("graph launch: {e:?}"))
    }

    pub fn forward(&mut self, image_chw: &[f32]) -> Result<()> {
        let v3 = self.version == 3;
        // ref width: 4 numbers (cx, cy, w, h) for V3, 10 quad coordinates for V4
        let refw: usize = if v3 { 4 } else { 10 };
        self.eng.tail_fp32.set(false);
        self.stopped = false;        if self.prof { self.prof_items.clear(); self.prof_t = std::time::Instant::now(); }
        if self.eng.prof { self.eng.ev.clear(); }
        self.eng.mark("start");        self.eng.used = self.arena_base;
        self.dumps.clear();
        if !self.skip_upload {
            self.eng.stream.memcpy_htod(image_chw, &mut self.input)?;
        }
        self.mark("h2d");

        let img = self.a(IMG * IMG * 3);
        let n_in = IMG * IMG * 3;
        klaunch!(self.eng, "k_chw_to_nhwc", (((n_in + 255) / 256) as u32, 1, 1), (256, 1, 1), 0,
                 self.input, self.p(img), 3i32, IMG as i32, IMG as i32)?;
        self.mark("nhwc");

        // ---- backbone
        let s1 = self.conv("stem1", img, IMG, IMG, ACT_RELU)?;
        self.mark("stem1");
        self.rec("stem1", s1, 400, 400, 32);
        let s1p = self.pad_rb(s1, 400, 400, 32)?;
        let a2a = self.conv("stem2a", s1p, 401, 401, ACT_RELU)?;
        self.mark("stem2a");
        self.rec("stem2a", a2a, 400, 400, 16);
        let a2ap = self.pad_rb(a2a, 400, 400, 16)?;
        let a2b = self.conv("stem2b", a2ap, 401, 401, ACT_RELU)?;
        self.mark("stem2b");
        self.rec("stem2b", a2b, 400, 400, 32);

        let pl = self.a(400 * 400 * 32);
        klaunch!(self.eng, "k_pool2", (((400 * 400 * 32 + 255) / 256) as u32, 1, 1), (256, 1, 1), 0,
                 self.p(s1p), self.p(pl), 401i32, 401i32, 32i32, 32i32, 0i32)?;
        self.rec("pl", pl, 400, 400, 32);
        self.mark("pool");
        let s1c = self.concat2(pl, a2b, 400 * 400, 32, 32)?;
        let s3 = self.conv("stem3", s1c, 400, 400, ACT_RELU)?;
        self.mark("stem3");
        self.rec("stem3", s3, 400, 400, 32);
        let x0 = self.conv("stem4", s3, 200, 200, ACT_RELU)?;
        self.mark("stem4");
        self.rec("img", img, IMG, IMG, 3);
        self.rec("stem4", x0, 200, 200, 48);

        let st0 = self.hg_block(x0, "st0.b0", 200, 200, false)?;
        self.rec("st0", st0, 200, 200, 128);
        if self.stop.as_deref() == Some("st0") { return Ok(()); }
        let ds1 = self.conv("st1.ds", st0, 200, 200, ACT_NONE)?;
        let st1 = self.hg_block(ds1, "st1.b0", 100, 100, false)?;
        self.rec("st1", st1, 100, 100, 512);
        if self.stop.as_deref() == Some("st1") { return Ok(()); }
        let ds2 = self.conv("st2.ds", st1, 100, 100, ACT_NONE)?;
        let b0 = self.hg_block(ds2, "st2.b0", 50, 50, true)?;
        if self.stopped { return Ok(()); }
        let st2a = b0;
        let b1 = self.hg_block(st2a, "st2.b1", 50, 50, true)?;
        if self.stopped { return Ok(()); }
        let st2b = self.add_out(st2a, b1, 50 * 50 * 1024)?;
        let b2 = self.hg_block(st2b, "st2.b2", 50, 50, true)?;
        if self.stopped { return Ok(()); }
        let st2 = self.add_out(st2b, b2, 50 * 50 * 1024)?;
        self.rec("st2", st2, 50, 50, 1024);
        if self.stop.as_deref() == Some("st2") { return Ok(()); }
        let ds3 = self.conv("st3.ds", st2, 50, 50, ACT_NONE)?;
        let st3 = self.hg_block(ds3, "st3.b0", 25, 25, true)?;
        self.rec("st3", st3, 25, 25, 2048);
        if self.stop.as_deref() == Some("st3") { return Ok(()); }
        self.mark("backbone");
        if self.stop.as_deref() == Some("backbone") { return Ok(()); }

        // ---- encoder
        let p8 = self.conv("enc_in0", st1, 100, 100, ACT_NONE)?;
        let p16 = self.conv("enc_in1", st2, 50, 50, ACT_NONE)?;
        let mut p32 = self.conv("enc_in2", st3, 25, 25, ACT_NONE)?;
        self.mark("enc_in");
        self.rec("p8", p8, 100, 100, 256);        self.rec("p16", p16, 50, 50, 256);
        self.rec("p32_in", p32, 25, 25, 256);

        // AIFI
        {
            let qk = self.add_out_ptr(p32, self.pos, 625 * DM)?;
            let at = self.mha(qk, p32, 625, "aifi")?;
            let mut x1 = self.add_out(p32, at, 625 * DM)?;
            self.ln_inplace(x1, 625, "aifi.ln1")?;
            let f1 = self.linear(x1, "aifi.fc1", 625, ACT_GELU)?;
            let f2 = self.linear(f1, "aifi.fc2", 625, ACT_NONE)?;
            let mut x2 = self.add_out(x1, f2, 625 * DM)?;
            self.ln_inplace(x2, 625, "aifi.ln2")?;
            p32 = x2;
        }
        self.rec("p32", p32, 25, 25, 256);
        self.mark("aifi");

        // FPN
        let lat0 = self.conv("lat0", p32, 25, 25, ACT_SILU)?;
        let up0 = self.upsample2(lat0, 25, 25, 256)?;
        self.mark("lat0_up0");
        let f16 = self.csp(&[(up0, 256), (p16, 256)], "fpn0", 50, 50)?;
        self.rec("f16", f16, 50, 50, 256);
        if self.stop.as_deref() == Some("fpn0") { return Ok(()); }
        let lat1 = self.conv("lat1", f16, 50, 50, ACT_SILU)?;
        let up1 = self.upsample2(lat1, 50, 50, 256)?;
        let f8 = self.csp(&[(up1, 256), (p8, 256)], "fpn1", 100, 100)?;
        self.rec("f8", f8, 100, 100, 256);
        if self.stop.as_deref() == Some("fpn1") { return Ok(()); }

        // PAN
        let d16 = self.conv("pand0", f8, 100, 100, ACT_SILU)?;
        let n16 = self.csp(&[(d16, 256), (lat1, 256)], "pan0", 50, 50)?;
        self.rec("n16", n16, 50, 50, 256);
        if self.stop.as_deref() == Some("pan0") { return Ok(()); }
        let d32 = self.conv("pand1", n16, 50, 50, ACT_SILU)?;
        let n32 = self.csp(&[(d32, 256), (lat0, 256)], "pan1", 25, 25)?;
        self.rec("n32", n32, 25, 25, 256);
        if self.stop.as_deref() == Some("pan1") { return Ok(()); }
        self.mark("encoder");
        if self.stop.as_deref() == Some("encoder") { return Ok(()); }

        // ---- V3 mask feature head, on [f8, n16, n32] fused with st0
        let mut mfeat = 0usize;
        if v3 {
            let h0 = self.conv("mh0.0", f8, 100, 100, ACT_SILU)?;
            self.rec("vh0", h0, 100, 100, 64);
            let h1 = self.conv("mh1.0", n16, 50, 50, ACT_SILU)?;
            self.rec("vh1", h1, 50, 50, 64);
            let h1 = self.up_bilinear2(h1, 50, 50, 64)?;
            let h2 = self.conv("mh2.0", n32, 25, 25, ACT_SILU)?;
            self.rec("vh2", h2, 25, 25, 64);
            let h2 = self.up_bilinear2(h2, 25, 25, 64)?;
            let h2 = self.conv("mh2.2", h2, 50, 50, ACT_SILU)?;
            self.rec("vh2b", h2, 50, 50, 64);
            let h2 = self.up_bilinear2(h2, 50, 50, 64)?;
            self.rec("vh2c", h2, 100, 100, 64);
            let mf = self.add_out(h0, h1, 100 * 100 * 64)?;
            let mf = self.add_out(mf, h2, 100 * 100 * 64)?;
            self.rec("vmfsum", mf, 100, 100, 64);
            let mf = self.conv("mh.out", mf, 100, 100, ACT_SILU)?;
            self.rec("vmfout", mf, 100, 100, 64);
            let mf = self.up_bilinear2(mf, 100, 100, 64)?;
            self.rec("vmfup", mf, 200, 200, 64);
            let mlat = self.conv("mlat", st0, 200, 200, ACT_SILU)?;
            self.rec("vmlat", mlat, 200, 200, 64);
            let mf = self.add_out(mf, mlat, 200 * 200 * 64)?;
            let mf = self.conv("mout.base", mf, 200, 200, ACT_SILU)?;
            mfeat = self.conv("mout.conv", mf, 200, 200, ACT_NONE)?;
            self.rec("mask_feat", mfeat, 200, 200, 32);
            self.mark("mfeat");
        }

        // ---- decoder input sequence
        let source = self.a(NTOK * DM);
        if self.eng.tf32 == 3 { self.eng.tail_fp32.set(true); }
        self.dec_in(f8, "dec_in0", 10000, source, 0)?;
        self.dec_in(n16, "dec_in1", 2500, source, 10000)?;
        self.dec_in(n32, "dec_in2", 625, source, 12500)?;
        self.rec("source", source, NTOK, 1, DM);

        let memory = self.a(NTOK * DM);
        {
            let n = NTOK * DM;
            klaunch!(self.eng, "k_mul_rows", (((n + 255) / 256) as u32, 1, 1), (256, 1, 1), 0,
                     self.p(memory), self.p(source), self.valid, NTOK as i32, DM as i32)?;
        }

        let om = self.linear(memory, "enc_out.l", NTOK, ACT_NONE)?;
        self.ln_inplace(om, NTOK, "enc_out.ln")?;
        self.rec("om", om, NTOK, 1, DM);
        let ecls = self.linear(om, "score_head", NTOK, ACT_NONE)?;
        self.rec("ecls", ecls, NTOK, 1, NC);

        let idx = self.a(NQ);
        klaunch!(self.eng, "k_topk", (1, 1, 1), (256, 1, 1), 0,
                 self.p(ecls), self.p(idx), NTOK as i32, NC as i32, NQ as i32)?;

        let target = self.a(NQ * DM);
        klaunch!(self.eng, "k_gather", (NQ as u32, 1, 1), (256, 1, 1), 0,
                 self.p(om), self.p(idx), self.p(target), NQ as i32, DM as i32)?;

        let refr = if v3 {
            // enhanced reference straight from the encoder masks
            let outq0 = self.dup(target, NQ * DM)?;
            self.ln_inplace(outq0, NQ, "dec_norm")?;
            let mq0 = self.mlp3(outq0, "mq", NQ)?;
            self.rec("mq0", mq0, NQ, 1, 32);
            let refu = self.mask_box(mfeat, mq0)?;
            if self.dump {
                let pix = 200 * 200;
                let encm = self.a(pix * NQ);
                self.eng.gemm_kq(NQ as i32, pix as i32, 32, self.p(mq0), self.p(mfeat), self.p(encm))?;
                self.rec("enc_masks", encm, pix, NQ, 1);
            }
            let snap = self.dup(refu, NQ * 4)?;
            self.rec("init_ref_unact", snap, NQ, 1, 4);
            let n = NQ * 4;
            klaunch!(self.eng, "k_sigmoid", (((n / 256) + 1) as u32, 1, 1), (256, 1, 1), 0,
                     self.p(refu), n as u64)?;
            self.rec("ref0", refu, NQ, 1, 4);
            refu
        } else {
            let eref0 = self.mlp3(target, "ebbox", NQ)?;
            self.rec("eref0", eref0, NQ, 1, 10);
            let anch = self.a(NQ * 10);
            klaunch!(self.eng, "k_gather", (NQ as u32, 1, 1), (32, 1, 1), 0,
                     self.anchor, self.p(idx), self.p(anch), NQ as i32, 10i32)?;
            self.rec("anch", anch, NQ, 1, 10);
            let eref = self.add_out_ptr(eref0, self.p(anch), NQ * 10)?;
            klaunch!(self.eng, "k_sigmoid", (((NQ * 10) / 256 + 1) as u32, 1, 1), (256, 1, 1), 0,
                     self.p(eref), (NQ * 10) as u64)?;
            self.rec("ref0", eref, NQ, 1, 10);
            eref
        };
        self.rec("target", target, NQ, 1, DM);
        self.mark("seq");
        if self.stop.as_deref() == Some("seq") { return Ok(()); }

        // ---- decoder
        let mut x = target;
        for i in 0..6 {
            let dp = format!("dec{i}");
            let q0 = self.linear(refr, "qpos.0", NQ, ACT_RELU)?;
            let qpos = self.linear(q0, "qpos.1", NQ, ACT_NONE)?;
            let qk = self.add_out(x, qpos, NQ * DM)?;
            let sa = self.mha(qk, x, NQ, &format!("{dp}.sa"))?;
            if i == 0 { self.rec("sa0", sa, NQ, 1, DM); }
            if i == 0 && self.stop.as_deref() == Some("d0sa") { return Ok(()); }
            let mut xx = self.add_out(x, sa, NQ * DM)?;
            self.ln_inplace(xx, NQ, &format!("{dp}.ln1"))?;
            x = xx;

            let z = self.add_out(x, qpos, NQ * DM)?;
            let value = self.linear(source, &format!("{dp}.ca.vp"), NTOK, ACT_NONE)?;
            self.mark(&format!("{dp}.vp"));
            let offs = self.linear(z, &format!("{dp}.ca.so"), NQ, ACT_NONE)?;
            let aw = self.linear(z, &format!("{dp}.ca.aw"), NQ, ACT_NONE)?;
            let ca0 = self.a(NQ * DM);
            klaunch!(self.eng, "k_deform", (NQ as u32, 1, 1), (256, 1, 1), 0,
                     self.p(value), self.p(offs), self.p(aw), self.p(refr), self.p(ca0), NQ as i32, refw as i32)?;
            self.mark(&format!("{dp}.dfm"));
            let ca = self.linear(ca0, &format!("{dp}.ca.op"), NQ, ACT_NONE)?;
            if i == 0 { self.rec("ca00", ca0, NQ, 1, DM); }
            if i == 0 && self.stop.as_deref() == Some("d0ca") { return Ok(()); }
            let mut x2 = self.add_out(x, ca, NQ * DM)?;
            self.ln_inplace(x2, NQ, &format!("{dp}.ln2"))?;
            x = x2;

            let f1 = self.linear(x, &format!("{dp}.fc1"), NQ, ACT_RELU)?;
            let f2 = self.linear(f1, &format!("{dp}.fc2"), NQ, ACT_NONE)?;
            if i == 0 && self.stop.as_deref() == Some("d0ffn") { return Ok(()); }
            let mut x3 = self.add_out(x, f2, NQ * DM)?;
            self.ln_inplace(x3, NQ, &format!("{dp}.ln3"))?;
            x = x3;

            let delta = if v3 {
                self.mlp3(x, "bbox_head", NQ)?
            } else {
                self.mlp3(x, &format!("dbbox{i}"), NQ)?
            };
            let nref = NQ * refw;
            klaunch!(self.eng, "k_ref_update", (((nref + 255) / 256) as u32, 1, 1), (256, 1, 1), 0,
                     self.p(refr), self.p(delta), nref as u64)?;
            let stag = format!("dec{i}");
            self.rec(&format!("hidden{i}"), x, NQ, 1, DM);
            self.rec(&stag, x, NQ, 1, DM);
            self.mark(&stag);
            if self.stop.as_deref() == Some(stag.as_str()) { return Ok(()); }
        }

        let outq = if v3 {
            let o = self.dup(x, NQ * DM)?;
            self.ln_inplace(o, NQ, "dec_norm")?;
            o
        } else {
            x
        };
        let logits = self.linear(outq, if v3 { "score_head" } else { "dcls5" }, NQ, ACT_NONE)?;
        self.eng.tail_fp32.set(true);
        self.rec("logits", logits, NQ, 1, NC);

        if v3 {
            // single global pointer: [q | k] halves of one 128-wide projection
            let oh = self.linear(x, "order5", NQ, ACT_NONE)?;
            let gp = self.linear(oh, "gp", NQ, ACT_NONE)?;
            let qv = self.a(NQ * 64);
            let kv = self.a(NQ * 64);
            klaunch!(self.eng, "k_split_gp", (((NQ * 64 + 255) / 256) as u32, 1, 1), (256, 1, 1), 0,
                     self.p(gp), self.p(qv), self.p(kv), NQ as i32)?;
            let order = self.a(NQ * NQ);
            self.eng.gemm_kq(NQ as i32, NQ as i32, 64, self.p(kv), self.p(qv), self.p(order))?;
            let n = NQ * NQ;
            klaunch!(self.eng, "k_scale", (((n + 255) / 256) as u32, 1, 1), (256, 1, 1), 0,
                     self.p(order), 0.125f32, n as u64)?;
            self.rec("order", order, NQ, NQ, 1);
            self.mark("order");
            return self.finish(logits, refr, order, 0, 0);
        }

        // order heads
        let oh = self.linear(x, "ord5", NQ, ACT_NONE)?;
        let q = self.linear(oh, "gp.q", NQ, ACT_NONE)?;
        let k = self.linear(oh, "gp.k", NQ, ACT_NONE)?;
        let rel_raw = self.a(NQ * NQ);
        self.eng.gemm_kq(NQ as i32, NQ as i32, 64, self.p(k), self.p(q), self.p(rel_raw))?;
        {
            let n = NQ * NQ;
            klaunch!(self.eng, "k_scale", (((n + 255) / 256) as u32, 1, 1), (256, 1, 1), 0,
                     self.p(rel_raw), 0.125f32, n as u64)?;
        }
        let rel_dir = self.a(NQ * NQ);
        klaunch!(self.eng, "k_rel_dir", (12, 38, 1), (32, 8, 1), 0,
                 self.p(rel_dir), self.p(rel_raw), NQ as i32)?;

        let roh = self.linear(x, "roor5", NQ, ACT_NONE)?;
        let rq = self.linear(roh, "rgp.q", NQ, ACT_NONE)?;
        let rk = self.linear(roh, "rgp.k", NQ, ACT_NONE)?;
        let rr = self.a(NQ * NQ);
        self.eng.gemm_kq(NQ as i32, NQ as i32, 64, self.p(rk), self.p(rq), self.p(rr))?;
        let roor = self.a(NQ * NQ);
        klaunch!(self.eng, "k_roor", (12, 38, 1), (32, 8, 1), 0,
                 self.p(roor), self.p(rr), NQ as i32)?;

        let adj = self.a(NQ * NQ);
        klaunch!(self.eng, "k_adj", (NQ as u32, 1, 1), (256, 1, 1), 0,
                 self.p(roor), self.p(adj), NQ as i32)?;
        let a2 = self.a(NQ * NQ);
        self.eng.gemm_rn(NQ as i32, NQ as i32, NQ as i32, self.p(adj), self.p(adj), self.p(a2), 0.0)?;
        let a3 = self.a(NQ * NQ);
        self.eng.gemm_rn(NQ as i32, NQ as i32, NQ as i32, self.p(a2), self.p(adj), self.p(a3), 0.0)?;
        let rel = self.a(NQ * NQ);
        klaunch!(self.eng, "k_s2r_finalize", (12, 38, 1), (32, 8, 1), 0,
                 self.p(rel), self.p(rel_dir), self.p(adj), self.p(a2), self.p(a3), self.s2r_a, NQ as i32)?;

        // warp head
        self.mark("heads_rr");
        let dc = self.concat2p(n16, self.coord, 50 * 50, 256, 2)?;
        let w0 = self.conv("dfm.0", dc, 50, 50, ACT_RELU)?;
        let w1 = self.conv("dfm.2", w0, 50, 50, ACT_RELU)?;
        let w2 = self.conv("dfm.4", w1, 50, 50, ACT_RELU)?;
        let warp = self.conv("dfm.6", w2, 50, 50, ACT_NONE)?;
        self.rec("warp", warp, 2500, 1, 89);
        self.mark("warp");

        self.last = Outputs { logits, boxes: refr, rel, roor, warp };
        self.finish_prof()?;
        Ok(())
    }

    fn finish(&mut self, logits: usize, boxes: usize, rel: usize, roor: usize, warp: usize) -> Result<()> {
        self.last = Outputs { logits, boxes, rel, roor, warp };
        self.finish_prof()
    }

    fn finish_prof(&mut self) -> Result<()> {
        if std::env::var("PPDL_RS_PROF").is_ok() {
            let used = self.eng.used - self.arena_base;
            eprintln!("[ppdl] arena used {} floats ({:.0} MB) of {:.0} MB",
                used, used as f64 * 4.0 / 1e6, (self.eng.cap - self.arena_base) as f64 * 4.0 / 1e6);
        }
        Ok(())
    }
}


