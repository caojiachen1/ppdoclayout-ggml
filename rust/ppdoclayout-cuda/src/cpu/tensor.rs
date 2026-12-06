//! Dense NHWC tensor ops for the CPU executor.
//!
//! Everything is f32 and channel-last so conv kernels, concat and the residual adds
//! all stream over `data` linearly. Scalar for now; the conv layer is the only place
//! where a hand-written SIMD kernel pays off at these sizes, and it already has one.

#[derive(Clone, Debug)]
pub struct Tensor {
    pub h: usize,
    pub w: usize,
    pub c: usize,
    pub data: Vec<f32>,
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
        assert_eq!(self.data.len(), other.data.len());
        let n = self.data.len();
        let a = self.data.as_mut_ptr();
        let b = other.data.as_ptr();
        unsafe {
            use std::arch::x86_64::*;
            let mut i = 0usize;
            while i + 16 <= n {
                let x = _mm512_add_ps(_mm512_loadu_ps(a.add(i)), _mm512_loadu_ps(b.add(i)));
                _mm512_storeu_ps(a.add(i), x);
                i += 16;
            }
            while i < n {
                *a.add(i) += *b.add(i);
                i += 1;
            }
        }
    }

    /// `out = a + b`, `a` and `b` sharing shape.
    pub fn add(a: &Tensor, b: &Tensor) -> Tensor {
        let mut out = a.clone();
        out.add_inplace(b);
        out
    }

    pub fn scale_inplace(&mut self, s: f32) {
        for v in &mut self.data {
            *v *= s;
        }
    }

    pub fn silu_inplace(&mut self) {
        let n = self.data.len();
        let p = self.data.as_mut_ptr() as usize;
        let threads = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(8);
        let chunk = n.div_ceil(threads).max(4096);
        std::thread::scope(|s| {
            let mut o = 0usize;
            while o < n {
                let e = (o + chunk).min(n);
                s.spawn(move || unsafe { silu_block((p as *mut f32).add(o), e - o) });
                o = e;
            }
        });
    }

    pub fn relu_inplace(&mut self) {
        let n = self.data.len();
        let p = self.data.as_mut_ptr();
        unsafe {
            use std::arch::x86_64::*;
            let zero = _mm512_setzero_ps();
            let mut i = 0usize;
            while i + 16 <= n {
                _mm512_storeu_ps(p.add(i), _mm512_max_ps(_mm512_loadu_ps(p.add(i)), zero));
                i += 16;
            }
            while i < n {
                if *p.add(i) < 0.0 {
                    *p.add(i) = 0.0;
                }
                i += 1;
            }
        }
    }

    /// Exact (erf) GELU, matching Paddle's `nn.GELU` default.
    pub fn gelu_inplace(&mut self) {
        for v in &mut self.data {
            let x = *v;
            *v = 0.5 * x * (1.0 + erf(x * std::f32::consts::FRAC_1_SQRT_2));
        }
    }

    pub fn sigmoid_inplace(&mut self) {
        for v in &mut self.data {
            *v = 1.0 / (1.0 + (-*v).exp());
        }
    }

    /// Channel-wise concat of tensors that share h and w.
    pub fn concat(parts: &[&Tensor]) -> Tensor {
        let h = parts[0].h;
        let w = parts[0].w;
        let rows = h * w;
        let total: usize = parts.iter().map(|p| p.c).sum();
        let mut data = vec![0f32; rows * total];
        let mut desc: Vec<(usize, usize, usize)> = Vec::with_capacity(parts.len());
        let mut base = 0usize;
        for p in parts {
            desc.push((p.data.as_ptr() as usize, p.c, base));
            base += p.c;
        }
        let addr = data.as_mut_ptr() as usize;
        let threads = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(8).min(rows);
        let per = rows.div_ceil(threads).max(1);
        std::thread::scope(|s| {
            let mut r0 = 0usize;
            while r0 < rows {
                let r1 = (r0 + per).min(rows);
                let d = &desc;
                s.spawn(move || unsafe {
                    let o = std::slice::from_raw_parts_mut(addr as *mut f32, rows * total);
                    for r in r0..r1 {
                        for &(p, c, b) in d {
                            let src = std::slice::from_raw_parts((p as *const f32).add(r * c), c);
                            o[r * total + b..r * total + b + c].copy_from_slice(src);
                        }
                    }
                });
                r0 = r1;
            }
        });
        Tensor { h, w, c: total, data }
    }

    /// Nearest-neighbour 2x upsample.
    pub fn upsample2(&self) -> Tensor {
        let (h2, w2) = (self.h * 2, self.w * 2);
        let mut out = vec![0f32; h2 * w2 * self.c];
        for y in 0..h2 {
            let sy = y / 2;
            for x in 0..w2 {
                let sx = x / 2;
                let s = (sy * self.w + sx) * self.c;
                let d = (y * w2 + x) * self.c;
                out[d..d + self.c].copy_from_slice(&self.data[s..s + self.c]);
            }
        }
        Tensor { h: h2, w: w2, c: self.c, data: out }
    }

    /// 22 max pool with stride 2, padding the bottom/right when odd.
    pub fn maxpool2(&self) -> Tensor {
        let h2 = self.h.div_ceil(2);
        let w2 = self.w.div_ceil(2);
        let mut out = vec![f32::NEG_INFINITY; h2 * w2 * self.c];
        for y in 0..self.h {
            for x in 0..self.w {
                let dy = y / 2;
                let dx = x / 2;
                let s = (y * self.w + x) * self.c;
                let d = (dy * w2 + dx) * self.c;
                for c in 0..self.c {
                    let v = self.data[s + c];
                    if v > out[d + c] {
                        out[d + c] = v;
                    }
                }
            }
        }
        Tensor { h: h2, w: w2, c: self.c, data: out }
    }

    /// Layer norm over the channel axis, per row.
    pub fn layer_norm_inplace(&mut self, gamma: &[f32], beta: &[f32], eps: f32) {
        let c = self.c;
        for r in self.data.chunks_mut(c) {
            let mean = r.iter().sum::<f32>() / c as f32;
            let var = r.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / c as f32;
            let inv = 1.0 / (var + eps).sqrt();
            for i in 0..c {
                r[i] = (r[i] - mean) * inv * gamma[i] + beta[i];
            }
        }
    }

    /// Softmax over the channel axis, per row.
    pub fn softmax_inplace(&mut self) {
        let c = self.c;
        for r in self.data.chunks_mut(c) {
            let mut m = f32::NEG_INFINITY;
            for v in r.iter() {
                if *v > m {
                    m = *v;
                }
            }
            let mut sum = 0f32;
            for v in r.iter_mut() {
                *v = (*v - m).exp();
                sum += *v;
            }
            let inv = 1.0 / sum;
            for v in r.iter_mut() {
                *v *= inv;
            }
        }
    }

    /// `out = x @ w + b` with `w` laid out `[ic][oc]`.
    ///
    /// 4 rows x 64 columns per register block: 16 accumulators, 4 broadcasts and 4 weight
    /// loads per input channel, the same shape as the conv hot loop.
    pub fn linear(&self, w: &[f32], b: &[f32], oc: usize) -> Tensor {
        let rows = self.rows();
        let ic = self.c;
        assert_eq!(w.len(), ic * oc.div_ceil(64) * 64, "w must be padded to 64-wide rows");
        assert!(b.len() >= oc.div_ceil(64) * 64, "b must be padded to 64-wide rows");
        let mut out = vec![0f32; rows * oc];
        let threads = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(8);
        let per = rows.div_ceil(threads).max(4);
        let dst = out.as_mut_ptr() as usize;
        let (xp, wp, bp) = (
            self.data.as_ptr() as usize,
            w.as_ptr() as usize,
            b.as_ptr() as usize,
        );
        std::thread::scope(|s| {
            let mut r0 = 0usize;
            while r0 < rows {
                let r1 = (r0 + per).min(rows);
                s.spawn(move || unsafe {
                    let o = std::slice::from_raw_parts_mut(dst as *mut f32, rows * oc);
                    gemm_rows(xp as *const f32, wp as *const f32, bp as *const f32, ic, oc, o, r0, r1);
                });
                r0 = r1;
            }
        });
        Tensor { h: self.h, w: self.w, c: oc, data: out }
    }

    /// NCHW -> NHWC, as the network's input conversion.
    pub fn from_chw(chw: &[f32], h: usize, w: usize, c: usize) -> Tensor {
        let mut out = vec![0f32; h * w * c];
        for ch in 0..c {
            for y in 0..h {
                for x in 0..w {
                    out[(y * w + x) * c + ch] = chw[(ch * h + y) * w + x];
                }
            }
        }
        Tensor { h, w, c, data: out }
    }

    /// Cuts a channel range out of a tensor (used by the SPP-like split).
    pub fn slice_channels(&self, start: usize, len: usize) -> Tensor {
        let rows = self.rows();
        let mut out = vec![0f32; rows * len];
        for r in 0..rows {
            let s = r * self.c + start;
            out[r * len..(r + 1) * len].copy_from_slice(&self.data[s..s + len]);
        }
        Tensor { h: self.h, w: self.w, c: len, data: out }
    }
}

/// `out[r0..r1] = x @ w + b`, 4 rows x 64 output columns per register block.
/// `w` must be padded to `[ic][ceil(oc/64)*64]` and `b` likewise so the 512-bit loads
/// never run past the end of a row.
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_rows(
    x: *const f32,
    w: *const f32,
    b: *const f32,
    ic: usize,
    oc: usize,
    out: &mut [f32],
    r0: usize,
    r1: usize,
) {
    use std::arch::x86_64::*;
    let ocb = oc.div_ceil(64);
    let ws = ocb * 64;
    let mut r = r0;
    while r + 4 <= r1 {
        for ob in 0..ocb {
            let mut a = [[_mm512_setzero_ps(); 4]; 4];
            for i in 0..ic {
                let wp = w.add(i * ws + ob * 64);
                let w0 = _mm512_loadu_ps(wp);
                let w1 = _mm512_loadu_ps(wp.add(16));
                let w2 = _mm512_loadu_ps(wp.add(32));
                let w3 = _mm512_loadu_ps(wp.add(48));
                for j in 0..4 {
                    let xv = _mm512_set1_ps(*x.add((r + j) * ic + i));
                    a[j][0] = _mm512_fmadd_ps(xv, w0, a[j][0]);
                    a[j][1] = _mm512_fmadd_ps(xv, w1, a[j][1]);
                    a[j][2] = _mm512_fmadd_ps(xv, w2, a[j][2]);
                    a[j][3] = _mm512_fmadd_ps(xv, w3, a[j][3]);
                }
            }
            for j in 0..4 {
                for k in 0..4 {
                    let base = ob * 64 + k * 16;
                    if base >= oc {
                        continue;
                    }
                    let v = _mm512_add_ps(a[j][k], _mm512_loadu_ps(b.add(base)));
                    let dst = out.as_mut_ptr().add((r + j) * oc + base);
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
        r += 4;
    }
    while r < r1 {
        for ob in 0..ocb {
            let mut a = [_mm512_setzero_ps(); 4];
            for i in 0..ic {
                let xv = _mm512_set1_ps(*x.add(r * ic + i));
                let wp = w.add(i * ws + ob * 64);
                a[0] = _mm512_fmadd_ps(xv, _mm512_loadu_ps(wp), a[0]);
                a[1] = _mm512_fmadd_ps(xv, _mm512_loadu_ps(wp.add(16)), a[1]);
                a[2] = _mm512_fmadd_ps(xv, _mm512_loadu_ps(wp.add(32)), a[2]);
                a[3] = _mm512_fmadd_ps(xv, _mm512_loadu_ps(wp.add(48)), a[3]);
            }
            for (k, ak) in a.iter().enumerate() {
                let base = ob * 64 + k * 16;
                if base >= oc {
                    continue;
                }
                let v = _mm512_add_ps(*ak, _mm512_loadu_ps(b.add(base)));
                let dst = out.as_mut_ptr().add(r * oc + base);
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
        r += 1;
    }
}

/// `x * sigmoid(x)` over a block, exp evaluated as 2^(x*log2e).
unsafe fn silu_block(p: *mut f32, n: usize) {
    use std::arch::x86_64::*;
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
unsafe fn exp512(x: std::arch::x86_64::__m512) -> std::arch::x86_64::__m512 {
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
