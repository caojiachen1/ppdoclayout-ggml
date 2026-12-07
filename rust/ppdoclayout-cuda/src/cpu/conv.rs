//! Convolution kernels for the CPU executor.
//!
//! Input and output are NHWC f32; weights are repacked at load time into
//! `[kh*kw][oc_blk][ic][64]` so the inner loop reads 256 contiguous bytes per input
//! channel instead of striding a whole output-channel plane. The hot kernel works on a
//! 4-pixel x 64-channel block: 16 zmm accumulators, 8 loads and 16 FMAs per input
//! channel. That is what reaches ~1.7 TFLOPS on Zen 5; MLAS measures 1.8 on the same
//! layer.
//!
//! `PPDL_CPU_BF16=1` additionally packs the input into (2c, 2c+1) bf16 pairs and runs the
//! 3x3 layers on `vdpbf16ps`, which is 1.55x faster for that shape and 11% end to end.
//! It is off by default because 8 mantissa bits move the encoder's class logits by ~1e-2,
//! which is enough to change which 300 anchors the decoder selects.

use std::arch::x86_64::*;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Act {
    None,
    Silu,
    Relu,
}

pub struct PackedConv {
    pub ic: usize,
    pub oc: usize,
    pub k: usize,
    pub stride: usize,
    pub pad: usize,
    pub dil: usize,
    /// `[k*k][ceil(oc/64)][ic][64]`
    pub w: Vec<f32>,
    /// The same bank as bf16 pairs, `[k*k][ceil(oc/64)][ic/2][64]`, one u32 per lane
    /// holding input channels `(2c, 2c+1)`. Empty unless the bf16 path is on.
    pub w16: Vec<u32>,
    pub bf16: bool,
    pub b: Vec<f32>,
    pub act: Act,
}

/// bf16 accumulation halves the instruction count of the inner loop at 8 mantissa bits.
/// Off unless `PPDL_CPU_BF16` is set, because it moves the output away from the f32
/// reference the CUDA path and MLAS both produce.
fn bf16_enabled() -> bool {
    std::env::var_os("PPDL_CPU_BF16").is_some_and(|v| v != "0")
}

/// f32 -> bf16 with round-to-nearest-even, in the low half of a u32 lane.
#[inline(always)]
fn bf16_bits(x: f32) -> u32 {
    let b = x.to_bits();
    b.wrapping_add(0x7FFF + ((b >> 16) & 1)) >> 16
}

/// `out[i] = bf16(x[2i]) | bf16(x[2i+1]) << 16`.
unsafe fn pack_pairs(input: &[f32], out: &mut [u32]) {
    let n = out.len();
    let mut i = 0usize;
    while i + 16 <= n {
        // Two 16-float sweeps produce 32 adjacent bf16 words; word 2j and 2j+1 already sit
        // in one u32 lane as (low, high), which is exactly the pair layout the kernel wants.
        let a = _mm512_cvtneps_pbh(_mm512_loadu_ps(input.as_ptr().add(i * 2)));
        let b = _mm512_cvtneps_pbh(_mm512_loadu_ps(input.as_ptr().add(i * 2 + 16)));
        let lo = _mm512_castsi256_si512(std::mem::transmute::<_, __m256i>(a));
        let both = _mm512_inserti64x4(lo, std::mem::transmute::<_, __m256i>(b), 1);
        _mm512_storeu_si512(out.as_mut_ptr().add(i).cast(), both);
        i += 16;
    }
    while i < n {
        out[i] = bf16_bits(input[i * 2]) | (bf16_bits(input[i * 2 + 1]) << 16);
        i += 1;
    }
}

impl PackedConv {
    /// `w` is the GGUF layout `[oc][ic][kh][kw]`.
    #[allow(clippy::too_many_arguments)]
    pub fn pack(
        w: &[f32],
        b: &[f32],
        ic: usize,
        oc: usize,
        k: usize,
        stride: usize,
        pad: usize,
        dil: usize,
        act: Act,
    ) -> Self {
        Self::pack_inner(w, b, ic, oc, k, stride, pad, dil, act, None)
    }

    /// Whether a layer is worth running in bf16: only where the input is re-read per tap
    /// and the channel count is large enough to hide the packing pass. A 1x1 or a
    /// 16-channel stem reads its input once and the extra f32->bf16 sweep costs more than
    /// the wider MAC buys.
    fn bf16_fits(ic: usize, oc: usize, k: usize) -> bool {
        ic % 2 == 0 && k >= 3 && ic >= 96 && oc >= 64
    }

    fn pack_inner(
        w: &[f32],
        b: &[f32],
        ic: usize,
        oc: usize,
        k: usize,
        stride: usize,
        pad: usize,
        dil: usize,
        act: Act,
        force_bf16: Option<bool>,
    ) -> Self {
        let ocb = oc.div_ceil(64);
        let mut packed = vec![0f32; k * k * ocb * ic * 64];
        for o in 0..oc {
            for c in 0..ic {
                for ky in 0..k {
                    for kx in 0..k {
                        let src = ((o * ic + c) * k + ky) * k + kx;
                        let dst = (((ky * k + kx) * ocb + o / 64) * ic + c) * 64 + (o % 64);
                        packed[dst] = w[src];
                    }
                }
            }
        }
        let mut bias = b.to_vec();
        bias.resize(ocb * 64, 0.0);
        let bf16 = force_bf16.unwrap_or_else(|| bf16_enabled() && Self::bf16_fits(ic, oc, k));
        let mut w16 = Vec::new();
        if bf16 {
            let half = ic / 2;
            w16 = vec![0u32; k * k * ocb * half * 64];
            for j in 0..k * k {
                for o in 0..ocb * 64 {
                    for c in 0..half {
                        let lo = packed[((j * ocb + o / 64) * ic + 2 * c) * 64 + (o % 64)];
                        let hi = packed[((j * ocb + o / 64) * ic + 2 * c + 1) * 64 + (o % 64)];
                        w16[((j * ocb + o / 64) * half + c) * 64 + (o % 64)] =
                            bf16_bits(lo) | (bf16_bits(hi) << 16);
                    }
                }
            }
        }
        Self { ic, oc, k, stride, pad, dil, w: packed, w16, bf16, b: bias, act }
    }

    pub fn out_hw(&self, ih: usize, iw: usize) -> (usize, usize) {
        let e = (self.k - 1) * self.dil;
        let oh = (ih + 2 * self.pad).saturating_sub(e + 1) / self.stride + 1;
        let ow = (iw + 2 * self.pad).saturating_sub(e + 1) / self.stride + 1;
        (oh, ow)
    }

    /// Row bands that keep `bands * ocb` near the pool's ideal task count.
    ///
    /// Splitting a layer by rows alone leaves a shallow one starved: 25 output rows over 12
    /// workers is two full rounds plus a one-row tail, and 50 rows in two-row bands is the
    /// same 25 tasks. Splitting the channel blocks out as well turns the same layer into
    /// `bands * ocb` tasks, and it also cuts the weight traffic, since a task then streams
    /// one 64-channel block instead of the whole filter bank.
    fn plan(oh: usize, ocb: usize) -> (usize, usize) {
        let bands = (super::pool::ideal_tasks() / ocb.max(1)).max(1).min(oh);
        let grain = oh.div_ceil(bands);
        (grain, oh.div_ceil(grain))
    }

    pub fn forward(&self, input: &[f32], ih: usize, iw: usize, out: &mut [f32], _threads: usize) {
        let (oh, ow) = self.out_hw(ih, iw);
        assert_eq!(out.len(), oh * ow * self.oc, "output buffer size");
        let addr = out.as_mut_ptr() as usize;
        let total = out.len();
        // The flat 1x1 case keeps the f32 row-tiled kernel: it is already the fastest
        // shape in the graph and a pair packing pass would not pay for itself.
        let flat = ow == 1 && self.k == 1 && self.stride == 1 && self.pad == 0;
        let ocb = self.oc.div_ceil(64);
        if flat {
            super::pool::run_chunked(oh, |y0, y1| unsafe {
                let o = std::slice::from_raw_parts_mut(addr as *mut f32, total);
                self.rows_flat(input, ih, iw, ow, o, y0, y1, ocb);
            });
            return;
        }
        if self.bf16 {
            let half = self.ic / 2;
            let mut pairs: Vec<u32> = Vec::with_capacity(ih * iw * half);
            unsafe {
                pairs.set_len(ih * iw * half);
                pack_pairs(input, &mut pairs);
            }
            let src = pairs.as_ptr() as usize;
            let (grain, nbands) = Self::plan(oh, ocb);
            super::pool::run(nbands * ocb, |t| unsafe {
                let o = std::slice::from_raw_parts_mut(addr as *mut f32, total);
                let p = std::slice::from_raw_parts(src as *const u32, ih * iw * half);
                let (b, k) = (t / nbands, t % nbands);
                let (y0, y1) = (k * grain, ((k + 1) * grain).min(oh));
                self.rows_band16(p, ih, iw, ow, o, y0, y1, b);
            });
            return;
        }
        // one contiguous row band per task: the filter block for one group of 64 output
        // channels then stays in L2 for the whole band instead of being re-streamed per row
        let (grain, nbands) = Self::plan(oh, ocb);
        super::pool::run(nbands * ocb, |t| unsafe {
            let o = std::slice::from_raw_parts_mut(addr as *mut f32, total);
            let (b, k) = (t / nbands, t % nbands);
            let (y0, y1) = (k * grain, ((k + 1) * grain).min(oh));
            self.rows_band(input, ih, iw, ow, o, y0, y1, b);
        });
    }

    /// One output-channel block over one row band.
    #[allow(clippy::too_many_arguments)]
    unsafe fn rows_band(
        &self,
        input: &[f32],
        ih: usize,
        iw: usize,
        ow: usize,
        out: &mut [f32],
        y0: usize,
        y1: usize,
        b: usize,
    ) {
        // A block that is not full (48 channels, say) only needs three of the four
        // accumulators, and the padded lanes would otherwise burn a quarter of the FMAs.
        let jn = self.oc.saturating_sub(b * 64).min(64).div_ceil(16);
        match jn {
            0 => {}
            1 => self.rows_block::<1>(input, ih, iw, ow, out, y0, y1, b),
            2 => self.rows_block::<2>(input, ih, iw, ow, out, y0, y1, b),
            3 => self.rows_block::<3>(input, ih, iw, ow, out, y0, y1, b),
            _ => self.rows_block::<4>(input, ih, iw, ow, out, y0, y1, b),
        }
    }

    unsafe fn rows_band16(
        &self,
        input: &[u32],
        ih: usize,
        iw: usize,
        ow: usize,
        out: &mut [f32],
        y0: usize,
        y1: usize,
        b: usize,
    ) {
        let jn = self.oc.saturating_sub(b * 64).min(64).div_ceil(16);
        match jn {
            0 => {}
            1 => self.rows_block16::<1>(input, ih, iw, ow, out, y0, y1, b),
            2 => self.rows_block16::<2>(input, ih, iw, ow, out, y0, y1, b),
            3 => self.rows_block16::<3>(input, ih, iw, ow, out, y0, y1, b),
            _ => self.rows_block16::<4>(input, ih, iw, ow, out, y0, y1, b),
        }
    }

    /// Flat projection: a plain matmul over rows, four rows per pass through the weights.
    #[allow(clippy::too_many_arguments)]
    unsafe fn rows_flat(
        &self,
        input: &[f32],
        ih: usize,
        iw: usize,
        ow: usize,
        out: &mut [f32],
        y0: usize,
        y1: usize,
        ocb: usize,
    ) {
        for b in 0..ocb {
            let mut y = y0;
            while y + 6 <= y1 {
                self.block_rows::<6>(input, out, y, b);
                y += 6;
            }
            while y + 4 <= y1 {
                self.block_rows::<4>(input, out, y, b);
                y += 4;
            }
            while y < y1 {
                self.block_rows::<1>(input, out, y, b);
                y += 1;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn rows_block<const J: usize>(
        &self,
        input: &[f32],
        ih: usize,
        iw: usize,
        ow: usize,
        out: &mut [f32],
        y0: usize,
        y1: usize,
        b: usize,
    ) {
        for y in y0..y1 {
            let mut x = 0usize;
            // Widest tile that still sits strictly inside the padded input, then four, then
            // one. Six pixels per pass is 6J accumulators, so the four weight vectors are
            // amortised over six broadcasts instead of four; x is free to lose that
            // granularity because the row band owns the parallelism, which is what a 6-row
            // y-tile could not do without starving the pool.
            while x < ow {
                if x + 6 <= ow {
                    let left = (x * self.stride) as isize - self.pad as isize;
                    let right = ((x + 5) * self.stride + (self.k - 1) * self.dil) as isize - self.pad as isize;
                    if left >= 0 && right < iw as isize {
                        self.block6::<J>(input, ih, iw, ow, out, y, x, b);
                        x += 6;
                        continue;
                    }
                }
                if x + 4 <= ow {
                    let left = (x * self.stride) as isize - self.pad as isize;
                    let right = ((x + 3) * self.stride + (self.k - 1) * self.dil) as isize - self.pad as isize;
                    if left >= 0 && right < iw as isize {
                        self.block4::<J>(input, ih, iw, ow, out, y, x, b);
                        x += 4;
                        continue;
                    }
                }
                self.block1::<J>(input, ih, iw, ow, out, y, x, b);
                x += 1;
            }
        }
    }

    // ---- bf16 pair kernels -------------------------------------------------------
    //
    // Same tiling as the f32 kernels, one input channel pair at a time:
    // `vdpbf16ps` multiplies the two bf16 halves of each lane and accumulates in f32, so
    // a 64-lane weight load covers 128 multiply-adds instead of 64.

    #[allow(clippy::too_many_arguments)]
    unsafe fn rows_block16<const J: usize>(
        &self,
        input: &[u32],
        ih: usize,
        iw: usize,
        ow: usize,
        out: &mut [f32],
        y0: usize,
        y1: usize,
        b: usize,
    ) {
        for y in y0..y1 {
            let mut x = 0usize;
            while x + 4 <= ow {
                let left = (x * self.stride) as isize - self.pad as isize;
                let right = ((x + 3) * self.stride + (self.k - 1) * self.dil) as isize - self.pad as isize;
                if left >= 0 && right < iw as isize {
                    self.block4_16::<J>(input, ih, iw, ow, out, y, x, b);
                    x += 4;
                } else {
                    self.block1_16::<J>(input, ih, iw, ow, out, y, x, b);
                    x += 1;
                }
            }
            while x < ow {
                self.block1_16::<J>(input, ih, iw, ow, out, y, x, b);
                x += 1;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    unsafe fn block1_16<const J: usize>(
        &self,
        input: &[u32],
        ih: usize,
        iw: usize,
        ow: usize,
        out: &mut [f32],
        y: usize,
        x: usize,
        ob: usize,
    ) {
        let half = self.ic / 2;
        let ocb = self.oc.div_ceil(64);
        let mut acc = [_mm512_setzero_ps(); J];
        for ky in 0..self.k {
            let iy = (y * self.stride) as isize + (ky * self.dil) as isize - self.pad as isize;
            if iy < 0 || iy >= ih as isize {
                continue;
            }
            for kx in 0..self.k {
                let ix = (x * self.stride) as isize + (kx * self.dil) as isize - self.pad as isize;
                if ix < 0 || ix >= iw as isize {
                    continue;
                }
                let src = input.as_ptr().add((iy as usize * iw + ix as usize) * half);
                let wb = self.w16.as_ptr().add(((ky * self.k + kx) * ocb + ob) * half * 64);
                for c in 0..half {
                    let bh = std::mem::transmute::<__m512i, __m512bh>(_mm512_set1_epi32(*src.add(c) as i32));
                    let wp = wb.add(c * 64);
                    for j in 0..J {
                        let a = std::mem::transmute::<__m512i, __m512bh>(_mm512_castps_si512(_mm512_loadu_ps(
                            wp.add(j * 16).cast(),
                        )));
                        acc[j] = _mm512_dpbf16_ps(acc[j], a, bh);
                    }
                }
            }
        }
        let base = (y * ow + x) * self.oc + ob * 64;
        for j in 0..J {
            let bias = _mm512_loadu_ps(self.b.as_ptr().add(ob * 64 + j * 16));
            let a = apply_act(_mm512_add_ps(acc[j], bias), self.act);
            store16(out.as_mut_ptr().add(base + j * 16), a, self.oc.saturating_sub(ob * 64 + j * 16));
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    unsafe fn block4_16<const J: usize>(
        &self,
        input: &[u32],
        ih: usize,
        iw: usize,
        ow: usize,
        out: &mut [f32],
        y: usize,
        x0: usize,
        ob: usize,
    ) {
        let half = self.ic / 2;
        let ocb = self.oc.div_ceil(64);
        let mut acc = [[_mm512_setzero_ps(); J]; 4];
        let ybase = y * self.stride;
        let xbase = x0 * self.stride;
        for ky in 0..self.k {
            let iy = ybase as isize + (ky * self.dil) as isize - self.pad as isize;
            if iy < 0 || iy >= ih as isize {
                continue;
            }
            for kx in 0..self.k {
                let ix = xbase as isize + (kx * self.dil) as isize - self.pad as isize;
                if ix < 0 || ix >= iw as isize {
                    continue;
                }
                let src = input.as_ptr().add((iy as usize * iw + ix as usize) * half);
                let wb = self.w16.as_ptr().add(((ky * self.k + kx) * ocb + ob) * half * 64);
                for c in 0..half {
                    let s = src.add(c);
                    let wp = wb.add(c * 64);
                    let mut a = [_mm512_setzero_ps(); J];
                    for j in 0..J {
                        a[j] = _mm512_loadu_ps(wp.add(j * 16).cast());
                    }
                    for i in 0..4 {
                        let bh = std::mem::transmute::<__m512i, __m512bh>(_mm512_set1_epi32(
                            *s.add(i * self.stride * half) as i32,
                        ));
                        for j in 0..J {
                            let av = std::mem::transmute::<__m512i, __m512bh>(_mm512_castps_si512(a[j]));
                            acc[i][j] = _mm512_dpbf16_ps(acc[i][j], av, bh);
                        }
                    }
                }
            }
        }
        for i in 0..4 {
            for j in 0..J {
                let bias = _mm512_loadu_ps(self.b.as_ptr().add(ob * 64 + j * 16));
                let a = apply_act(_mm512_add_ps(acc[i][j], bias), self.act);
                let off = (y * ow + x0 + i) * self.oc + ob * 64 + j * 16;
                store16(out.as_mut_ptr().add(off), a, self.oc.saturating_sub(ob * 64 + j * 16));
            }
        }
    }

    /// One pixel, J x 16 output channels.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    unsafe fn block1<const J: usize>(
        &self,
        input: &[f32],
        ih: usize,
        iw: usize,
        ow: usize,
        out: &mut [f32],
        y: usize,
        x: usize,
        ob: usize,
    ) {
        let ocb = self.oc.div_ceil(64);
        let mut acc = [_mm512_setzero_ps(); J];
        let ybase = y * self.stride;
        let xbase = x * self.stride;
        for ky in 0..self.k {
            let iy = ybase as isize + (ky * self.dil) as isize - self.pad as isize;
            if iy < 0 || iy >= ih as isize {
                continue;
            }
            for kx in 0..self.k {
                let ix = xbase as isize + (kx * self.dil) as isize - self.pad as isize;
                if ix < 0 || ix >= iw as isize {
                    continue;
                }
                let src = input.as_ptr().add((iy as usize * iw + ix as usize) * self.ic);
                let wb = self.w.as_ptr().add(((ky * self.k + kx) * ocb + ob) * self.ic * 64);
                for c in 0..self.ic {
                    let xv = _mm512_set1_ps(*src.add(c));
                    let wp = wb.add(c * 64);
                    for j in 0..J {
                        acc[j] = _mm512_fmadd_ps(xv, _mm512_loadu_ps(wp.add(j * 16)), acc[j]);
                    }
                }
            }
        }
        let base = (y * ow + x) * self.oc + ob * 64;
        for j in 0..J {
            let bias = _mm512_loadu_ps(self.b.as_ptr().add(ob * 64 + j * 16));
            let a = apply_act(_mm512_add_ps(acc[j], bias), self.act);
            let rem = self.oc.saturating_sub(ob * 64 + j * 16);
            if rem > 0 {
                store16(out.as_mut_ptr().add(base + j * 16), a, rem);
            }
        }
    }

    /// `R` consecutive rows of a flat projection (`k == 1`, `iw == 1`), 64 output channels.
    /// The row takes the place the four pixels take in `block4`, so the tile has the same
    /// 4R accumulators; six rows is the deepest block that still leaves the four weight
    /// vectors room in the 32 zmm registers.
    #[inline(always)]
    unsafe fn block_rows<const R: usize>(&self, input: &[f32], out: &mut [f32], y: usize, ob: usize) {
        let mut acc = [[_mm512_setzero_ps(); 4]; R];
        let src = input.as_ptr().add(y * self.ic);
        let wb = self.w.as_ptr().add(ob * self.ic * 64);
        for c in 0..self.ic {
            let wp = wb.add(c * 64);
            let w0 = _mm512_loadu_ps(wp);
            let w1 = _mm512_loadu_ps(wp.add(16));
            let w2 = _mm512_loadu_ps(wp.add(32));
            let w3 = _mm512_loadu_ps(wp.add(48));
            for i in 0..R {
                let xv = _mm512_set1_ps(*src.add(i * self.ic + c));
                acc[i][0] = _mm512_fmadd_ps(xv, w0, acc[i][0]);
                acc[i][1] = _mm512_fmadd_ps(xv, w1, acc[i][1]);
                acc[i][2] = _mm512_fmadd_ps(xv, w2, acc[i][2]);
                acc[i][3] = _mm512_fmadd_ps(xv, w3, acc[i][3]);
            }
        }
        for i in 0..R {
            let base = (y + i) * self.oc + ob * 64;
            for j in 0..4 {
                let bias = _mm512_loadu_ps(self.b.as_ptr().add(ob * 64 + j * 16));
                let a = apply_act(_mm512_add_ps(acc[i][j], bias), self.act);
                let rem = self.oc.saturating_sub(ob * 64 + j * 16);
                if rem > 0 {
                    store16(out.as_mut_ptr().add(base + j * 16), a, rem);
                }
            }
        }
    }

    /// Four adjacent pixels, J x 16 output channels, 4J accumulators.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    unsafe fn block4<const J: usize>(
        &self,
        input: &[f32],
        ih: usize,
        iw: usize,
        ow: usize,
        out: &mut [f32],
        y: usize,
        x0: usize,
        ob: usize,
    ) {
        let ocb = self.oc.div_ceil(64);
        let mut acc = [[_mm512_setzero_ps(); J]; 4];
        let ybase = y * self.stride;
        let xbase = x0 * self.stride;
        for ky in 0..self.k {
            let iy = ybase as isize + (ky * self.dil) as isize - self.pad as isize;
            if iy < 0 || iy >= ih as isize {
                continue;
            }
            for kx in 0..self.k {
                let ix = xbase as isize + (kx * self.dil) as isize - self.pad as isize;
                if ix < 0 || ix >= iw as isize {
                    continue;
                }
                let src = input.as_ptr().add((iy as usize * iw + ix as usize) * self.ic);
                let wb = self.w.as_ptr().add(((ky * self.k + kx) * ocb + ob) * self.ic * 64);
                for c in 0..self.ic {
                    let s = src.add(c);
                    let wp = wb.add(c * 64);
                    let mut wv = [_mm512_setzero_ps(); J];
                    for j in 0..J {
                        wv[j] = _mm512_loadu_ps(wp.add(j * 16));
                    }
                    for i in 0..4 {
                        let xv = _mm512_set1_ps(*s.add(i * self.stride * self.ic));
                        for j in 0..J {
                            acc[i][j] = _mm512_fmadd_ps(xv, wv[j], acc[i][j]);
                        }
                    }
                }
            }
        }
        for i in 0..4 {
            for j in 0..J {
                let bias = _mm512_loadu_ps(self.b.as_ptr().add(ob * 64 + j * 16));
                let a = apply_act(_mm512_add_ps(acc[i][j], bias), self.act);
                let off = (y * ow + x0 + i) * self.oc + ob * 64 + j * 16;
                store16(out.as_mut_ptr().add(off), a, self.oc.saturating_sub(ob * 64 + j * 16));
            }
        }
    }
    /// Six adjacent pixels, J x 16 output channels, 6J accumulators.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    unsafe fn block6<const J: usize>(
        &self,
        input: &[f32],
        ih: usize,
        iw: usize,
        ow: usize,
        out: &mut [f32],
        y: usize,
        x0: usize,
        ob: usize,
    ) {
        let ocb = self.oc.div_ceil(64);
        let mut acc = [[_mm512_setzero_ps(); J]; 6];
        let ybase = y * self.stride;
        let xbase = x0 * self.stride;
        for ky in 0..self.k {
            let iy = ybase as isize + (ky * self.dil) as isize - self.pad as isize;
            if iy < 0 || iy >= ih as isize {
                continue;
            }
            for kx in 0..self.k {
                let ix = xbase as isize + (kx * self.dil) as isize - self.pad as isize;
                if ix < 0 || ix >= iw as isize {
                    continue;
                }
                let src = input.as_ptr().add((iy as usize * iw + ix as usize) * self.ic);
                let wb = self.w.as_ptr().add(((ky * self.k + kx) * ocb + ob) * self.ic * 64);
                for c in 0..self.ic {
                    let s = src.add(c);
                    let wp = wb.add(c * 64);
                    let mut wv = [_mm512_setzero_ps(); J];
                    for j in 0..J {
                        wv[j] = _mm512_loadu_ps(wp.add(j * 16));
                    }
                    for i in 0..6 {
                        let xv = _mm512_set1_ps(*s.add(i * self.stride * self.ic));
                        for j in 0..J {
                            acc[i][j] = _mm512_fmadd_ps(xv, wv[j], acc[i][j]);
                        }
                    }
                }
            }
        }
        for i in 0..6 {
            for j in 0..J {
                let bias = _mm512_loadu_ps(self.b.as_ptr().add(ob * 64 + j * 16));
                let a = apply_act(_mm512_add_ps(acc[i][j], bias), self.act);
                let off = (y * ow + x0 + i) * self.oc + ob * 64 + j * 16;
                store16(out.as_mut_ptr().add(off), a, self.oc.saturating_sub(ob * 64 + j * 16));
            }
        }
    }
    /// A 1x1 convolution whose input is the channel concatenation of `parts`, consumed
    /// without ever being materialised. Every caller that concatenates seven feature maps
    /// only to run one 1x1 over them (`hg_block.agg0`, `csp.c1`/`c2`) pays a write and a
    /// read of the joined tensor for nothing; the kernel just walks the parts in order.
    pub fn forward_parts(&self, parts: &[(&[f32], usize)], ih: usize, iw: usize, out: &mut [f32]) {
        debug_assert_eq!(self.k, 1);
        debug_assert_eq!(self.stride, 1);
        debug_assert_eq!(self.pad, 0);
        let npx = ih * iw;
        let total = out.len();
        let addr = out.as_mut_ptr() as usize;
        let pts: Vec<(usize, usize)> = parts.iter().map(|(d, c)| (d.as_ptr() as usize, *c)).collect();
        let ic: usize = pts.iter().map(|(_, c)| *c).sum();
        assert_eq!(ic, self.ic, "parts describe {ic} channels, weights want {}", self.ic);
        let pts: &[(usize, usize)] = &pts;
        let ocb = self.oc.div_ceil(64);
        let (grain, nbands) = Self::plan(ih, ocb);
        super::pool::run(nbands * ocb, |t| unsafe {
            let o = std::slice::from_raw_parts_mut(addr as *mut f32, total);
            let (b, k) = (t / nbands, t % nbands);
            let (y0, y1) = (k * grain, ((k + 1) * grain).min(ih));
            self.rows_parts(pts, iw, npx, o, y0, y1, b);
        });
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn rows_parts(
        &self,
        parts: &[(usize, usize)],
        iw: usize,
        _npx: usize,
        out: &mut [f32],
        y0: usize,
        y1: usize,
        b: usize,
    ) {
        let wb = self.w.as_ptr().add(b * self.ic * 64);
        for y in y0..y1 {
            let mut x = 0usize;
            while x < iw {
                if x + 6 <= iw {
                    self.parts_tile::<6>(parts, wb, iw, y, x, b, out);
                    x += 6;
                    continue;
                }
                if x + 4 <= iw {
                    self.parts_tile::<4>(parts, wb, iw, y, x, b, out);
                    x += 4;
                    continue;
                }
                self.parts_tile::<1>(parts, wb, iw, y, x, b, out);
                x += 1;
            }
        }
    }

    /// `R` adjacent pixels of a concatenated-channel 1x1, 4R accumulators.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    unsafe fn parts_tile<const R: usize>(
        &self,
        parts: &[(usize, usize)],
        wb: *const f32,
        iw: usize,
        y: usize,
        x: usize,
        b: usize,
        out: &mut [f32],
    ) {
        let mut acc = [[_mm512_setzero_ps(); 4]; R];
        let mut icb = 0usize;
        for &(pp, pc) in parts {
            let src = pp as *const f32;
            for c in 0..pc {
                let s = src.add((y * iw + x) * pc + c);
                let wp = wb.add((icb + c) * 64);
                let w0 = _mm512_loadu_ps(wp);
                let w1 = _mm512_loadu_ps(wp.add(16));
                let w2 = _mm512_loadu_ps(wp.add(32));
                let w3 = _mm512_loadu_ps(wp.add(48));
                for i in 0..R {
                    let xv = _mm512_set1_ps(*s.add(i * pc));
                    acc[i][0] = _mm512_fmadd_ps(xv, w0, acc[i][0]);
                    acc[i][1] = _mm512_fmadd_ps(xv, w1, acc[i][1]);
                    acc[i][2] = _mm512_fmadd_ps(xv, w2, acc[i][2]);
                    acc[i][3] = _mm512_fmadd_ps(xv, w3, acc[i][3]);
                }
            }
            icb += pc;
        }
        for i in 0..R {
            for j in 0..4 {
                let bias = _mm512_loadu_ps(self.b.as_ptr().add(b * 64 + j * 16));
                let a = apply_act(_mm512_add_ps(acc[i][j], bias), self.act);
                let off = (y * iw + x + i) * self.oc + b * 64 + j * 16;
                store16(out.as_mut_ptr().add(off), a, self.oc.saturating_sub(b * 64 + j * 16));
            }
        }
    }

    /// Shift-GEMM: every tap is a GEMM over a row-contiguous slice of the NHWC input.
    #[allow(dead_code)]
    fn gemm_forward(&self, input: &[f32], ih: usize, iw: usize, out: &mut [f32], threads: usize) {
        let (oh, ow) = self.out_hw(ih, iw);
        let oc = self.oc;
        let ocb = oc / 64;
        for r in 0..oh * ow {
            out[r * oc..(r + 1) * oc].copy_from_slice(&self.b[..oc]);
        }
        let threads = threads.max(1).min(oh);
        let per = oh.div_ceil(threads);
        let addr = out.as_mut_ptr() as usize;
        let inp = input.as_ptr() as usize;
        let wp = self.w.as_ptr() as usize;
        let (k, dil, pad, ic) = (self.k, self.dil, self.pad, self.ic);
        std::thread::scope(|s| {
            let mut rest = 0usize;
            for _ in 0..threads {
                let n = per.min(oh - rest);
                if n == 0 {
                    break;
                }
                let (y0, y1) = (rest, rest + n);
                rest += n;
                s.spawn(move || unsafe {
                    let o = std::slice::from_raw_parts_mut(addr as *mut f32, oh * ow * oc);
                    for y in y0..y1 {
                        for ky in 0..k {
                            let iy = y as isize + (ky * dil) as isize - pad as isize;
                            if iy < 0 || iy >= ih as isize {
                                continue;
                            }
                            for kx in 0..k {
                                let dx = (kx * dil) as isize - pad as isize;
                                let xs = 0isize.max(-dx) as usize;
                                let xe = (ow as isize).min(iw as isize - dx) as usize;
                                if xs >= xe {
                                    continue;
                                }
                                let a = (inp as *const f32)
                                    .add((iy as usize * iw + (xs as isize + dx) as usize) * ic);
                                let w = (wp as *const f32).add((ky * k + kx) * ocb * ic * 64);
                                gemm_acc(
                                    a,
                                    xe - xs,
                                    ic,
                                    w,
                                    oc,
                                    o.as_mut_ptr().add((y * ow + xs) * oc),
                                    ocb,
                                );
                            }
                        }
                    }
                });
            }
        });
        match self.act {
            Act::None => {}
            Act::Relu => {
                for v in out.iter_mut() {
                    if *v < 0.0 {
                        *v = 0.0;
                    }
                }
            }
            Act::Silu => {
                for v in out.iter_mut() {
                    *v = *v / (1.0 + (-*v).exp());
                }
            }
        }
    }

    /// One pixel, up to 256 output channels, 16 accumulators.
    #[allow(dead_code)]
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    unsafe fn block_oc4(
        &self,
        input: &[f32],
        ih: usize,
        iw: usize,
        ow: usize,
        out: &mut [f32],
        y: usize,
        x: usize,
        ob: usize,
    ) {
        let ocb = self.oc.div_ceil(64);
        let nb = (ocb - ob * 4).min(4);
        let mut acc = [_mm512_setzero_ps(); 16];
        let ybase = y * self.stride;
        let xbase = x * self.stride;
        for ky in 0..self.k {
            let iy = ybase as isize + (ky * self.dil) as isize - self.pad as isize;
            if iy < 0 || iy >= ih as isize {
                continue;
            }
            for kx in 0..self.k {
                let ix = xbase as isize + (kx * self.dil) as isize - self.pad as isize;
                if ix < 0 || ix >= iw as isize {
                    continue;
                }
                let src = input.as_ptr().add((iy as usize * iw + ix as usize) * self.ic);
                let wb = self
                    .w
                    .as_ptr()
                    .add(((ky * self.k + kx) * ocb + ob * 4) * self.ic * 64);
                for c in 0..self.ic {
                    let xv = _mm512_set1_ps(*src.add(c));
                    let wp = wb.add(c * 64);
                    for b in 0..nb {
                        let wq = wp.add(b * self.ic * 64);
                        let a = &mut acc[b * 4..b * 4 + 4];
                        a[0] = _mm512_fmadd_ps(xv, _mm512_loadu_ps(wq), a[0]);
                        a[1] = _mm512_fmadd_ps(xv, _mm512_loadu_ps(wq.add(16)), a[1]);
                        a[2] = _mm512_fmadd_ps(xv, _mm512_loadu_ps(wq.add(32)), a[2]);
                        a[3] = _mm512_fmadd_ps(xv, _mm512_loadu_ps(wq.add(48)), a[3]);
                    }
                }
            }
        }
        for b in 0..nb {
            let base = (ob * 4 + b) * 64;
            for j in 0..4 {
                let o = base + j * 16;
                if o >= self.oc {
                    break;
                }
                let bias = _mm512_loadu_ps(self.b.as_ptr().add(o));
                let a = apply_act(_mm512_add_ps(acc[b * 4 + j], bias), self.act);
                store16(
                    out.as_mut_ptr().add((y * ow + x) * self.oc + o),
                    a,
                    self.oc - o,
                );
            }
        }
    }
}

#[inline(always)]
unsafe fn store16(dst: *mut f32, v: __m512, rem: usize) {
    if rem >= 16 {
        _mm512_storeu_ps(dst, v);
    } else if rem > 0 {
        let mut tmp = [0f32; 16];
        _mm512_storeu_ps(tmp.as_mut_ptr(), v);
        std::ptr::copy_nonoverlapping(tmp.as_ptr(), dst, rem);
    }
}

#[inline(always)]
unsafe fn store64(dst: *mut f32, v: __m512, rem: usize) {
    store16(dst, v, rem);
}

/// `out[0..rows] += a[0..rows] @ w[0..ic]`, `w` blocked as `[ocb][ic][64]`.
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_acc(
    a: *const f32,
    rows: usize,
    ic: usize,
    w: *const f32,
    oc: usize,
    out: *mut f32,
    ocb: usize,
) {
    let mut r = 0usize;
    while r + 4 <= rows {
        for ob in 0..ocb {
            let mut acc = [[_mm512_setzero_ps(); 4]; 4];
            for j in 0..4 {
                for k in 0..4 {
                    acc[j][k] = _mm512_loadu_ps(out.add((r + j) * oc + ob * 64 + k * 16));
                }
            }
            for i in 0..ic {
                let wp = w.add(ob * ic * 64 + i * 64);
                let w0 = _mm512_loadu_ps(wp);
                let w1 = _mm512_loadu_ps(wp.add(16));
                let w2 = _mm512_loadu_ps(wp.add(32));
                let w3 = _mm512_loadu_ps(wp.add(48));
                for j in 0..4 {
                    let xv = _mm512_set1_ps(*a.add((r + j) * ic + i));
                    acc[j][0] = _mm512_fmadd_ps(xv, w0, acc[j][0]);
                    acc[j][1] = _mm512_fmadd_ps(xv, w1, acc[j][1]);
                    acc[j][2] = _mm512_fmadd_ps(xv, w2, acc[j][2]);
                    acc[j][3] = _mm512_fmadd_ps(xv, w3, acc[j][3]);
                }
            }
            for j in 0..4 {
                for k in 0..4 {
                    _mm512_storeu_ps(out.add((r + j) * oc + ob * 64 + k * 16), acc[j][k]);
                }
            }
        }
        r += 4;
    }
    while r < rows {
        for ob in 0..ocb {
            let mut acc = [_mm512_setzero_ps(); 4];
            for k in 0..4 {
                acc[k] = _mm512_loadu_ps(out.add(r * oc + ob * 64 + k * 16));
            }
            for i in 0..ic {
                let xv = _mm512_set1_ps(*a.add(r * ic + i));
                let wp = w.add(ob * ic * 64 + i * 64);
                acc[0] = _mm512_fmadd_ps(xv, _mm512_loadu_ps(wp), acc[0]);
                acc[1] = _mm512_fmadd_ps(xv, _mm512_loadu_ps(wp.add(16)), acc[1]);
                acc[2] = _mm512_fmadd_ps(xv, _mm512_loadu_ps(wp.add(32)), acc[2]);
                acc[3] = _mm512_fmadd_ps(xv, _mm512_loadu_ps(wp.add(48)), acc[3]);
            }
            for k in 0..4 {
                _mm512_storeu_ps(out.add(r * oc + ob * 64 + k * 16), acc[k]);
            }
        }
        r += 1;
    }
}

#[inline(always)]
unsafe fn apply_act(v: __m512, a: Act) -> __m512 {
    match a {
        Act::None => v,
        Act::Relu => _mm512_max_ps(v, _mm512_setzero_ps()),
        Act::Silu => _mm512_mul_ps(v, sigmoid512(v)),
    }
}

#[inline(always)]
unsafe fn sigmoid512(x: __m512) -> __m512 {
    _mm512_div_ps(
        _mm512_set1_ps(1.0),
        _mm512_add_ps(_mm512_set1_ps(1.0), exp512(_mm512_sub_ps(_mm512_setzero_ps(), x))),
    )
}

/// exp(x) as 2^(x*log2e); polynomial on the fractional part, ~1e-7 relative error.
#[inline(always)]
unsafe fn exp512(x: __m512) -> __m512 {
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

#[cfg(test)]
mod tests {
    use super::*;

    fn naive(w: &[f32], b: &[f32], ic: usize, oc: usize, k: usize, s: usize, p: usize, act: Act, input: &[f32], ih: usize, iw: usize) -> (Vec<f32>, usize, usize) {
        let oh = (ih + 2 * p).saturating_sub(k) / s + 1;
        let ow = (iw + 2 * p).saturating_sub(k) / s + 1;
        let mut out = vec![0f32; oh * ow * oc];
        for y in 0..oh {
            for x in 0..ow {
                for o in 0..oc {
                    let mut acc = b[o];
                    for ky in 0..k {
                        for kx in 0..k {
                            let iy = (y * s + ky) as isize - p as isize;
                            let ix = (x * s + kx) as isize - p as isize;
                            if iy < 0 || iy >= ih as isize || ix < 0 || ix >= iw as isize {
                                continue;
                            }
                            for c in 0..ic {
                                let wv = w[((o * ic + c) * k + ky) * k + kx];
                                acc += wv * input[(iy as usize * iw + ix as usize) * ic + c];
                            }
                        }
                    }
                    out[(y * ow + x) * oc + o] = match act {
                        Act::None => acc,
                        Act::Relu => acc.max(0.0),
                        Act::Silu => acc / (1.0 + (-acc).exp()),
                    };
                }
            }
        }
        (out, oh, ow)
    }

    #[test]
    fn tiny_uniform() {
        let (ih, iw, ic, oc) = (5, 8, 1, 64);
        let w = vec![1f32; 9 * ic * oc];
        let b = vec![0f32; oc];
        let input = vec![1f32; ih * iw * ic];
        let pc = PackedConv::pack(&w, &b, ic, oc, 3, 1, 1, 1, Act::None);
        let (oh, ow) = pc.out_hw(ih, iw);
        let mut got = vec![0f32; oh * ow * oc];
        pc.forward(&input, ih, iw, &mut got, 1);
        let mut rows = Vec::new();
        for y in 0..oh {
            let mut r = Vec::new();
            for x in 0..ow {
                r.push(format!("{:5.1}", got[(y * ow + x) * oc]));
            }
            rows.push(r.join(" "));
        }
        println!("{}", rows.join("\n"));
        // interior pixel must sum all nine taps
        assert!((got[(2 * ow + 4) * oc] - 9.0).abs() < 1e-4);
    }

    #[test]
    #[ignore = "timing assertion; run with --ignored on an idle machine"]
    fn bench_layer() {
        let (ih, iw, ic, oc) = (100, 100, 256, 256);
        let mut w = vec![0f32; 9 * ic * oc];
        for (i, v) in w.iter_mut().enumerate() {
            *v = ((i * 37) % 101) as f32 * 0.001 - 0.05;
        }
        let b = vec![0f32; oc];
        let input: Vec<f32> = (0..ih * iw * ic).map(|i| ((i * 13) % 89) as f32 * 0.01).collect();
        let pc = PackedConv::pack(&w, &b, ic, oc, 3, 1, 1, 1, Act::Silu);
        let (oh, ow) = pc.out_hw(ih, iw);
        let mut out = vec![0f32; oh * ow * oc];
        for _ in 0..2 {
            pc.forward(&input, ih, iw, &mut out, 16);
        }
        let mut best = f64::MAX;
        for _ in 0..5 {
            let t = std::time::Instant::now();
            pc.forward(&input, ih, iw, &mut out, 16);
            best = best.min(t.elapsed().as_secs_f64() * 1e3);
        }
        let fl = 2.0 * (oh * ow) as f64 * (oc as f64) * (ic as f64) * 9.0;
        println!("layer {ih}x{iw} {ic}->{oc} 3x3 silu: {best:.2} ms  {:.0} GFLOPS", fl / best / 1e6);
        assert!(best < 50.0);
    }

    /// Times every distinct layer shape of the real model with the gate deciding whether
    /// that layer may run in bf16, versus the same layer forced to f32.
    #[test]
    fn bench_gated_layers() {
        // (ih, iw, ic, oc, k, s, p, act)
        let shapes = [
            (100, 100, 256, 256, 3, 1, 1, true),  // fpn1.bn*.c1
            (50, 50, 256, 256, 3, 1, 1, true),    // fpn0/pan0.bn*.c1
            (100, 100, 96, 96, 3, 1, 1, true),    // st1.b0.l*
            (50, 50, 512, 512, 3, 1, 1, true),    // st2.b*.l*
            (25, 25, 1024, 1024, 3, 1, 1, true),  // st3.b0.l*
            (200, 200, 48, 48, 3, 1, 1, true),    // st0.b0.l*
            (400, 400, 64, 32, 3, 2, 1, true),    // stem3
            (401, 401, 32, 16, 2, 2, 0, true),    // stem2a
            (100, 100, 512, 256, 1, 1, 0, true),  // fpn1.c1
            (13125, 1, 256, 256, 1, 1, 0, false), // dec*.ca.vp
        ];
        let mut tot = [0f64; 2];
        for (ih, iw, ic, oc, k, s, p, act) in shapes {
            let act = if act { Act::Silu } else { Act::None };
            let mut w = vec![0f32; k * k * ic * oc];
            for (i, v) in w.iter_mut().enumerate() {
                *v = ((i * 37) % 101) as f32 * 0.001 - 0.05;
            }
            let b = vec![0f32; oc];
            let input: Vec<f32> =
                (0..ih * iw * ic).map(|i| ((i * 13) % 89) as f32 * 0.01).collect();
            let mut pc16 =
                PackedConv::pack_inner(&w, &b, ic, oc, k, s, p, 1, act, Some(true));
            let gated = PackedConv::bf16_fits(ic, oc, k);
            let pc32 = PackedConv::pack_inner(&w, &b, ic, oc, k, s, p, 1, act, Some(false));
            let (oh, ow) = pc16.out_hw(ih, iw);
            let mut out = vec![0f32; oh * ow * oc];
            let mut best = [f64::MAX; 2];
            for r in 0..2 {
                let pc = if r == 0 { &pc16 } else { &pc32 };
                for _ in 0..2 {
                    pc.forward(&input, ih, iw, &mut out, 16);
                }
                for _ in 0..5 {
                    let t = std::time::Instant::now();
                    pc.forward(&input, ih, iw, &mut out, 16);
                    best[r] = best[r].min(t.elapsed().as_secs_f64() * 1e3);
                }
            }
            tot[0] += best[0];
            tot[1] += best[1];
            println!(
                "{ih}x{iw} {ic}->{oc} k{k}s{s} gate={} bf16 {:.2} f32 {:.2} x{:.2}",
                gated as u8,
                best[0],
                best[1],
                best[1] / best[0]
            );
        }
        println!("sum bf16 {:.2} f32 {:.2} x{:.2}", tot[0], tot[1], tot[1] / tot[0]);
    }

    #[test]
    fn matches_naive_reference() {
        let (ih, iw, ic, oc) = (13, 11, 8, 72);
        let mut w = vec![0f32; 9 * ic * oc];
        for (i, v) in w.iter_mut().enumerate() {
            *v = ((i * 37) % 101) as f32 * 0.01 - 0.5;
        }
        let b: Vec<f32> = (0..oc).map(|i| (i % 7) as f32 * 0.1 - 0.3).collect();
        let input: Vec<f32> = (0..ih * iw * ic).map(|i| ((i * 13) % 89) as f32 * 0.01).collect();

        for act in [Act::None, Act::Silu] {
            let pc = PackedConv::pack(&w, &b, ic, oc, 3, 1, 1, 1, act);
            let (oh, ow) = pc.out_hw(ih, iw);
            let mut got = vec![0f32; oh * ow * oc];
            pc.forward(&input, ih, iw, &mut got, 1);
            let (want, _, _) = naive(&w, &b, ic, oc, 3, 1, 1, act, &input, ih, iw);
            let mut worst = 0f32;
            let mut at = (0usize, 0usize, 0usize);
            for y in 0..oh {
                for x in 0..ow {
                    for o in 0..oc {
                        let i = (y * ow + x) * oc + o;
                        let d = (got[i] - want[i]).abs();
                        if d > worst {
                            worst = d;
                            at = (y, x, o);
                        }
                    }
                }
            }
            println!("act={act:?} worst {worst} at {at:?} got={} want={}", got[(at.0 * ow + at.1) * oc + at.2], want[(at.0 * ow + at.1) * oc + at.2]);
            assert!(worst < 1e-3, "act={act:?} max diff {worst} at {at:?}");
        }
    }

    /// Output-channel blocks that are not full drop the padded lanes instead of computing
    /// them: 48 channels need three accumulators, 20 need two.
    #[test]
    fn matches_naive_partial_oc() {
        let (ih, iw, ic) = (9, 11, 6);
        for oc in [48usize, 20, 17, 8] {
            let mut w = vec![0f32; 9 * ic * oc];
            for (i, v) in w.iter_mut().enumerate() {
                *v = ((i * 41) % 89) as f32 * 0.01 - 0.4;
            }
            let b: Vec<f32> = (0..oc).map(|i| (i % 3) as f32 * 0.1 - 0.2).collect();
            let input: Vec<f32> = (0..ih * iw * ic).map(|i| ((i * 11) % 79) as f32 * 0.01).collect();
            let pc = PackedConv::pack(&w, &b, ic, oc, 3, 1, 1, 1, Act::None);
            let (oh, ow) = pc.out_hw(ih, iw);
            let mut got = vec![0f32; oh * ow * oc];
            pc.forward(&input, ih, iw, &mut got, 1);
            let (want, _, _) = naive(&w, &b, ic, oc, 3, 1, 1, Act::None, &input, ih, iw);
            let worst = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            println!("oc={oc} worst {worst}");
            assert!(worst < 1e-3, "oc={oc} max diff {worst}");
        }
    }

    /// The bf16 path only has to stay inside the tolerance the f32 kernel already
    /// carries against CUDA; it is opt-in for exactly that reason.
    #[test]
    fn bf16_tracks_f32() {
        let (ih, iw, ic, oc) = (19usize, 15, 64, 72);
        let mut w = vec![0f32; 9 * ic * oc];
        for (i, v) in w.iter_mut().enumerate() {
            *v = (((i * 37) % 101) as f32 * 0.01 - 0.5) * 0.3;
        }
        let b: Vec<f32> = (0..oc).map(|i| (i % 7) as f32 * 0.05 - 0.15).collect();
        let input: Vec<f32> = (0..ih * iw * ic).map(|i| ((i * 13) % 97) as f32 * 0.01 - 0.48).collect();
        let done = |pc: &PackedConv| {
            let (oh, ow) = pc.out_hw(ih, iw);
            let mut y = vec![0f32; oh * ow * oc];
            pc.forward(&input, ih, iw, &mut y, 1);
            y
        };
        std::env::remove_var("PPDL_CPU_BF16");
        let f32y = done(&PackedConv::pack(&w, &b, ic, oc, 3, 1, 1, 1, Act::Silu));
        std::env::set_var("PPDL_CPU_BF16", "1");
        let pc = PackedConv::pack_inner(&w, &b, ic, oc, 3, 1, 1, 1, Act::Silu, Some(true));
        let bf16y = done(&pc);
        std::env::remove_var("PPDL_CPU_BF16");
        assert!(pc.bf16, "bf16 path not engaged");
        let scale = f32y.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
        let worst = f32y.iter().zip(&bf16y).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        println!("bf16 vs f32 worst {:.3e} (scale {:.3e}, rel {:.2e})", worst, scale, worst / scale);
        assert!(worst / scale < 2e-2, "bf16 drift {:.2e}", worst / scale);
    }

    /// A projection onto a single-column tensor takes the row-tiled kernel, including its
    /// tail when the row count is not a multiple of four.
    #[test]
    fn matches_naive_flat() {
        let (ih, iw, ic, oc) = (37, 1, 40, 72);
        let mut w = vec![0f32; ic * oc];
        for (i, v) in w.iter_mut().enumerate() {
            *v = ((i * 29) % 97) as f32 * 0.01 - 0.5;
        }
        let b: Vec<f32> = (0..oc).map(|i| (i % 5) as f32 * 0.1 - 0.2).collect();
        let input: Vec<f32> = (0..ih * ic).map(|i| ((i * 17) % 83) as f32 * 0.01).collect();
        for act in [Act::None, Act::Silu] {
            let pc = PackedConv::pack(&w, &b, ic, oc, 1, 1, 0, 1, act);
            let (oh, ow) = pc.out_hw(ih, iw);
            assert_eq!((oh, ow), (37, 1));
            let mut got = vec![0f32; oh * oc];
            pc.forward(&input, ih, iw, &mut got, 1);
            let (want, _, _) = naive(&w, &b, ic, oc, 1, 1, 0, act, &input, ih, iw);
            let worst = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            println!("flat act={act:?} worst {worst}");
            assert!(worst < 1e-3, "act={act:?} max diff {worst}");
        }
    }
}
