//! Depthwise convolution (one filter per channel), the `*.ds` downsamplers.

use std::arch::x86_64::*;

use super::conv::Act;

pub struct PackedDw {
    pub c: usize,
    pub k: usize,
    pub stride: usize,
    pub pad: usize,
    /// `[k*k][c]`
    pub w: Vec<f32>,
    pub b: Vec<f32>,
    pub act: Act,
}

impl PackedDw {
    /// `w` is the GGUF layout `[c][1][kh][kw]`.
    #[allow(clippy::too_many_arguments)]
    pub fn pack(w: &[f32], b: &[f32], c: usize, k: usize, stride: usize, pad: usize, act: Act) -> Self {
        let mut packed = vec![0f32; k * k * c];
        for ch in 0..c {
            for t in 0..k * k {
                packed[t * c + ch] = w[ch * k * k + t];
            }
        }
        Self { c, k, stride, pad, w: packed, b: b.to_vec(), act }
    }

    pub fn out_hw(&self, ih: usize, iw: usize) -> (usize, usize) {
        let oh = (ih + 2 * self.pad).saturating_sub(self.k) / self.stride + 1;
        let ow = (iw + 2 * self.pad).saturating_sub(self.k) / self.stride + 1;
        (oh, ow)
    }

    pub fn forward(&self, input: &[f32], ih: usize, iw: usize, out: &mut [f32], threads: usize) {
        let (oh, ow) = self.out_hw(ih, iw);
        assert_eq!(out.len(), oh * ow * self.c);
        let threads = threads.max(1).min(oh.max(1));
        let per = oh.div_ceil(threads);
        let addr = out.as_mut_ptr() as usize;
        let total = out.len();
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
                    let o = std::slice::from_raw_parts_mut(addr as *mut f32, total);
                    self.rows(input, ih, iw, ow, o, y0, y1);
                });
            }
        });
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn rows(&self, input: &[f32], ih: usize, iw: usize, ow: usize, out: &mut [f32], y0: usize, y1: usize) {
        let c = self.c;
        let vec = c / 16 * 16;
        for y in y0..y1 {
            let ybase = y * self.stride;
            for x in 0..ow {
                let xbase = x * self.stride;
                let dst = out.as_mut_ptr().add((y * ow + x) * c);
                // start from the bias
                for ch in 0..c {
                    *dst.add(ch) = *self.b.get_unchecked(ch);
                }
                for ky in 0..self.k {
                    let iy = ybase as isize + ky as isize - self.pad as isize;
                    if iy < 0 || iy >= ih as isize {
                        continue;
                    }
                    for kx in 0..self.k {
                        let ix = xbase as isize + kx as isize - self.pad as isize;
                        if ix < 0 || ix >= iw as isize {
                            continue;
                        }
                        let src = input.as_ptr().add((iy as usize * iw + ix as usize) * c);
                        let wp = self.w.as_ptr().add((ky * self.k + kx) * c);
                        let mut ch = 0usize;
                        while ch + 16 <= vec {
                            let a = _mm512_loadu_ps(dst.add(ch));
                            let v = _mm512_loadu_ps(src.add(ch));
                            let wv = _mm512_loadu_ps(wp.add(ch));
                            _mm512_storeu_ps(dst.add(ch), _mm512_fmadd_ps(v, wv, a));
                            ch += 16;
                        }
                        while ch < c {
                            *dst.add(ch) += *src.add(ch) * *wp.add(ch);
                            ch += 1;
                        }
                    }
                }
                match self.act {
                    Act::None => {}
                    Act::Relu => {
                        for ch in 0..c {
                            if *dst.add(ch) < 0.0 {
                                *dst.add(ch) = 0.0;
                            }
                        }
                    }
                    Act::Silu => {
                        for ch in 0..c {
                            let v = *dst.add(ch);
                            *dst.add(ch) = v / (1.0 + (-v).exp());
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_scalar_reference() {
        let (ih, iw, c) = (7, 9, 24);
        let w: Vec<f32> = (0..c * 9).map(|i| ((i * 17) % 41) as f32 * 0.01 - 0.2).collect();
        let b: Vec<f32> = (0..c).map(|i| i as f32 * 0.01).collect();
        let input: Vec<f32> = (0..ih * iw * c).map(|i| ((i * 11) % 53) as f32 * 0.01).collect();
        let dw = PackedDw::pack(&w, &b, c, 3, 2, 1, Act::None);
        let (oh, ow) = dw.out_hw(ih, iw);
        let mut got = vec![0f32; oh * ow * c];
        dw.forward(&input, ih, iw, &mut got, 1);

        for y in 0..oh {
            for x in 0..ow {
                for ch in 0..c {
                    let mut acc = b[ch];
                    for ky in 0..3 {
                        for kx in 0..3 {
                            let iy = (y * 2 + ky) as isize - 1;
                            let ix = (x * 2 + kx) as isize - 1;
                            if iy < 0 || iy >= ih as isize || ix < 0 || ix >= iw as isize {
                                continue;
                            }
                            acc += w[ch * 9 + ky * 3 + kx] * input[(iy as usize * iw + ix as usize) * c + ch];
                        }
                    }
                    let d = (y * ow + x) * c + ch;
                    assert!((got[d] - acc).abs() < 1e-4, "at {y},{x},{ch}");
                }
            }
        }
    }
}
