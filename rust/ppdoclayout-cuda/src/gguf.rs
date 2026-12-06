//! Minimal GGUF reader for the F32 PP-DocLayout exports.

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

use anyhow::{anyhow, bail, Context, Result};
use memmap2::Mmap;

pub const GGML_TYPE_F32: u32 = 0;

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<usize>,
    pub ty: u32,
    pub offset: usize,
}

pub struct Gguf {
    pub mmap: Mmap,
    pub data_off: usize,
    pub tensors: Vec<TensorInfo>,
    pub index: HashMap<String, usize>,
    pub version: i32,
    pub s2r_a: f32,
}

fn rd_u32(b: &[u8], p: &mut usize) -> u32 {
    let v = u32::from_le_bytes(b[*p..*p + 4].try_into().unwrap());
    *p += 4;
    v
}
fn rd_u64(b: &[u8], p: &mut usize) -> u64 {
    let v = u64::from_le_bytes(b[*p..*p + 8].try_into().unwrap());
    *p += 8;
    v
}
fn rd_str(b: &[u8], p: &mut usize) -> Result<String> {
    let n = rd_u64(b, p) as usize;
    let s = std::str::from_utf8(&b[*p..*p + n])?.to_string();
    *p += n;
    Ok(s)
}

impl Gguf {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
        let mmap = unsafe { Mmap::map(&file)? };
        let b = &mmap[..];
        if &b[0..4] != b"GGUF" {
            bail!("not a gguf file");
        }
        let mut p = 4;
        let ver = rd_u32(b, &mut p);
        let n_tensors = rd_u64(b, &mut p) as usize;
        let n_kv = rd_u64(b, &mut p) as usize;

        let mut version = if ver >= 3 { 4 } else { 3 };
        let mut s2r_a = 1.0f32;
        for _ in 0..n_kv {
            let key = rd_str(b, &mut p)?;
            let ty = rd_u32(b, &mut p);
            match ty {
                0 => p += 1,
                1 => p += 1,
                2 => p += 2,
                3 => p += 2,
                4 => {
                    let v = rd_u32(b, &mut p);
                    if key == "ppdlv4.version" {
                        version = v as i32;
                    }
                }
                5 => p += 4,
                6 => {
                    let v = f32::from_le_bytes(b[p..p + 4].try_into().unwrap());
                    p += 4;
                    if key == "s2r.a" {
                        s2r_a = v;
                    }
                }
                7 => p += 1,
                8 => {
                    let s = rd_str(b, &mut p)?;
                    if key == "general.architecture" {
                        if s.contains("v4") {
                            version = 4;
                        }
                    }
                }
                9 => {
                    let at = rd_u32(b, &mut p);
                    let n = rd_u64(b, &mut p) as usize;
                    for _ in 0..n {
                        p = skip_val(b, p, at)?;
                    }
                }
                10 | 11 | 12 => p += 8,
                _ => bail!("unknown gguf kv type {ty}"),
            }
        }

        let mut tensors = Vec::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            let name = rd_str(b, &mut p)?;
            let nd = rd_u32(b, &mut p) as usize;
            let mut dims = Vec::with_capacity(nd);
            for _ in 0..nd {
                dims.push(rd_u64(b, &mut p) as usize);
            }
            let ty = rd_u32(b, &mut p);
            let offset = rd_u64(b, &mut p) as usize;
            tensors.push(TensorInfo { name, dims, ty, offset });
        }
        // tensor data start: aligned to 32 bytes from the current cursor
        p = (p + 31) & !31;
        let data_off = p;
        let index = tensors.iter().enumerate().map(|(i, t)| (t.name.clone(), i)).collect();
        Ok(Gguf { mmap, data_off, tensors, index, version, s2r_a })
    }

    pub fn tensor(&self, name: &str) -> Result<&TensorInfo> {
        let i = *self.index.get(name).ok_or_else(|| anyhow!("missing tensor {name}"))?;
        Ok(&self.tensors[i])
    }

    pub fn f32(&self, name: &str) -> Result<&[f32]> {
        let t = self.tensor(name)?;
        if t.ty != GGML_TYPE_F32 {
            bail!("tensor {name} is not f32 (type {})", t.ty);
        }
        let n: usize = t.dims.iter().product();
        let off = self.data_off + t.offset;
        let bytes = &self.mmap[off..off + n * 4];
        Ok(unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const f32, n) })
    }

    pub fn shape(&self, name: &str) -> Result<Vec<usize>> {
        Ok(self.tensor(name)?.dims.clone())
    }
}

fn skip_val(b: &[u8], mut p: usize, ty: u32) -> Result<usize> {
    match ty {
        0 | 1 | 7 => p += 1,
        2 | 3 => p += 2,
        4 | 5 | 6 => p += 4,
        8 => {
            let n = rd_u64(b, &mut p) as usize;
            p += n;
        }
        9 => {
            let at = rd_u32(b, &mut p);
            let n = rd_u64(b, &mut p) as usize;
            for _ in 0..n {
                p = skip_val(b, p, at)?;
            }
        }
        10 | 11 | 12 => p += 8,
        _ => bail!("bad kv type {ty}"),
    }
    Ok(p)
}
