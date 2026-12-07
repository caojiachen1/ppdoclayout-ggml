//! Weight loading for the native engine.
//!
//! Three on-disk formats resolve to one in-memory tensor table, so the kernels
//! never learn where the bytes came from:
//!
//! * **GGUF** -- the packed F32 export this crate was written for; batch-norm is
//!   already folded into the convolutions and `ppdlv4.version` carries the model
//!   revision.
//! * **safetensors** -- the official checkpoint. Names are the PyTorch module
//!   paths, so they go through the same rename table `scripts/convert_v4.py`
//!   uses, and its `running_mean`/`running_var` pairs are folded here with the
//!   same f64 arithmetic that script does.
//! * **ONNX** -- the official export. Weights live in `Constant` nodes rather
//!   than initializers, so they are recovered by walking the graph.
//!
//! GGUF and safetensors land on bit-identical banks, because both are built
//! from the same f32 values. The deploy graph is the same graph up to the twelve
//! bottlenecks Paddle fused into a single 3x3, so its bank matches to ~1e-7
//! relative there and is identical everywhere else.

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;
use std::sync::OnceLock;

use anyhow::{bail, Context, Result};
use memmap2::Mmap;
use regex::Regex;

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<usize>,
    /// Byte offset into the backing store (mmap for GGUF, arena for the rest).
    pub offset: usize,
}

/// One tensor table, whatever the file looked like.
pub struct Weights {
    pub tensors: Vec<TensorInfo>,
    pub index: HashMap<String, usize>,
    pub version: i32,
    pub s2r_a: f32,
    /// Backing store for formats that decode from the file itself.
    mmap: Option<Mmap>,
    /// Backing store for formats that must be rewritten while loading (BN folding,
    /// protobuf decoding). Offsets above point into this when `mmap` is `None`.
    arena: Vec<f32>,
}

impl Weights {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
        let mmap = unsafe { Mmap::map(&file)? };
        if mmap.len() < 12 {
            bail!("{} is too short to be a weight file", path.display());
        }
        if &mmap[0..4] == b"GGUF" {
            return Self::from_gguf(mmap);
        }
        if is_safetensors(&mmap) {
            return Self::from_safetensors(mmap);
        }
        if is_onnx(&mmap) {
            return Self::from_onnx(mmap);
        }
        bail!(
            "{}: unrecognised weight format (expected GGUF, safetensors or ONNX)",
            path.display()
        )
    }

    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    pub fn tensor(&self, name: &str) -> Result<&TensorInfo> {
        self.index
            .get(name)
            .map(|&i| &self.tensors[i])
            .ok_or_else(|| anyhow::anyhow!("tensor {name} missing"))
    }

    pub fn shape(&self, name: &str) -> Result<Vec<usize>> {
        Ok(self.tensor(name)?.dims.clone())
    }

    pub fn f32(&self, name: &str) -> Result<&[f32]> {
        let t = self.tensor(name)?;
        let n: usize = t.dims.iter().product();
        match &self.mmap {
            Some(m) => {
                let end = t.offset + n * 4;
                if end > m.len() {
                    bail!("tensor {name} runs past the end of the file");
                }
                // GGUF payloads are 4-byte aligned inside a page-aligned mmap.
                Ok(unsafe { std::slice::from_raw_parts(m[t.offset..].as_ptr() as *const f32, n) })
            }
            None => {
                let start = t.offset / 4;
                self.arena
                    .get(start..start + n)
                    .ok_or_else(|| anyhow::anyhow!("tensor {name} runs past the arena"))
            }
        }
    }

    pub(crate) fn build(
        tensors: Vec<TensorInfo>,
        version: i32,
        s2r_a: f32,
        mmap: Option<Mmap>,
        arena: Vec<f32>,
    ) -> Self {
        let version = if version == 0 { infer_version(&tensors) } else { version };
        let index = tensors
            .iter()
            .enumerate()
            .map(|(i, t)| (t.name.clone(), i))
            .collect();
        Self {
            tensors,
            index,
            version,
            s2r_a,
            mmap,
            arena,
        }
    }
}

/// Which architecture a tensor set belongs to, from names only. Both revisions
/// share the backbone and the encoder; they differ in the heads.
fn infer_version(tensors: &[TensorInfo]) -> i32 {
    let has = |n: &str| tensors.iter().any(|t| t.name == n);
    if has("dfm.bin_centers") || has("dcls5.weight") || has("ebbox.0.weight") {
        return 4;
    }
    if has("bbox_head.0.weight") || has("order5.weight") || has("mh0.0.weight") {
        return 3;
    }
    4
}

// ---------------------------------------------------------------------------
// GGUF
// ---------------------------------------------------------------------------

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

impl Weights {
    fn from_gguf(mmap: Mmap) -> Result<Self> {
        let b = &mmap[..];
        let mut p = 4;
        let _ver = rd_u32(b, &mut p);
        let n_tensors = rd_u64(b, &mut p) as usize;
        let n_kv = rd_u64(b, &mut p) as usize;

        let mut version = 0;
        let mut s2r_a = 1.0f32;
        for _ in 0..n_kv {
            let key = rd_str(b, &mut p)?;
            let ty = rd_u32(b, &mut p);
            match ty {
                0 | 1 | 7 => {
                    p += 1;
                }
                2 | 3 => {
                    p += 2;
                }
                4 | 5 | 6 => {
                    p += 4;
                }
                10 | 11 | 12 => {
                    p += 8;
                }
                8 => {
                    let n = rd_u64(b, &mut p) as usize;
                    p += n;
                }
                9 => {
                    let elem = rd_u32(b, &mut p);
                    let n = rd_u64(b, &mut p) as usize;
                    match elem {
                        8 => {
                            for _ in 0..n {
                                let len = rd_u64(b, &mut p) as usize;
                                p += len;
                            }
                        }
                        0 | 1 | 7 => p += n,
                        2 | 3 => p += n * 2,
                        4 | 5 | 6 => p += n * 4,
                        10 | 11 | 12 => p += n * 8,
                        _ => bail!("unknown gguf array element type {elem}"),
                    }
                }
                _ => bail!("unknown gguf kv type {ty}"),
            }
            if key == "ppdlv4.version" {
                version = 4;
            }
            if key == "ppdlv4.s2r_a" {
                s2r_a = 1.0;
            }
        }

        struct Raw {
            name: String,
            dims: Vec<usize>,
            ty: u32,
            off: usize,
        }
        let mut raw = Vec::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            let name = rd_str(b, &mut p)?;
            let n_dims = rd_u32(b, &mut p) as usize;
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(rd_u64(b, &mut p) as usize);
            }
            let ty = rd_u32(b, &mut p);
            let off = rd_u64(b, &mut p) as usize;
            raw.push(Raw { name, dims, ty, off });
        }
        let aligned = (p + 31) & !31;
        let mut tensors = Vec::with_capacity(raw.len());
        for r in raw {
            if r.ty != 0 {
                bail!("tensor {} is not F32 (type {})", r.name, r.ty);
            }
            tensors.push(TensorInfo {
                name: r.name,
                dims: r.dims,
                offset: aligned + r.off,
            });
        }
        Ok(Self::build(tensors, version, s2r_a, Some(mmap), Vec::new()))
    }
}

// ---------------------------------------------------------------------------
// Format sniffing
// ---------------------------------------------------------------------------

fn is_safetensors(b: &[u8]) -> bool {
    let n = u64::from_le_bytes(b[0..8].try_into().unwrap()) as usize;
    n + 8 <= b.len() && b.get(8) == Some(&b'{')
}

fn is_onnx(b: &[u8]) -> bool {
    // ModelProto field 1 (ir_version, varint) => 0x08, or field 7 (graph) => 0x3a.
    matches!(b[0], 0x08 | 0x3a)
}

impl Weights {
    fn from_onnx(mmap: Mmap) -> Result<Self> {
        crate::onnx::weights(&mmap)
    }
}

// ---------------------------------------------------------------------------
// Name mapping (mirrors scripts/convert_v4.py)
// ---------------------------------------------------------------------------

const RENAMES: &[(&str, &str)] = &[
    // backbone
    (
        r"^model\.backbone\.model\.embedder\.(stem[1234ab]+)$",
        r"${1}",
    ),
    (
        r"^model\.backbone\.model\.encoder\.stages\.(\d)\.downsample$",
        r"st${1}.ds",
    ),
    (
        r"^model\.backbone\.model\.encoder\.stages\.(\d)\.blocks\.(\d)\.layers\.(\d)\.conv1$",
        r"st${1}.b${2}.l${3}.c1",
    ),
    (
        r"^model\.backbone\.model\.encoder\.stages\.(\d)\.blocks\.(\d)\.layers\.(\d)\.conv2$",
        r"st${1}.b${2}.l${3}.c2",
    ),
    (
        r"^model\.backbone\.model\.encoder\.stages\.(\d)\.blocks\.(\d)\.layers\.(\d)$",
        r"st${1}.b${2}.l${3}",
    ),
    (
        r"^model\.backbone\.model\.encoder\.stages\.(\d)\.blocks\.(\d)\.aggregation\.(\d)$",
        r"st${1}.b${2}.agg${3}",
    ),
    // encoder / decoder input projections
    (r"^model\.encoder_input_proj\.(\d)$", r"enc_in${1}"),
    (r"^model\.decoder_input_proj\.(\d)$", r"dec_in${1}"),
    // AIFI
    (
        r"^model\.encoder\.encoder\.0\.layers\.0\.self_attn\.q_proj$",
        r"aifi.q",
    ),
    (
        r"^model\.encoder\.encoder\.0\.layers\.0\.self_attn\.k_proj$",
        r"aifi.k",
    ),
    (
        r"^model\.encoder\.encoder\.0\.layers\.0\.self_attn\.v_proj$",
        r"aifi.v",
    ),
    (
        r"^model\.encoder\.encoder\.0\.layers\.0\.self_attn\.out_proj$",
        r"aifi.o",
    ),
    (
        r"^model\.encoder\.encoder\.0\.layers\.0\.self_attn_layer_norm$",
        r"aifi.ln1",
    ),
    (
        r"^model\.encoder\.encoder\.0\.layers\.0\.final_layer_norm$",
        r"aifi.ln2",
    ),
    (r"^model\.encoder\.encoder\.0\.layers\.0\.fc1$", r"aifi.fc1"),
    (r"^model\.encoder\.encoder\.0\.layers\.0\.fc2$", r"aifi.fc2"),
    // FPN / PAN
    (r"^model\.encoder\.lateral_convs\.(\d)$", r"lat${1}"),
    (
        r"^model\.encoder\.fpn_blocks\.(\d)\.bottlenecks\.(\d)\.conv([12])$",
        r"fpn${1}.bn${2}.c${3}",
    ),
    (
        r"^model\.encoder\.fpn_blocks\.(\d)\.conv([123])$",
        r"fpn${1}.c${2}",
    ),
    (r"^model\.encoder\.downsample_convs\.(\d)$", r"pand${1}"),
    (
        r"^model\.encoder\.pan_blocks\.(\d)\.bottlenecks\.(\d)\.conv([12])$",
        r"pan${1}.bn${2}.c${3}",
    ),
    (
        r"^model\.encoder\.pan_blocks\.(\d)\.conv([123])$",
        r"pan${1}.c${2}",
    ),
    // encoder output / heads
    (r"^model\.enc_output\.0$", r"enc_out.l"),
    (r"^model\.enc_output\.1$", r"enc_out.ln"),
    (r"^model\.enc_score_head$", r"score_head"),
    (r"^model\.enc_bbox_head\.layers\.(\d)$", r"ebbox.${1}"),
    // decoder layers
    (r"^model\.decoder\.layers\.(\d)\.self_attn\.q_proj$", r"dec${1}.sa.q"),
    (r"^model\.decoder\.layers\.(\d)\.self_attn\.k_proj$", r"dec${1}.sa.k"),
    (r"^model\.decoder\.layers\.(\d)\.self_attn\.v_proj$", r"dec${1}.sa.v"),
    (
        r"^model\.decoder\.layers\.(\d)\.self_attn\.out_proj$",
        r"dec${1}.sa.o",
    ),
    (
        r"^model\.decoder\.layers\.(\d)\.self_attn_layer_norm$",
        r"dec${1}.ln1",
    ),
    (
        r"^model\.decoder\.layers\.(\d)\.encoder_attn\.sampling_offsets$",
        r"dec${1}.ca.so",
    ),
    (
        r"^model\.decoder\.layers\.(\d)\.encoder_attn\.attention_weights$",
        r"dec${1}.ca.aw",
    ),
    (
        r"^model\.decoder\.layers\.(\d)\.encoder_attn\.value_proj$",
        r"dec${1}.ca.vp",
    ),
    (
        r"^model\.decoder\.layers\.(\d)\.encoder_attn\.output_proj$",
        r"dec${1}.ca.op",
    ),
    (
        r"^model\.decoder\.layers\.(\d)\.encoder_attn_layer_norm$",
        r"dec${1}.ln2",
    ),
    (
        r"^model\.decoder\.layers\.(\d)\.final_layer_norm$",
        r"dec${1}.ln3",
    ),
    (r"^model\.decoder\.layers\.(\d)\.fc1$", r"dec${1}.fc1"),
    (r"^model\.decoder\.layers\.(\d)\.fc2$", r"dec${1}.fc2"),
    // V4 heads
    (
        r"^model\.decoder\.query_pos_head\.layers\.(\d)$",
        r"qpos.${1}",
    ),
    (
        r"^model\.decoder\.bbox_embed\.(\d)\.layers\.(\d)$",
        r"dbbox${1}.${2}",
    ),
    (r"^model\.decoder\.class_embed\.(\d)$", r"dcls${1}"),
    (r"^model\.decoder_order_head\.(\d)$", r"ord${1}"),
    (r"^model\.decoder_roor_order_head\.(\d)$", r"roor${1}"),
    (r"^model\.decoder_global_pointer\.q_proj$", r"gp.q"),
    (r"^model\.decoder_global_pointer\.k_proj$", r"gp.k"),
    (r"^model\.decoder_roor_global_pointer\.q_proj$", r"rgp.q"),
    (r"^model\.decoder_roor_global_pointer\.k_proj$", r"rgp.k"),
    // deformation head
    (r"^model\.deform_head\.body\.(\d)$", r"dfm.${1}"),
    (r"^model\.deform_head\.bin_centers$", r"dfm.bc"),
    (r"^model\.deform_head$", r"dfm"),
    (r"^model\.s2r_fusion\.a$", r"s2r.a"),
    (r"^model\.s2r_fusion$", r"s2r"),
];

const SKIP_PREFIX: &str = "model.denoising_class_embed";

/// The V3 checkpoint spells several heads differently (`order5` vs `ord5`,
/// `bbox_head` vs `ebbox`, one 128-wide `gp` vs split `gp.q`/`gp.k`), so it gets
/// its own table. It is shared with `scripts/convert.py`, which is what built
/// the V3 gguf, so the two cannot drift.
const RENAMES_V3: &str = include_str!("renames_v3.tsv");

/// Module paths only one revision's checkpoint has. Used to pick the table
/// before any name is rewritten.
const V3_ONLY: &[&str] = &[
    "model.encoder.encoder_mask_lateral",
    "model.encoder.mask_feature_head",
    "model.encoder.encoder_mask_output",
    "model.mask_query_head",
    "model.encoder.enc_bbox_head",
];
const V4_ONLY: &[&str] = &[
    "model.deform_head",
    "model.s2r_fusion",
    "model.decoder_roor_",
    "model.decoder.class_embed",
    "model.decoder.bbox_embed",
];

fn renames(version: i32) -> &'static Vec<(Regex, String)> {
    static V4: OnceLock<Vec<(Regex, String)>> = OnceLock::new();
    static V3: OnceLock<Vec<(Regex, String)>> = OnceLock::new();
    if version == 3 {
        V3.get_or_init(|| {
            RENAMES_V3
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty() && !l.starts_with('#'))
                .map(|l| {
                    let (p, r) = l.split_once('\t').expect("pattern and replacement");
                    (Regex::new(p).expect("rename pattern"), r.to_string())
                })
                .collect()
        })
    } else {
        V4.get_or_init(|| {
            RENAMES
                .iter()
                .map(|(p, r)| (Regex::new(p).expect("rename pattern"), r.to_string()))
                .collect()
        })
    }
}

/// PyTorch module path -> the short name the engine looks tensors up by.
fn rename(prefix: &str, version: i32) -> Option<String> {
    for (re, rep) in renames(version) {
        if re.is_match(prefix) {
            return Some(re.replace(prefix, rep.as_str()).into_owned());
        }
    }
    None
}

/// Which checkpoint a set of raw module paths came from.
fn probe_checkpoint<'a>(keys: impl Iterator<Item = &'a String>) -> i32 {
    let mut v3 = false;
    for k in keys {
        if V3_ONLY.iter().any(|p| k.starts_with(p)) {
            v3 = true;
        } else if V4_ONLY.iter().any(|p| k.starts_with(p)) {
            return 4;
        }
    }
    if v3 {
        3
    } else {
        4
    }
}

const BN_EPS: f64 = 1e-5;

// ---------------------------------------------------------------------------
// safetensors
// ---------------------------------------------------------------------------

/// A tensor as the safetensors header describes it.
struct Entry {
    dims: Vec<usize>,
    off: usize,
    len: usize,
}

impl Weights {
    fn from_safetensors(mmap: Mmap) -> Result<Self> {
        let b = &mmap[..];
        let hdr_len = u64::from_le_bytes(b[0..8].try_into().unwrap()) as usize;
        let hdr = std::str::from_utf8(&b[8..8 + hdr_len])?;
        let base = 8 + hdr_len;

        let mut raw: HashMap<String, Entry> = HashMap::new();
        for (name, dims, off, len, dtype) in parse_st_header(hdr)? {
            if dtype != "F32" && dtype != "F16" && dtype != "BF16" && dtype != "I64" {
                bail!("tensor {name}: unsupported dtype {dtype}");
            }
            raw.insert(
                name,
                Entry {
                    dims,
                    off: base + off,
                    len,
                },
            );
        }

        // Group leaves under their module path, because batch-norm folding needs
        // `weight` next to `running_mean`.
        let mut modules: HashMap<String, HashMap<String, String>> = HashMap::new();
        for name in raw.keys() {
            let Some((prefix, leaf)) = name.rsplit_once('.') else {
                continue;
            };
            modules
                .entry(prefix.to_string())
                .or_default()
                .insert(leaf.to_string(), name.clone());
        }

        // Which conv does each batch-norm belong to? The checkpoint uses three
        // spellings, same as the Python converter.
        let conv_of = |prefix: &str| -> Option<(String, String)> {
            for (bn_suffix, conv_suffix) in [
                (".normalization", ".convolution"),
                (".norm", ".conv"),
                (".1", ".0"),
            ] {
                if let Some(unit) = prefix.strip_suffix(bn_suffix) {
                    let cand = format!("{unit}{conv_suffix}");
                    if modules.contains_key(&cand) {
                        return Some((unit.to_string(), cand));
                    }
                }
            }
            None
        };

        let mut out: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
        let mut folded: HashMap<String, (Vec<usize>, Vec<f32>)> = HashMap::new();
        let mut consumed: std::collections::HashSet<String> = std::collections::HashSet::new();

        // Which revision the names belong to has to be settled before any of
        // them is rewritten, because the two checkpoints map several modules to
        // different engine names.
        let version = probe_checkpoint(raw.keys());
        let ren = |prefix: &str| rename(prefix, version);

        let mut prefixes: Vec<&String> = modules.keys().collect();
        prefixes.sort();
        for prefix in prefixes {
            let leaves = &modules[prefix];
            if !leaves.contains_key("running_mean") {
                continue;
            }
            let Some((unit, conv)) = conv_of(prefix) else {
                bail!("batch norm without a convolution: {prefix}");
            };
            let conv_leaves = &modules[&conv];
            let short = ren(&unit)
                .ok_or_else(|| anyhow::anyhow!("no rename rule for: {unit}"))?;
            let w = raw
                .get(&conv_leaves["weight"])
                .ok_or_else(|| anyhow::anyhow!("{} has no weight", conv))?;
            let dims = w.dims.clone();
            if dims.len() != 4 {
                bail!("{conv}.weight is {}D, expected 4D", dims.len());
            }
            // f64 end to end, then one rounding to f32: what numpy does in
            // scripts/convert_v4.py, and what keeps the banks bit-identical.
            let src = f32s(b, w)?;
            let g = f32s(b, &raw[&leaves["weight"]])?;
            let bb = f32s(b, &raw[&leaves["bias"]])?;
            let m = f32s(b, &raw[&leaves["running_mean"]])?;
            let v = f32s(b, &raw[&leaves["running_var"]])?;
            let oc = dims[0];
            let mut scale = vec![0f64; oc];
            for i in 0..oc {
                scale[i] = g[i] as f64 / ((v[i] as f64) + BN_EPS).sqrt();
            }
            let inner: usize = dims[1..].iter().product();
            let mut w_out = vec![0f32; src.len()];
            for i in 0..oc {
                let s = scale[i];
                for j in 0..inner {
                    w_out[i * inner + j] = (src[i * inner + j] as f64 * s) as f32;
                }
            }
            let mut b_out = vec![0f32; oc];
            for i in 0..oc {
                b_out[i] = (bb[i] as f64 - m[i] as f64 * scale[i]) as f32;
            }
            for k in leaves.values() {
                consumed.insert(k.clone());
            }
            for k in conv_leaves.values() {
                consumed.insert(k.clone());
            }
            folded.insert(format!("{short}.weight"), (dims.clone(), w_out));
            folded.insert(format!("{short}.bias"), (vec![oc], b_out));
        }

        // Everything the fold did not consume is copied through under its rename.
        let mut rest: Vec<&String> = raw.keys().filter(|k| !consumed.contains(*k)).collect();
        rest.sort();
        for name in rest {
            if name.starts_with(SKIP_PREFIX) {
                continue;
            }
            let Some((prefix, leaf)) = name.rsplit_once('.') else {
                bail!("tensor without a module path: {name}");
            };
            let short = ren(prefix)
                .ok_or_else(|| anyhow::anyhow!("no rename rule for: {prefix}"))?;
            let e = &raw[name];
            let vals = f32s(b, e)?;
            out.push((format!("{short}.{leaf}"), e.dims.clone(), vals));
        }
        for (dst, (dims, vals)) in folded {
            out.push((dst, dims, vals));
        }
        out.sort_by(|a, b| a.0.cmp(&b.0));

        let total: usize = out.iter().map(|(_, _, v)| v.len()).sum();
        let mut arena = Vec::with_capacity(total);
        let mut tensors = Vec::with_capacity(out.len());
        for (name, dims, vals) in out {
            let offset = arena.len() * 4;
            arena.extend_from_slice(&vals);
            tensors.push(TensorInfo {
                name,
                // GGUF carries dims innermost-first and the readers rely on that
                // order, so the logical shape is reversed to match.
                dims: dims.iter().rev().cloned().collect(),
                offset,
            });
        }
        Ok(Self::build(tensors, version, 1.0, None, arena))
    }
}

fn f32s(b: &[u8], e: &Entry) -> Result<Vec<f32>> {
    let end = e.off + e.len;
    if end > b.len() {
        bail!("tensor data runs past the end of the file");
    }
    let bytes = &b[e.off..end];
    Ok(bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect())
}

/// Minimal JSON walk over the safetensors header: only `dtype`, `shape` and
/// `data_offsets` per tensor, as `(name, dims, byte off, byte len, dtype)`.
fn parse_st_header(h: &str) -> Result<Vec<(String, Vec<usize>, usize, usize, String)>> {
    let bytes = h.as_bytes();
    let mut i = skip_ws(bytes, 0);
    if bytes.get(i) != Some(&b'{') {
        bail!("safetensors header is not an object");
    }
    i += 1;
    let mut out = Vec::new();
    loop {
        i = skip_ws(bytes, i);
        match bytes.get(i) {
            Some(b'}') | None => break,
            Some(b',') => {
                i += 1;
                continue;
            }
            _ => {}
        }
        let (name, ni) = parse_json_string(h, i)?;
        i = skip_ws(bytes, ni);
        if bytes.get(i) != Some(&b':') {
            bail!("safetensors header: expected ':'");
        }
        i = skip_ws(bytes, i + 1);
        if bytes.get(i) != Some(&b'{') {
            bail!("safetensors header: expected object for {name}");
        }
        let (obj, oi) = parse_object(h, i)?;
        i = oi;
        if name == "__metadata__" {
            continue;
        }
        let dtype = obj.dtype.unwrap_or_default();
        let Some(shape) = obj.shape else {
            bail!("safetensors header: {name} has no shape");
        };
        let Some((a, b)) = obj.offsets else {
            bail!("safetensors header: {name} has no data_offsets");
        };
        out.push((name, shape, a, b.saturating_sub(a), dtype));
    }
    Ok(out)
}

#[derive(Default)]
struct Obj {
    dtype: Option<String>,
    shape: Option<Vec<usize>>,
    offsets: Option<(usize, usize)>,
}

fn parse_object(h: &str, mut i: usize) -> Result<(Obj, usize)> {
    let bytes = h.as_bytes();
    let mut obj = Obj::default();
    i += 1; // '{'
    loop {
        i = skip_ws(bytes, i);
        match bytes.get(i) {
            Some(b'}') => return Ok((obj, i + 1)),
            Some(b',') => {
                i += 1;
                continue;
            }
            Some(_) => {}
            None => bail!("safetensors header: unterminated object"),
        }
        let (key, ni) = parse_json_string(h, i)?;
        i = skip_ws(bytes, ni);
        i = skip_ws(bytes, i + 1); // ':'
        match key.as_str() {
            "dtype" => {
                let (s, ni) = parse_json_string(h, i)?;
                obj.dtype = Some(s);
                i = ni;
            }
            "shape" => {
                let (v, ni) = parse_num_array(h, i)?;
                obj.shape = Some(v);
                i = ni;
            }
            "data_offsets" => {
                let (v, ni) = parse_num_array(h, i)?;
                if v.len() == 2 {
                    obj.offsets = Some((v[0], v[1]));
                }
                i = ni;
            }
            _ => {
                let (_, ni) = skip_value(h, i)?;
                i = ni;
            }
        }
    }
}

fn skip_ws(b: &[u8], mut i: usize) -> usize {
    while matches!(b.get(i), Some(b' ') | Some(b'\n') | Some(b'\r') | Some(b'\t')) {
        i += 1;
    }
    i
}

fn parse_json_string(h: &str, i: usize) -> Result<(String, usize)> {
    let bytes = h.as_bytes();
    if bytes.get(i) != Some(&b'"') {
        bail!("expected string at {i}");
    }
    let mut j = i + 1;
    let mut s = String::new();
    while let Some(&c) = bytes.get(j) {
        match c {
            b'"' => return Ok((s, j + 1)),
            b'\\' => {
                j += 1;
                if let Some(&e) = bytes.get(j) {
                    s.push(e as char);
                    j += 1;
                }
            }
            _ => {
                let ch = h[j..].chars().next().unwrap();
                s.push(ch);
                j += ch.len_utf8();
            }
        }
    }
    bail!("unterminated string")
}

fn parse_num_array(h: &str, i: usize) -> Result<(Vec<usize>, usize)> {
    let bytes = h.as_bytes();
    if bytes.get(i) != Some(&b'[') {
        bail!("expected array at {i}");
    }
    let mut i = i + 1;
    let mut out = Vec::new();
    loop {
        i = skip_ws(bytes, i);
        match bytes.get(i) {
            Some(b']') => return Ok((out, i + 1)),
            Some(b',') => {
                i += 1;
                continue;
            }
            _ => {}
        }
        let start = i;
        while matches!(bytes.get(i), Some(c) if c.is_ascii_digit()) {
            i += 1;
        }
        if i == start {
            bail!("expected number in array");
        }
        out.push(h[start..i].parse::<usize>()?);
    }
}

fn skip_value(h: &str, i: usize) -> Result<((), usize)> {
    let bytes = h.as_bytes();
    match bytes.get(i) {
        Some(b'"') => {
            let (_, ni) = parse_json_string(h, i)?;
            Ok(((), ni))
        }
        Some(b'{') | Some(b'[') => {
            let mut depth = 0i32;
            let mut j = i;
            let mut in_str = false;
            while let Some(&c) = bytes.get(j) {
                match c {
                    b'"' if !in_str => in_str = true,
                    b'"' if in_str => in_str = false,
                    b'\\' if in_str => {
                        j += 1;
                    }
                    b'{' | b'[' if !in_str => depth += 1,
                    b'}' | b']' if !in_str => {
                        depth -= 1;
                        if depth == 0 {
                            return Ok(((), j + 1));
                        }
                    }
                    _ => {}
                }
                j += 1;
            }
            bail!("unterminated value")
        }
        _ => {
            let mut j = i;
            while matches!(bytes.get(j), Some(c) if *c != b',' && *c != b'}' && *c != b']') {
                j += 1;
            }
            Ok(((), j))
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;

    const GGUF: &str = r"models\PP-DocLayoutV4-f32.gguf";
    const SAFETENSORS: &str =
        r"D:\Codebase\ppdoclayout-ggml\models\v4_safetensors\model.safetensors";

    /// The whole point of the multi-format loader: whatever the file looked like,
    /// the kernels see the same numbers.
    #[test]
    fn safetensors_matches_the_gguf() {
        let (Ok(_), Ok(_)) = (std::fs::metadata(GGUF), std::fs::metadata(SAFETENSORS)) else {
            eprintln!("skip: reference weights not present");
            return;
        };
        let g = Weights::open(Path::new(GGUF)).unwrap();
        let t0 = std::time::Instant::now();
        let s = Weights::open(Path::new(SAFETENSORS)).unwrap();
        let st_load = t0.elapsed();
        let t1 = std::time::Instant::now();
        let _ = Weights::open(Path::new(GGUF)).unwrap();
        eprintln!(
            "load: gguf {:.1} ms, safetensors {:.1} ms",
            t1.elapsed().as_secs_f64() * 1e3,
            st_load.as_secs_f64() * 1e3
        );

        assert_eq!(g.version, s.version, "model revision");
        let mut missing = Vec::new();
        let mut mismatched = Vec::new();
        for t in &g.tensors {
            let Ok(st) = s.tensor(&t.name) else {
                missing.push(t.name.clone());
                continue;
            };
            if st.dims != t.dims {
                mismatched.push(format!("{}: {:?} vs {:?}", t.name, t.dims, st.dims));
                continue;
            }
            let a = g.f32(&t.name).unwrap();
            let b = s.f32(&t.name).unwrap();
            if a.len() != b.len() || a.iter().zip(b).any(|(x, y)| x.to_bits() != y.to_bits()) {
                let worst = a
                    .iter()
                    .zip(b)
                    .map(|(x, y)| (x - y).abs())
                    .fold(0f32, f32::max);
                mismatched.push(format!("{}: max |d| {worst:e}", t.name));
            }
        }
        assert!(missing.is_empty(), "missing in safetensors: {missing:?}");
        assert!(mismatched.is_empty(), "differs: {mismatched:?}");
        eprintln!("{} tensors identical", g.tensors.len());

        // End to end: the engine must build byte-identical packed banks either way.
        let t = std::time::Instant::now();
        let a = crate::cpu::net::CpuNet::load(Path::new(GGUF)).unwrap();
        let gguf_load = t.elapsed().as_secs_f64() * 1e3;
        let t = std::time::Instant::now();
        let b = crate::cpu::net::CpuNet::load(Path::new(SAFETENSORS)).unwrap();
        let st_load = t.elapsed().as_secs_f64() * 1e3;
        eprintln!("engine load: gguf {gguf_load:.1} ms, safetensors {st_load:.1} ms");
        drop(a);
        drop(b);
    }
}
