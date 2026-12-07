# ppdoclayout-ggml

PP-DocLayoutV3 and PP-DocLayoutV4 document-layout analysis, in two runtimes over the
same weights:

- **C++ / ggml** (`src`, `include`, `ggml`) — the reference engine, with a C API and a CLI.
  CPU and CUDA backends.
- **Rust** (`rust/ppdoclayout-cuda`) — a self-contained engine that needs neither ggml nor
  ONNX Runtime. CUDA kernels compiled through NVRTC, or an AVX-512 CPU executor. It drops
  into a cargo project as an ordinary git dependency.

Both read the checkpoint directly: `.gguf`, `.safetensors` and `.onnx` are supported, and
the revision (V3 or V4) is detected from the weight names.

V3 detects 25 layout classes with boxes, instance masks and reading order. V4 replaces the
masks with direct quadrilateral regression, adds per-layer box/class heads, S2R
reading-order fusion and D²RO ordering, plus a warp head for page rectification.

## Features

- Full RT-DETR-style pipeline: HGNetV2-L backbone, hybrid encoder, deformable-attention
  decoder, mask head (V3), quad head + S2R/D²RO ordering (V4)
- CPU and CUDA backends, from the same weights and the same preprocessing
- C API (`ppdoclayout_c` shared library), CLI, and a Rust crate
- FP32 numerics, checked against the official Paddle exports layer by layer
- CUDA path: whole-graph capture and replay, deformable attention and mask-box ops as GPU
  kernels, 1x1 and 3x3-stride-1 convolutions as batched cuBLAS GEMMs with repacked weights

## Repository layout

| Path | What it is |
| --- | --- |
| `src`, `include` | C++ engine, CLI and C API (`ppdoclayout_c`) |
| `rust/ppdoclayout-cuda` | native Rust engine, CUDA and AVX-512 CPU |
| `rust/ppdoclayout` | safe Rust wrapper around the C API |
| `scripts` | weight conversion and the ONNX tensor-name map |
| `docs` | C API reference |

## Build

The C++ engine needs CMake ≥ 3.18, a C++17 compiler and, optionally, the CUDA toolkit
(≥ 12.8 recommended).

```bat
git clone --recursive https://github.com/caojiachen1/ppdoclayout-ggml
cd ppdoclayout-ggml

rem CPU only
cmake -S . -B build-cpu -DUSE_CUDA=OFF
cmake --build build-cpu --config Release -j

rem CUDA
cmake -S . -B build-cuda -DUSE_CUDA=ON
cmake --build build-cuda --config Release -j
```

The first configure initialises the ggml submodule and applies
`patches/ggml-ppdl.patch` (FP32 math mode plus tagged custom-op GPU support). MSVC puts the
ggml DLLs in `build-<cfg>\bin\Release`; copy them next to the executable (or add that folder
to `PATH`), otherwise the CLI exits with `0xC0000135`.

The Rust engine builds with cargo; see [its README](rust/ppdoclayout-cuda/README.md) for
the required `RUSTFLAGS`.

## Weights

V3, from the [safetensors checkpoint](https://huggingface.co/PaddlePaddle/PP-DocLayoutV3):

```sh
pip install safetensors gguf numpy
python scripts/convert.py       # -> model-f32.gguf
```

V4, from the
[safetensors checkpoint](https://huggingface.co/PaddlePaddle/PP-DocLayoutV4_safetensors):

```sh
python scripts/convert_v4.py    # -> models/PP-DocLayoutV4-f32.gguf
```

Preprocessing differs: V3 resizes bilinearly to 800×800 and divides by 255, V4 uses
OpenCV `INTER_CUBIC`. Both take a 3×800×800 CHW RGB tensor.

## Usage

Every entry point takes a raw 3×800×800 float32 RGB tensor, values already divided by 255.

CLI (`build-<cfg>\Release\ppdoclayout.exe`):

```sh
ppdoclayout -m model-f32.gguf -i input.bin --ori-h 2339 --ori-w 1654 -o out --backend cuda
```

`--thr` sets the V4 score threshold. Rows follow `det_fields` (V3: 7 floats, V4: 11), and
`out/warp.bin` holds `[angle, confidence, shear, kx, ky]`.

C:

```c
ppdl_ctx * ctx = ppdl_init("model-f32.gguf", PPDL_BACKEND_CUDA);
ppdl_result res;
ppdl_infer(ctx, image_chw, 2339, 1654, &res);   // res.dets: label, score, corners, order
ppdl_free(ctx);
```

Rust:

```rust
use std::path::Path;
use ppdoclayout_cuda::{post, Net};

let mut net = Net::new(Path::new("PP-DocLayoutV4-f32.gguf"), 320_000_000)?; // arena floats
net.forward(&image_chw)?;                                  // 3x800x800 CHW f32, /255
let out = post::run(&mut net, Path::new(""), 2339, 1654, 0.5, false)?;
for det in &out.dets { /* det.quad, det.score, det.cls_id, det.order */ }
// V3 weights instead: let dets: Vec<post::V3Det> = post::run_v3(&mut net, 2339, 1654)?;
// V3Det carries cls_id, score, x0/y0/x1/y1 and order.
```

`out_dir` in `post::run` is only touched when the last flag is `true`; pass `Path::new("")`
otherwise.

Full C API reference: [docs/API.en.md](docs/API.en.md) ([中文](docs/API.md)).

## Performance

800×800 input, single image, steady state, warm graph:

| Runtime | V3 graph | V4 graph |
|---|---|---|
| C++ ggml, CUDA (RTX 5080) | ~12.5 ms | ~12.8 ms |
| Rust engine, CUDA (RTX 5080) | ~10.5 ms | ~11.9 ms |
| C++ ggml, CPU (Ryzen 7 9800X3D, 16T) | ~0.90 s | ~1.41 s |
| Rust engine, CPU (same machine, 16T) | ~0.21 s | ~0.20 s |

Graph execution only; end to end adds the host postprocess (V3 pays for the 300 masks).
The C++ CPU path only reaches 16 threads with `PPDL_CPU_THREADS=16` — it otherwise reads
`hardware_concurrency()`, which reports 8 on this part. The Rust CPU executor is also ahead
of ONNX Runtime on the same input (~200 ms against ~206 ms at ORT's default 8 threads).

Per-runtime details are in the respective READMEs.

## Correctness

Checked against the Paddle2ONNX export with identical input tensors.

V3, 4,261 pages from 37 PDFs (papers, slides, formula-dense books, engineering drawings):
every confident detection (score ≥ 0.3) has an identical class, an identical relative
reading order, a box within 0.14 px and mask IoU ≥ 0.99. Residual FP32 divergence is
confined to the third decimal of individual scores and to rank shuffling among background
detections.

V4, 12 pages: identical box count, class and reading order on all of them; max quad
difference 0.001 px, max score difference 5e-6.

The Rust engine's weight paths are checked the same way: `.safetensors` is bit-identical to
the converted GGUF on all 522 tensors and on all five outputs, `.onnx` stays within
`rel_l2 ≤ 1.6e-6` (the exporter fused twelve 1×1 branches into their 3×3 neighbours, so the
two forms cannot be bit-identical).

## License

The ggml submodule is MIT licensed. Model weights follow the PaddlePaddle license.
