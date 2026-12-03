# ppdoclayout-ggml

[PP-DocLayoutV3](https://huggingface.co/PaddlePaddle/PP-DocLayoutV3) and [PP-DocLayoutV4](https://huggingface.co/PaddlePaddle/PP-DocLayoutV4_safetensors) document layout analysis inference in pure C++ with [ggml](https://github.com/ggml-org/ggml). CPU and CUDA backends, aligned with the official ONNX export on a multi-PDF oracle (V3: identical labels / reading order / selected top-300, score diff < 3e-6, box diff <= 0.001 px, mask IoU ~ 1.0 for every confident detection; V4: identical box count / labels / reading order on 12 pages, quad diff <= 0.001 px, score diff < 5e-6).

V3 detects 25 layout element classes with boxes, instance masks and reading order. V4 adds direct quadrilateral regression, per-layer box/class heads, S2R reading-order fusion and D²RO ordering, plus a warp head for page rectification.

## Features

- Single-file C++ implementation of the full RT-DETR-style pipeline: HGNetV2-L backbone, hybrid encoder, deformable-attention decoder, mask head (V3), quad head + S2R/D²RO ordering (V4)
- V4 hybrid encoder/decoder with 10-D anchors, per-layer quad regression, graph-side S2R closure and host-side D²RO
- C API (`ppdoclayout_c` shared library) + CLI + safe Rust crate
- CPU and CUDA (RTX 20 through RTX 50 / Blackwell) via `ggml_backend_sched`
- FP32 numerical parity with ONNX Runtime, including on GPU (TF32 disabled via a vendored ggml patch, applied automatically at configure time)
- CUDA path: whole-graph capture/replay, deformable attention + mask-box ops as
  GPU kernels, and 1x1 / 3x3-stride1 convs decomposed into batched cuBLAS GEMMs
  (weights repacked at load; no im2col materialization, no layout transposes)
- Numerical parity validated against the Paddle2ONNX export that
  the app ships

## Build

Requires CMake ≥ 3.18, a C++17 compiler, and optionally the CUDA toolkit (≥ 12.8 recommended).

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

The first configure initializes the ggml submodule and applies the
`patches/ggml-ppdl.patch` (FP32 parity + tagged custom-op GPU support)
automatically.

## Get the model

V3:

```sh
pip install safetensors gguf numpy
python scripts/convert.py   # PP-DocLayoutV3_safetensors/ -> model-f32.gguf
```

V4:

```sh
python scripts/convert_v4.py  # PP-DocLayoutV4_safetensors/model.safetensors -> models/PP-DocLayoutV4-f32.gguf
```

Preprocessing differs: V3 uses bilinear resize to 800×800 + /255; V4 uses OpenCV `INTER_CUBIC` to 800×800 + /255.

## Usage

CLI (input is a raw 3×800×800 CHW float32 RGB tensor, values /255):

```sh
ppdoclayout -m model-f32.gguf -i input.bin --ori-h 2339 --ori-w 1654 -o out --backend cuda
```

For V4 pass `--thr 0.5`; rows follow `det_fields` (11 floats), and `out/warp.bin`
holds `[angle, confidence, shear, kx, ky]`:

C:

```c
ppdl_ctx * ctx = ppdl_init("model-f32.gguf", PPDL_BACKEND_CUDA);
ppdl_result res;
ppdl_infer(ctx, image_chw, ori_h, ori_w, &res);   // res.dets: 300 x [label, score, x1, y1, x2, y2, order]
ppdl_free(ctx);
```

Rust:

```rust
let mut model = ppdoclayout::Model::new("model-f32.gguf", Backend::Cuda)?;
let out = model.infer(&image_chw, 2339, 1654)?;
for det in out.detections().filter(|d| d.score > 0.5) { /* ... */ }
```

Full API reference: [docs/API.en.md](docs/API.en.md) ([中文](docs/API.md)).

## Performance

800×800 input, single image, steady state (`--bench`, warm graph):

| Runtime | V3 latency | V4 latency |
|---|---|---|
| onnxruntime 1.30 (CPU, 24T) | 300 – 550 ms | ~209 ms |
| ggml (CPU) | ~1600 ms | ~1450 ms |
| ggml (CUDA, RTX 5080) | **graph ~12.4 ms / total ~23.0 ms** | **graph ~12.8 ms / total ~13.3 ms** |

V4 is ~1.75× faster end-to-end on CUDA because it has no 300×200×200 mask head;
the graph itself is ~2% slower. V3 `total` includes mask postprocess; compare
`graph_ms` when only the network is of interest.

CUDA notes: `GGML_CUDA_GRAPHS` is forced on for `USE_CUDA` builds (removes
per-kernel launch overhead of the ~1000-node graph). The 2026-10 perf round
took the RTX 5080 from ~17.6 ms to ~12.1 ms:

- 1x1 convs run as single cuBLAS GEMMs writing CHW directly, with the bias +
  activation fused into one follow-up kernel (tagged custom ops)
- k3 s1 p1 convs run as **Winograd F(4,3)**: input transform → 36-plane
  batched cuBLAS SGEMM (4x fewer FLOPs than the direct convolution) → output
  transform fused with bias + activation (tagged custom ops; matrices solved
  numerically, FP32 tile error ~1e-6, oracle-exact)
- k2 / k3-s2 convs stay on the coalesced F32 im2col + SGEMM path
- numerics stay FP32 throughout (TF32 off), so oracle parity is preserved

The remaining wall time is dominated by FP32 GEMM work (~30 TFLOPS ceiling
with tensor cores unusable under the parity constraint — BF16x9 emulation
measured at 1.0x on this part).

## Correctness

Validated against the Paddle2ONNX export with identical input tensors. Full-corpus run (2026-10): **4261 unique pages from
37 local PDFs** (EN/ZH papers, slides, formula-dense math books, engineering
drawings) — every confident detection (score >= 0.3) on every page has an
identical class, identical relative reading order, a box within 0.14 px and
mask IoU >= 0.99. Residual cross-backend FP32 divergence is confined to the
third decimal of individual scores on rare hard queries (max observed 2.6e-3)
and to rank shuffling among background detections.

V4 oracle (2026-12): 12 pages, same PNG inputs, Python/PaddleX semantics as
reference. GGML CPU and CUDA agree on box count, class and reading order for
all 12 pages; max quad difference 0.001 px and max score difference 5e-6.
CUDA and CPU differ by at most 0.0006 px on a single page.

2026-10 fix: the reading-order head previously consumed the `dec_norm` output;
it must consume the final decoder hidden state *before* that norm (as in the
ONNX graph). Before this fix reading-order ranks diverged from ONNX on most
pages; they are now exact for all confident detections.

## License

The ggml submodule is MIT licensed. Model weights follow the PaddlePaddle license.
