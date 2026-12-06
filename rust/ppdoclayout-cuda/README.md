# ppdoclayout-cuda

Native Rust CUDA backend for PP-DocLayoutV4 — no ggml, no ONNX Runtime. The graph is
hand-built from the GGUF weights and executed as raw CUDA kernels (NVRTC) plus cuBLAS
GEMMs, captured into a CUDA graph.

## Requirements

- CUDA 13.x driver, sm_120 (built and tested on RTX 5080)
- Rust 1.8x, `cudarc 0.19`

## Build

```sh
cargo build --release
```

## Run

```sh
# run from the repository root; model is models/PP-DocLayoutV4-f32.gguf (F32, from the ONNX export)
.\rust\ppdoclayout-cuda\target\release\ppdl-rs.exe `
  -m .\models\PP-DocLayoutV4-f32.gguf `
  -i .\bench\in800.bin `
  -o .\bench\rs_out --bench 30 --thr 0.02 --graph
```

Useful flags: `--stages` (per-stage timing), `--opbench` (single-op timing),
`--gemmtest` (cuBLAS ceilings), `--enq`. Env: `PPDL_RS_TF32=0..4`, `PPDL_RS_PROF=1`,
`PPDL_RS_DUMP=1`, `PPDL_RS_E2E=1`, `PPDL_RS_POSTPROF=1`.

## Layout

- `gguf.rs` — minimal GGUF reader (mmap, F32 tensors, `s2r` kv)
- `gpu.rs` — context/stream/cuBLAS, NVRTC kernel registry (sm_120), arena, GEMM helpers,
  CUDA graph capture/replay
- `kernels.cu` — kernels: attention (tiled flash), im2col (stride-2 / dilated), depthwise,
  Winograd transforms, top-k, bias/act, concat/add
- `model.rs` — weight layout, conv/linear/Winograd/im2col paths, HG block, CSP, MHA,
  `forward`, op bench
- `post.rs` — V4 decode: score sort, quad boxes, order graph, page filter, NMS, warp params

## Numerics (FP32 default path)

Compared against the C++ ggml backend output on the same input (`bench/in800.bin`,
800x800): 154 detections on both sides, nearest-center distance median 0.00012 px /
max 0.00166 px, score max diff 1.0e-5, identical classes, top-1 score 0.9931891 on both.
Boxes are within float rounding; the residual comes from GEMM accumulation order only.

One known residual: 5 of the 154 rows differ in the `order` column by ±1 (adjacent swaps).
`roor` differs by up to 2.3e-3 between the two backends and cycle removal compares edge
weights with a strict `<`, so when two edges of a cycle sit inside that noise the two
backends drop different ones and the affected queries swap rank. It cannot be fixed
without matching ggml's GEMM accumulation order bit for bit, i.e. giving up cuBLAS. Runs of
this crate are bit-reproducible (4 runs, identical `dets.bin`).

TF32 (`PPDL_RS_TF32=1`) is faster but not a drop-in: cuBLAS picks different kernels run
to run, so the detection count drifts between 154 and 156 and boxes move by up to ~8 px.
It is not the default for that reason.

## Performance (RTX 5080, same input, 30 iterations, same session)

| Path | graph (ms) | total (ms) |
|---|---|---|
| C++ ggml CUDA (`--backend cuda`) | 12.44 / 12.50 / 12.56 | 14.86 / 14.93 / 15.07 |
| this crate, FP32 | 8.50 / 8.51 / 8.51 | 10.84 |
| this crate, TF32 | ~6.7 | ~9.0 |

Graph-to-graph: **12.50 / 8.51 = 1.47x** (47% faster), end-to-end 14.93 / 10.84 = 1.38x.
`total` is H2D + graph + postprocess on the host, output files excluded (same scope as
`infer_ms` in the C++ tool). Writing `dets.bin` / `sel.bin` / `warp_params.bin` costs
another ~1.3 ms on this machine (`PPDL_RS_E2E=1` bench skips it).

## Cold start (RTX 5080, same process layout, 5 runs)

| Step | ggml CUDA | this crate |
|---|---|---|
| load + init (ms) | 415–426 | 476–479 |
| first page result (ms) | 311–313 | 191–192 |
| → to first result (ms) | ~730 | ~669 |
| steady graph (ms) | 12.4–12.6 | 8.8 |
| dedicated VRAM (MB) | 992 | 1642 |

`Engine::new` compiles `kernels.cu` (33 KB) with NVRTC at process start: **73–74 ms**,
which is the whole init delta (476 vs 415). After that the PTX is JIT-ed to SASS once and
the steady state is unaffected. The first-inference advantage (192 ms graph capture vs
311 ms for building a 1627-node ggml graph) more than pays it back, so time-to-first-result
is still lower than ggml. The real cost of this backend is VRAM: the activation arena is
allocated up front — 1.12 GB reserved against a measured 944 MB peak — so 1.6 GB total vs
1.0 GB. It is a bump allocator with no lifetime reuse, which is why the reservation has to
cover the sum of every intermediate tensor in a frame rather than the simultaneous peak;
ggml's graph allocator reuses freed ranges and peaks around 550 MB of workspace.

The 73 ms can be removed by caching the PTX on disk (key: arch + source hash) or by
pre-compiling a cubin with `nvcc` at build time, but neither is worth it for startup —
they matter only when shipping to machines without the CUDA toolkit, which need the
NVRTC DLLs bundled or the cubin embedded.

## Where postprocess time goes

1.68 ms per frame on the host (`PPDL_RS_POSTPROF=1`):

| step | ms | note |
|---|---|---|
| D2H of logits/boxes/rel/roor/warp | 0.28 | 1.9 MB, 5 blocking copies |
| sigmoid + top-k sort of 7500 scores | 0.20 | |
| cycle removal + topological order | 0.50 | 868 edges, 55 cycles |
| NMS + page filter | 0.11 | 154 boxes |
| warp params | 0.50 | 88 strided sums over 2500 rows |
| rest | 0.09 | |

The order step used to cost 1.46 ms: `remove_cycles` rebuilt a `Vec<Vec<usize>>` adjacency
list (n vecs, heap-allocated) and re-ran a full DFS after every single edge removal, so 55
iterations meant ~10k mallocs. Reusing the adjacency buffer and flags brings it to 0.50 ms
without changing the result (byte-identical `dets.bin`).

The 2x target is not reachable in strict FP32 on this part. The model is ~136 GFLOP;
cuBLAS plain-FP32 ceilings measured here are 33 TF (13125x256x256), 37 TF
(2500x512x1664), 18 TF (2500x192x512, the st2 shape) and 2.3 TF (300x256x256), so the
achievable average is ~16 TF — 8.5 ms. Reaching 6.3 ms needs ~21.6 TF, which only the
tensor-core path provides. Options left for FP32: a hand-written split-K SGEMM for the
2500x192x512 1x1 convolutions (cuBLAS uses too few CTAs there), or fusing bias/act into
the GEMM epilogue.
