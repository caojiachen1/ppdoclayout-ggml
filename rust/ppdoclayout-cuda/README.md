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

## CPU executor (`src/cpu`)

A second backend with no CUDA and no ONNX Runtime: `Net::load` reads the same GGUF and
runs the whole graph on AVX-512. This is the backend the app ships by default; the CUDA path
stays for machines with a GPU.

Build/run:

```sh
cargo test --release --lib cpu:: -- --nocapture --test-threads=1   # 19 tests
cargo run --release --example dump_outputs -- --backend cpu \
  -m <path to PP-DocLayoutV4-f32.gguf> -i <abs path to a 3x800x800 .bin> -o dump_cpu
```

`PPDL_CPU_PROF=1` prints per-stage timings, the 28 slowest conv layers and an operator
table; `PPDL_CPU_THREADS`, `PPDL_BANDS` and `PPDL_CPU_DUMP` override the thread count,
the row-band count and dump a tensor directory.

### Numerics

Checked against the CUDA backend on the same input, layer by layer
(`dump_outputs --backend cuda` vs `--backend cpu`): backbone/FPN/decoder stages agree to
float rounding, the 5 graph outputs differ by at most 2.1e-3 (`rel`), 1.0e-3 (`roor`),
3.0e-4 (`logits`), 4.8e-4 (`warp`) and 2.1e-5 (`boxes`); every output has cosine
similarity 1.000000, and `centers` is bit-identical. Nothing is quantised — both sides
run FP32, so the residual is accumulation order.

### Performance (Ryzen 7 9800X3D, 8C/16T, same input, 16 interleaved runs)

| Path | min (ms) | p50 (ms) |
|---|---|---|
| ONNX Runtime CPU EP, `infer` incl. decode | 183–202 | 168–219 |
| this crate, CPU executor, `forward` | 171–234 | 175–250 |
| this crate, `forward` + `post::run_data` | 173–236 | 177–252 |

Median across the whole sample set: **203.6 ms for ORT against 184 ms here**, i.e. ~10%
faster end to end. The two rows cover the same work — ORT's `infer` runs its session and
then the same `post.rs` decode, which costs 2.0 ms on this part.

A later window, four interleaved rounds at 8% load: ORT p50 211–217 ms (min 209–214), this
crate 174–185 ms forward (min) and 181–196 ms median, so 12% ahead on the median and 16% on
the best run.

Both sides move by ±10 ms between runs, and they move *together*: the cleanest samples pair
169 against 183 (8% ahead), the most contended 184 against 219 (16% ahead). A single run
proves nothing here; the comparison has to be interleaved and repeated. The tail comes from
whatever else is on the desktop stealing a core mid-op, not from this code — a 12-thread
run and an 8-thread run degrade by the same factor when the machine is busy.

Where the ~176 ms goes (`PPDL_CPU_PROF=1`): backbone 78, FPN/PAN 54, decoder 19, input
stem/neck 6, warp and ordering 3.5. 130 ms of it is 224 conv layers; the remaining ~43 ms
is 108 `linear` calls (17, of which the six 13125x256 value projections are 9), concat
and copies (5), and the attention softmax plus deform/order heads.

The 3x3 kernels reach 836 GFLOPS on the 100x100x256 shape, i.e. 76% of this part's 1.1 T
MAC/s FP32 ceiling, so the convolution side is done. Two things get it there on the shapes
this net actually uses: an output-channel block that is not full (`st0`'s 48 channels,
`stem2`'s 32) only carries three or two accumulators instead of four, so the padded lanes
stop consuming FMAs, and a 1x1 onto a single-column tensor tiles over rows rather than
columns, sharing one weight load between four rows. Three attempts to go further are
recorded here so they are not repeated: Winograd F(2x2,3x3) is slower end to end (the
input/output transforms cost more than the 2.25x MAC saving buys at 256 channels), fusing
the RepVGG 1x1 branch into the 3x3 kernel doubles the kernel footprint and spills the
accumulator block out of registers (fpn1 29 -> 40 ms), and a 6-row x 1-column tile with 24
accumulators wins 10% on an isolated layer but loses end to end: six-row granularity drops a
100-row layer from 48 tasks to 17, so the tail idles a third of the threads. It would need a
2D (row x column) split to pay off.

