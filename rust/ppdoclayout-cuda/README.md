# ppdoclayout-cuda

Native Rust CUDA backend for PP-DocLayoutV4 — no ggml, no ONNX Runtime. The graph is
hand-built from the GGUF weights and executed as raw CUDA kernels (NVRTC) plus cuBLAS
GEMMs, captured into a CUDA graph.

## Requirements

- CUDA 13.x driver, sm_120 (built and tested on RTX 5080)
- Rust 1.8x, `cudarc 0.19`

## Build

```sh
RUSTFLAGS="-C target-cpu=native" cargo build --release
```

The flag is not optional for the CPU executor: its AVX-512 intrinsics only inline
into a function that has the same target features, and a build without them turns
every intrinsic into an out-of-line call, which measures **4377 ms** for the graph
against **176 ms** with them. `CpuNet::load` prints a warning when the binary was
built without AVX-512 so a degraded build cannot ship quietly. Consumers set this
in their own `.cargo/config.toml`; `ppdoclayout-cuda` is pulled as a git
dependency, and Cargo ignores a dependency's build configuration.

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

## Weight formats

`src/weights.rs` reads three container types into one tensor table, so the
kernels never see where the bytes came from. Inference is identical because
every layer is repacked into the same bank from the same f32 values.

| file | how it is read | tensor parity | output parity |
| --- | --- | --- | --- |
| `.gguf` | mmap, BN already folded by `scripts/convert_v4.py` | reference | reference |
| `.safetensors` | mmap + header decode, names mapped by the converter's rename table, BN folded at load in f64 | 522/522 bit-identical | `rel_l2 = 0` on all five outputs |
| `.onnx` | protobuf graph decode, BN folded at load, fused branches kept fused | 464/464 bit-identical, 12 fused blocks equal as a sum | `rel_l2 <= 1.6e-06` |

The official `.onnx` is a Paddle deploy graph rather than a tensor list: 6759
nodes, no initializers (weights sit in unnamed `Constant` nodes), 122 `MatMul`,
98 unfolded `BatchNormalization` nodes, and six post-processed outputs. Reading
it means reading the graph, so `onnx.rs` decodes the protobuf wire format
directly, follows the constant sub-graphs the exporter left behind
(`Identity`, `Slice`, `Reshape`, `Concat`), folds every convolution with the
batch norm that follows it at the same `1e-5` the converter uses, and takes each
bias from either the batch norm or the separate `Add` the export wrote instead.
Twelve bottlenecks are two parallel convolutions in the checkpoint and a single
fused 3x3 in the graph; the graph's form is kept (the 1x1 branch is zero) so the
engine evaluates the export's own numbers rather than a re-derivation.

The name of each tensor is not inferable from the graph -- Paddle calls
everything `conv2d.37.0` -- so `src/onnx_map.tsv` records which node each engine
tensor comes from; `scripts/onnx_map.py` derives that table and is the only
place the correspondence is stated. Because the export folded 12 pairs into one
convolution, the ONNX path cannot be bit-identical to the checkpoint it was
folded from: the fused weights themselves differ by ~6e-08 relative, which
carries through to 1.6e-06 on the logits. Loading costs ~160 ms more than the
GGUF because the 137 MB of weights are decoded and repacked instead of mapped;
measured forward time is unchanged.


## Layout

- `weights.rs` — format-independent tensor table: GGUF, safetensors (rename +
  batch-norm folding), ONNX (graph decode, folded pairs, name table)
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
cargo test --release --lib cpu:: -- --nocapture --test-threads=1   # 24 tests
cargo run --release --example dump_outputs -- --backend cpu \
  -m <path to PP-DocLayoutV4-f32.gguf> -i <abs path to a 3x800x800 .bin> -o dump_cpu
```

`PPDL_CPU_PROF=1` prints per-stage timings, the 28 slowest conv layers and an operator
table; `PPDL_CPU_THREADS`, `PPDL_BANDS`, `PPDL_CPU_DUMP` and `PPDL_CPU_BF16` override the
thread count, the row-band count, dump a tensor directory and switch the 3x3 layers to
bf16 (see below).

### Numerics

Checked against the CUDA backend on the same input, layer by layer
(`dump_outputs --backend cuda` vs `--backend cpu`): backbone/FPN/decoder stages agree to
float rounding, the 5 graph outputs differ by at most 2.1e-3 (`rel`), 1.0e-3 (`roor`),
3.0e-4 (`logits`), 4.8e-4 (`warp`) and 2.1e-5 (`boxes`); every output has cosine
similarity 1.000000, and `centers` is bit-identical. Nothing is quantised — both sides
run FP32, so the residual is accumulation order.

That agreement is a test, not a claim: `cpu::net::tests::matches_the_cuda_oracle` pushes the
pinned fixture `bench/inputs/formula_proof_p0.bin` through the graph and compares eight
sampled values plus the L1 mass of all five outputs against what the CUDA backend produced
for the same input, at 4e-4 relative. The window is deliberately narrow — the bf16 path
moves `logits` by 0.5, so `PPDL_CPU_BF16=1` trips the gate on its first tensor — and it
costs 0.3 s, which is cheap enough to keep in the default suite.

### Performance (Ryzen 7 9800X3D, 8C/16T, same input, interleaved runs)

| Path | min (ms) | p50 (ms) |
|---|---|---|
| ONNX Runtime CPU EP, `session` only, 8 threads (its default) | 200–203 | 205–209 |
| this crate, CPU executor, `forward` | 171–179 | 175–188 |

Four paired rounds in one quiet window, both processes started back to back: ORT's `session`
p50 reads 208.7 / 205.7 / 205.6 / 205.1 against this crate's per-window minimum of 173 / 179
/ 176 / 171. **~206 ms against ~177 ms, 14% ahead**, and the spread is 5-13 ms here versus
ORT's, because a 224-layer graph with 500 pool barriers tracks a busy desktop more evenly
than 1478 separate ORT nodes. The same window put the pre-optimisation build at 188-193.

That is the like-for-like comparison: the app builds its session with a plain
`Session::builder()` and never sets intra-op threads, so ORT runs its default 8. Handing it
16 by hand buys nothing — measured in one window this round, 16 threads reads 197-212 ms
against 189-213 for 8, inside the run-to-run spread, because its convs already occupy every
core. This crate does not follow it to 16 either: at 8 threads it measures 182, at 12 (the
default) 175, at 16 179, so the kernel is already at 84% of the FP32 FMA ceiling and SMT
only adds cache pressure. Per node, not one ORT convolution is faster:
100x100x256 k3 9.32 ms against 6.8, 50x50x2176 k1 4.47 against 3.5, 25x25x3328 k1 3.55
against 3.0, 100x100x704 k1 2.93 against 1.9. ORT's own profile (`Conv` 129 ms over 113
nodes, `MatMul`+`FusedMatMul` 26, `Add`+`Mul`+`Concat`+`Transpose` 32, `GridSample` 14,
`ReorderInput`+`ReorderOutput` 5) is unfused glue on top of an `nchwc` blocked layout,
which is the same thing this executor does with `PackedConv` and its conv epilogue.

#### Task split: rows x output-channel blocks

A layer used to be split by output rows alone, which starves the shallow ones: 25 rows over
12 workers is two full rounds plus a one-row tail, and 50 rows in two-row bands is the same
25 tasks. The task space is now `bands x ceil(oc/64)` with the band count picked so the
product lands near 48, which balances the tail and cuts weight traffic at the same time — a
task streams one 64-channel block instead of the whole filter bank. Paired A/B, five rounds
alternating the two binaries in one window: 198 / 193 / 200 / 212 / 190 ms before against
194 / 184 / 194 / 185 / 183 after, **~6% off**, and the fused `forward_parts` 1x1s get the
same treatment.

Where the ~175 ms goes (`PPDL_CPU_PROF=1`): backbone 82, FPN/PAN 49, decoder 21, input
stem 6, warp and ordering 3.7. 127 ms of it is 224 conv layers; the remaining ~35 ms is 108
`linear` calls (17, of which the six 13125x256 value projections are 8), concat and copies
(5), attention softmax and the deform/order heads, and the padding sweeps in the stem.

The 3x3 kernels reach 1843 GFLOPS on the 100x100x256 shape, i.e. 84% of this part's 1.1 T
MAC/s FP32 ceiling, so the convolution side is close to done. Four things get it there on
the shapes this net actually uses: an output-channel block that is not full (`st0`'s 48
channels, `stem2`'s 32) only carries three or two accumulators instead of four, so the
padded lanes stop consuming FMAs; a 1x1 onto a single-column tensor tiles over rows rather
than columns, sharing one weight load between rows; those row tiles are six deep, not four,
which puts 24 accumulators next to the four weight vectors and hides more FMA latency —
`linear` drops from 17.3-18.2 to 15.5 ms over 108 calls, and the flat projections (`ca.vp`)
follow, for about 2.7% end to end (median of six paired rounds: 0.973); and the 3x3 kernel
does the same along x, six pixels per pass, which is free of the granularity problem below
because the row band owns the parallelism — an isolated 100x100x256 layer goes 7.2 -> 6.4 ms
(1635 -> 1843 GFLOPS) and the whole graph 0.943 in the median of six paired rounds. Three
attempts to go further are
recorded here so they are not repeated: Winograd F(2x2,3x3) is slower end to end (the
input/output transforms cost more than the 2.25x MAC saving buys at 256 channels), fusing
the RepVGG 1x1 branch into the 3x3 kernel doubles the kernel footprint and spills the
accumulator block out of registers (fpn1 29 -> 40 ms), and a 6-row x 1-column y-tile with 24
accumulators wins 10% on an isolated layer but loses end to end: six-row granularity drops a
100-row layer from 48 tasks to 17, so the tail idles a third of the threads.
Prefetching the weight bank 16 input channels ahead (`_mm_prefetch` at `wb + (c+16)*64`) is
neutral: four paired rounds put the layer at 6.14 ms without it and 6.19 ms with it, so the
L1/L2 prefetcher already covers that stream. Folding the input broadcast into the FMA
(`vfmadd231ps zmm, zmm, dword [x]{1to16}`, worth 21% in AMD's DGEMM write-up) does not
transfer: one broadcast feeds four FMAs here, so folding it would turn one load into four.
The assembly already folds 565 of 2052 FMAs and leaves the rest in registers on purpose.
That leaves 24 accumulators + 4 weight vectors + 1 broadcast in 32 zmm registers, which is
why the ic loop cannot be unrolled and why the layer sits at ~89% of the all-core peak
(a pure 8x3 GEMM microkernel measures 91% on the same core).

#### `PPDL_CPU_BF16`: 1.55x on the 3x3 layers, not usable

`vdpbf16ps` doubles the MAC rate, so the 3x3 layers got a second kernel: the input is packed
once per layer into `(2c, 2c+1)` bf16 pairs (`vcvtneps2bf16`, 16 pairs per instruction) and
the inner loop does 16 accumulators of 32 lanes. Measured 6.94 -> 4.50 ms on
100x100x256 k3, 7.58 -> 4.01 on 50x50x512, 11.9 -> 5.6 on 25x25x1024: **1.55-2.1x**, and 11%
end to end (188 -> 169 ms) once the gate stops it from applying to layers where the packing
pass cannot be amortised (1x1 projections read their input once — bf16 makes them 1.5x
*slower*; 16- and 32-channel stems likewise; there the pass costs more than the wider MAC
buys). The gate is `k >= 3 && ic >= 96 && oc >= 64`.

It is off by default because it does not hold the numeric line: against the CUDA reference
`logits` moves by 5.3e0 (rel 0.5) and `rel` by 59 (cos 0.586). 8 mantissa bits are enough to
change which 300 anchors the encoder's top-k selects, so the outputs are a different — not
a slightly different — detection set. `boxes` (0.89) and `rel` (cos 0.59) show it; `roor`
(2.7e-3) and `warp` (6.7e-3) still agree, which is exactly the trap. A layer-level test
(`bf16_tracks_f32`) covers the kernel itself at 3.5e-3.`

