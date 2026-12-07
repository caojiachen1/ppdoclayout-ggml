# ppdoclayout-cuda

Native Rust engine for PP-DocLayoutV3 and PP-DocLayoutV4 — no ggml, no ONNX Runtime.

The graph is built from the checkpoint itself and runs either as NVRTC-compiled CUDA
kernels plus cuBLAS GEMMs (captured into a single CUDA graph) or as AVX-512 CPU kernels.
The revision is detected from the weight names, and all three weight containers are read
directly: `.gguf`, `.safetensors`, `.onnx`.

## Requirements

- GPU path: CUDA 13.x driver and an sm_120 device (RTX 50 series — the compile target is
  hardcoded in `gpu.rs`). Kernels are compiled at startup, so `nvrtc64_*.dll` has to be
  reachable
- CPU path: no CUDA at all, an AVX-512 capable CPU
- Stable Rust (edition 2021), `cudarc 0.19`

## Build

```sh
RUSTFLAGS="-C target-cpu=native" cargo build --release
```

The flag is not optional for the CPU executor: its AVX-512 intrinsics only inline into a
function that has the same target features, and a build without them turns every intrinsic
into an out-of-line call — 4377 ms for the graph against 176 ms with them. `CpuNet::load`
warns when the binary was built without AVX-512, so a degraded build cannot ship quietly.
Consumers have to set the flag in their own `.cargo/config.toml`; this crate is pulled as a
git dependency, and Cargo ignores a dependency's build configuration.

## Run

```bat
rem V4, run from the repository root
rust\ppdoclayout-cuda\target\release\ppdl-rs.exe -m models\PP-DocLayoutV4-f32.gguf ^
  -i bench\in800.bin -o bench\rs_out --bench 30 --thr 0.02 --graph
```

Flags: `--bench N` (iterations), `--thr`, `--ori-h`, `--ori-w`, `--graph` (capture/replay),
`--stages` (per-stage timing), `--opbench` (single-op timing, V4), `--gemmtest` (cuBLAS
ceilings), `--enq` (enqueue only).

V3 checkpoints go through the same loader; the example binaries are the quickest way to run
them:

```sh
cargo run --release --example v3_cpu  -- -m <v3.gguf> -i <3x800x800.bin> -o out_v3 --bench 10
cargo run --release --example v3_dets -- -m <v3.gguf> -i <3x800x800.bin> -o out_v3
cargo run --release --example dump_outputs -- -m <weights> -i <3x800x800.bin> -o dump --backend cpu
```

Environment: `PPDL_RS_TF32=0..4`, `PPDL_RS_PROF=1`, `PPDL_RS_DUMP=1`, `PPDL_RS_E2E=1`,
`PPDL_RS_POSTPROF=1`; CPU executor: `PPDL_CPU_THREADS` (defaults to `hardware_concurrency`),
`PPDL_BANDS`, `PPDL_CPU_PROF=1`.

## Weight formats

`src/weights.rs` reads all three containers into one tensor table, so the kernels never see
where the bytes came from. Inference is identical because every layer is repacked into the
same bank from the same f32 values.

| file | how it is read | tensor parity | output parity |
| --- | --- | --- | --- |
| `.gguf` | mmap, batch norm already folded at conversion time | reference | reference |
| `.safetensors` | mmap + header decode, names mapped by the converter's rename table, BN folded at load in f64 | 522/522 bit-identical | `rel_l2 = 0` on all five outputs |
| `.onnx` | protobuf graph decode, BN folded at load, fused branches kept fused | 464/464 bit-identical, the 12 fused blocks match the checkpoint's two branches summed | `rel_l2 <= 1.6e-06` |

The official `.onnx` is a Paddle deploy graph rather than a tensor list: 6759 nodes, no
initializers (weights sit in unnamed `Constant` nodes), 122 `MatMul`, 98 unfolded
`BatchNormalization` nodes and six post-processed outputs. `src/onnx.rs` decodes the
protobuf wire format directly, follows the constant sub-graphs the exporter left behind
(`Identity`, `Slice`, `Reshape`, `Concat`), folds every convolution with the batch norm that
follows it, and takes each bias from either the norm or the separate `Add` the export wrote
instead. Twelve bottleneck blocks are two parallel convolutions in the checkpoint but a
single fused 3x3 in the graph; the engine keeps the graph's form and reproduces the export.

Paddle names tensors `conv2d.37.0`, which says nothing about where a weight belongs, so
`src/onnx_map.tsv` records the correspondence and `scripts/onnx_map.py` derives it. Because
the export folded twelve 1x1 branches into their 3x3 neighbours, the ONNX path cannot be
bit-identical to the checkpoint: the fused weights differ by ~6e-08 relative, which carries
through to 1.6e-06 on the logits. Loading costs ~160 ms more than the GGUF path (weights are
decoded and repacked instead of mapped); forward time is unchanged.

## Layout

- `weights.rs` — format-independent tensor table: GGUF, safetensors (rename + BN folding),
  ONNX (graph decode, folded pairs, name table)
- `gpu.rs` — context/stream/cuBLAS, NVRTC kernel registry (sm_120), arena, GEMM helpers,
  CUDA graph capture and replay
- `kernels.cu` — attention (tiled flash), im2col (stride-2 / dilated), depthwise, Winograd
  transforms, top-k, bias/act, concat/add
- `model.rs` — weight layout, conv/linear/Winograd/im2col paths, HG block, CSP, MHA,
  `forward`, op bench
- `post.rs` — decode and postprocess for both revisions: V4 quads, order graph and warp
  parameters; V3 masks, boxes and vote-based ordering
- `cpu/` — the AVX-512 executor (`CpuNet`, packed conv/depthwise kernels, row-band thread
  pool)

## Numerics

CUDA against the C++ ggml backend on the same input (V4, 800x800): 154 detections on both
sides, nearest-centre distance median 0.00012 px / max 0.00166 px, score max diff 1.0e-5,
identical classes, top-1 score 0.9931891 on both. The residual comes from GEMM accumulation
order only.

5 of those 154 rows differ in the `order` column by ±1 (adjacent swaps): `roor` differs by
up to 2.3e-3 between the backends and cycle removal compares edge weights with a strict
`<`, so two near-tied edges of a cycle can drop differently. Matching bit for bit would mean
giving up cuBLAS. Runs of this crate are bit-reproducible (4 runs, identical `dets.bin`).

CPU against CUDA, layer by layer (`dump_outputs --backend cuda` vs `--backend cpu`):
backbone/FPN/decoder agree to float rounding, the five graph outputs differ by at most
2.1e-3 (`rel`), 1.0e-3 (`roor`), 3.0e-4 (`logits`), 4.8e-4 (`warp`) and 2.1e-5 (`boxes`);
every output has cosine similarity 1.000000 and `centers` is bit-identical. Nothing is
quantised — both sides run FP32.

`PPDL_RS_TF32=1` is faster but not a drop-in: cuBLAS picks different kernels run to run, so
the detection count drifts and boxes move by up to ~8 px. It is off by default.

## Performance

800×800 input, RTX 5080 for the CUDA rows, Ryzen 7 9800X3D for the CPU ones:

| Path | V3 | V4 |
| --- | --- | --- |
| CUDA, graph only | 10.5 ms | 11.9 ms |
| CPU, 16 threads (`forward`) | 215 ms | ~199 ms |

End to end on CUDA adds ~1.7 ms of host postprocess plus the H2D copy (V3 measures
~12.5 ms total).

The CPU executor is ahead of ONNX Runtime on the same input (~200 ms against ~206 ms with
ORT's default 8 threads), and it holds up better on a busy desktop: it runs a ~224-operator
graph instead of ORT's 1478 nodes, so there are far fewer barriers to be descheduled at.

CUDA memory: the activation arena is reserved up front (1.28 GB, against a measured ~944 MB
peak for V4), so the process holds ~1.6 GB of VRAM. A per-frame bump allocator with no
lifetime reuse is what forces the reservation to cover the sum of all intermediates rather
than the simultaneous peak.

Cold start pays one NVRTC compile of `kernels.cu` (~75 ms) plus the JIT to SASS; the arena
allocation and weight upload dominate load time otherwise.

## License

MIT.
