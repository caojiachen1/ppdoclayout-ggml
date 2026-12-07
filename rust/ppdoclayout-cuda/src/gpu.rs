//! CUDA context, NVRTC-compiled kernels, cuBLAS wrappers and the activation arena.

use std::collections::HashMap;
use std::ffi::CString;
use std::sync::Arc;

use anyhow::{anyhow, Context, Result};
use cudarc::cublas::{self, sys as csys, CudaBlas};
use cudarc::driver::{CudaContext, CudaEvent, CudaFunction, CudaSlice, CudaStream, LaunchConfig};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};

pub const KERNELS: &str = include_str!("kernels.cu");

pub const ACT_NONE: i32 = 0;
pub const ACT_RELU: i32 = 1;
pub const ACT_SILU: i32 = 2;
pub const ACT_GELU: i32 = 3;

unsafe fn set_tf32(blas: &CudaBlas, on: bool) {
    let mode = if on {
        csys::cublasMath_t::CUBLAS_TF32_TENSOR_OP_MATH
    } else {
        csys::cublasMath_t::CUBLAS_PEDANTIC_MATH
    };
    let _ = csys::cublasSetMathMode(*blas.handle(), mode);
}

pub struct Engine {    pub ctx: Arc<CudaContext>,
    pub stream: Arc<CudaStream>,
    pub blas: CudaBlas,
    funcs: HashMap<String, CudaFunction>,
    arena: CudaSlice<f32>,
    pub arena_ptr: u64,
    pub used: usize,
    pub cap: usize,
    pub prof: bool,
    pub tf32: u8,
    pub tail_fp32: std::cell::Cell<bool>,
    pub ev: Vec<(String, CudaEvent)>,
}

impl Engine {
    pub fn new(arena_floats: usize) -> Result<Self> {
        let ctx = CudaContext::new(0).context("CudaContext::new")?;
        unsafe { ctx.disable_event_tracking() };
        let stream = ctx.new_stream().context("new_stream")?;
        let blas = CudaBlas::new(stream.clone()).context("CudaBlas")?;
        let tf32: u8 = std::env::var("PPDL_RS_TF32").ok()
            .map(|v| v.parse().unwrap_or(1)).unwrap_or(0);
        unsafe {
            let mode = if tf32 == 1 {
                csys::cublasMath_t::CUBLAS_TF32_TENSOR_OP_MATH
            } else if std::env::var("PPDL_RS_PEDANTIC").map(|v| v != "0").unwrap_or(true) {
                csys::cublasMath_t::CUBLAS_PEDANTIC_MATH
            } else {
                csys::cublasMath_t::CUBLAS_DEFAULT_MATH
            };
            let st = csys::cublasSetMathMode(*blas.handle(), mode);
            if st != csys::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
                return Err(anyhow!("cublasSetMathMode failed: {st:?}"));
            }
            set_tf32(&blas, tf32 == 1);
        }

        let ptx = {
            let t = std::time::Instant::now();
            let opts = CompileOptions {
                arch: Some("sm_120"),
                use_fast_math: Some(false),
                ..Default::default()
            };
            let p = compile_ptx_with_opts(KERNELS, opts).map_err(|e| anyhow!("nvrtc: {e:?}"))?;
            if std::env::var("PPDL_RS_PROF").is_ok() {
                eprintln!("[ppdl] nvrtc compile {:.0} ms ({} bytes src)", t.elapsed().as_secs_f64() * 1000.0, KERNELS.len());
            }
            p
        };
        let module = ctx.load_module(ptx).context("load_module")?;
        if std::env::var("PPDL_RS_PROF").is_ok() {
            eprintln!("[ppdl] module loaded");
        }
        let mut funcs = HashMap::new();
        for name in [
            "k_chw_to_nhwc", "k_bias_act", "k_bias_act2", "k_act", "k_add_inplace", "k_add_out",
            "k_mul_inplace", "k_ln", "k_ln_res", "k_sigmoid", "k_copy", "k_ref_update", "k_upsample2",
            "k_mul_rows", "k_scale",
            "k_pool2", "k_concat2", "k_gather", "k_topk", "k_wg_input", "k_wg_output",
            "k_pad_rb", "k_im2col_s2", "k_im2col_s1", "k_im2col_d", "k_dw5t", "k_dw5v",
            "k_attn", "k_attn2", "k_deform", "k_rel_dir", "k_adj", "k_s2r_finalize", "k_roor",
            "k_up_bilinear", "k_mask_box", "k_split_gp",
            "k_cv3s2p1_relu", "k_cv2s1p0_relu", "k_cv3s2p1_silu", "k_cv3s1p1_d2_relu",
            "k_cv3s1p1_d4_relu", "k_cv3s1p1_d1_none", "k_dw3s2p1_none", "k_dw5s1p2_relu",
        ] {
            let f = module.load_function(name).map_err(|e| anyhow!("missing kernel {name}: {e:?}"))?;
            funcs.insert(name.to_string(), f);
        }

        let arena = stream.alloc_zeros::<f32>(arena_floats).context("arena alloc")?;
        let arena_ptr = {
            use cudarc::driver::DevicePtr;
            let (p, _g) = arena.device_ptr(&stream);
            p
        };

        Ok(Engine { ctx, stream, blas, funcs, arena, arena_ptr, used: 0, cap: arena_floats,
                    prof: std::env::var("PPDL_RS_PROF").is_ok(), tf32,
                    tail_fp32: std::cell::Cell::new(false), ev: Vec::new() })
    }

    pub fn mark(&mut self, tag: &str) {
        if !self.prof { return; }
        let e = self.ctx.new_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
        e.record(&self.stream).unwrap();
        self.ev.push((tag.to_string(), e));
    }

    pub fn prof_report(&self) {
        let n = self.ev.len();
        for i in 1..n {
            let (ref a, ref ea) = self.ev[i - 1];
            let (ref b, ref eb) = self.ev[i];
            let ms = ea.elapsed_ms(eb).unwrap_or(-1.0);
            println!("  {:28} {:7.3} ms", format!("{a}>{b}"), ms);
        }
    }

    pub fn func(&self, name: &str) -> Result<&CudaFunction> {
        self.funcs.get(name).ok_or_else(|| anyhow!("unknown kernel {name}"))
    }

    pub fn reset(&mut self) {
        self.used = 0;
    }

    pub fn alloc(&mut self, n: usize) -> usize {
        let off = self.used;
        self.used += n;
        assert!(self.used <= self.cap, "arena overflow: {} > {}", self.used, self.cap);
        off
    }

    #[inline]
    pub fn ptr(&self, off: usize) -> u64 {
        self.arena_ptr + (off as u64) * 4
    }

    pub fn sync(&self) -> Result<()> {
        self.stream.synchronize().map_err(|e| anyhow!("sync: {e:?}"))
    }

    pub fn upload(&self, data: &[f32]) -> Result<CudaSlice<f32>> {
        let mut d = self.stream.alloc_zeros::<f32>(data.len())?;
        self.stream.memcpy_htod(data, &mut d)?;
        Ok(d)
    }

    pub fn download(&self, src: &CudaSlice<f32>, dst: &mut [f32]) -> Result<()> {
        self.stream.memcpy_dtoh(src, dst)?;
        self.stream.synchronize()?;
        Ok(())
    }

    pub fn arena_view(&self, off: usize, n: usize) -> Result<cudarc::driver::CudaView<'_, f32>> {
        Ok(self.arena.slice(off..off + n))
    }

    pub fn download_view(&self, src: &cudarc::driver::CudaView<'_, f32>, dst: &mut [f32]) -> Result<()> {
        self.stream.memcpy_dtoh(src, dst)?;
        self.stream.synchronize()?;
        Ok(())
    }

    // ------------------------------------------------------------ GEMMs

    /// C[m,n] = A[m,k] * B[k,n], all row-major.
    fn tf32_on(&self, planes: bool) -> bool {
        match self.tf32 {
            1 => true,
            2 => planes,
            3 | 4 => !self.tail_fp32.get(),
            _ => false,
        }
    }

    pub fn gemm_rn(&self, m: i32, n: i32, k: i32, a: u64, b: u64, c: u64, beta: f32) -> Result<()> {
        if self.tf32 >= 2 { unsafe { set_tf32(&self.blas, self.tf32_on(false)) }; }
        let alpha = 1.0f32;
        unsafe {
            cublas::result::sgemm(
                *self.blas.handle(),
                csys::cublasOperation_t::CUBLAS_OP_N,
                csys::cublasOperation_t::CUBLAS_OP_N,
                n, m, k,
                &alpha,
                b as *const f32, n,
                a as *const f32, k,
                &beta,
                c as *mut f32, n,
            )?;
        }
        Ok(())
    }

    /// C[m,n] = Q[m,k] * K[n,k]^T (row-major), used for score matrices.
    pub fn gemm_kq(&self, m: i32, n: i32, k: i32, q: u64, kk: u64, c: u64) -> Result<()> {
        let alpha = 1.0f32;
        let beta = 0.0f32;
        unsafe {
            cublas::result::sgemm(
                *self.blas.handle(),
                csys::cublasOperation_t::CUBLAS_OP_T,
                csys::cublasOperation_t::CUBLAS_OP_N,
                m, n, k,
                &alpha,
                q as *const f32, k,
                kk as *const f32, k,
                &beta,
                c as *mut f32, m,
            )?;
        }
        Ok(())
    }

    /// Batched per-plane GEMM for Winograd: C[t,oc] = sum_ic X[t,ic] * W[ic,oc].
    /// W [IC][OC], X [T][IC], C [T][OC]; all row-major, one batch per transform plane.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_planes(&self, batch: i32, t: i32, oc: i32, ic: i32,
                       w: u64, w_stride: i64, x: u64, x_stride: i64,
                       c: u64, c_stride: i64, beta: f32) -> Result<()> {
        if self.tf32 >= 2 { unsafe { set_tf32(&self.blas, self.tf32_on(true)) }; }
        let alpha = 1.0f32;
        unsafe {
            cublas::result::sgemm_strided_batched(
                *self.blas.handle(),
                csys::cublasOperation_t::CUBLAS_OP_N,
                csys::cublasOperation_t::CUBLAS_OP_N,
                oc, t, ic,
                &alpha,
                w as *const f32, oc, w_stride,
                x as *const f32, ic, x_stride,
                &beta,
                c as *mut f32, oc, c_stride,
                batch,
            )?;
        }
        Ok(())
    }
}

#[macro_export]
macro_rules! klaunch {
    ($eng:expr, $name:expr, $grid:expr, $block:expr, $sh:expr $(, $arg:expr)* $(,)?) => {{
        (|| -> anyhow::Result<()> {
            let f = $eng.func($name)?;
            let cfg = cudarc::driver::LaunchConfig { grid_dim: $grid, block_dim: $block, shared_mem_bytes: $sh };
            unsafe {
                $eng.stream.launch_builder(f)
                    $( .arg(&$arg) )*
                    .launch(cfg)?;
            }
            Ok(())
        })()
    }};
}
