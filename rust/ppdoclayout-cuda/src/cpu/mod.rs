//! CPU executor for the PP-DocLayout V4 graph.
//!
//! Tensors are NHWC f32 throughout: every kernel writes the channel-major-within-pixel
//! layout the next one wants, so no transposes or blocked-layout conversions exist in
//! the pipeline. Weights are repacked once at load time into block layouts the kernels
//! read sequentially.

pub mod conv;
pub mod dw;
pub mod net;
pub mod pool;
pub mod tensor;

pub use conv::{Act, PackedConv};
pub use dw::PackedDw;
pub use net::CpuNet;
pub use tensor::Tensor;
