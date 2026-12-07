pub mod cpu;
pub mod weights;
pub mod gpu;
pub mod model;
pub mod onnx;
pub mod post;

pub use model::{Net, Outputs};

/// Weight files the tests open: `PPDL_TEST_WEIGHTS` when set, otherwise the `models/`
/// directory at the repository root.
#[cfg(test)]
pub(crate) fn test_weights(name: &str) -> std::path::PathBuf {
    match std::env::var_os("PPDL_TEST_WEIGHTS") {
        Some(dir) => std::path::PathBuf::from(dir).join(name),
        None => std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../models")
            .join(name),
    }
}
