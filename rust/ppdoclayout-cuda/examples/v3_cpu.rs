//! V3 detections from the CPU executor: run, time, write dets.
//!
//!   cargo run --release --example v3_cpu -- -m model.gguf -i in.bin -o out_dir [--bench N]

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result};
use ppdoclayout_cuda::cpu::net::CpuNet;
use ppdoclayout_cuda::post;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let mut model: Option<PathBuf> = None;
    let mut input: Option<PathBuf> = None;
    let mut out = PathBuf::from("dump_v3_cpu");
    let (mut ori_h, mut ori_w) = (800usize, 800usize);
    let mut bench = 0usize;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "-m" => {
                model = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "-i" => {
                input = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "-o" => {
                out = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--ori-h" => {
                ori_h = args[i + 1].parse()?;
                i += 2;
            }
            "--ori-w" => {
                ori_w = args[i + 1].parse()?;
                i += 2;
            }
            "--bench" => {
                bench = args[i + 1].parse()?;
                i += 2;
            }
            other => anyhow::bail!("unknown arg {other}"),
        }
    }
    let model = model.context("missing -m")?;
    let input = input.context("missing -i")?;
    let raw = std::fs::read(&input)?;
    let img: Vec<f32> = raw
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    anyhow::ensure!(img.len() == 3 * 800 * 800, "input must be 3x800x800 f32");

    let t = Instant::now();
    let net = CpuNet::load(&model)?;
    let load = t.elapsed().as_secs_f64() * 1000.0;

    let t = Instant::now();
    let o = net.forward(&img)?;
    let first = t.elapsed().as_secs_f64() * 1000.0;

    let t = Instant::now();
    let dets = post::run_v3_data(&o.logits, &o.boxes, &o.rel, ori_h, ori_w);
    let post_ms = t.elapsed().as_secs_f64() * 1000.0;

    let mut ms = Vec::new();
    for _ in 0..bench {
        let t = Instant::now();
        let _ = net.forward(&img)?;
        ms.push(t.elapsed().as_secs_f64() * 1000.0);
    }
    if !ms.is_empty() {
        let mean = ms.iter().sum::<f64>() / ms.len() as f64;
        println!(
            "cpu_ms mean={mean:.2} n={bench} (min {:.2})",
            ms.iter().cloned().fold(f64::MAX, f64::min)
        );
    }

    std::fs::create_dir_all(&out)?;
    let rows = post::v3_rows(&dets);
    let mut bytes = Vec::with_capacity(rows.len() * 4);
    for v in &rows {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(out.join("out0.bin"), &bytes)?;
    println!(
        "v{} load {load:.1} ms  first {first:.1} ms  post {post_ms:.2} ms  dets {}",
        net.version,
        dets.len()
    );
    Ok(())
}
