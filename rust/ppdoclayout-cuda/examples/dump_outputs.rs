//! Dump the five raw V4 outputs from either backend so they can be diffed.
//!
//!   cargo run --release --example dump_outputs -- --backend cuda -m model.gguf -i in.bin -o out_cuda
//!   cargo run --release --example dump_outputs -- --backend cpu  -m model.gguf -i in.bin -o out_cpu

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result};
use ppdoclayout_cuda::cpu::CpuNet;
use ppdoclayout_cuda::Net;

fn write_f32(p: &Path, v: &[f32]) -> Result<()> {
    let mut bytes = Vec::with_capacity(v.len() * 4);
    for x in v {
        bytes.extend_from_slice(&x.to_le_bytes());
    }
    std::fs::write(p, bytes)?;
    println!("{}  {} floats", p.display(), v.len());
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let mut model: Option<PathBuf> = None;
    let mut input: Option<PathBuf> = None;
    let mut out = PathBuf::from("dump");
    let mut backend = String::from("cuda");
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "-m" | "--model" => {
                model = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "-i" | "--input" => {
                input = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "-o" | "--out" => {
                out = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--backend" => {
                backend = args[i + 1].clone();
                i += 2;
            }
            other => anyhow::bail!("unknown arg {other}"),
        }
    }
    let model = model.context("missing -m")?;
    let input = input.context("missing -i")?;
    std::fs::create_dir_all(&out)?;

    let raw = std::fs::read(&input)?;
    let img: Vec<f32> = raw
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    anyhow::ensure!(img.len() == 3 * 800 * 800, "input must be 3x800x800 f32");

    let t = Instant::now();
    if backend == "cpu" {
        let net = CpuNet::load(&model)?;
        let load = t.elapsed().as_secs_f64() * 1000.0;
        let o = net.forward(&img)?;
        println!(
            "cpu load {load:.1} ms  forward {:.1} ms  logits {} boxes {} rel {} roor {} warp {}",
            t.elapsed().as_secs_f64() * 1000.0 - load,
            o.logits.len(),
            o.boxes.len(),
            o.rel.len(),
            o.roor.len(),
            o.warp.len()
        );
        write_f32(&out.join("logits.bin"), &o.logits)?;
        write_f32(&out.join("boxes.bin"), &o.boxes)?;
        write_f32(&out.join("rel.bin"), &o.rel)?;
        write_f32(&out.join("roor.bin"), &o.roor)?;
        write_f32(&out.join("warp.bin"), &o.warp)?;
        write_f32(&out.join("centers.bin"), &net.warp_centers)?;
    } else {
        let mut net = Net::new(&model, 320_000_000)?;
        net.dump = std::env::var("PPDL_RS_DUMP_DIR").is_ok();
        net.capture_graph(&img)?;
        net.eng.sync()?;
        println!("cuda graph {:.1} ms", t.elapsed().as_secs_f64() * 1000.0);
        if let Ok(d) = std::env::var("PPDL_RS_DUMP_DIR") {
            net.dump_all(std::path::Path::new(&d))?;
            println!("layers -> {d}");
        }
        let o = net.last;
        let v3 = net.version == 3;
        macro_rules! dump {
            ($off:expr, $name:expr) => {{
                let n = match $name {
                    "logits" => 300 * 25,
                    "boxes" => 300 * if v3 { 4 } else { 10 },
                    "rel" => 300 * 300,
                    "roor" => if v3 { 0 } else { 300 * 300 },
                    _ => 0,
                };
                let v = net.eng.arena_view($off, n.max(1))?;
                let mut buf = vec![0f32; n.max(1)];
                net.eng.download_view(&v, &mut buf)?;
                buf.truncate(n);
                write_f32(&out.join(format!("{}.bin", $name)), &buf)?;
            }};
        }
        dump!(o.logits, "logits");
        dump!(o.boxes, "boxes");
        dump!(o.rel, "rel");
        dump!(o.roor, "roor");
        if !v3 {
            // warp: 2500 spatial positions x 89 channels, as in `post::run`.
            let n = 2500 * 89;
            let v = net.eng.arena_view(o.warp, n)?;
            let mut buf = vec![0f32; n];
            net.eng.download_view(&v, &mut buf)?;
            write_f32(&out.join("warp.bin"), &buf)?;
        }
        write_f32(&out.join("centers.bin"), &net.warp_centers)?;
    }
    Ok(())
}

