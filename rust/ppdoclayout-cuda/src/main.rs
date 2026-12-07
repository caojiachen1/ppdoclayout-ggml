use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result};
use ppdoclayout_cuda::Net;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let mut model = None;
    let mut input = None;
    let mut out_dir = PathBuf::from("out");
    let mut bench = 10usize;
    let mut ori_h = 800usize;
    let mut ori_w = 800usize;
    let mut thr = 0.2f32;
    let mut gemmtest = false;
    let mut enq = false;
    let mut use_graph = false;
    let mut stages = false;
    let mut opbench = false;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "-m" | "--model" => { model = Some(PathBuf::from(&args[i + 1])); i += 2; }
            "-i" | "--input" => { input = Some(PathBuf::from(&args[i + 1])); i += 2; }
            "-o" | "--out" => { out_dir = PathBuf::from(&args[i + 1]); i += 2; }
            "--bench" => { bench = args[i + 1].parse()?; i += 2; }
            "--ori-h" => { ori_h = args[i + 1].parse()?; i += 2; }
            "--ori-w" => { ori_w = args[i + 1].parse()?; i += 2; }
            "--thr" => { thr = args[i + 1].parse()?; i += 2; }
            "--gemmtest" => { gemmtest = true; i += 1; }
            "--enq" => { enq = true; i += 1; }
            "--graph" => { use_graph = true; i += 1; }
            "--stages" => { stages = true; i += 1; }
            "--opbench" => { opbench = true; i += 1; }
            other => anyhow::bail!("unknown arg {other}"),
        }
    }
    let model = model.context("missing -m")?;
    if gemmtest {
        let mut net = Net::new(&model, 64_000_000)?;
        let shapes = [
            (13125i32, 256i32, 256i32),
            (10000, 256, 256),
            (2500, 512, 1664),
            (2500, 512, 512),
            (2500, 192, 512),
            (625, 1024, 3328),
            (300, 256, 256),
        ];
        for &(m, n, k) in &shapes {
            let a = net.eng.alloc((m * k) as usize);
            let b = net.eng.alloc((k * n) as usize);
            let c = net.eng.alloc((m * n) as usize);
            for _ in 0..20 { net.eng.gemm_rn(m, n, k, net.eng.ptr(a), net.eng.ptr(b), net.eng.ptr(c), 0.0)?; }
            net.eng.sync()?;
            let t = std::time::Instant::now();
            let it = 100;
            for _ in 0..it { net.eng.gemm_rn(m, n, k, net.eng.ptr(a), net.eng.ptr(b), net.eng.ptr(c), 0.0)?; }
            net.eng.sync()?;
            let ms = t.elapsed().as_secs_f64() * 1000.0 / it as f64;
            println!("gemm {m}x{n}x{k}: {ms:.4} ms  {:.2} TFLOPS", 2.0 * (m as f64) * (n as f64) * (k as f64) / (ms * 1e-3) / 1e12);
        }
        // fp16 tensor-core throughput, f32 accumulate
        {
            use cudarc::cublas::{Gemm, GemmConfig};
            use cudarc::cublas::sys as cs;
            use half::f16;
            let (m, n, k) = (2500i32, 256i32, 256i32);
            let a = net.eng.stream.alloc_zeros::<f16>((m * k) as usize)?;
            let b = net.eng.stream.alloc_zeros::<f16>((k * n) as usize)?;
            let mut c = net.eng.stream.alloc_zeros::<f16>((m * n) as usize)?;
            let cfg = GemmConfig {
                transa: cs::cublasOperation_t::CUBLAS_OP_N,
                transb: cs::cublasOperation_t::CUBLAS_OP_N,
                m: n, n: m, k,
                alpha: f16::from_f32(1.0), lda: n, ldb: k, beta: f16::from_f32(0.0), ldc: n,
            };
            for _ in 0..20 { unsafe { net.eng.blas.gemm(cfg, &b, &a, &mut c)? }; }
            net.eng.sync()?;
            let t = std::time::Instant::now();
            let it = 200;
            for _ in 0..it { unsafe { net.eng.blas.gemm(cfg, &b, &a, &mut c)? }; }
            net.eng.sync()?;
            let ms = t.elapsed().as_secs_f64() * 1000.0 / it as f64;
            println!("hgemm {m}x{n}x{k}: {ms:.4} ms  {:.2} TFLOPS(f16)", 2.0 * (m as f64) * (n as f64) * (k as f64) / (ms * 1e-3) / 1e12);
        }
        return Ok(());
    }

    if opbench {
        let mut net = Net::new(&model, 320_000_000)?;
        let ops = [
            ("stem1", 800usize, 800usize), ("stem2a", 400, 400), ("stem2b", 400, 400), ("stem3", 400, 400), ("stem4", 200, 200),
            ("st0.b0.l0", 200, 200), ("st0.b0.agg0", 200, 200),
            ("st1.ds", 200, 200), ("st1.b0.l0", 100, 100), ("st1.b0.agg0", 100, 100),
            ("st2.ds", 100, 100), ("st2.b0.l0.c1", 50, 50), ("st2.b0.l0.c2", 50, 50),
            ("st2.b0.agg0", 50, 50), ("st3.b0.l0.c1", 25, 25), ("st3.b0.agg0", 25, 25),
            ("enc_in0", 100, 100), ("fpn1.c1", 100, 100), ("fpn1.bn0.c1", 100, 100),
            ("fpn1.bn0.c2", 100, 100), ("pand0", 100, 100), ("pand1", 50, 50),
            ("dfm.0", 50, 50), ("dfm.2", 50, 50), ("dfm.4", 50, 50), ("dfm.6", 50, 50),
        ];
        for (name, w, h) in ops {
            let (ms, ic, oc, k) = net.bench_op(name, w, h, 20)?;
            let gf = 2.0 * (w * h) as f64 * (ic * oc * k * k) as f64 / 1e9;
            println!("{name:16} {w}x{h} ic{ic} oc{oc} k{k}  {ms:7.3} ms  {:.1} GF  {:.1} TF", gf, gf / ms);
        }
        return Ok(());
    }

    let input = input.context("missing -i")?;
    let raw = std::fs::read(&input)?;    let img: Vec<f32> = raw.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
    anyhow::ensure!(img.len() == 3 * 800 * 800, "input must be 3x800x800 f32");

    let mut net = Net::new(&model, 320_000_000)?;
    let v3 = net.version == 3;
    if v3 && opbench {
        anyhow::bail!("--opbench times the V4 head layout; point it at V4 weights");
    }

    for _ in 0..3 {
        net.forward(&img)?;
    }
    net.eng.sync()?;

    if stages {
        let tags = ["stem1", "st0", "st1", "st2", "st3", "backbone",
                    "fpn0", "fpn1", "pan0", "pan1",
                    "encoder", "seq", "d0sa", "d0ca", "d0ffn", "dec5", "warp"];
        let mut prev = 0.0;
        for tag in tags {
            net.stop = Some(tag.to_string());
            net.graph = None;
            net.capture_graph(&img)?;
            let it = 20;
            let t = Instant::now();
            for _ in 0..it { net.replay()?; }
            net.eng.sync()?;
            let ms = t.elapsed().as_secs_f64() * 1000.0 / it as f64;
            println!("{tag:9} cumulative {ms:6.2} ms   delta {:6.2} ms", ms - prev);
            prev = ms;
        }
        net.stop = None;
        return Ok(());
    }
    if enq {
        let it = 20;
        let t = Instant::now();
        for _ in 0..it { net.forward(&img)?; }
        let e = t.elapsed().as_secs_f64() * 1000.0 / it as f64;
        let t2 = Instant::now();
        net.eng.sync()?;
        let s = t2.elapsed().as_secs_f64() * 1000.0;
        println!("enqueue {e:.2} ms/iter, drain {s:.2} ms");
        return Ok(());
    }
    let mut times = Vec::new();
    if std::env::var("PPDL_RS_E2E").is_ok() {
        net.capture_graph(&img)?;
        let mut ts = Vec::new();
        for _ in 0..bench {
            let t = Instant::now();
            net.set_input(&img)?;
            net.replay()?;
            net.eng.sync()?;
            let _ = ppdoclayout_cuda::post::run(&mut net, &out_dir, ori_h, ori_w, thr, false);
            ts.push(t.elapsed().as_secs_f64() * 1000.0);
        }
        ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let m = ts.iter().sum::<f64>() / ts.len() as f64;
        println!("e2e mean {m:.2} ms  min {:.2}  p50 {:.2}  max {:.2}",
                 ts[0], ts[ts.len() / 2], ts[ts.len() - 1]);
        return Ok(());
    }
    if use_graph {
        net.capture_graph(&img)?;
        for _ in 0..bench {
            let t = Instant::now();
            net.replay()?;
            net.eng.sync()?;
            times.push(t.elapsed().as_secs_f64() * 1000.0);
        }
    } else {
    for _ in 0..bench {
        let t = Instant::now();
        net.forward(&img)?;
        net.eng.sync()?;
        times.push(t.elapsed().as_secs_f64() * 1000.0);
    }
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mean = times.iter().sum::<f64>() / times.len() as f64;
    println!("forward mean {mean:.2} ms  min {:.2}  p50 {:.2}  max {:.2}",
             times[0], times[times.len() / 2], times[times.len() - 1]);

    let o = net.last;
    if net.prof {
        net.eng.sync()?;
        if use_graph { net.replay()?; net.eng.sync()?; }
        net.eng.prof_report();
    }
    if net.dump {
        let dir = out_dir.join("dump_rs");
        std::fs::create_dir_all(&dir).ok();
        let mut meta = String::new();
        let dumps = net.dumps.clone();
        for (name, off, shape) in dumps {
            let n = shape[0] * shape[1] * shape[2];
            let mut v = vec![0.0f32; n];
            {
                let view = net.eng.arena_view(off, n)?;
                net.eng.download_view(&view, &mut v)?;
            }
            let mut bytes = Vec::with_capacity(n * 4);
            for x in v { bytes.extend_from_slice(&x.to_le_bytes()); }
            std::fs::write(dir.join(format!("{name}.bin")), bytes)?;
            meta.push_str(&format!("{name} {} {} {}\n", shape[0], shape[1], shape[2]));
        }
        std::fs::write(dir.join("meta.txt"), meta)?;
    }
    let dump = |name: &str, off: usize, n: usize| -> Result<()> {
        let mut v = vec![0.0f32; n];
        {
            let view = net.eng.arena_view(off, n)?;
            net.eng.download_view(&view, &mut v)?;
        }
        let mut bytes = Vec::with_capacity(n * 4);
        for x in v { bytes.extend_from_slice(&x.to_le_bytes()); }
        std::fs::create_dir_all(&out_dir).ok();
        std::fs::write(out_dir.join(name), bytes)?;
        Ok(())
    };
    dump("logits.bin", o.logits, 300 * 25)?;
    if v3 {
        // V3 boxes are the four mask-derived fields; there is no warp head.
        dump("boxes.bin", o.boxes, 300 * 4)?;
        dump("rel.bin", o.rel, 300 * 300)?;
        let dets = ppdoclayout_cuda::post::run_v3(&mut net, ori_h, ori_w)?;
        let rows = ppdoclayout_cuda::post::v3_rows(&dets);
        let mut bytes = Vec::with_capacity(rows.len() * 4);
        for x in &rows {
            bytes.extend_from_slice(&x.to_le_bytes());
        }
        std::fs::create_dir_all(&out_dir).ok();
        std::fs::write(out_dir.join("out0.bin"), bytes)?;
        println!("dets {}", dets.len());
        return Ok(());
    }
    dump("boxes.bin", o.boxes, 300 * 10)?;
    dump("rel.bin", o.rel, 300 * 300)?;
    dump("roor.bin", o.roor, 300 * 300)?;
    dump("warp.bin", o.warp, 2500 * 89)?;

    match ppdoclayout_cuda::post::run(&mut net, &out_dir, ori_h, ori_w, thr, true) {
        Ok(o) => println!("dets {}", o.dets.len()),
        Err(e) => println!("postprocess skipped: {e:?}"),
    }
    Ok(())
}

