//! V4 postprocess: top-300 decode, ROOR cycle removal, reading-order recovery.

use std::path::Path;

use anyhow::Result;

use crate::model::{NC, NQ, NTOK};
use crate::Net;

const PPDL_V4_DET_FIELDS: usize = 11;

/// One decoded V4 detection, in original-image pixel coordinates.
#[derive(Clone, Copy, Debug)]
pub struct V4Det {
    pub cls_id: u32,
    pub score: f32,
    pub quad: [[f32; 2]; 4],
    pub order: u32,
}

/// Decode result: detections sorted by reading order plus the warp parameters.
pub struct PostOut {
    pub dets: Vec<V4Det>,
    pub warp: [f32; 5],
}

#[derive(Clone, Copy)]
struct Edge {
    i: i32,
    j: i32,
    w: f32,
}

#[derive(Clone, Copy, Default)]
struct Det {
    q: usize,
    c: usize,
    score: f32,
    quad: [f32; 8],
    xmin: f32,
    xmax: f32,
    ymin: f32,
    ymax: f32,
    order: i32,
}

fn quad_area(q: &[f32; 8]) -> f32 {
    let mut a = 0.0f32;
    for i in 0..4 {
        let j = (i + 1) % 4;
        a += q[2 * i] * q[2 * j + 1] - q[2 * j] * q[2 * i + 1];
    }
    a.abs() * 0.5
}

fn find_cycle_dfs(u: usize, g: &Vec<Vec<usize>>, vis: &mut [bool], rec: &mut [bool],
                  path: &mut Vec<usize>, out: &mut Vec<usize>) -> bool {
    vis[u] = true;
    rec[u] = true;
    path.push(u);
    for &v in &g[u] {
        if !vis[v] {
            if find_cycle_dfs(v, g, vis, rec, path, out) {
                return true;
            }
        } else if rec[v] {
            let at = path.iter().position(|&x| x == v).unwrap();
            out.extend_from_slice(&path[at..]);
            return true;
        }
    }
    path.pop();
    rec[u] = false;
    false
}

fn find_cycle(n: usize, edges: &[Edge], g: &mut Vec<Vec<usize>>, vis: &mut [bool],
              rec: &mut [bool], path: &mut Vec<usize>) -> Option<Vec<usize>> {
    for v in g.iter_mut() {
        v.clear();
    }
    for e in edges {
        g[e.i as usize].push(e.j as usize);
    }
    vis.fill(false);
    rec.fill(false);
    for i in 0..n {
        if !vis[i] {
            path.clear();
            let mut cyc = Vec::new();
            if find_cycle_dfs(i, g, vis, rec, path, &mut cyc) {
                return Some(cyc);
            }
        }
    }
    None
}

fn remove_cycles(n: usize, mut edges: Vec<Edge>) -> Vec<Edge> {
    let mut g: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut vis = vec![false; n];
    let mut rec = vec![false; n];
    let mut path: Vec<usize> = Vec::with_capacity(n);
    while let Some(cyc) = find_cycle(n, &edges, &mut g, &mut vis, &mut rec, &mut path) {
        let mut min_pos: Option<usize> = None;
        let mut min_w = f32::MAX;
        for k in 0..cyc.len() {
            let a = cyc[k] as i32;
            let b = cyc[(k + 1) % cyc.len()] as i32;
            for (p, e) in edges.iter().enumerate() {
                if e.i == a && e.j == b && e.w < min_w {
                    min_w = e.w;
                    min_pos = Some(p);
                }
            }
        }
        match min_pos {
            Some(p) => { edges.remove(p); }
            None => break,
        }
    }
    edges
}

fn components(n: usize, edges: &[Edge]) -> Vec<Vec<usize>> {
    let mut par: Vec<usize> = (0..n).collect();
    fn find(par: &mut Vec<usize>, mut x: usize) -> usize {
        while par[x] != x {
            par[x] = par[par[x]];
            x = par[x];
        }
        x
    }
    for e in edges {
        let a = find(&mut par, e.i as usize);
        let b = find(&mut par, e.j as usize);
        if a != b {
            par[a] = b;
        }
    }
    let mut root_idx = vec![-1i32; n];
    let mut comps: Vec<Vec<usize>> = Vec::new();
    for i in 0..n {
        let r = find(&mut par, i);
        if root_idx[r] < 0 {
            root_idx[r] = comps.len() as i32;
            comps.push(Vec::new());
        }
        comps[root_idx[r] as usize].push(i);
    }
    comps
}

fn topo_sort(n: usize, edges: &[(i32, i32)], rel: &[f32]) -> Vec<usize> {
    let pr = std::env::var("PPDL_RS_POSTPROF").is_ok();
    let mut min_gap = f32::MAX;
    let mut indeg = vec![0usize; n];
    let mut g = vec![Vec::new(); n];
    for &(a, b) in edges {
        g[a as usize].push(b as usize);
        indeg[b as usize] += 1;
    }
    let mut cand: Vec<usize> = (0..n).filter(|&i| indeg[i] == 0).collect();
    let mut out = Vec::with_capacity(n);
    while !cand.is_empty() {
        let mut best = cand[0];
        if cand.len() > 1 {
            let mut best_score = -1.0f32;
            for &c in &cand {
                let mut s = 0.0f32;
                for &o in &cand {
                    if o != c {
                        s += rel[c * n + o];
                    }
                }
                if s > best_score || (s == best_score && c < best) {
                    best_score = s;
                    best = c;
                }
            }
        }
        let pos = cand.iter().position(|&x| x == best).unwrap();
        cand.remove(pos);
        out.push(best);
        for &nb in &g[best] {
            indeg[nb] -= 1;
            if indeg[nb] == 0 {
                cand.push(nb);
            }
        }
        if pr && cand.len() > 1 {
            let mut sv: Vec<f32> = cand.iter().map(|&c| {
                let mut s = 0.0f32;
                for &o in &cand { if o != c { s += rel[c * n + o]; } }
                s
            }).collect();
            sv.sort_by(|a, b| b.partial_cmp(a).unwrap());
            let gap = sv[0] - sv[1];
            if gap < min_gap { min_gap = gap; }
        }
    }
    if pr {
        eprintln!("  topo: n={} min cand gap={:.3e}", n, min_gap);
    }
    out
}

fn order_single(n: usize, roor: &[f32], rel: &[f32]) -> Vec<i32> {
    let pr = std::env::var("PPDL_RS_POSTPROF").is_ok();
    let t0 = std::time::Instant::now();
    let mut edges = Vec::new();
    for i in 0..n {
        for j in 0..n {
            if i != j && roor[i * n + j] > 0.0 {
                edges.push(Edge { i: i as i32, j: j as i32, w: roor[i * n + j] });
            }
        }
    }
    let ne = edges.len();
    let edges = remove_cycles(n, edges);
    if pr {
        eprintln!("  os: n={} edges={}->{} rmcyc={:.2}ms", n, ne, edges.len(),
                  t0.elapsed().as_secs_f64() * 1000.0);
    }
    let comps = components(n, &edges);

    let mut rs = vec![0.0f32; n * n];
    for i in 0..n {
        for j in 0..n {
            if i == j { continue; }
            let v = rel[i * n + j];
            let a = (-v.abs()).exp();
            rs[i * n + j] = if v >= 0.0 { 1.0 / (1.0 + a) } else { a / (1.0 + a) };
        }
    }
    let mut votes = vec![0.0f32; n];
    for j in 0..n {
        let mut s = 0.0f32;
        for i in 0..n {
            s += rs[i * n + j];
        }
        votes[j] = s;
    }

    let mut seqs: Vec<Vec<usize>> = Vec::with_capacity(comps.len());
    for comp in &comps {
        if comp.len() == 1 {
            seqs.push(comp.clone());
            continue;
        }
        let mut comp = comp.clone();
        comp.sort_unstable();
        let m = comp.len();
        let mut old2new = vec![-1i32; n];
        for k in 0..m {
            old2new[comp[k]] = k as i32;
        }
        let mapped: Vec<(i32, i32)> = edges.iter()
            .filter(|e| old2new[e.i as usize] >= 0 && old2new[e.j as usize] >= 0)
            .map(|e| (old2new[e.i as usize], old2new[e.j as usize]))
            .collect();
        let mut local = vec![0.0f32; m * m];
        for a in 0..m {
            for b in 0..m {
                local[a * m + b] = rs[comp[a] * n + comp[b]];
            }
        }
        let lo = topo_sort(m, &mapped, &local);
        seqs.push(lo.iter().map(|&k| comp[k]).collect());
    }

    let mut avg: Vec<(f32, usize)> = comps.iter().enumerate().map(|(ci, c)| {
        let s: f32 = c.iter().map(|&v| votes[v]).sum();
        (s / c.len() as f32, ci)
    }).collect();
    avg.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal).then(a.1.cmp(&b.1)));
    if std::env::var("PPDL_RS_POSTPROF").is_ok() {
        let mut gaps: Vec<(f32, usize)> = (1..avg.len()).map(|i| (avg[i].0 - avg[i - 1].0, i)).collect();
        gaps.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        for g in gaps.iter().take(3) {
            eprintln!("  avg gap {:.3e} @{} comps {}|{}", g.0, g.1,
                      comps[avg[g.1 - 1].1].len(), comps[avg[g.1].1].len());
        }
    }
    let mut order_list = Vec::with_capacity(n);
    for &(_, ci) in &avg {
        order_list.extend_from_slice(&seqs[ci]);
    }
    let mut pos = vec![0i32; n];
    for r in 0..n {
        pos[order_list[r]] = r as i32;
    }
    pos
}

pub fn warp_params(raw: &[f32], centers: &[f32]) -> [f32; 5] {
    let mut out = [0.0f32; 5];
    let p = 2500usize;
    if raw.len() < 89 * p || centers.len() < 41 {
        return out;
    }
    let mut att = vec![0.0f32; p];
    let mut amax = f32::MIN;
    for i in 0..p {
        amax = amax.max(raw[i * 89]);
    }
    let mut asum = 0.0f32;
    for i in 0..p {
        att[i] = (raw[i * 89] - amax).exp();
        asum += att[i];
    }
    for i in 0..p {
        att[i] /= asum;
    }
    let mut v = vec![0.0f32; 88];
    for j in 0..88 {
        let mut s = 0.0f32;
        for i in 0..p {
            s += att[i] * raw[i * 89 + j + 1];
        }
        v[j] = s;
    }
    let mut qmax = f32::MIN;
    for i in 0..4 {
        qmax = qmax.max(v[i]);
    }
    let mut qsum = 0.0f32;
    let mut prob = [0.0f32; 4];
    for i in 0..4 {
        prob[i] = (v[i] - qmax).exp();
        qsum += prob[i];
    }
    let mut quad = 0usize;
    for i in 0..4 {
        prob[i] /= qsum;
        if prob[i] > prob[quad] {
            quad = i;
        }
    }
    let softmax_weight = |off: usize, n: usize| -> f32 {
        let mut mx = f32::MIN;
        for i in 0..n {
            mx = mx.max(v[off + i]);
        }
        let mut sum = 0.0f32;
        for i in 0..n {
            sum += (v[off + i] - mx).exp();
        }
        let mut acc = 0.0f32;
        for i in 0..n {
            acc += (v[off + i] - mx).exp() / sum * centers[i];
        }
        acc
    };
    let mut angle = 90.0 * quad as f32 + 45.0 * v[4];
    while angle >= 180.0 {
        angle -= 360.0;
    }
    while angle < -180.0 {
        angle += 360.0;
    }
    out[0] = angle;
    out[1] = prob[quad];
    out[2] = 45.0 * v[5];
    out[3] = softmax_weight(6, 41);
    out[4] = softmax_weight(47, 41);
    out
}

pub fn run(net: &mut Net, out_dir: &Path, ori_h: usize, ori_w: usize, thr: f32, write_files: bool) -> Result<PostOut> {
    let o = net.last;
    let mut logits = vec![0.0f32; NQ * NC];
    let mut boxes = vec![0.0f32; NQ * 10];
    let mut rel = vec![0.0f32; NQ * NQ];
    let mut roor = vec![0.0f32; NQ * NQ];
    let mut warp = vec![0.0f32; 2500 * 89];
    {
        let v = net.eng.arena_view(o.logits, logits.len())?;
        net.eng.download_view(&v, &mut logits)?;
        let v = net.eng.arena_view(o.boxes, boxes.len())?;
        net.eng.download_view(&v, &mut boxes)?;
        let v = net.eng.arena_view(o.rel, rel.len())?;
        net.eng.download_view(&v, &mut rel)?;
        let v = net.eng.arena_view(o.roor, roor.len())?;
        net.eng.download_view(&v, &mut roor)?;
        let v = net.eng.arena_view(o.warp, warp.len())?;
        net.eng.download_view(&v, &mut warp)?;
    }
    run_data(
        &logits,
        &boxes,
        &rel,
        &roor,
        &warp,
        &net.warp_centers,
        out_dir,
        ori_h,
        ori_w,
        thr,
        write_files,
    )
}

/// Same post-processing as [`run`], on host buffers.
#[allow(clippy::too_many_arguments)]
pub fn run_data(
    logits: &[f32],
    boxes: &[f32],
    rel: &[f32],
    roor: &[f32],
    warp: &[f32],
    centers: &[f32],
    out_dir: &Path,
    ori_h: usize,
    ori_w: usize,
    thr: f32,
    write_files: bool,
) -> Result<PostOut> {
    let t0 = std::time::Instant::now();
    let prof = std::env::var("PPDL_RS_POSTPROF").is_ok();
    let mut laps: Vec<(&'static str, f64)> = Vec::new();
    let mut last = std::time::Instant::now();
    macro_rules! lap {
        ($n:expr) => {
            if prof {
                laps.push(($n, last.elapsed().as_secs_f64() * 1000.0));
                last = std::time::Instant::now();
            }
        };
    }
    lap!("download");

    let mut scores = vec![0.0f32; NQ * NC];
    for i in 0..scores.len() {
        scores[i] = 1.0 / (1.0 + (-logits[i]).exp());
    }
    let mut fi: Vec<usize> = (0..scores.len()).collect();
    fi.sort_unstable_by(|&a, &b| {
        if scores[a] != scores[b] {
            scores[b].partial_cmp(&scores[a]).unwrap()
        } else {
            a.cmp(&b)
        }
    });
    let sel: Vec<i32> = fi.iter().map(|&x| x as i32).collect();
    lap!("sigmoid+sort");

    let oh = ori_h as f32;
    let ow = ori_w as f32;
    let mut dets: Vec<Det> = Vec::new();
    for r in 0..NQ {
        let flat = fi[r];
        let q = flat / NC;
        let c = flat % NC;
        let score = scores[flat];
        if score <= thr {
            continue;
        }
        let b = &boxes[q * 10..q * 10 + 10];
        let mut quad = [0.0f32; 8];
        for k in 0..4 {
            quad[2 * k] = (b[0] + b[2 + 2 * k] - 0.5) * ow;
            quad[2 * k + 1] = (b[1] + b[3 + 2 * k] - 0.5) * oh;
        }
        let xmin = quad.iter().step_by(2).copied().fold(f32::MAX, f32::min);
        let xmax = quad.iter().step_by(2).copied().fold(f32::MIN, f32::max);
        let ymin = quad.iter().skip(1).step_by(2).copied().fold(f32::MAX, f32::min);
        let ymax = quad.iter().skip(1).step_by(2).copied().fold(f32::MIN, f32::max);
        dets.push(Det { q, c, score, quad, xmin, xmax, ymin, ymax, order: 0 });
    }
    lap!("decode");

    if dets.is_empty() {
        if write_files {
            std::fs::create_dir_all(out_dir).ok();
            std::fs::write(out_dir.join("dets.bin"), [])?;
        }
        return Ok(PostOut { dets: Vec::new(), warp: [0.0f32; 5] });
    }

    let mut uniq: Vec<usize> = dets.iter().map(|d| d.q).collect();
    uniq.sort_unstable();
    uniq.dedup();
    let m = uniq.len();
    let mut q2u = vec![-1i32; NQ];
    for (k, &q) in uniq.iter().enumerate() {
        q2u[q] = k as i32;
    }
    let mut sub_rel = vec![0.0f32; m * m];
    let mut sub_roor = vec![0.0f32; m * m];
    for a in 0..m {
        for b in 0..m {
            sub_rel[a * m + b] = rel[uniq[a] * NQ + uniq[b]];
            sub_roor[a * m + b] = roor[uniq[a] * NQ + uniq[b]];
        }
    }
    lap!("uniq+submat");
    let pos = order_single(m, &sub_roor, &sub_rel);
    lap!("order");
    if prof {
        println!("post dl+prep {:.2} ms", t0.elapsed().as_secs_f64() * 1000.0);
    }
    for d in dets.iter_mut() {
        d.order = pos[q2u[d.q] as usize];
    }

    let page_area = ow * oh;
    let area_thr = if ori_w > ori_h { 0.82 } else { 0.93 } * page_area;
    let all = dets.clone();
    let kept: Vec<Det> = dets.into_iter()
        .filter(|d| !(d.c == 14 && all.len() > 1 && quad_area(&d.quad) > area_thr))
        .collect();

    lap!("pageflt");
    let mut drop = vec![false; kept.len()];    for i in 0..kept.len() {
        if drop[i] { continue; }
        for j in (i + 1)..kept.len() {
            if drop[j] { continue; }
            let vi = matches!(kept[i].c, 3 | 14 | 20 | 21);
            let vj = matches!(kept[j].c, 3 | 14 | 20 | 21);
            if vi && vj { continue; }
            let iw = (kept[i].xmax.min(kept[j].xmax) - kept[i].xmin.max(kept[j].xmin)).max(0.0);
            let ih = (kept[i].ymax.min(kept[j].ymax) - kept[i].ymin.max(kept[j].ymin)).max(0.0);
            let inter = iw * ih;
            let aa = (kept[i].xmax - kept[i].xmin) * (kept[i].ymax - kept[i].ymin);
            let bb = (kept[j].xmax - kept[j].xmin) * (kept[j].ymax - kept[j].ymin);
            let uni = aa + bb - inter;
            if uni > 0.0 && inter / uni >= 0.8 {
                if kept[i].score >= kept[j].score {
                    drop[j] = true;
                } else {
                    drop[i] = true;
                    break;
                }
            }
        }
    }
    let mut final_dets: Vec<Det> = kept.iter().enumerate()
        .filter(|(i, _)| !drop[*i]).map(|(_, d)| *d).collect();
    final_dets.sort_by(|a, b| {
        if a.order != b.order { a.order.cmp(&b.order) } else { b.score.partial_cmp(&a.score).unwrap() }
    });

    lap!("dedup");
    let mut out0 = vec![0.0f32; final_dets.len() * PPDL_V4_DET_FIELDS];
    for (i, d) in final_dets.iter().enumerate() {
        let o = &mut out0[i * PPDL_V4_DET_FIELDS..];
        o[0] = d.c as f32;
        o[1] = d.score;
        o[2..10].copy_from_slice(&d.quad);
        o[10] = d.order as f32;
    }

    let mut bytes = Vec::with_capacity(out0.len() * 4);
    for v in &out0 {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    let mut sb = Vec::with_capacity(sel.len() * 4);
    for v in &sel {
        sb.extend_from_slice(&v.to_le_bytes());
    }
    if write_files {
        std::fs::create_dir_all(out_dir).ok();
        std::fs::write(out_dir.join("dets.bin"), bytes)?;
        lap!("w:dets");
        std::fs::write(out_dir.join("sel.bin"), sb)?;
        lap!("w:sel");
    }

    let wp = warp_params(warp, centers);
    lap!("warp");
    let mut wb = Vec::with_capacity(20);
    for v in wp {
        wb.extend_from_slice(&v.to_le_bytes());
    }
    if write_files {
        std::fs::write(out_dir.join("warp_params.bin"), wb)?;
    }

    if prof {
        let mut s = String::from("post:");
        for (n, v) in &laps {
            s.push_str(&format!(" {}={:.2}", n, v));
        }
        println!("{} total {:.2} ms", s, t0.elapsed().as_secs_f64() * 1000.0);
    }

    let out = PostOut {
        dets: final_dets.iter().map(|d| V4Det {
            cls_id: d.c as u32,
            score: d.score,
            quad: [
                [d.quad[0], d.quad[1]], [d.quad[2], d.quad[3]],
                [d.quad[4], d.quad[5]], [d.quad[6], d.quad[7]],
            ],
            order: d.order as u32,
        }).collect(),
        warp: wp,
    };
    Ok(out)
}

// ---------------------------------------------------------------------------
// V3 postprocess: top-300 over 7500 sigmoid scores, bbox decode, reading order
// from the pairwise order matrix. Mirrors the ggml reference exactly.
// ---------------------------------------------------------------------------

/// One decoded V3 detection, in original-image pixel coordinates.
#[derive(Clone, Copy, Debug)]
pub struct V3Det {
    pub cls_id: u32,
    pub score: f32,
    pub x0: f32,
    pub y0: f32,
    pub x1: f32,
    pub y1: f32,
    pub order: u32,
}

pub const PPDL_V3_DET_FIELDS: usize = 7;

/// Decode V3 outputs already on the host.
pub fn run_v3_data(
    logits: &[f32],
    boxes: &[f32],
    order: &[f32],
    ori_h: usize,
    ori_w: usize,
) -> Vec<V3Det> {
    // votes[j] = sum_i sigmoid(R[i][j] - R[j][i]) with R[i][j] = order[i*NQ + j] = q_i . k_j / 8
    let mut votes = vec![0.0f32; NQ];
    for j in 0..NQ {
        let mut acc = 0.0f32;
        for i in 0..NQ {
            if i == j {
                continue;
            }
            let diff = order[i * NQ + j] - order[j * NQ + i];
            acc += 1.0 / (1.0 + (-diff).exp());
        }
        votes[j] = acc;
    }
    let mut ptr: Vec<usize> = (0..NQ).collect();
    ptr.sort_by(|a, b| votes[*a].partial_cmp(&votes[*b]).unwrap());
    let mut seq = vec![0u32; NQ];
    for (rank, q) in ptr.iter().enumerate() {
        seq[*q] = rank as u32;
    }

    let mut flat: Vec<(f32, usize)> = (0..NQ * NC)
        .map(|i| (1.0 / (1.0 + (-logits[i]).exp()), i))
        .collect();
    flat.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then(a.1.cmp(&b.1)));

    let ow = ori_w as f32;
    let oh = ori_h as f32;
    let mut out = Vec::with_capacity(NQ);
    for (score, idx) in flat.into_iter().take(NQ) {
        let q = idx / NC;
        let c = idx % NC;
        let b = &boxes[q * 4..q * 4 + 4];
        out.push(V3Det {
            cls_id: c as u32,
            score,
            x0: (b[0] - b[2] * 0.5) * ow,
            y0: (b[1] - b[3] * 0.5) * oh,
            x1: (b[0] + b[2] * 0.5) * ow,
            y1: (b[1] + b[3] * 0.5) * oh,
            order: seq[q],
        });
    }
    out
}

/// V3 decode straight from the engine buffers.
pub fn run_v3(net: &mut Net, ori_h: usize, ori_w: usize) -> Result<Vec<V3Det>> {
    let o = net.last;
    let mut logits = vec![0.0f32; NQ * NC];
    let mut boxes = vec![0.0f32; NQ * 4];
    let mut order = vec![0.0f32; NQ * NQ];
    {
        let v = net.eng.arena_view(o.logits, logits.len())?;
        net.eng.download_view(&v, &mut logits)?;
        let v = net.eng.arena_view(o.boxes, boxes.len())?;
        net.eng.download_view(&v, &mut boxes)?;
        let v = net.eng.arena_view(o.rel, order.len())?;
        net.eng.download_view(&v, &mut order)?;
    }
    Ok(run_v3_data(&logits, &boxes, &order, ori_h, ori_w))
}

/// Flat 7-field rows, same layout as the ggml reference `out0.bin`.
pub fn v3_rows(dets: &[V3Det]) -> Vec<f32> {
    let mut v = Vec::with_capacity(dets.len() * PPDL_V3_DET_FIELDS);
    for d in dets {
        v.push(d.cls_id as f32);
        v.push(d.score);
        v.push(d.x0);
        v.push(d.y0);
        v.push(d.x1);
        v.push(d.y1);
        v.push(d.order as f32);
    }
    v
}
