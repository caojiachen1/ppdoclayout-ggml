// PP-DocLayoutV3 inference with ggml.
// Weights: model-f32.gguf (BN folded, produced by convert.py).
// Output binary layout matches the official ONNX export's three fetches.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include "ppdoclayout.h"

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#include <direct.h>
#define MKDIR(p) _mkdir(p)
#else
#include <sys/stat.h>
#define MKDIR(p) mkdir(p, 0755)
#endif

// ---------------------------------------------------------------- constants

static const int IMG        = 800;
static const int NQ         = 300;   // num queries
static const int NC         = 25;    // num classes
static const int DM         = 256;   // d_model
static const int NH         = 8;     // heads
static const int HD         = 32;    // head dim
static const int NLVL       = 3;
static const int NPTS       = 4;
static const int MASK_HW    = 200;
static const int MASK_PIX   = MASK_HW * MASK_HW;
static const int LVL_W[3]   = {100, 50, 25};
static const int LVL_H[3]   = {100, 50, 25};
static const int LVL_START[3] = {0, 10000, 12500};
static const int NTOK       = 13125;

struct dump_entry { std::string name; ggml_tensor * t; };

// Tag a custom-op tensor so the patched ggml-cuda can run it on the GPU
// (slots 12/13 of op_params are unused by ggml_custom_op_params).
static void tag_custom_op(ggml_tensor * t, int id) {
    t->op_params[12] = 0x5050444Cu;
    t->op_params[13] = id;
}

// host callback for the GPU conv op; running it on CPU is a placement bug
static void op_conv_unsupported(ggml_tensor *, int, int, void *) {
    fprintf(stderr, "ppdl: custom conv op ran on CPU (unsupported)\n");
    exit(1);
}

// ---------------------------------------------------------------- custom ops
// all run on CPU; sched migrates inputs automatically

static double op_now_ms() {
    return std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
static bool ops_time_dbg() {
    static const bool e = getenv("PPDL_OPS_TIME") != nullptr;
    return e;
}

// src0: class logits ne(25, 13125) -> dst i32 ne(300): indices of top-300
// queries by max-class logit, descending, ties -> lower index first
static void op_topk300(ggml_tensor * dst, int ith, int nth, void *) {
    const double t0 = ith == 0 && ops_time_dbg() ? op_now_ms() : 0.0;
    if (ith != 0) return;
    const ggml_tensor * s = dst->src[0];
    const float * lg = (const float *) s->data;
    std::vector<float> mx(NTOK);
    for (int q = 0; q < NTOK; q++) {
        const float * p = lg + (size_t) q * NC;
        float m = p[0];
        for (int c = 1; c < NC; c++) m = std::max(m, p[c]);
        mx[q] = m;
    }
    std::vector<int> idx(NTOK);
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + NQ, idx.end(), [&](int a, int b) {
        if (mx[a] != mx[b]) return mx[a] > mx[b];
        return a < b;
    });
    int32_t * out = (int32_t *) dst->data;
    for (int i = 0; i < NQ; i++) out[i] = idx[i];
    if (t0 != 0.0) fprintf(stderr, "[op] topk300 %.2f ms\n", op_now_ms() - t0);
}

// src0: mask logits ne(40000, 300) -> dst f32 ne(4, 300):
// inverse_sigmoid(mask_to_box(logit > 0)), cxcywh normalized by 200
static void op_mask_box(ggml_tensor * dst, int ith, int nth, void *) {
    const double t0 = ith == 0 && ops_time_dbg() ? op_now_ms() : 0.0;
    const ggml_tensor * s = dst->src[0];
    const float * ml = (const float *) s->data;
    float * out = (float *) dst->data;
    auto invsig = [](float x) {
        x = std::min(std::max(x, 0.0f), 1.0f);
        float x1 = std::max(x, 1e-5f);
        float x2 = std::max(1.0f - x, 1e-5f);
        return std::log(x1 / x2);
    };
    for (int q = ith; q < NQ; q += nth) {
        const float * m = ml + (size_t) q * MASK_PIX;
        float xmin = FLT_MAX, ymin = FLT_MAX, xmax = -FLT_MAX, ymax = -FLT_MAX;
        bool any = false;
        for (int y = 0; y < MASK_HW; y++) {
            const float * row = m + (size_t) y * MASK_HW;
            for (int x = 0; x < MASK_HW; x++) {
                if (row[x] > 0.0f) {
                    any = true;
                    xmin = std::min(xmin, (float) x);
                    xmax = std::max(xmax, (float) x);
                    ymin = std::min(ymin, (float) y);
                    ymax = std::max(ymax, (float) y);
                }
            }
        }
        float bx0, by0, bx1, by1;
        if (!any) {
            bx0 = by0 = bx1 = by1 = 0.0f;
        } else {
            bx0 = xmin; by0 = ymin; bx1 = xmax + 1.0f; by1 = ymax + 1.0f;
        }
        bx0 /= MASK_HW; bx1 /= MASK_HW; by0 /= MASK_HW; by1 /= MASK_HW;
        float cx = (bx0 + bx1) * 0.5f, cy = (by0 + by1) * 0.5f;
        float bw = bx1 - bx0, bh = by1 - by0;
        float * o = out + (size_t) q * 4;
        o[0] = invsig(cx); o[1] = invsig(cy); o[2] = invsig(bw); o[3] = invsig(bh);
    }
    if (t0 != 0.0) fprintf(stderr, "[op] mask_box %.2f ms\n", op_now_ms() - t0);
}

// multiscale deformable attention
// src0 value ne(256,13125)  [t*256 + h*32 + c]
// src1 offsets ne(192,300)  [q*192 + ((h*3+l)*4+p)*2 + xy]
// src2 attn weights (pre-softmax) ne(96,300) [q*96 + h*12 + l*4 + p]
// src3 ref cxcywh sigmoid space ne(4,300)
// dst ne(256,300)
static void op_msdeform(ggml_tensor * dst, int ith, int nth, void *) {
    const double t0 = ith == 0 && ops_time_dbg() ? op_now_ms() : 0.0;
    const float * val = (const float *) dst->src[0]->data;
    const float * off = (const float *) dst->src[1]->data;
    const float * awr = (const float *) dst->src[2]->data;
    const float * ref = (const float *) dst->src[3]->data;
    float * out = (float *) dst->data;

    for (int q = ith; q < NQ; q += nth) {
        const float * rq = ref + (size_t) q * 4;
        float * oq = out + (size_t) q * DM;
        memset(oq, 0, DM * sizeof(float));
        for (int h = 0; h < NH; h++) {
            // softmax over 12 (levels*points)
            const float * a = awr + (size_t) q * 96 + h * 12;
            float amax = a[0];
            for (int i = 1; i < 12; i++) amax = std::max(amax, a[i]);
            float w[12], wsum = 0.0f;
            for (int i = 0; i < 12; i++) { w[i] = std::exp(a[i] - amax); wsum += w[i]; }
            for (int i = 0; i < 12; i++) w[i] /= wsum;

            for (int l = 0; l < NLVL; l++) {
                const int W = LVL_W[l], H = LVL_H[l], st = LVL_START[l];
                for (int p = 0; p < NPTS; p++) {
                    const float ox = off[(size_t) q * 192 + (((h * 3 + l) * 4 + p) * 2 + 0)];
                    const float oy = off[(size_t) q * 192 + (((h * 3 + l) * 4 + p) * 2 + 1)];
                    const float lx = rq[0] + ox / NPTS * rq[2] * 0.5f;
                    const float ly = rq[1] + oy / NPTS * rq[3] * 0.5f;
                    // grid_sample bilinear, zeros pad, align_corners=false
                    const float fx = lx * W - 0.5f;
                    const float fy = ly * H - 0.5f;
                    const int x0 = (int) std::floor(fx), y0 = (int) std::floor(fy);
                    const float tx = fx - x0, ty = fy - y0;
                    const float wt = w[l * 4 + p];
                    const float cw[4] = {
                        (1 - tx) * (1 - ty), tx * (1 - ty), (1 - tx) * ty, tx * ty };
                    const int xs[4] = { x0, x0 + 1, x0, x0 + 1 };
                    const int ys[4] = { y0, y0, y0 + 1, y0 + 1 };
                    for (int k = 0; k < 4; k++) {
                        const int xx = xs[k], yy = ys[k];
                        if (xx < 0 || xx >= W || yy < 0 || yy >= H || cw[k] == 0.0f) continue;
                        const float * v = val + ((size_t) (st + yy * W + xx) * DM) + h * HD;
                        const float ww = wt * cw[k];
                        for (int c = 0; c < HD; c++) oq[h * HD + c] += ww * v[c];
                    }
                }
            }
        }
    }
    if (t0 != 0.0) fprintf(stderr, "[op] msdeform %.2f ms (threads %d)\n", op_now_ms() - t0, nth);
}

// ---------------------------------------------------------------- model

struct model {
    ggml_context * ctx_w = nullptr;
    gguf_context * gctx  = nullptr;
    ggml_backend_buffer_t wbuf = nullptr;
    ggml_context * ctx_r = nullptr;  // repacked conv weights (K*K, IC, OC), CUDA path
    ggml_backend_buffer_t rbuf = nullptr;
    int version = 3;                 // 3 = PP-DocLayoutV3, 4 = PP-DocLayoutV4
    float s2r_a = 1.0f;              // V4 S2R closure weight

    ggml_tensor * get(const std::string & name) const {
        ggml_tensor * t = ctx_w ? ggml_get_tensor(ctx_w, name.c_str()) : nullptr;
        if (!t && ctx_r) t = ggml_get_tensor(ctx_r, name.c_str());
        if (!t) { fprintf(stderr, "missing tensor: %s\n", name.c_str()); exit(1); }
        return t;
    }
};

static bool load_model(model & m, const char * path, ggml_backend_t backend) {
    gguf_init_params gp;
    gp.no_alloc = true;
    gp.ctx = &m.ctx_w;
    m.gctx = gguf_init_from_file(path, gp);
    if (!m.gctx) return false;
    const int64_t vk = gguf_find_key(m.gctx, "ppdlv4.version");
    if (vk >= 0) m.version = (int) gguf_get_val_u32(m.gctx, vk);
    m.wbuf = ggml_backend_alloc_ctx_tensors(m.ctx_w, backend);
    if (!m.wbuf) return false;

    FILE * f = fopen(path, "rb");
    if (!f) return false;
    const size_t data_off = gguf_get_data_offset(m.gctx);
    const int64_t n = gguf_get_n_tensors(m.gctx);
    std::vector<uint8_t> buf;
    for (int64_t i = 0; i < n; i++) {
        const char * name = gguf_get_tensor_name(m.gctx, i);
        ggml_tensor * t = ggml_get_tensor(m.ctx_w, name);
        const size_t nb = ggml_nbytes(t);
        buf.resize(nb);
#if defined(_WIN32)
        _fseeki64(f, (long long) (data_off + gguf_get_tensor_offset(m.gctx, i)), SEEK_SET);
#else
        fseeko(f, (off_t) (data_off + gguf_get_tensor_offset(m.gctx, i)), SEEK_SET);
#endif
        if (fread(buf.data(), 1, nb, f) != nb) { fclose(f); return false; }
        ggml_backend_tensor_set(t, buf.data(), 0, nb);
    }
    fclose(f);
    if (m.version == 4) {
        ggml_tensor * ta = ggml_get_tensor(m.ctx_w, "s2r.a");
        if (ta) ggml_backend_tensor_get(ta, &m.s2r_a, 0, sizeof(float));
    }
    return true;
}

// Repack every qualifying conv weight (KW=KH in {1,2,3}, IC>1) from
// (KW,KH,IC,OC) to (KW*KH, IC, OC) row-major, as "<name>.wr".
// Consumed by the GEMM-decomposed k1 op and the fused direct-conv kernel.
static void repack_convs(model & m, ggml_backend_t dev) {
    const int64_t n = gguf_get_n_tensors(m.gctx);
    const size_t meta = 4 * 1024 * 1024 + (size_t) n * ggml_tensor_overhead();
    ggml_init_params ip = { meta, nullptr, true };
    m.ctx_r = ggml_init(ip);

    struct pending { ggml_tensor * dst; std::vector<float> data; };
    std::vector<pending> todo;
    std::vector<float> src;

    for (int64_t i = 0; i < n; i++) {
        const char * name = gguf_get_tensor_name(m.gctx, i);
        const std::string nm(name);
        if (nm.size() < 7 || nm.substr(nm.size() - 7) != ".weight") continue;
        ggml_tensor * t = ggml_get_tensor(m.ctx_w, name);
        if (t->ne[3] <= 1 || t->ne[2] <= 1) continue;         // 4D real conv only
        if (t->ne[0] != t->ne[1] || t->ne[0] < 1 || t->ne[0] > 3) continue;
        const int64_t KW = t->ne[0], IC = t->ne[2], OC = t->ne[3];
        const size_t nelem = (size_t) KW * KW * IC * OC;
        src.resize(nelem);
        ggml_backend_tensor_get(t, src.data(), 0, nelem * 4);
        std::vector<float> rp(nelem);
        for (int oc = 0; oc < OC; oc++)
            for (int ic = 0; ic < IC; ic++)
                for (int kh = 0; kh < KW; kh++)
                    for (int kw = 0; kw < KW; kw++) {
                        const size_t sidx = (((size_t) oc * IC + ic) * KW + kh) * KW + kw;
                        const size_t didx = (((size_t) (kh * KW + kw) * IC + ic) * OC) + oc;
                        rp[didx] = src[sidx];
                    }
        ggml_tensor * rt = ggml_new_tensor_3d(m.ctx_r, GGML_TYPE_F32, OC, IC, KW * KW);
        ggml_set_name(rt, (nm.substr(0, nm.size() - 7) + ".wr").c_str());
        todo.push_back({rt, std::move(rp)});

        if (KW == 3) {
            // Winograd F(2,3) filter transform: wg[u*4+v][ic][oc] =
            // sum_{a,b} G[u][a] g[a][b][ic][oc] G[v][b]
            static const float WG[4][3] = {
                { 2.146311759948731f,  0.933696150779724f,  0.406179785728455f},
                {-1.755281925201416f,  1.310971140861511f, -0.979127824306488f},
                { 1.023769974708557f,  1.312750458717346f,  1.683301687240601f},
                { 0.915698945522308f, -2.015886306762695f,  4.437918186187744f},
            };
            std::vector<float> wg((size_t) 16 * IC * OC);
            for (int u = 0; u < 4; u++)
                for (int v = 0; v < 4; v++)
                    for (int ic = 0; ic < IC; ic++)
                        for (int oc = 0; oc < OC; oc++) {
                            float s = 0.0f;
                            for (int a = 0; a < 3; a++)
                                for (int b = 0; b < 3; b++) {
                                    const size_t sidx =
                                        (((size_t) oc * IC + ic) * 3 + a) * 3 + b;
                                    s += WG[u][a] * WG[v][b] * src[sidx];
                                }
                            wg[((size_t) (u * 4 + v) * IC + ic) * OC + oc] = s;
                        }
            ggml_tensor * wt = ggml_new_tensor_3d(m.ctx_r, GGML_TYPE_F32, OC, IC, 16);
            ggml_set_name(wt, (nm.substr(0, nm.size() - 7) + ".wg").c_str());
            todo.push_back({wt, std::move(wg)});

            // F(4,3) filter transform: 36 planes
            static const float G4[6][3] = {
                {-0.019582119f, -0.133662105f, -0.912340343f},
                { 0.650278211f,  0.720138848f,  0.797504783f},
                {-0.947692990f,  0.466171294f, -0.229310215f},
                { 0.060792211f, -0.344588995f,  1.953236461f},
                { 0.647394836f,  0.272543609f,  0.114736818f},
                {-0.911203325f,  0.880876958f, -0.851559937f},
            };
            std::vector<float> wg4((size_t) 36 * IC * OC);
            for (int u = 0; u < 6; u++)
                for (int v = 0; v < 6; v++)
                    for (int ic = 0; ic < IC; ic++)
                        for (int oc = 0; oc < OC; oc++) {
                            float s = 0.0f;
                            for (int a = 0; a < 3; a++)
                                for (int b = 0; b < 3; b++) {
                                    const size_t sidx =
                                        (((size_t) oc * IC + ic) * 3 + a) * 3 + b;
                                    s += G4[u][a] * G4[v][b] * src[sidx];
                                }
                            wg4[((size_t) (u * 6 + v) * IC + ic) * OC + oc] = s;
                        }
            ggml_tensor * w4t = ggml_new_tensor_3d(m.ctx_r, GGML_TYPE_F32, OC, IC, 36);
            ggml_set_name(w4t, (nm.substr(0, nm.size() - 7) + ".wg4").c_str());
            todo.push_back({w4t, std::move(wg4)});
        }
    }

    m.rbuf = ggml_backend_alloc_ctx_tensors(m.ctx_r, dev);
    for (auto & p : todo) {
        ggml_backend_tensor_set(p.dst, p.data.data(), 0, p.data.size() * 4);
    }
    fprintf(stderr, "ppdl: repacked %zu conv weights for the GEMM-decomposed path\n", todo.size());
}

// ---------------------------------------------------------------- graph build

struct graph_out {
    ggml_tensor * image  = nullptr; // input ne(800,800,3,1)
    ggml_tensor * pos    = nullptr; // input ne(256,625)
    ggml_tensor * valid  = nullptr; // input ne(1,13125)
    ggml_tensor * anchor = nullptr; // V4 input ne(10,13125), inverse-sigmoid anchors
    ggml_tensor * coord  = nullptr; // V4 input ne(50,50,2), deform-head coordinate channels
    ggml_tensor * eye    = nullptr; // V4 input ne(300,300), 1e4 on the diagonal
    ggml_tensor * logits = nullptr; // ne(25,300)
    ggml_tensor * boxes  = nullptr; // V3 ne(4,300) sigmoid cxcywh; V4 ne(10,300) quad params
    ggml_tensor * order  = nullptr; // V3 ne(300,300) raw q@k^T/8; V4 input/eye helper
    ggml_tensor * masks  = nullptr; // ne(40000,300) logits
    ggml_tensor * rel    = nullptr; // V4 ne(300,300) fused relative-order logits
    ggml_tensor * roor   = nullptr; // V4 ne(300,300) raw ROOR logits
    ggml_tensor * warp   = nullptr; // V4 ne(89,2500) raw deformation-head output
    std::vector<dump_entry> dumps;
};

enum act_t { ACT_NONE, ACT_RELU, ACT_SILU };

struct builder {
    ggml_context * ctx;
    const model  * m;
    graph_out    * out;
    bool           want_dumps;
    bool           gpu_convs = false; // use the tagged custom conv op (CUDA only)
    int            stop_after = 0;    // PPDL_STOP: 0=full; 1=backbone; 2=+encoder;
                                     // 3=+source; 4=+decoder; 5..9=backbone stages; 10..12=stem
    ggml_tensor  * trunc_t = nullptr; // interior truncation hook

    void dump(const char * name, ggml_tensor * t) {
        if (!want_dumps) return;
        ggml_set_output(t);
        out->dumps.push_back({name, t});
    }

    ggml_tensor * act(ggml_tensor * x, act_t a) {
        switch (a) {
            case ACT_RELU: return ggml_relu(ctx, x);
            case ACT_SILU: return ggml_silu(ctx, x);
            default:       return x;
        }
    }

    // conv with F32 im2col (ggml_conv_2d uses F16 im2col -> precision loss)
    ggml_tensor * conv(ggml_tensor * x, const std::string & name, int s, int p, act_t a) {
        ggml_tensor * w = m->get(name + ".weight");
        ggml_tensor * b = m->get(name + ".bias");
        ggml_tensor * r;
        // path select (debug bisect): bit1=k1 GEMM, bit2=k3 GEMM-decomp,
        // bit4=direct fused kernel (k2/k3 any stride), bit8=fused bias+act for k1,
        // bit16=Winograd F(2,3), bit32=Winograd F(4,3) (k3 s1 p1)
        static const int conv_mode = [] {
            const char * e = getenv("PPDL_CONV_MODE");
            return e ? atoi(e) : 1 | 2 | 8 | 32;
        }();

        if (w->ne[2] == 1 && x->ne[2] != 1) { // depthwise
            r = ggml_conv_2d_dw_direct(ctx, w, x, s, s, p, p, 1, 1);
            r = ggml_add(ctx, r, ggml_reshape_4d(ctx, b, 1, 1, b->ne[0], 1));
            return act(r, a);
        }

        if (gpu_convs && w->ne[0] == w->ne[1] && w->ne[2] > 1) {
            const int K = (int) w->ne[0];
            if (K == 1 && s == 1 && p == 0 && (conv_mode & 1)) {
                // 1x1 = one cuBLAS GEMM writing CHW (OW,OH,OC) directly
                ggml_tensor * cargs[3] = { x, m->get(name + ".wr"), b };
                ggml_tensor * g = ggml_custom_4d(ctx, GGML_TYPE_F32, x->ne[0], x->ne[1], w->ne[3], 1,
                                                 cargs, 3, op_conv_unsupported, 1, nullptr);
                tag_custom_op(g, 3);
                g->op_params[14] = 1 | (p << 8);
                g->op_params[15] = 0;
                if (conv_mode & 8) { // bias + activation fused into one pass
                    ggml_tensor * cargs2[2] = { g, b };
                    ggml_tensor * r2 = ggml_custom_4d(ctx, GGML_TYPE_F32, g->ne[0], g->ne[1], g->ne[2], 1,
                                                      cargs2, 2, op_conv_unsupported, 1, nullptr);
                    tag_custom_op(r2, 5);
                    r2->op_params[14] = (int) a;
                    return r2;
                }
                r = ggml_add(ctx, g, ggml_reshape_4d(ctx, b, 1, 1, b->ne[0], 1));
                return act(r, a);
            }
            const bool dir_ok =
                (K == 3 && s == 1 && p == 1) || (K == 3 && s == 2 && p == 1) ||
                (K == 2 && s == 1 && p == 0) || (K == 1 && s == 1 && p == 0);
            if ((conv_mode & 32) && K == 3 && s == 1 && p == 1) {
                // Winograd F(4,3): 6x6 input tiles -> 4x4 output tiles, 36 planes
                const int64_t OW_t = (x->ne[0] + 3) / 4;
                const int64_t OH_t = (x->ne[1] + 3) / 4;
                const int64_t IW_p = 4 * OW_t + 2, IH_p = 4 * OH_t + 2;
                ggml_tensor * xp = x;
                if (x->ne[0] + 1 != IW_p || x->ne[1] + 1 != IH_p) {
                    xp = ggml_pad_ext(ctx, x, 1, IW_p - x->ne[0] - 1,
                                      1, IH_p - x->ne[1] - 1, 0, 0, 0, 0);
                }
                const int64_t T = OW_t * OH_t;
                ggml_tensor * ca1[1] = { xp };
                ggml_tensor * dt = ggml_custom_4d(ctx, GGML_TYPE_F32, T, x->ne[2], 36, 1,
                                                  ca1, 1, op_conv_unsupported, 1, nullptr);
                tag_custom_op(dt, 10);
                dt->op_params[14] = (int) T;
                dt->op_params[15] = (int) OH_t;
                ggml_tensor * ca2[2] = { dt, m->get(name + ".wg4") };
                ggml_tensor * yt = ggml_custom_4d(ctx, GGML_TYPE_F32, T, w->ne[3], 36, 1,
                                                  ca2, 2, op_conv_unsupported, 1, nullptr);
                tag_custom_op(yt, 12);
                ggml_tensor * ca3[2] = { yt, b };
                ggml_tensor * r = ggml_custom_4d(ctx, GGML_TYPE_F32, x->ne[0], x->ne[1], w->ne[3], 1,
                                                 ca3, 2, op_conv_unsupported, 1, nullptr);
                tag_custom_op(r, 11);
                r->op_params[14] = (int) a;
                r->op_params[15] = (int) OW_t;
                if (want_dumps && name == "st0.b0.l0") {
                    dump("wg_xp", xp);
                    dump("wg_dt", dt);
                    dump("wg_yt", yt);
                    dump("wg_r", r);
                }
                return r;
            }
            if ((conv_mode & 16) && K == 3 && s == 1 && p == 1) {
                // Winograd F(2,3): pad to the 2x2-output tile grid (left/top pad
                // is the conv's own p=1; right/bottom completes the tile grid),
                // then input transform -> 16-plane batched GEMM -> output transform
                const int64_t OW_t = (x->ne[0] + 1) / 2;
                const int64_t OH_t = (x->ne[1] + 1) / 2;
                const int64_t IW_p = 2 * OW_t + 2, IH_p = 2 * OH_t + 2;
                ggml_tensor * xp = x;
                if (x->ne[0] + 1 != IW_p || x->ne[1] + 1 != IH_p) {
                    xp = ggml_pad_ext(ctx, x, 1, IW_p - x->ne[0] - 1,
                                      1, IH_p - x->ne[1] - 1, 0, 0, 0, 0);
                }
                const int64_t T = OW_t * OH_t;
                ggml_tensor * ca1[1] = { xp };
                ggml_tensor * dt = ggml_custom_4d(ctx, GGML_TYPE_F32, T, x->ne[2], 16, 1,
                                                  ca1, 1, op_conv_unsupported, 1, nullptr);
                tag_custom_op(dt, 7);
                dt->op_params[14] = (int) T;      // total tile count
                dt->op_params[15] = (int) OH_t;   // TH (TW = T/TH)
                ggml_tensor * ca2[2] = { dt, m->get(name + ".wg") };
                ggml_tensor * yt = ggml_custom_4d(ctx, GGML_TYPE_F32, T, w->ne[3], 16, 1,
                                                  ca2, 2, op_conv_unsupported, 1, nullptr);
                tag_custom_op(yt, 9);
                ggml_tensor * ca3[2] = { yt, b };
                ggml_tensor * r = ggml_custom_4d(ctx, GGML_TYPE_F32, x->ne[0], x->ne[1], w->ne[3], 1,
                                                 ca3, 2, op_conv_unsupported, 1, nullptr);
                tag_custom_op(r, 8);
                r->op_params[14] = (int) a;
                r->op_params[15] = (int) OW_t;
                if (want_dumps && name == "st0.b0.l0") {
                    dump("wg_xp", xp);
                    dump("wg_dt", dt);
                    dump("wg_yt", yt);
                    dump("wg_r", r);
                }
                return r;
            }
            if ((conv_mode & 4) && dir_ok) {
                // fused direct conv kernel: one pass, no im2col/pad/permute/cont
                const int64_t OW = (x->ne[0] + 2 * p - K) / s + 1;
                const int64_t OH = (x->ne[1] + 2 * p - K) / s + 1;
                ggml_tensor * cargs[3] = { x, m->get(name + ".wr"), b };
                r = ggml_custom_4d(ctx, GGML_TYPE_F32, OW, OH, w->ne[3], 1,
                                   cargs, 3, op_conv_unsupported, 1, nullptr);
                tag_custom_op(r, 4);
                r->op_params[14] = K | (s << 8) | (p << 16) | ((int) a << 24);
                return r;
            }
            if (K == 3 && s == 1 && p <= 1 && (conv_mode & 2)) {
                // legacy: k3 GEMM-decomposed, channel-last under (OC,OW,OH) ne;
                // permute+cont turns it into the CHW (OW,OH,OC) everyone expects
                ggml_tensor * xin = x;
                if (p == 1) {
                    xin = ggml_pad_ext(ctx, x, 1, 1, 1, 1, 0, 0, 0, 0);
                }
                const int64_t OW = xin->ne[0] - 2;
                const int64_t OH = xin->ne[1] - 2;
                ggml_tensor * cargs[3] = { xin, m->get(name + ".wr"), b };
                r = ggml_custom_4d(ctx, GGML_TYPE_F32, w->ne[3], OW, OH, 1,
                                   cargs, 3, op_conv_unsupported, 1, nullptr);
                tag_custom_op(r, 3);
                r->op_params[14] = 3 | (p << 8);
                r->op_params[15] = 1;
                // source axis order (OC, OW, OH) -> logical (OW, OH, OC):
                // ggml_permute dims say where each SOURCE axis goes
                r = ggml_cont(ctx, ggml_permute(ctx, r, 2, 0, 1, 3));
                r = ggml_add(ctx, r, ggml_reshape_4d(ctx, b, 1, 1, b->ne[0], 1));
                return act(r, a);
            }
        }
        ggml_tensor * im = ggml_im2col(ctx, w, x, s, s, p, p, 1, 1, true, GGML_TYPE_F32);
        r = ggml_mul_mat(ctx,
            ggml_reshape_2d(ctx, im, im->ne[0], im->ne[1] * im->ne[2] * im->ne[3]),
            ggml_reshape_2d(ctx, w, w->ne[0] * w->ne[1] * w->ne[2], w->ne[3]));
        r = ggml_reshape_4d(ctx, r, im->ne[1], im->ne[2], im->ne[3], w->ne[3]);
        r = ggml_cont(ctx, ggml_permute(ctx, r, 0, 1, 3, 2));
        r = ggml_add(ctx, r, ggml_reshape_4d(ctx, b, 1, 1, b->ne[0], 1));
        return act(r, a);
    }

    ggml_tensor * lin(ggml_tensor * x, const std::string & name) {
        ggml_tensor * r = ggml_mul_mat(ctx, m->get(name + ".weight"), x);
        return ggml_add(ctx, r, m->get(name + ".bias"));
    }

    ggml_tensor * ln(ggml_tensor * x, const std::string & name) {
        ggml_tensor * r = ggml_norm(ctx, x, 1e-5f);
        r = ggml_mul(ctx, r, m->get(name + ".weight"));
        return ggml_add(ctx, r, m->get(name + ".bias"));
    }

    // 3-layer MLP head: lin relu lin relu lin
    ggml_tensor * mlp3(ggml_tensor * x, const std::string & pfx) {
        x = ggml_relu(ctx, lin(x, pfx + ".0"));
        x = ggml_relu(ctx, lin(x, pfx + ".1"));
        return lin(x, pfx + ".2");
    }

    // 3x3 convolution with dilation d, expressed as zero-pad + p=0 convolution.
    ggml_tensor * conv_dil(ggml_tensor * x, const std::string & name, int d, act_t a) {
        int p = d;
        ggml_tensor * xp = ggml_pad_ext(ctx, x, p, p, p, p, 0, 0, 0, 0);
        ggml_tensor * w = m->get(name + ".weight");
        ggml_tensor * b = m->get(name + ".bias");
        ggml_tensor * r = ggml_conv_2d(ctx, w, xp, 1, 1, 0, 0, 1, 1);
        r = ggml_add(ctx, r, ggml_reshape_4d(ctx, b, 1, 1, b->ne[0], 1));
        return act(r, a);
    }

    ggml_tensor * row(ggml_tensor * x, int i) {
        return ggml_cont(ctx, ggml_view_2d(ctx, x, 1, x->ne[1], x->nb[1], (size_t) i * x->nb[0]));
    }

    ggml_tensor * max2(ggml_tensor * a, ggml_tensor * b) {
        ggml_tensor * s = ggml_add(ctx, a, b);
        ggml_tensor * d = ggml_abs(ctx, ggml_sub(ctx, a, b));
        return ggml_scale(ctx, ggml_add(ctx, s, d), 0.5f);
    }

    ggml_tensor * min2(ggml_tensor * a, ggml_tensor * b) {
        ggml_tensor * s = ggml_add(ctx, a, b);
        ggml_tensor * d = ggml_abs(ctx, ggml_sub(ctx, a, b));
        return ggml_scale(ctx, ggml_sub(ctx, s, d), 0.5f);
    }

    // V4 10-D quad parameter -> cx,cy,w,h (4,300), all graph ops.
    ggml_tensor * quad_rect(ggml_tensor * ref) {
        ggml_tensor * cx = row(ref, 0);
        ggml_tensor * cy = row(ref, 1);
        ggml_tensor * dx0 = ggml_scale_bias(ctx, row(ref, 2), 1.0f, -0.5f);
        ggml_tensor * dy0 = ggml_scale_bias(ctx, row(ref, 3), 1.0f, -0.5f);
        ggml_tensor * dx1 = ggml_scale_bias(ctx, row(ref, 4), 1.0f, -0.5f);
        ggml_tensor * dy1 = ggml_scale_bias(ctx, row(ref, 5), 1.0f, -0.5f);
        ggml_tensor * dx2 = ggml_scale_bias(ctx, row(ref, 6), 1.0f, -0.5f);
        ggml_tensor * dy2 = ggml_scale_bias(ctx, row(ref, 7), 1.0f, -0.5f);
        ggml_tensor * dx3 = ggml_scale_bias(ctx, row(ref, 8), 1.0f, -0.5f);
        ggml_tensor * dy3 = ggml_scale_bias(ctx, row(ref, 9), 1.0f, -0.5f);
        ggml_tensor * xmax = max2(max2(dx0, dx1), max2(dx2, dx3));
        ggml_tensor * xmin = min2(min2(dx0, dx1), min2(dx2, dx3));
        ggml_tensor * ymax = max2(max2(dy0, dy1), max2(dy2, dy3));
        ggml_tensor * ymin = min2(min2(dy0, dy1), min2(dy2, dy3));
        ggml_tensor * w = ggml_sub(ctx, xmax, xmin);
        ggml_tensor * h = ggml_sub(ctx, ymax, ymin);
        ggml_tensor * a = ggml_concat(ctx, cx, cy, 0);
        ggml_tensor * b = ggml_concat(ctx, w, h, 0);
        return ggml_concat(ctx, a, b, 0);
    }

    // A @ B for row-major (ne0=cols, ne1=rows) tensors.
    ggml_tensor * matmul(ggml_tensor * a, ggml_tensor * b) {
        ggml_tensor * at = ggml_cont(ctx, ggml_transpose(ctx, a));
        return ggml_mul_mat(ctx, at, b);
    }

    // image ne(W,H,C,1) -> sequence ne(C, W*H), token = y*W + x
    // (kept as cont(permute): feeding views of custom-op outputs into stock
    //  ops misplaces buffers under the CUDA-graph sched — see 2026-10 notes)
    ggml_tensor * to_seq(ggml_tensor * x) {
        ggml_tensor * t = ggml_cont(ctx, ggml_permute(ctx, x, 1, 2, 0, 3));
        return ggml_reshape_2d(ctx, t, t->ne[0], t->ne[1] * t->ne[2]);
    }

    // MHA, 8 heads x 32: q,k from qk_in, v from v_in. all ne(256,T)
    ggml_tensor * mha(ggml_tensor * qk_in, ggml_tensor * v_in, const std::string & pfx) {
        const int64_t T = qk_in->ne[1];
        ggml_tensor * q = lin(qk_in, pfx + ".q");
        ggml_tensor * k = lin(qk_in, pfx + ".k");
        ggml_tensor * v = lin(v_in,  pfx + ".v");
        q = ggml_permute(ctx, ggml_reshape_3d(ctx, q, HD, NH, T), 0, 2, 1, 3); // (32,T,8)
        k = ggml_permute(ctx, ggml_reshape_3d(ctx, k, HD, NH, T), 0, 2, 1, 3);
        ggml_tensor * kq = ggml_mul_mat(ctx, k, q);                            // (Tk,Tq,8)
        kq = ggml_soft_max(ctx, ggml_scale(ctx, kq, 1.0f / std::sqrt((float) HD)));
        ggml_tensor * vt = ggml_cont(ctx, ggml_permute(ctx,
            ggml_reshape_3d(ctx, v, HD, NH, T), 1, 2, 0, 3));                  // (T,32,8)
        ggml_tensor * kqv = ggml_mul_mat(ctx, vt, kq);                         // (32,Tq,8)
        kqv = ggml_cont(ctx, ggml_permute(ctx, kqv, 0, 2, 1, 3));              // (32,8,Tq)
        kqv = ggml_reshape_2d(ctx, kqv, DM, T);
        return lin(kqv, pfx + ".o");
    }

    ggml_tensor * inv_sigmoid(ggml_tensor * x) {
        x = ggml_clamp(ctx, x, 0.0f, 1.0f);
        ggml_tensor * x1 = ggml_clamp(ctx, x, 1e-5f, 1.0f);
        ggml_tensor * x2 = ggml_clamp(ctx, ggml_scale_bias(ctx, x, -1.0f, 1.0f), 1e-5f, 1.0f);
        return ggml_sub(ctx, ggml_log(ctx, x1), ggml_log(ctx, x2));
    }

    // ---- backbone

    ggml_tensor * hg_block(ggml_tensor * x, const std::string & pfx, bool light) {
        ggml_tensor * cat = x;
        ggml_tensor * cur = x;
        for (int l = 0; l < 6; l++) {
            const std::string lp = pfx + ".l" + std::to_string(l);
            if (light) {
                cur = conv(cur, lp + ".c1", 1, 0, ACT_NONE);
                cur = conv(cur, lp + ".c2", 1, 2, ACT_RELU); // dw k5 p2
            } else {
                cur = conv(cur, lp, 1, 1, ACT_RELU);          // k3 p1
            }
            cat = ggml_concat(ctx, cat, cur, 2);
        }
        ggml_tensor * y = conv(cat, pfx + ".agg0", 1, 0, ACT_RELU);
        y = conv(y, pfx + ".agg1", 1, 0, ACT_RELU);
        return y;
    }

    void backbone(ggml_tensor * img, ggml_tensor ** x4, ggml_tensor ** p8,
                  ggml_tensor ** p16, ggml_tensor ** p32) {
        ggml_tensor * x = conv(img, "stem1", 2, 1, ACT_RELU);          // 400,32
        if (stop_after == 12) { trunc_t = x; return; }
        dump("stem1", x);
        ggml_tensor * xp = ggml_pad(ctx, x, 1, 1, 0, 0);               // 401
        ggml_tensor * a = conv(xp, "stem2a", 1, 0, ACT_RELU);          // 400,16
        a = ggml_pad(ctx, a, 1, 1, 0, 0);
        a = conv(a, "stem2b", 1, 0, ACT_RELU);                          // 400,32
        ggml_tensor * pl = ggml_pool_2d(ctx, xp, GGML_OP_POOL_MAX, 2, 2, 1, 1, 0, 0); // 400,32
        x = ggml_concat(ctx, pl, a, 2);                                 // 400,64
        if (stop_after == 10) { trunc_t = x; return; }
        x = conv(x, "stem3", 2, 1, ACT_RELU);                           // 200,32
        if (stop_after == 11) { trunc_t = x; return; }
        x = conv(x, "stem4", 1, 0, ACT_RELU);                           // 200,48
        dump("stem", x);

        // stage0: no downsample, 1 block, no residual
        ggml_tensor * s0 = hg_block(x, "st0.b0", false);                // 200,128
        dump("st0", s0);
        // stage1
        ggml_tensor * s1 = conv(s0, "st1.ds", 2, 1, ACT_NONE);          // 100 dw
        s1 = hg_block(s1, "st1.b0", false);                             // 100,512
        dump("st1", s1);
        // stage2: 3 blocks, light, residual on b1/b2
        ggml_tensor * s2 = conv(s1, "st2.ds", 2, 1, ACT_NONE);          // 50
        s2 = hg_block(s2, "st2.b0", true);                              // 50,1024
        s2 = ggml_add(ctx, hg_block(s2, "st2.b1", true), s2);
        s2 = ggml_add(ctx, hg_block(s2, "st2.b2", true), s2);
        dump("st2", s2);
        // stage3
        ggml_tensor * s3 = conv(s2, "st3.ds", 2, 1, ACT_NONE);          // 25
        s3 = hg_block(s3, "st3.b0", true);                              // 25,2048
        dump("st3", s3);

        *x4 = s0; *p8 = s1; *p16 = s2; *p32 = s3;
    }

    // ---- hybrid encoder

    ggml_tensor * repvgg(ggml_tensor * x, const std::string & pfx) {
        ggml_tensor * y = ggml_add(ctx,
            conv(x, pfx + ".c1", 1, 1, ACT_NONE),
            conv(x, pfx + ".c2", 1, 0, ACT_NONE));
        return ggml_silu(ctx, y);
    }

    ggml_tensor * csp(ggml_tensor * x, const std::string & pfx) {
        ggml_tensor * a = conv(x, pfx + ".c1", 1, 0, ACT_SILU);
        for (int i = 0; i < 3; i++) a = repvgg(a, pfx + ".bn" + std::to_string(i));
        ggml_tensor * b = conv(x, pfx + ".c2", 1, 0, ACT_SILU);
        return ggml_add(ctx, a, b);
    }

    ggml_tensor * interp(ggml_tensor * x, int w, int h, uint32_t mode) {
        return ggml_interpolate(ctx, x, w, h, x->ne[2], x->ne[3], mode);
    }

    void encoder(ggml_tensor * x4, ggml_tensor * p8r, ggml_tensor * p16r, ggml_tensor * p32r,
                 ggml_tensor * pos, ggml_tensor ** f8o, ggml_tensor ** n16o,
                 ggml_tensor ** n32o, ggml_tensor ** mfeat) {
        ggml_tensor * p8  = conv(p8r,  "enc_in0", 1, 0, ACT_NONE); // (100,100,256)
        ggml_tensor * p16 = conv(p16r, "enc_in1", 1, 0, ACT_NONE); // (50,50,256)
        ggml_tensor * p32 = conv(p32r, "enc_in2", 1, 0, ACT_NONE); // (25,25,256)

        // AIFI on p32 (post-norm)
        {
            ggml_tensor * s = to_seq(p32);                       // (256,625)
            ggml_tensor * qk = ggml_add(ctx, s, pos);
            ggml_tensor * at = mha(qk, s, "aifi");
            s = ln(ggml_add(ctx, s, at), "aifi.ln1");
            ggml_tensor * ff = lin(ggml_gelu_erf(ctx, lin(s, "aifi.fc1")), "aifi.fc2");
            s = ln(ggml_add(ctx, s, ff), "aifi.ln2");
            // back to image (25,25,256)
            ggml_tensor * t = ggml_reshape_3d(ctx, s, DM, 25, 25);
            p32 = ggml_cont(ctx, ggml_permute(ctx, t, 2, 0, 1, 3));
            dump("aifi", p32);
        }

        // FPN (top-down); laterals replace the stored top maps
        ggml_tensor * lat0 = conv(p32, "lat0", 1, 0, ACT_SILU);                 // 25
        ggml_tensor * up0  = interp(lat0, 50, 50, GGML_SCALE_MODE_NEAREST);
        ggml_tensor * f16  = csp(ggml_concat(ctx, up0, p16, 2), "fpn0");        // 50
        ggml_tensor * lat1 = conv(f16, "lat1", 1, 0, ACT_SILU);
        ggml_tensor * up1  = interp(lat1, 100, 100, GGML_SCALE_MODE_NEAREST);
        ggml_tensor * f8   = csp(ggml_concat(ctx, up1, p8, 2), "fpn1");         // 100
        dump("f8", f8);

        // PAN (bottom-up) against laterals
        ggml_tensor * d16 = conv(f8, "pand0", 2, 1, ACT_SILU);                  // 50
        ggml_tensor * n16 = csp(ggml_concat(ctx, d16, lat1, 2), "pan0");
        dump("n16", n16);
        ggml_tensor * d32 = conv(n16, "pand1", 2, 1, ACT_SILU);                 // 25
        ggml_tensor * n32 = csp(ggml_concat(ctx, d32, lat0, 2), "pan1");
        dump("n32", n32);

        // mask feature head on [f8, n16, n32] (V3 only)
        if (mfeat) {
            ggml_tensor * h0 = conv(f8, "mh0.0", 1, 1, ACT_SILU);                // 100,64
            ggml_tensor * h1 = conv(n16, "mh1.0", 1, 1, ACT_SILU);
            h1 = interp(h1, 100, 100, GGML_SCALE_MODE_BILINEAR);
            ggml_tensor * h2 = conv(n32, "mh2.0", 1, 1, ACT_SILU);
            h2 = interp(h2, 50, 50, GGML_SCALE_MODE_BILINEAR);
            h2 = conv(h2, "mh2.2", 1, 1, ACT_SILU);
            h2 = interp(h2, 100, 100, GGML_SCALE_MODE_BILINEAR);
            ggml_tensor * mf = ggml_add(ctx, ggml_add(ctx, h0, h1), h2);
            mf = conv(mf, "mh.out", 1, 1, ACT_SILU);                             // 100,64
            mf = interp(mf, 200, 200, GGML_SCALE_MODE_BILINEAR);                 // 200,64
            mf = ggml_add(ctx, mf, conv(x4, "mlat", 1, 1, ACT_SILU));
            mf = conv(mf, "mout.base", 1, 1, ACT_SILU);
            mf = conv(mf, "mout.conv", 1, 0, ACT_NONE);                          // 200,32
            dump("mask_feat", mf);
            *mfeat = mf;
        }

        *f8o = f8; *n16o = n16; *n32o = n32;
    }

    // ---- full graph

    void build_v4(graph_out & go, ggml_cgraph * gf) {
        go.image = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, IMG, IMG, 3, 1);
        ggml_set_name(go.image, "image");
        ggml_set_input(go.image);
        go.pos = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, DM, 625);
        ggml_set_name(go.pos, "pos");
        ggml_set_input(go.pos);
        go.valid = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, NTOK);
        ggml_set_name(go.valid, "valid");
        ggml_set_input(go.valid);
        go.anchor = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 10, NTOK);
        ggml_set_name(go.anchor, "anchor");
        ggml_set_input(go.anchor);
        go.coord = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 50, 50, 2);
        ggml_set_name(go.coord, "coord");
        ggml_set_input(go.coord);
        go.eye = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, NQ, NQ);
        ggml_set_name(go.eye, "eye");
        ggml_set_input(go.eye);

        ggml_tensor *x4, *p8, *p16, *p32;
        backbone(go.image, &x4, &p8, &p16, &p32);
        if (stop_after == 1) {
            ggml_set_output(p8); ggml_set_output(p16); ggml_set_output(p32);
            ggml_build_forward_expand(gf, p8);
            ggml_build_forward_expand(gf, p16);
            ggml_build_forward_expand(gf, p32);
            return;
        }

        ggml_tensor *f8, *n16, *n32;
        encoder(x4, p8, p16, p32, go.pos, &f8, &n16, &n32, nullptr);
        if (stop_after == 2) {
            ggml_set_output(f8); ggml_set_output(n16); ggml_set_output(n32);
            ggml_build_forward_expand(gf, f8);
            ggml_build_forward_expand(gf, n16);
            ggml_build_forward_expand(gf, n32);
            return;
        }

        ggml_tensor * s0 = to_seq(conv(f8,  "dec_in0", 1, 0, ACT_NONE));
        ggml_tensor * s1 = to_seq(conv(n16, "dec_in1", 1, 0, ACT_NONE));
        ggml_tensor * s2 = to_seq(conv(n32, "dec_in2", 1, 0, ACT_NONE));
        ggml_tensor * source = ggml_concat(ctx, ggml_concat(ctx, s0, s1, 1), s2, 1);
        dump("source", source);
        if (stop_after == 3) {
            ggml_set_output(source);
            ggml_build_forward_expand(gf, source);
            return;
        }

        ggml_tensor * memory = ggml_mul(ctx, source, go.valid);
        ggml_tensor * om = ln(lin(memory, "enc_out.l"), "enc_out.ln");
        ggml_tensor * ecls = lin(om, "score_head");
        ggml_tensor * targs[1] = { ecls };
        ggml_tensor * topk = ggml_custom_4d(ctx, GGML_TYPE_I32, NQ, 1, 1, 1,
                                            targs, 1, op_topk300, 1, nullptr);
        dump("topk_idx", topk);
        if (gpu_convs) tag_custom_op(topk, 13);
        ggml_tensor * target = ggml_get_rows(ctx, om, topk);
        dump("target", target);

        // V4: reference points come from the 10-D encoder box head + anchors.
        ggml_tensor * eref = ggml_add(ctx, mlp3(om, "ebbox"), go.anchor);
        dump("enc_ref_unact", eref);
        ggml_tensor * ref = ggml_sigmoid(ctx, ggml_get_rows(ctx, eref, topk)); // (10,300)

        ggml_tensor * x = target;
        for (int i = 0; i < 6; i++) {
            const std::string dp = "dec" + std::to_string(i);
            ggml_tensor * qpos = lin(ggml_relu(ctx, lin(ref, "qpos.0")), "qpos.1");
            ggml_tensor * qk = ggml_add(ctx, x, qpos);
            ggml_tensor * sa = mha(qk, x, dp + ".sa");
            x = ln(ggml_add(ctx, x, sa), dp + ".ln1");
            ggml_tensor * z = ggml_add(ctx, x, qpos);
            ggml_tensor * rect = quad_rect(ref);
            ggml_tensor * value = lin(source, dp + ".ca.vp");
            ggml_tensor * offs = lin(z, dp + ".ca.so");
            ggml_tensor * aw = lin(z, dp + ".ca.aw");
            ggml_tensor * cargs[4] = { ggml_cont(ctx, value), ggml_cont(ctx, offs),
                                       ggml_cont(ctx, aw), ggml_cont(ctx, rect) };
            ggml_tensor * ca = ggml_custom_4d(ctx, GGML_TYPE_F32, DM, NQ, 1, 1,
                                              cargs, 4, op_msdeform, GGML_N_TASKS_MAX, nullptr);
            tag_custom_op(ca, 2);
            ca = lin(ca, dp + ".ca.op");
            x = ln(ggml_add(ctx, x, ca), dp + ".ln2");
            ggml_tensor * ff = lin(ggml_relu(ctx, lin(x, dp + ".fc1")), dp + ".fc2");
            x = ln(ggml_add(ctx, x, ff), dp + ".ln3");
            dump(("hidden" + std::to_string(i)).c_str(), x);
            ggml_tensor * delta = mlp3(x, "dbbox" + std::to_string(i));
            ref = ggml_sigmoid(ctx, ggml_add(ctx, delta, inv_sigmoid(ref)));
        }

        go.logits = lin(x, "dcls5");
        go.boxes = ref;

        ggml_tensor * oh = lin(x, "ord5");
        ggml_tensor * q = lin(oh, "gp.q");
        ggml_tensor * k = lin(oh, "gp.k");
        ggml_tensor * rel_raw = ggml_scale(ctx, ggml_mul_mat(ctx, k, q), 1.0f / 8.0f);
        ggml_tensor * rel_dir = ggml_sub(ctx, rel_raw, ggml_transpose(ctx, rel_raw));

        ggml_tensor * roh = lin(x, "roor5");
        ggml_tensor * rq = lin(roh, "rgp.q");
        ggml_tensor * rk = lin(roh, "rgp.k");
        ggml_tensor * roor_raw = ggml_scale(ctx, ggml_mul_mat(ctx, rk, rq), 1.0f / 8.0f);
        go.roor = ggml_sub(ctx, roor_raw, go.eye);

        // S2R closure: A = sigmoid(roor); A /= max(rowsum,1);
        // closure = A + 0.5 A^2 + 0.25 A^3; rel = a*(closure-closure^T) + rel_dir
        ggml_tensor * adj = ggml_sigmoid(ctx, go.roor);
        ggml_tensor * rs = ggml_clamp(ctx, ggml_sum_rows(ctx, adj), 1.0f, FLT_MAX);
        adj = ggml_div(ctx, adj, ggml_repeat(ctx, rs, adj));
        ggml_tensor * a2 = matmul(adj, adj);
        ggml_tensor * a3 = matmul(a2, adj);
        ggml_tensor * closure = ggml_add(ctx, adj,
            ggml_add(ctx, ggml_scale(ctx, a2, 0.5f), ggml_scale(ctx, a3, 0.25f)));
        ggml_tensor * prop = ggml_sub(ctx, closure, ggml_transpose(ctx, closure));
        go.rel = ggml_add(ctx, ggml_scale(ctx, prop, m->s2r_a), rel_dir);

        // page-deformation head on the stride-16 feature map
        ggml_tensor * dc = ggml_concat(ctx, n16, go.coord, 2);
        ggml_tensor * dw = conv(dc, "dfm.0", 1, 1, ACT_RELU);
        dw = conv_dil(dw, "dfm.2", 2, ACT_RELU);
        dw = conv_dil(dw, "dfm.4", 4, ACT_RELU);
        dw = conv(dw, "dfm.6", 1, 0, ACT_NONE);
        go.warp = to_seq(dw);

        ggml_set_output(go.logits);
        ggml_set_output(go.boxes);
        ggml_set_output(go.rel);
        ggml_set_output(go.roor);
        ggml_set_output(go.warp);
        ggml_set_name(go.logits, "logits");
        ggml_set_name(go.boxes, "boxes10");
        ggml_set_name(go.rel, "rel");
        ggml_set_name(go.roor, "roor");
        ggml_set_name(go.warp, "warp_raw");

        ggml_build_forward_expand(gf, go.logits);
        ggml_build_forward_expand(gf, go.boxes);
        ggml_build_forward_expand(gf, go.rel);
        ggml_build_forward_expand(gf, go.roor);
        ggml_build_forward_expand(gf, go.warp);
        for (auto & d : go.dumps) ggml_build_forward_expand(gf, d.t);
    }

    void build(graph_out & go, ggml_cgraph * gf) {
        if (m->version == 4) { build_v4(go, gf); return; }
        out = &go;
        stop_after = getenv("PPDL_STOP") ? atoi(getenv("PPDL_STOP")) : 0;

        go.image = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, IMG, IMG, 3, 1);
        ggml_set_name(go.image, "image");
        ggml_set_input(go.image);
        go.pos = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, DM, 625);
        ggml_set_name(go.pos, "pos");
        ggml_set_input(go.pos);
        go.valid = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, NTOK);
        ggml_set_name(go.valid, "valid");
        ggml_set_input(go.valid);

        ggml_tensor *x4, *p8, *p16, *p32;
        backbone(go.image, &x4, &p8, &p16, &p32);
        if (trunc_t) {
            ggml_set_output(trunc_t);
            ggml_build_forward_expand(gf, trunc_t);
            return;
        }
        if (stop_after >= 5) { // 5=stem, 6=+st0, 7=+st1, 8=+st2, 9=+st3
            ggml_tensor * outs[4] = { x4, p8, p16, p32 };
            const int keep = stop_after - 5;
            for (int i = 0; i <= keep && i < 4; i++) ggml_set_output(outs[i]);
            for (int i = 0; i <= keep && i < 4; i++) ggml_build_forward_expand(gf, outs[i]);
            return;
        }
        if (stop_after == 1) {
            ggml_set_output(x4); ggml_set_output(p8); ggml_set_output(p16); ggml_set_output(p32);
            ggml_build_forward_expand(gf, x4);
            ggml_build_forward_expand(gf, p8);
            ggml_build_forward_expand(gf, p16);
            ggml_build_forward_expand(gf, p32);
            return;
        }

        ggml_tensor *f8, *n16, *n32, *mfeat;
        encoder(x4, p8, p16, p32, go.pos, &f8, &n16, &n32, &mfeat);
        if (stop_after == 2) {
            ggml_set_output(f8); ggml_set_output(n16); ggml_set_output(n32); ggml_set_output(mfeat);
            ggml_build_forward_expand(gf, f8);
            ggml_build_forward_expand(gf, n16);
            ggml_build_forward_expand(gf, n32);
            ggml_build_forward_expand(gf, mfeat);
            return;
        }

        // mask_feat flattened: (32, 40000)
        ggml_tensor * mflat = ggml_reshape_2d(ctx,
            ggml_cont(ctx, ggml_permute(ctx, mfeat, 1, 2, 0, 3)), 32, MASK_PIX);

        // decoder input projections + flatten + concat -> source (256,13125)
        ggml_tensor * s0 = to_seq(conv(f8,  "dec_in0", 1, 0, ACT_NONE));
        ggml_tensor * s1 = to_seq(conv(n16, "dec_in1", 1, 0, ACT_NONE));
        ggml_tensor * s2 = to_seq(conv(n32, "dec_in2", 1, 0, ACT_NONE));
        ggml_tensor * source = ggml_concat(ctx, ggml_concat(ctx, s0, s1, 1), s2, 1);
        dump("source", source);
        if (stop_after == 3) {
            ggml_set_output(source);
            ggml_build_forward_expand(gf, source);
            return;
        }

        // two-stage selection
        ggml_tensor * memory = ggml_mul(ctx, source, go.valid);
        ggml_tensor * om = ln(lin(memory, "enc_out.l"), "enc_out.ln");
        ggml_tensor * ecls = lin(om, "score_head");                    // (25,13125)
        ggml_tensor * targs[1] = { ecls };
        ggml_tensor * topk = ggml_custom_4d(ctx, GGML_TYPE_I32, NQ, 1, 1, 1,
                                            targs, 1, op_topk300, 1, nullptr);
        dump("topk_idx", topk);
        if (gpu_convs) {
            tag_custom_op(topk, 13); // GPU top-300: keeps the whole graph on CUDA
        }
        ggml_tensor * target = ggml_get_rows(ctx, om, topk);           // (256,300)
        dump("target", target);

        // enhanced reference from encoder masks
        ggml_tensor * outq0 = ln(target, "dec_norm");
        ggml_tensor * mq0 = mlp3(outq0, "mq");                          // (32,300)
        ggml_tensor * encm = ggml_mul_mat(ctx, mflat, ggml_cont(ctx, mq0)); // (40000,300)
        dump("enc_masks", encm);
        ggml_tensor * margs[1] = { encm };
        ggml_tensor * refu = ggml_custom_4d(ctx, GGML_TYPE_F32, 4, NQ, 1, 1,
                                            margs, 1, op_mask_box, GGML_N_TASKS_MAX, nullptr);
        tag_custom_op(refu, 1);
        dump("init_ref_unact", refu);
        ggml_tensor * ref = ggml_sigmoid(ctx, refu);

        // decoder layers
        ggml_tensor * x = target;
        for (int i = 0; i < 6; i++) {
            const std::string dp = "dec" + std::to_string(i);
            ggml_tensor * qpos = lin(ggml_relu(ctx, lin(ref, "qpos.0")), "qpos.1");
            // self attention
            ggml_tensor * qk = ggml_add(ctx, x, qpos);
            ggml_tensor * sa = mha(qk, x, dp + ".sa");
            x = ln(ggml_add(ctx, x, sa), dp + ".ln1");
            // cross attention (deformable)
            ggml_tensor * z = ggml_add(ctx, x, qpos);
            ggml_tensor * value = lin(source, dp + ".ca.vp");
            ggml_tensor * offs = lin(z, dp + ".ca.so");
            ggml_tensor * aw = lin(z, dp + ".ca.aw");
            ggml_tensor * cargs[4] = { ggml_cont(ctx, value), ggml_cont(ctx, offs),
                                       ggml_cont(ctx, aw), ggml_cont(ctx, ref) };
            ggml_tensor * ca = ggml_custom_4d(ctx, GGML_TYPE_F32, DM, NQ, 1, 1,
                                              cargs, 4, op_msdeform, GGML_N_TASKS_MAX, nullptr);
            tag_custom_op(ca, 2);
            ca = lin(ca, dp + ".ca.op");
            x = ln(ggml_add(ctx, x, ca), dp + ".ln2");
            // ffn
            ggml_tensor * ff = lin(ggml_relu(ctx, lin(x, dp + ".fc1")), dp + ".fc2");
            x = ln(ggml_add(ctx, x, ff), dp + ".ln3");
            dump(("hidden" + std::to_string(i)).c_str(), x);
            // box refinement (tied bbox head)
            ggml_tensor * delta = mlp3(x, "bbox_head");
            ref = ggml_sigmoid(ctx, ggml_add(ctx, delta, inv_sigmoid(ref)));
        }

        // heads on final layer
        ggml_tensor * outq = ln(x, "dec_norm");
        go.logits = lin(outq, "score_head");                            // (25,300)
        go.boxes  = ref;                                                 // (4,300)
        ggml_tensor * mq6 = mlp3(outq, "mq");
        if (stop_after < 4) {
            go.masks = ggml_mul_mat(ctx, mflat, ggml_cont(ctx, mq6));    // (40000,300)
        }
        // order head consumes the final decoder hidden (pre dec_norm), per the ONNX export
        ggml_tensor * oh = lin(x, "order5");
        ggml_tensor * gp = lin(oh, "gp");                                // (128,300)
        ggml_tensor * qv = ggml_cont(ctx, ggml_view_2d(ctx, gp, 64, NQ, gp->nb[1], 0));
        ggml_tensor * kv = ggml_cont(ctx, ggml_view_2d(ctx, gp, 64, NQ, gp->nb[1], 64 * sizeof(float)));
        go.order = ggml_scale(ctx, ggml_mul_mat(ctx, kv, qv), 1.0f / 8.0f); // (300k,300q)

        ggml_set_output(go.logits);
        ggml_set_output(go.boxes);
        ggml_set_output(go.order);
        ggml_set_output(go.masks);
        ggml_set_name(go.logits, "logits");
        ggml_set_name(go.boxes, "boxes");
        ggml_set_name(go.order, "order_raw");
        ggml_set_name(go.masks, "mask_logits");

        ggml_build_forward_expand(gf, go.logits);
        ggml_build_forward_expand(gf, go.boxes);
        ggml_build_forward_expand(gf, go.order);
        ggml_build_forward_expand(gf, go.masks);
        for (auto & d : go.dumps) ggml_build_forward_expand(gf, d.t);
    }
};

// ---------------------------------------------------------------- host-side constants

static void fill_pos_embed(std::vector<float> & pos) {
    // [sin_h | cos_h | sin_w | cos_w], H-outer, float64 math
    pos.resize((size_t) DM * 625);
    double omega[64];
    for (int i = 0; i < 64; i++) omega[i] = 1.0 / std::pow(10000.0, (double) i / 64.0);
    for (int h = 0; h < 25; h++) {
        for (int w = 0; w < 25; w++) {
            float * p = pos.data() + (size_t) (h * 25 + w) * DM;
            for (int i = 0; i < 64; i++) {
                p[i]       = (float) std::sin(h * omega[i]);
                p[64 + i]  = (float) std::cos(h * omega[i]);
                p[128 + i] = (float) std::sin(w * omega[i]);
                p[192 + i] = (float) std::cos(w * omega[i]);
            }
        }
    }
}

static void fill_valid_mask(std::vector<float> & vm) {
    vm.resize(NTOK);
    const float eps = 1e-2f;
    int t = 0;
    for (int l = 0; l < NLVL; l++) {
        const int W = LVL_W[l], H = LVL_H[l];
        const float wh = 0.05f * (float) std::pow(2.0f, (float) l);
        for (int y = 0; y < H; y++) {
            for (int x = 0; x < W; x++) {
                const float cx = ((float) x + 0.5f) / (float) W;
                const float cy = ((float) y + 0.5f) / (float) H;
                const bool ok = cx > eps && cx < 1.0f - eps &&
                                cy > eps && cy < 1.0f - eps &&
                                wh > eps && wh < 1.0f - eps;
                vm[t++] = ok ? 1.0f : 0.0f;
            }
        }
    }
}

// V4 anchors: [cx, cy, 8 corner offsets], inverse-sigmoid, invalid -> +inf.
static void fill_anchors_v4(std::vector<float> & a) {
    const float eps = 1e-2f;
    a.assign((size_t) 10 * NTOK, 0.0f);
    int t = 0;
    for (int l = 0; l < NLVL; l++) {
        const int W = LVL_W[l], H = LVL_H[l];
        const float half = 0.05f * (float) std::pow(2.0f, (float) l) * 0.5f;
        const float lo = 0.5f - half, hi = 0.5f + half;
        for (int y = 0; y < H; y++) {
            for (int x = 0; x < W; x++) {
                float v[10] = {
                    ((float) x + 0.5f) / (float) W, ((float) y + 0.5f) / (float) H,
                    lo, lo, hi, lo, hi, hi, lo, hi
                };
                bool ok = true;
                for (int k = 0; k < 10; k++) {
                    if (!(v[k] > eps && v[k] < 1.0f - eps)) { ok = false; break; }
                }
                float * p = a.data() + (size_t) t * 10;
                for (int k = 0; k < 10; k++) {
                    p[k] = ok ? std::log(v[k] / (1.0f - v[k])) : INFINITY;
                }
                t++;
            }
        }
    }
}

static void fill_coord_v4(std::vector<float> & c) {
    c.resize((size_t) 2 * 50 * 50);
    for (int y = 0; y < 50; y++) {
        for (int x = 0; x < 50; x++) {
            float gx = 2.0f * ((float) x + 0.5f) / 50.0f - 1.0f;
            float gy = 2.0f * ((float) y + 0.5f) / 50.0f - 1.0f;
            size_t p = ((size_t) y * 50 + x) * 2;
            c[p] = gx;
            c[p + 1] = gy;
        }
    }
}

static void fill_eye_v4(std::vector<float> & e) {
    e.assign((size_t) NQ * NQ, 0.0f);
    for (int i = 0; i < NQ; i++) e[(size_t) i * NQ + i] = 1e4f;
}

// ---------------------------------------------------------------- V4 postprocess

struct v4_edge { int i, j; float w; };

static bool v4_find_cycle_dfs(int u, const std::vector<std::vector<int>> & g,
                              std::vector<char> & vis, std::vector<char> & rec,
                              std::vector<int> & path, std::vector<int> & out) {
    vis[u] = 1; rec[u] = 1; path.push_back(u);
    for (int v : g[u]) {
        if (!vis[v]) {
            if (v4_find_cycle_dfs(v, g, vis, rec, path, out)) return true;
        } else if (rec[v]) {
            auto it = std::find(path.begin(), path.end(), v);
            out.assign(it, path.end());
            return true;
        }
    }
    path.pop_back(); rec[u] = 0;
    return false;
}

static bool v4_find_cycle(int n, const std::vector<v4_edge> & edges, std::vector<int> & cyc) {
    std::vector<std::vector<int>> g(n);
    for (auto & e : edges) g[e.i].push_back(e.j);
    std::vector<char> vis(n, 0), rec(n, 0);
    std::vector<int> path;
    for (int i = 0; i < n; i++) {
        if (!vis[i] && v4_find_cycle_dfs(i, g, vis, rec, path, cyc)) return true;
    }
    return false;
}

static std::vector<v4_edge> v4_remove_cycles(int n, std::vector<v4_edge> edges) {
    std::vector<int> cyc;
    while (v4_find_cycle(n, edges, cyc)) {
        int min_pos = -1; float min_w = FLT_MAX;
        for (size_t k = 0; k < cyc.size(); k++) {
            int a = cyc[k], b = cyc[(k + 1) % cyc.size()];
            for (size_t p = 0; p < edges.size(); p++) {
                if (edges[p].i == a && edges[p].j == b && edges[p].w < min_w) {
                    min_w = edges[p].w; min_pos = (int) p;
                }
            }
        }
        if (min_pos < 0) break;
        edges.erase(edges.begin() + min_pos);
    }
    return edges;
}

static std::vector<int> v4_topological_sort(int n, const std::vector<std::pair<int,int>> & edges,
                                            const std::vector<float> & rel) {
    std::vector<int> indeg(n, 0);
    std::vector<std::vector<int>> g(n);
    for (auto & e : edges) { g[e.first].push_back(e.second); indeg[e.second]++; }
    std::vector<int> cand;
    for (int i = 0; i < n; i++) if (!indeg[i]) cand.push_back(i);
    std::vector<int> out;
    while (!cand.empty()) {
        int best = cand[0];
        if (cand.size() > 1) {
            float best_score = -1.0f;
            for (int c : cand) {
                float s = 0.0f;
                for (int o : cand) if (o != c) s += rel[(size_t) c * n + o];
                if (s > best_score || (s == best_score && c < best)) { best_score = s; best = c; }
            }
        }
        cand.erase(std::find(cand.begin(), cand.end(), best));
        out.push_back(best);
        for (int nb : g[best]) if (--indeg[nb] == 0) cand.push_back(nb);
    }
    return out;
}

static std::vector<std::vector<int>> v4_components(int n, const std::vector<v4_edge> & edges) {
    std::vector<int> par(n);
    std::iota(par.begin(), par.end(), 0);
    std::function<int(int)> find = [&](int x) {
        while (par[x] != x) { par[x] = par[par[x]]; x = par[x]; }
        return x;
    };
    for (auto & e : edges) {
        int a = find(e.i), b = find(e.j);
        if (a != b) par[a] = b;
    }
    std::vector<int> root_idx(n, -1);
    std::vector<std::vector<int>> comps;
    for (int i = 0; i < n; i++) {
        int r = find(i);
        if (root_idx[r] < 0) { root_idx[r] = (int) comps.size(); comps.push_back({}); }
        comps[root_idx[r]].push_back(i);
    }
    return comps;
}

static std::vector<int> v4_order_single(int n, const std::vector<float> & roor,
                                        const std::vector<float> & rel) {
    std::vector<v4_edge> edges;
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            if (i != j && roor[(size_t) i * n + j] > 0.0f)
                edges.push_back({i, j, roor[(size_t) i * n + j]});
    edges = v4_remove_cycles(n, edges);
    std::vector<std::vector<int>> comps = v4_components(n, edges);

    std::vector<float> rs((size_t) n * n, 0.0f);
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            if (i == j) continue;
            float v = rel[(size_t) i * n + j];
            float a = std::exp(-std::fabs(v));
            rs[(size_t) i * n + j] = v >= 0.0f ? 1.0f / (1.0f + a) : a / (1.0f + a);
        }
    }
    std::vector<float> votes(n, 0.0f);
    for (int j = 0; j < n; j++) {
        float s = 0.0f;
        for (int i = 0; i < n; i++) s += rs[(size_t) i * n + j];
        votes[j] = s;
    }

    std::vector<std::vector<int>> seqs(comps.size());
    for (size_t ci = 0; ci < comps.size(); ci++) {
        auto comp = comps[ci];
        if (comp.size() == 1) { seqs[ci] = comp; continue; }
        std::sort(comp.begin(), comp.end());
        int m = (int) comp.size();
        std::vector<int> old2new(n, -1);
        for (int k = 0; k < m; k++) old2new[comp[k]] = k;
        std::vector<std::pair<int,int>> mapped;
        for (auto & e : edges) {
            if (old2new[e.i] >= 0 && old2new[e.j] >= 0)
                mapped.push_back({old2new[e.i], old2new[e.j]});
        }
        std::vector<float> local((size_t) m * m);
        for (int a = 0; a < m; a++)
            for (int b = 0; b < m; b++)
                local[(size_t) a * m + b] = rs[(size_t) comp[a] * n + comp[b]];
        auto lo = v4_topological_sort(m, mapped, local);
        seqs[ci].resize(m);
        for (int k = 0; k < m; k++) seqs[ci][k] = comp[lo[k]];
    }

    std::vector<std::pair<float,int>> avg;
    for (size_t ci = 0; ci < comps.size(); ci++) {
        float s = 0.0f;
        for (int v : comps[ci]) s += votes[v];
        avg.push_back({s / (float) comps[ci].size(), (int) ci});
    }
    std::stable_sort(avg.begin(), avg.end(), [](auto & a, auto & b) { return a.first < b.first; });
    std::vector<int> order_list, pos(n, 0);
    for (auto & p : avg) order_list.insert(order_list.end(), seqs[p.second].begin(), seqs[p.second].end());
    for (int r = 0; r < n; r++) pos[order_list[r]] = r;
    return pos;
}

static float v4_quad_area(const float * q) {
    float a = 0.0f;
    for (int i = 0; i < 4; i++) {
        int j = (i + 1) % 4;
        a += q[2 * i] * q[2 * j + 1] - q[2 * j] * q[2 * i + 1];
    }
    return std::fabs(a) * 0.5f;
}

struct v4_det {
    int q, c;
    float score;
    float quad[8];
    float xmin, ymin, xmax, ymax;
    int order;
};

// V4 deform head: 89x2500 raw -> [angle, confidence, shear, kx, ky].
static void v4_warp_params(const std::vector<float> & raw, const std::vector<float> & centers,
                           std::vector<float> & out) {
    out.assign(5, 0.0f);
    if (raw.size() < (size_t) 89 * 2500 || centers.size() < 41) return;
    const int P = 2500;
    std::vector<float> att(P), v(88, 0.0f);
    float amax = -FLT_MAX;
    for (int p = 0; p < P; p++) amax = std::max(amax, raw[p]);
    float asum = 0.0f;
    for (int p = 0; p < P; p++) { att[p] = std::exp(raw[p] - amax); asum += att[p]; }
    for (int p = 0; p < P; p++) att[p] /= asum;
    for (int j = 0; j < 88; j++) {
        const float * r = raw.data() + (size_t) (j + 1) * P;
        float s = 0.0f;
        for (int p = 0; p < P; p++) s += att[p] * r[p];
        v[j] = s;
    }
    // quadrant softmax over the first 4 values
    float qmax = *std::max_element(v.begin(), v.begin() + 4);
    float qsum = 0.0f, prob[4];
    for (int i = 0; i < 4; i++) { prob[i] = std::exp(v[i] - qmax); qsum += prob[i]; }
    int quad = 0;
    for (int i = 0; i < 4; i++) { prob[i] /= qsum; if (prob[i] > prob[quad]) quad = i; }

    auto softmax_weight = [&](int off, int n) {
        float mx = -FLT_MAX;
        for (int i = 0; i < n; i++) mx = std::max(mx, v[off + i]);
        float sum = 0.0f;
        for (int i = 0; i < n; i++) sum += std::exp(v[off + i] - mx);
        float acc = 0.0f;
        for (int i = 0; i < n; i++) acc += std::exp(v[off + i] - mx) / sum * centers[i];
        return acc;
    };

    float angle = 90.0f * (float) quad + 45.0f * v[4];
    while (angle >= 180.0f) angle -= 360.0f;
    while (angle < -180.0f) angle += 360.0f;
    out[0] = angle;
    out[1] = prob[quad];
    out[2] = 45.0f * v[5];
    out[3] = softmax_weight(6, 41);
    out[4] = softmax_weight(47, 41);
}

static void postprocess_v4(const std::vector<float> & logits,  // (300,25)
                           const std::vector<float> & boxes,   // (300,10) quad params
                           const std::vector<float> & rel,     // (300,300) fused
                           const std::vector<float> & roor,    // (300,300) raw
                           int ori_h, int ori_w, float thr,
                           std::vector<float> & out0,
                           std::vector<int32_t> & sel_out) {
    std::vector<float> scores((size_t) NQ * NC);
    for (size_t i = 0; i < scores.size(); i++) scores[i] = 1.0f / (1.0f + std::exp(-logits[i]));
    std::vector<int> fi(scores.size());
    std::iota(fi.begin(), fi.end(), 0);
    std::partial_sort(fi.begin(), fi.begin() + NQ, fi.end(), [&](int a, int b) {
        if (scores[a] != scores[b]) return scores[a] > scores[b];
        return a < b;
    });
    sel_out.assign(fi.begin(), fi.begin() + NQ);

    const float oh = (float) ori_h, ow = (float) ori_w;
    std::vector<v4_det> dets;
    for (int r = 0; r < NQ; r++) {
        int flat = fi[r], q = flat / NC, c = flat % NC;
        float score = scores[flat];
        if (score <= thr) continue;
        const float * b = boxes.data() + (size_t) q * 10;
        float cx = b[0], cy = b[1];
        float quad[8];
        for (int k = 0; k < 4; k++) {
            quad[2 * k]     = (cx + b[2 + 2 * k] - 0.5f) * ow;
            quad[2 * k + 1] = (cy + b[3 + 2 * k] - 0.5f) * oh;
        }
        v4_det d{q, c, score, {0}, 0, 0, 0, 0, 0};
        std::memcpy(d.quad, quad, sizeof(quad));
        d.xmin = std::min({quad[0], quad[2], quad[4], quad[6]});
        d.xmax = std::max({quad[0], quad[2], quad[4], quad[6]});
        d.ymin = std::min({quad[1], quad[3], quad[5], quad[7]});
        d.ymax = std::max({quad[1], quad[3], quad[5], quad[7]});
        dets.push_back(d);
    }
    if (dets.empty()) { out0.clear(); return; }

    std::vector<int> uniq;
    for (auto & d : dets) uniq.push_back(d.q);
    std::sort(uniq.begin(), uniq.end());
    uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
    int m = (int) uniq.size();
    std::vector<int> q2u(NQ, -1);
    for (int k = 0; k < m; k++) q2u[uniq[k]] = k;
    std::vector<float> sub_rel((size_t) m * m), sub_roor((size_t) m * m);
    for (int a = 0; a < m; a++) {
        for (int b = 0; b < m; b++) {
            sub_rel[(size_t) a * m + b]  = rel[(size_t) uniq[a] * NQ + uniq[b]];
            sub_roor[(size_t) a * m + b] = roor[(size_t) uniq[a] * NQ + uniq[b]];
        }
    }
    std::vector<int> pos = v4_order_single(m, sub_roor, sub_rel);
    for (auto & d : dets) d.order = pos[q2u[d.q]];

    // drop page-covering image blocks
    const float page_area = (float) ori_w * (float) ori_h;
    const float area_thr = (ori_w > ori_h ? 0.82f : 0.93f) * page_area;
    std::vector<v4_det> kept;
    for (auto & d : dets) {
        if (d.c == 14 && dets.size() > 1 && v4_quad_area(d.quad) > area_thr) continue;
        kept.push_back(d);
    }

    // conservative duplicate removal (AABB IoU >= 0.8), visual blocks exempt
    std::vector<char> drop(kept.size(), 0);
    for (size_t i = 0; i < kept.size(); i++) {
        if (drop[i]) continue;
        for (size_t j = i + 1; j < kept.size(); j++) {
            if (drop[j]) continue;
            bool vi = (kept[i].c == 3 || kept[i].c == 14 || kept[i].c == 20 || kept[i].c == 21);
            bool vj = (kept[j].c == 3 || kept[j].c == 14 || kept[j].c == 20 || kept[j].c == 21);
            if (vi && vj) continue;
            float iw = std::max(0.0f, std::min(kept[i].xmax, kept[j].xmax) - std::max(kept[i].xmin, kept[j].xmin));
            float ih = std::max(0.0f, std::min(kept[i].ymax, kept[j].ymax) - std::max(kept[i].ymin, kept[j].ymin));
            float inter = iw * ih;
            float aa = (kept[i].xmax - kept[i].xmin) * (kept[i].ymax - kept[i].ymin);
            float bb = (kept[j].xmax - kept[j].xmin) * (kept[j].ymax - kept[j].ymin);
            float uni = aa + bb - inter;
            if (uni > 0.0f && inter / uni >= 0.8f) {
                if (kept[i].score >= kept[j].score) drop[j] = 1;
                else { drop[i] = 1; break; }
            }
        }
    }
    std::vector<v4_det> final;
    for (size_t i = 0; i < kept.size(); i++) if (!drop[i]) final.push_back(kept[i]);
    std::sort(final.begin(), final.end(), [](auto & a, auto & b) {
        if (a.order != b.order) return a.order < b.order;
        return a.score > b.score;
    });

    out0.resize(final.size() * PPDL_V4_DET_FIELDS);
    for (size_t i = 0; i < final.size(); i++) {
        auto & d = final[i];
        float * o = out0.data() + i * PPDL_V4_DET_FIELDS;
        o[0] = (float) d.c;
        o[1] = d.score;
        std::memcpy(o + 2, d.quad, 8 * sizeof(float));
        o[10] = (float) d.order;
    }
}


static void postprocess(const std::vector<float> & logits,  // (300,25) row-major [q*25+c]
                        const std::vector<float> & boxes,   // (300,4)  [q*4+k] cxcywh
                        const std::vector<float> & order,   // [j + 300*i] = q_i . k_j / 8
                        const std::vector<float> & maskl,   // (300,40000)
                        int ori_h, int ori_w,
                        std::vector<float> & out0, std::vector<int32_t> & out2,
                        std::vector<int32_t> * sel_out = nullptr) {
    // reading order votes (Paddle semantics, verified against the ONNX export:
    // votes[n] = sum_m sigmoid(R[m,n] - R[n,m]) with R == our order matrix)
    std::vector<float> votes(NQ, 0.0f);
    for (int j = 0; j < NQ; j++) {
        float acc = 0.0f;
        for (int i = 0; i < NQ; i++) {
            if (i == j) continue;
            const float diff = order[(size_t) j + (size_t) NQ * i] - order[(size_t) i + (size_t) NQ * j];
            acc += 1.0f / (1.0f + std::exp(-diff));
        }
        votes[j] = acc;
    }
    std::vector<int> ptr(NQ);
    std::iota(ptr.begin(), ptr.end(), 0);
    std::stable_sort(ptr.begin(), ptr.end(), [&](int a, int b) { return votes[a] < votes[b]; });
    std::vector<int> order_seq(NQ);
    for (int r = 0; r < NQ; r++) order_seq[ptr[r]] = r;

    // flatten top-300 over 7500 scores
    std::vector<float> scores((size_t) NQ * NC);
    for (int q = 0; q < NQ; q++)
        for (int c = 0; c < NC; c++)
            scores[(size_t) q * NC + c] = 1.0f / (1.0f + std::exp(-logits[(size_t) q * NC + c]));
    std::vector<int> fi((size_t) NQ * NC);
    std::iota(fi.begin(), fi.end(), 0);
    std::partial_sort(fi.begin(), fi.begin() + NQ, fi.end(), [&](int a, int b) {
        if (scores[a] != scores[b]) return scores[a] > scores[b];
        return a < b;
    });

    // coordinate restore, ONNX style
    const float sf_h = (float) IMG / (float) ori_h;
    const float sf_w = (float) IMG / (float) ori_w;
    const float oh = std::floor((float) IMG / sf_h + 0.5f);
    const float ow = std::floor((float) IMG / sf_w + 0.5f);

    out0.resize((size_t) NQ * 7);
    out2.assign((size_t) NQ * MASK_PIX, 0);
    if (sel_out) {
        sel_out->resize(NQ);
        for (int r = 0; r < NQ; r++) (*sel_out)[r] = fi[r];
    }
    for (int r = 0; r < NQ; r++) {
        const int flat = fi[r];
        const int q = flat / NC, c = flat % NC;
        const float * b = boxes.data() + (size_t) q * 4;
        const float x1 = (b[0] - b[2] * 0.5f) * ow;
        const float y1 = (b[1] - b[3] * 0.5f) * oh;
        const float x2 = (b[0] + b[2] * 0.5f) * ow;
        const float y2 = (b[1] + b[3] * 0.5f) * oh;
        float * o = out0.data() + (size_t) r * 7;
        o[0] = (float) c;
        o[1] = scores[flat];
        o[2] = x1; o[3] = y1; o[4] = x2; o[5] = y2;
        o[6] = (float) order_seq[q];
        const float * ml = maskl.data() + (size_t) q * MASK_PIX;
        int32_t * mo = out2.data() + (size_t) r * MASK_PIX;
        for (int p = 0; p < MASK_PIX; p++) mo[p] = ml[p] > 0.0f ? 1 : 0;
    }
}

// ---------------------------------------------------------------- profiling

// PPDL_PROFILE=1: phase timing via sched eval callback. Sync points are the
// custom ops; each phase time = that op + all async GPU work queued before it.
struct prof_ctx {
    std::vector<std::pair<std::string, double>> rows; // name, ms
    std::chrono::steady_clock::time_point t0;
    ggml_backend_sched_t sched = nullptr;
};

static bool prof_cb(struct ggml_tensor * t, bool ask, void * ud) {
    prof_ctx * p = (prof_ctx *) ud;
    if (ask) {
        return t->op == GGML_OP_CUSTOM;
    }
    const double ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - p->t0).count();
    char buf[160];
    const char * bn = "?";
    if (p->sched) {
        ggml_backend_t b = ggml_backend_sched_get_tensor_backend(p->sched, t);
        if (b) bn = ggml_backend_name(b);
    }
    snprintf(buf, sizeof buf, "%s %s [%s] ne=(%lld,%lld,%lld,%lld)",
             ggml_op_desc(t), t->name[0] ? t->name : "", bn,
             (long long) t->ne[0], (long long) t->ne[1],
             (long long) t->ne[2], (long long) t->ne[3]);
    p->rows.push_back({std::string(buf), ms});
    p->t0 = std::chrono::steady_clock::now();
    return true;
}

static bool prof_enabled() {
    const char * e = getenv("PPDL_PROFILE");
    return e && *e && *e != '0';
}

static void prof_report(const prof_ctx & p) {
    // rows accumulate across iterations; report the last iteration's slice
    size_t start = 0;
    for (size_t i = 0; i < p.rows.size(); i++) {
        if (p.rows[i].first.rfind("CUSTOM topk300", 0) == 0) start = i;
    }
    fprintf(stderr, "==== phase profile (last iter, top 40 by ms) ====\n");
    std::vector<size_t> idx;
    for (size_t i = start; i < p.rows.size(); i++) idx.push_back(i);
    std::partial_sort(idx.begin(), idx.begin() + std::min<size_t>(40, idx.size()), idx.end(),
                      [&](size_t a, size_t b) { return p.rows[a].second > p.rows[b].second; });
    double total = 0;
    for (size_t i = start; i < p.rows.size(); i++) total += p.rows[i].second;
    for (size_t k = 0; k < std::min<size_t>(40, idx.size()); k++) {
        const auto & r = p.rows[idx[k]];
        fprintf(stderr, "%8.2f ms %5.1f%% %s\n", r.second, 100.0 * r.second / total, r.first.c_str());
    }
    fprintf(stderr, "sum-of-phases %.1f ms over %zu sync points\n", total, p.rows.size() - start);
}

// ---------------------------------------------------------------- C API

// ---------------------------------------------------------------- C API

struct ppdl_ctx {
    model m;
    std::vector<ggml_backend_t> backends;
    ggml_context * ctx0        = nullptr;
    ggml_backend_sched_t sched = nullptr;
    ggml_cgraph * gf           = nullptr;
    graph_out go;
    bool computed = false;
    std::vector<float>   out0;
    std::vector<int32_t> out2;
    std::vector<float>   raw_logits;   // (300,25)
    std::vector<float>   raw_boxes;    // (300,4) V3 cxcywh / (300,10) V4 quad params
    std::vector<float>   raw_order;    // (300,300) V3 order / V4 fused rel
    std::vector<float>   raw_roor;     // (300,300) V4 raw ROOR logits
    std::vector<float>   raw_warp;     // (89,2500) V4 deform head
    std::vector<float>   warp;         // V4 [5]
    std::vector<float>   warp_centers; // V4 deform bin centers (41)
    std::vector<int32_t> raw_sel;      // flat indices chosen by postprocess top-300
    int32_t              det_fields = 7;
    int32_t              num_dets = NQ;
    prof_ctx prof;
    bool profile = false;
};

static bool write_file(const std::string & path, const void * src, size_t nbytes) {
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) return false;
    const size_t wr = fwrite(src, 1, nbytes, f);
    fclose(f);
    return wr == nbytes;
}

extern "C" PPDL_API ppdl_ctx * ppdl_init_ex(const char * model_path, int backend, int enable_dumps) {
    // TF32 matmul on Ampere+ loses ~3 decimal digits; force full FP32 for ONNX parity
#ifdef _WIN32
    _putenv_s("NVIDIA_TF32_OVERRIDE", "0");
#else
    setenv("NVIDIA_TF32_OVERRIDE", "0", 1);
#endif
    ppdl_ctx * c = new ppdl_ctx();

    if (backend == PPDL_BACKEND_CUDA) {
        ggml_backend_t gpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
        if (!gpu) { fprintf(stderr, "ppdl: no GPU backend available\n"); delete c; return nullptr; }
        c->backends.push_back(gpu);
    }
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    c->backends.push_back(cpu);
    if (backend == PPDL_BACKEND_CPU) {
        // ggml defaults to GGML_DEFAULT_N_THREADS (4); use physical cores unless told otherwise.
        int nt = 0;
        if (const char * s = getenv("PPDL_CPU_THREADS")) nt = atoi(s);
        if (nt <= 0) nt = (int) std::max(1u, std::thread::hardware_concurrency());
        ggml_backend_cpu_set_n_threads(cpu, nt);
        fprintf(stderr, "ppdl: cpu threads %d\n", nt);
    }

    if (!load_model(c->m, model_path, c->backends[0])) {
        fprintf(stderr, "ppdl: failed to load %s\n", model_path);
        ppdl_free(c);
        return nullptr;
    }
    if (backend == PPDL_BACKEND_CUDA) {
        repack_convs(c->m, c->backends[0]);
    }
    fprintf(stderr, "ppdl: loaded %s (%lld tensors) on %s\n", model_path,
            (long long) gguf_get_n_tensors(c->m.gctx), ggml_backend_name(c->backends[0]));

    const size_t GRAPH_NODES = 8192;
    const size_t meta_size = 64 * 1024 * (size_t) ggml_tensor_overhead()
                           + ggml_graph_overhead_custom(GRAPH_NODES, false);
    ggml_init_params ip = { meta_size, nullptr, true };
    c->ctx0 = ggml_init(ip);
    c->gf = ggml_new_graph_custom(c->ctx0, GRAPH_NODES, false);

    builder B;
    B.ctx = c->ctx0; B.m = &c->m; B.want_dumps = enable_dumps != 0;
    B.gpu_convs = (backend == PPDL_BACKEND_CUDA);
    B.build(c->go, c->gf);
    fprintf(stderr, "ppdl: graph %d nodes\n", ggml_graph_n_nodes(c->gf));

    // parallel=true: run the CPU split (topk300) concurrently with GPU splits
    c->sched = ggml_backend_sched_new(
        c->backends.data(), nullptr, (int) c->backends.size(), GRAPH_NODES, true, true);
    if (!ggml_backend_sched_alloc_graph(c->sched, c->gf)) {
        fprintf(stderr, "ppdl: sched alloc failed\n");
        ppdl_free(c);
        return nullptr;
    }

    c->profile = prof_enabled();
    if (c->profile) {
        c->prof.sched = c->sched;
        c->prof.t0 = std::chrono::steady_clock::now();
        ggml_backend_sched_set_eval_callback(c->sched, prof_cb, &c->prof);
        fprintf(stderr, "ppdl: phase profiling enabled\n");
    }

    std::vector<float> pos, vm;
    fill_pos_embed(pos);
    fill_valid_mask(vm);
    if (c->go.pos->buffer) ggml_backend_tensor_set(c->go.pos, pos.data(), 0, pos.size() * 4);
    if (c->go.valid->buffer) ggml_backend_tensor_set(c->go.valid, vm.data(), 0, vm.size() * 4);
    if (c->m.version == 4) {
        std::vector<float> anchor, coord, eye;
        fill_anchors_v4(anchor);
        fill_coord_v4(coord);
        fill_eye_v4(eye);
        ggml_backend_tensor_set(c->go.anchor, anchor.data(), 0, anchor.size() * 4);
        ggml_backend_tensor_set(c->go.coord, coord.data(), 0, coord.size() * 4);
        ggml_backend_tensor_set(c->go.eye, eye.data(), 0, eye.size() * 4);
        c->det_fields = PPDL_V4_DET_FIELDS;
        ggml_tensor * bc = ggml_get_tensor(c->m.ctx_w, "dfm.bin_centers");
        if (bc) {
            c->warp_centers.resize(41);
            ggml_backend_tensor_get(bc, c->warp_centers.data(), 0, 41 * sizeof(float));
        }
    }
    return c;
}

extern "C" PPDL_API ppdl_ctx * ppdl_init(const char * model_path, int backend) {
    return ppdl_init_ex(model_path, backend, 0);
}

extern "C" PPDL_API int ppdl_infer(ppdl_ctx * c, const float * image_chw,
                                   int ori_h, int ori_w, ppdl_result * result) {
    return ppdl_infer_ex(c, image_chw, ori_h, ori_w, 0.0f, result);
}

extern "C" PPDL_API int ppdl_infer_ex(ppdl_ctx * c, const float * image_chw,
                                      int ori_h, int ori_w, float score_threshold,
                                      ppdl_result * result) {
    if (!c || !image_chw || !result) return 1;
    if (ori_h <= 0 || ori_w <= 0) return 1;

    ggml_backend_tensor_set(c->go.image, image_chw, 0, (size_t) 3 * IMG * IMG * 4);

    const auto t0 = std::chrono::steady_clock::now();
    if (c->profile) c->prof.t0 = std::chrono::steady_clock::now();
    if (ggml_backend_sched_graph_compute(c->sched, c->gf) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "ppdl: graph compute failed\n");
        return 2;
    }
    const auto t1 = std::chrono::steady_clock::now();
    c->computed = true;
    if (c->profile) prof_report(c->prof);

    if (!c->go.logits) { // truncated graph: timing only (PPDL_STOP)
        result->dets = nullptr; result->num_dets = 0; result->masks = nullptr;
        result->infer_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        result->graph_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        result->version = c->m.version; result->det_fields = c->det_fields;
        result->warp = nullptr;
        return 0;
    }
    if (getenv("PPDL_STOP_AFTER_GRAPH")) { // isolate graph vs postprocess
        result->dets = nullptr; result->num_dets = 0; result->masks = nullptr;
        result->infer_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        result->graph_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        result->version = c->m.version; result->det_fields = c->det_fields;
        result->warp = nullptr;
        return 0;
    }

    std::vector<float> logits((size_t) NQ * NC);
    ggml_backend_tensor_get(c->go.logits, logits.data(), 0, logits.size() * 4);
    c->raw_logits = logits;
    c->raw_sel.clear();

    if (c->m.version == 4) {
        std::vector<float> boxes((size_t) NQ * 10);
        std::vector<float> rel((size_t) NQ * NQ), roor((size_t) NQ * NQ);
        std::vector<float> warp_raw((size_t) 89 * 2500);
        ggml_backend_tensor_get(c->go.boxes, boxes.data(), 0, boxes.size() * 4);
        ggml_backend_tensor_get(c->go.rel, rel.data(), 0, rel.size() * 4);
        ggml_backend_tensor_get(c->go.roor, roor.data(), 0, roor.size() * 4);
        ggml_backend_tensor_get(c->go.warp, warp_raw.data(), 0, warp_raw.size() * 4);
        c->raw_boxes = boxes; c->raw_order = rel; c->raw_roor = roor; c->raw_warp = warp_raw;
        postprocess_v4(logits, boxes, rel, roor, ori_h, ori_w, score_threshold,
                       c->out0, c->raw_sel);
        v4_warp_params(warp_raw, c->warp_centers, c->warp);
        c->num_dets = (int32_t) (c->out0.size() / PPDL_V4_DET_FIELDS);
        result->masks = nullptr;
        result->warp = c->warp.data();
    } else {
        std::vector<float> boxes((size_t) NQ * 4);
        std::vector<float> order((size_t) NQ * NQ), maskl((size_t) NQ * MASK_PIX);
        ggml_backend_tensor_get(c->go.boxes, boxes.data(), 0, boxes.size() * 4);
        ggml_backend_tensor_get(c->go.order, order.data(), 0, order.size() * 4);
        if (c->go.masks) ggml_backend_tensor_get(c->go.masks, maskl.data(), 0, maskl.size() * 4);
        c->raw_boxes = boxes; c->raw_order = order;
        postprocess(logits, boxes, order, maskl, ori_h, ori_w, c->out0, c->out2, &c->raw_sel);
        c->num_dets = NQ;
        result->masks = c->out2.data();
        result->warp = nullptr;
    }

    result->dets = c->out0.data();
    result->num_dets = c->num_dets;
    result->version = c->m.version;
    result->det_fields = c->det_fields;
    result->infer_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    result->graph_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return 0;
}

extern "C" PPDL_API int ppdl_dump(ppdl_ctx * c, const char * dir) {
    if (!c || !dir) return 1;
    if (c->go.dumps.empty()) { fprintf(stderr, "ppdl: dumps not enabled\n"); return 1; }
    if (!c->computed) { fprintf(stderr, "ppdl: no inference to dump\n"); return 1; }
    MKDIR(dir);
    std::string meta = std::string(dir) + "/shapes.txt";
    FILE * mf = fopen(meta.c_str(), "w");
    if (!mf) return 1;
    for (auto & d : c->go.dumps) {
        std::vector<uint8_t> buf(ggml_nbytes(d.t));
        ggml_backend_tensor_get(d.t, buf.data(), 0, buf.size());
        write_file(std::string(dir) + "/" + d.name + ".bin", buf.data(), buf.size());
        fprintf(mf, "%s %s %lld %lld %lld %lld\n", d.name.c_str(),
                ggml_type_name(d.t->type),
                (long long) d.t->ne[0], (long long) d.t->ne[1],
                (long long) d.t->ne[2], (long long) d.t->ne[3]);
    }
    fclose(mf);
    fprintf(stderr, "ppdl: dumped %zu tensors to %s\n", c->go.dumps.size(), dir);
    return 0;
}

extern "C" PPDL_API int ppdl_dump_raw(ppdl_ctx * c, const char * pfx) {
    if (!c || !pfx) return 1;
    if (!c->computed) { fprintf(stderr, "ppdl: no inference to dump\n"); return 1; }
    write_file(std::string(pfx) + "logits.bin", c->raw_logits.data(), c->raw_logits.size() * 4);
    write_file(std::string(pfx) + "boxes.bin",  c->raw_boxes.data(),  c->raw_boxes.size() * 4);
    write_file(std::string(pfx) + "order.bin",  c->raw_order.data(),  c->raw_order.size() * 4);
    write_file(std::string(pfx) + "sel.bin",    c->raw_sel.data(),    c->raw_sel.size() * 4);
    if (c->m.version == 4) {
        write_file(std::string(pfx) + "roor.bin", c->raw_roor.data(), c->raw_roor.size() * 4);
        write_file(std::string(pfx) + "warp_raw.bin", c->raw_warp.data(), c->raw_warp.size() * 4);
        write_file(std::string(pfx) + "warp.bin", c->warp.data(), c->warp.size() * 4);
    }
    return 0;
}

extern "C" PPDL_API void ppdl_free(ppdl_ctx * c) {
    if (!c) return;
    const bool trace = getenv("PPDL_FREE_TRACE") != nullptr;
#define FREE_STEP(n, expr) do { if (trace) fprintf(stderr, "[free] %s\n", n); expr; } while (0)
    if (c->sched) FREE_STEP("sched", ggml_backend_sched_free(c->sched));
    if (c->ctx0)  FREE_STEP("ctx0", ggml_free(c->ctx0));
    if (c->m.rbuf)  FREE_STEP("rbuf", ggml_backend_buffer_free(c->m.rbuf));
    if (c->m.ctx_r) FREE_STEP("ctx_r", ggml_free(c->m.ctx_r));
    if (c->m.wbuf)  FREE_STEP("wbuf", ggml_backend_buffer_free(c->m.wbuf));
    if (c->m.gctx)  FREE_STEP("gctx", gguf_free(c->m.gctx));
    if (c->m.ctx_w) FREE_STEP("ctx_w", ggml_free(c->m.ctx_w));
    for (auto b : c->backends) FREE_STEP("backend", ggml_backend_free(b));
    if (trace) fprintf(stderr, "[free] delete\n");
    delete c;
#undef FREE_STEP
}
