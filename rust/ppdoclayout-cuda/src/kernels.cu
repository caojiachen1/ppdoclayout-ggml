// CUDA kernels for the native PP-DocLayout engine.
// All activations are NHWC (row-major [pixel][channel]); GEMMs are done by cuBLAS.
extern "C" {

#define ACT_NONE 0
#define ACT_RELU 1
#define ACT_SILU 2
#define ACT_GELU 3

__device__ __forceinline__ float actf(float v, int act) {
    if (act == ACT_RELU) return fmaxf(v, 0.0f);
    if (act == ACT_SILU) return v / (1.0f + expf(-v));
    if (act == ACT_GELU) return 0.5f * v * (1.0f + erff(v * 0.70710678118654752440f));
    return v;
}

// ---------------------------------------------------------------- basic

__global__ void k_chw_to_nhwc(const float * __restrict__ in, float * __restrict__ out,
                              int C, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n = H * W * C;
    if (idx >= n) return;
    int c = idx % C;
    int p = idx / C;
    out[idx] = in[(size_t)c * H * W + p];
}

__global__ void k_bias_act(float * __restrict__ x, const float * __restrict__ b,
                           int rows, int C, int act) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t n = (size_t)rows * C;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (; i < n; i += stride) {
        int c = (int)(i % C);
        x[i] = actf(x[i] + b[c], act);
    }
}

__global__ void k_bias_act2(const float * __restrict__ in, const float * __restrict__ b,
                            float * __restrict__ out, int rows, int C, int act) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t n = (size_t)rows * C;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (; i < n; i += stride) {
        int c = (int)(i % C);
        out[i] = actf(in[i] + b[c], act);
    }
}

__global__ void k_act(float * __restrict__ x, size_t n, int act) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (; i < n; i += stride) x[i] = actf(x[i], act);
}

__global__ void k_add_inplace(float * __restrict__ dst, const float * __restrict__ src, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (; i < n; i += stride) dst[i] += src[i];
}

__global__ void k_add_out(float * __restrict__ dst, const float * __restrict__ a,
                          const float * __restrict__ b, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (; i < n; i += stride) dst[i] = a[i] + b[i];
}

__global__ void k_mul_inplace(float * __restrict__ dst, const float * __restrict__ m, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (; i < n; i += stride) dst[i] *= m[i];
}

// row-wise layernorm over C channels (in place)
__global__ void k_ln(float * __restrict__ x, const float * __restrict__ w,
                     const float * __restrict__ b, int rows, int C) {
    int r = blockIdx.x;
    if (r >= rows) return;
    float * row = x + (size_t)r * C;
    float s = 0.0f, ss = 0.0f;
    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        float v = row[i];
        s += v;
        ss += v * v;
    }
    __shared__ float sh[2][32];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int o = 16; o > 0; o >>= 1) {
        s += __shfl_down_sync(0xffffffff, s, o);
        ss += __shfl_down_sync(0xffffffff, ss, o);
    }
    if (lane == 0) { sh[0][warp] = s; sh[1][warp] = ss; }
    __syncthreads();
    int nw = (blockDim.x + 31) >> 5;
    if (warp == 0) {
        s = (lane < nw) ? sh[0][lane] : 0.0f;
        ss = (lane < nw) ? sh[1][lane] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) {
            s += __shfl_down_sync(0xffffffff, s, o);
            ss += __shfl_down_sync(0xffffffff, ss, o);
        }
        if (lane == 0) { sh[0][0] = s; sh[1][0] = ss; }
    }
    __syncthreads();
    float mean = sh[0][0] / (float)C;
    float var = sh[1][0] / (float)C - mean * mean;
    float inv = rsqrtf(var + 1e-5f);
    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        row[i] = (row[i] - mean) * inv * w[i] + b[i];
    }
}

// x = ln(x + res)
__global__ void k_ln_res(float * __restrict__ x, const float * __restrict__ res,
                         const float * __restrict__ w, const float * __restrict__ b,
                         int rows, int C) {
    int r = blockIdx.x;
    if (r >= rows) return;
    float * row = x + (size_t)r * C;
    const float * rr = res + (size_t)r * C;
    float s = 0.0f, ss = 0.0f;
    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        float v = row[i] + rr[i];
        row[i] = v;
        s += v;
        ss += v * v;
    }
    __shared__ float sh[2][32];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int o = 16; o > 0; o >>= 1) {
        s += __shfl_down_sync(0xffffffff, s, o);
        ss += __shfl_down_sync(0xffffffff, ss, o);
    }
    if (lane == 0) { sh[0][warp] = s; sh[1][warp] = ss; }
    __syncthreads();
    int nw = (blockDim.x + 31) >> 5;
    if (warp == 0) {
        s = (lane < nw) ? sh[0][lane] : 0.0f;
        ss = (lane < nw) ? sh[1][lane] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) {
            s += __shfl_down_sync(0xffffffff, s, o);
            ss += __shfl_down_sync(0xffffffff, ss, o);
        }
        if (lane == 0) { sh[0][0] = s; sh[1][0] = ss; }
    }
    __syncthreads();
    float mean = sh[0][0] / (float)C;
    float var = sh[1][0] / (float)C - mean * mean;
    float inv = rsqrtf(var + 1e-5f);
    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        row[i] = (row[i] - mean) * inv * w[i] + b[i];
    }
}

__global__ void k_mul_rows(float * __restrict__ dst, const float * __restrict__ src,
                           const float * __restrict__ v, int rows, int C) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t n = (size_t)rows * C;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (; i < n; i += stride) dst[i] = src[i] * v[i / C];
}

__global__ void k_scale(float * __restrict__ x, float s, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (; i < n; i += stride) x[i] *= s;
}

__global__ void k_copy(const float * __restrict__ src, float * __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

__global__ void k_sigmoid(float * __restrict__ x, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (; i < n; i += stride) x[i] = 1.0f / (1.0f + expf(-x[i]));
}

__device__ __forceinline__ float invsig(float v) {
    v = fminf(fmaxf(v, 0.0f), 1.0f);
    float a = fmaxf(v, 1e-5f);
    float b = fmaxf(1.0f - v, 1e-5f);
    return logf(a / b);
}

// ref = sigmoid(delta + invsigmoid(ref))
__global__ void k_ref_update(float * __restrict__ ref, const float * __restrict__ delta, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (; i < n; i += stride) {
        float v = delta[i] + invsig(ref[i]);
        ref[i] = 1.0f / (1.0f + expf(-v));
    }
}

__global__ void k_upsample2(const float * __restrict__ in, float * __restrict__ out,
                            int H, int W, int C) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int OH = H * 2, OW = W * 2;
    if (idx >= OH * OW * C) return;
    int c = idx % C;
    int p = idx / C;
    int y = p / OW, x = p % OW;
    out[idx] = in[((size_t)(y >> 1) * W + (x >> 1)) * C + c];
}

// 2x2 stride 1 max pool, writes into `out` with channel stride OC (may be a channel slice)
__global__ void k_pool2(const float * __restrict__ in, float * __restrict__ out,
                        int H, int W, int C, int OC, int coff) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int OH = H - 1, OW = W - 1;
    if (idx >= OH * OW * C) return;
    int c = idx % C;
    int p = idx / C;
    int y = p / OW, x = p % OW;
    float m = -1e30f;
    for (int dy = 0; dy < 2; dy++)
        for (int dx = 0; dx < 2; dx++) {
            float v = in[((size_t)(y + dy) * W + (x + dx)) * C + c];
            m = fmaxf(m, v);
        }
    out[(size_t)p * OC + coff + c] = m;
}

__global__ void k_concat2(const float * __restrict__ a, const float * __restrict__ b,
                          float * __restrict__ out, int HW, int Ca, int Cb) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int Ct = Ca + Cb;
    if (idx >= HW * Ct) return;
    int c = idx % Ct;
    int p = idx / Ct;
    out[idx] = c < Ca ? a[(size_t)p * Ca + c] : b[(size_t)p * Cb + (c - Ca)];
}

__global__ void k_pad_rb(const float * __restrict__ in, float * __restrict__ out,
                         int H, int W, int C) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int OH = H + 1, OW = W + 1;
    if (idx >= OH * OW * C) return;
    int c = idx % C;
    int p = idx / C;
    int y = p / OW, x = p % OW;
    out[idx] = (y < H && x < W) ? in[((size_t)y * W + x) * C + c] : 0.0f;
}

__global__ void k_gather(const float * __restrict__ src, const int * __restrict__ idx,
                         float * __restrict__ out, int rows, int K) {
    int r = blockIdx.x;
    int k = threadIdx.x;
    if (r >= rows || k >= K) return;
    out[(size_t)r * K + k] = src[(size_t)idx[r] * K + k];
}

// ---------------------------------------------------------------- top-300

// lg [ntok, nc] -> out [nq] top indices by max class logit (descending, ties lower idx)
#define TOPK_TP 13
__global__ void k_topk(const float * __restrict__ lg, int * __restrict__ out,
                       int ntok, int nc, int nq) {
    __shared__ unsigned long long red[8];
    unsigned long long key[32];
    int cnt = 0;
    for (int q = threadIdx.x; q < ntok; q += 256) {
        const float * p = lg + (size_t)q * nc;
        float m = p[0];
        for (int c = 1; c < nc; c++) m = fmaxf(m, p[c]);
        unsigned int u = __float_as_uint(m);
        u ^= (u >> 31) ? 0xFFFFFFFFu : 0x80000000u;
        key[cnt++] = ((unsigned long long)u << 32) | (unsigned long long)(0xFFFFFFFFu - (unsigned int)q);
    }
    for (int i = 0; i < cnt; i++) {
        unsigned long long v = key[i];
        int j = i - 1;
        while (j >= 0 && key[j] < v) { key[j + 1] = key[j]; j--; }
        key[j + 1] = v;
    }
    for (; cnt < 32; cnt++) key[cnt] = 0;
    for (int r = 0; r < nq; r++) {
        unsigned long long best = key[0];
        for (int off = 16; off > 0; off >>= 1) {
            unsigned long long o = __shfl_down_sync(0xFFFFFFFFu, best, off);
            best = (best > o) ? best : o;
        }
        int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
        if (lane == 0) red[wid] = best;
        __syncthreads();
        if (threadIdx.x == 0) {
            unsigned long long m = red[0];
            for (int i = 1; i < 8; i++) m = (red[i] > m) ? red[i] : m;
            red[0] = m;
        }
        __syncthreads();
        unsigned long long w = red[0];
        int wq = (int)(0xFFFFFFFFu - (unsigned int)(w & 0xFFFFFFFFu));
        if (threadIdx.x == 0) out[r] = wq;
        if ((int)threadIdx.x == (wq & 255)) {
            for (int i = 0; i < 31; i++) key[i] = key[i + 1];
            key[31] = 0;
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------- winograd F(4,3)

__constant__ float WG_B4[36] = {
     0.156081140f, -0.005399639f, -0.912340343f, -0.209068865f,  0.695356965f,  0.124203928f,
    -0.153710172f, -0.110961877f,  0.797504783f,  0.794400156f,  0.002377054f, -0.019845223f,
     0.423170745f, -0.936912060f, -0.566737831f,  0.947692990f,  0.041719031f, -0.024267767f,
    -0.338096678f,  0.120876059f,  1.953236461f, -0.181245893f, -1.540627480f,  0.223424435f,
     0.295037359f,  0.647394836f, -0.185275897f, -0.582640827f, -0.011674470f,  0.014480385f,
     0.198828861f, -0.241681889f, -0.911203325f,  0.846514463f,  0.049163014f, -0.022408651f,
};
__constant__ float WG_A4[24] = {
    -0.015757650f, -0.107557341f, -0.734156489f, -5.011147976f,
     0.878285885f,  0.972641826f,  1.077134609f,  1.192853332f,
    -1.655853987f,  0.814516485f, -0.400661618f,  0.197085932f,
    -0.005868433f,  0.033264086f, -0.188551068f,  1.068765521f,
     3.145301104f,  1.324125051f,  0.557437003f,  0.234672695f,
     0.978109479f, -0.945556402f,  0.914086699f, -0.883664429f,
};

// x NHWC (H,W,IC) -> dt [p][ic][tile], tile = ty*TW+tx, 6x6 input tiles, stride 4, pad 1
__global__ void k_wg_input(const float * __restrict__ x, float * __restrict__ dt,
                           int IW, int IH, int IC, int TW, int TH) {
    int T = TW * TH;
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long)T * IC) return;
    int ic = (int)(idx % IC);
    int tile = (int)(idx / IC);
    int ty = tile / TW, tx = tile - ty * TW;

    float d[6][6];
#pragma unroll
    for (int a = 0; a < 6; a++) {
        int iy = 4 * ty + a - 1;
#pragma unroll
        for (int b = 0; b < 6; b++) {
            int ix = 4 * tx + b - 1;
            d[a][b] = (iy >= 0 && iy < IH && ix >= 0 && ix < IW)
                          ? x[((size_t)iy * IW + ix) * IC + ic] : 0.0f;
        }
    }
    float t1[6][6], o[36];
#pragma unroll
    for (int u = 0; u < 6; u++)
#pragma unroll
        for (int v = 0; v < 6; v++) {
            float s = 0.0f;
#pragma unroll
            for (int a = 0; a < 6; a++) s = fmaf(WG_B4[u * 6 + a], d[a][v], s);
            t1[u][v] = s;
        }
#pragma unroll
    for (int u = 0; u < 6; u++)
#pragma unroll
        for (int w = 0; w < 6; w++) {
            float s = 0.0f;
#pragma unroll
            for (int b = 0; b < 6; b++) s = fmaf(t1[u][b], WG_B4[w * 6 + b], s);
            o[u * 6 + w] = s;
        }
#pragma unroll
    for (int p = 0; p < 36; p++) dt[((size_t)p * T + tile) * IC + ic] = o[p];
}

// yt [p][oc][tile] + bias -> out NHWC (OH,OW,OC)
__global__ void k_wg_output(const float * __restrict__ yt, const float * __restrict__ bias,
                            float * __restrict__ out, int T, int TW, int OC,
                            int OW, int OH, int act) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long)T * OC) return;
    int oc = (int)(idx % OC);
    int tile = (int)(idx / OC);
    int ty = tile / TW, tx = tile - ty * TW;

    float m[36];
#pragma unroll
    for (int p = 0; p < 36; p++) m[p] = yt[((size_t)p * T + tile) * OC + oc];

    float t1[4][6], Y[16];
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int v = 0; v < 6; v++) {
            float s = 0.0f;
#pragma unroll
            for (int u = 0; u < 6; u++) s = fmaf(WG_A4[u * 4 + i], m[u * 6 + v], s);
            t1[i][v] = s;
        }
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) {
            float s = 0.0f;
#pragma unroll
            for (int v = 0; v < 6; v++) s = fmaf(t1[i][v], WG_A4[v * 4 + j], s);
            Y[i * 4 + j] = actf(s + bias[oc], act);
        }
#pragma unroll
    for (int i = 0; i < 4; i++) {
        int py = 4 * ty + i;
        if (py >= OH) break;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            int px = 4 * tx + j;
            if (px < OW) out[(size_t)py * OW * OC + (size_t)px * OC + oc] = Y[i * 4 + j];
        }
    }
}

// im2col for 3x3 stride-2 pad-1, NHWC in, patches [row][ky][kx][ic]
__global__ void k_im2col_s2(const float * __restrict__ x, float * __restrict__ p,
                            int IW, int IH, int IC, int OW, int R, int y0) {
    long total = (long)R * OW * 9 * IC;
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int ic = (int)(idx % IC);
    long r = idx / IC;
    int kk = (int)(r % 9);
    long t = r / 9;
    int xx = (int)(t % OW);
    int y = y0 + (int)(t / OW);
    int iy = y * 2 + (kk / 3) - 1;
    int ix = xx * 2 + (kk % 3) - 1;
    p[idx] = (iy >= 0 && iy < IH && ix >= 0 && ix < IW)
                 ? x[((size_t)iy * IW + ix) * IC + ic] : 0.0f;
}

// im2col for 3x3 stride-1 pad-1, NHWC in, patches [row][ky][kx][ic]
__global__ void k_im2col_s1(const float * __restrict__ x, float * __restrict__ p,
                            int IW, int IH, int IC, int OW, int R, int y0) {
    long total = (long)R * OW * 9 * IC;
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int ic = (int)(idx % IC);
    long r = idx / IC;
    int kk = (int)(r % 9);
    long t = r / 9;
    int xx = (int)(t % OW);
    int y = y0 + (int)(t / OW);
    int iy = y + (kk / 3) - 1;
    int ix = xx + (kk % 3) - 1;
    p[idx] = (iy >= 0 && iy < IH && ix >= 0 && ix < IW)
                 ? x[((size_t)iy * IW + ix) * IC + ic] : 0.0f;
}

// dilated 3x3 patch gather, NHWC, patch = [row][ky][kx][ic]
__global__ void k_im2col_d(const float * __restrict__ x, float * __restrict__ p,
                           int IW, int IH, int IC, int OW, int R, int y0, int dil) {
    long total = (long)R * OW * 9 * IC;
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int ic = (int)(idx % IC);
    long r = idx / IC;
    int kk = (int)(r % 9);
    long t = r / 9;
    int xx = (int)(t % OW);
    int y = y0 + (int)(t / OW);
    int iy = y + ((kk / 3) - 1) * dil;
    int ix = xx + ((kk % 3) - 1) * dil;
    p[idx] = (iy >= 0 && iy < IH && ix >= 0 && ix < IW)
                ? x[((size_t)iy * IW + ix) * IC + ic] : 0.0f;
}

// tiled depthwise 5x5 pad-2, NHWC, 32-channel groups, 16x16 pixel tiles
__global__ void k_dw5t(const float * __restrict__ x, const float * __restrict__ w,
                       const float * __restrict__ b, float * __restrict__ out,
                       int IW, int IH, int C, int OW, int OH) {
    __shared__ float sm[16 * 20 * 20];
    int cbase = blockIdx.z * 16;
    int bx = blockIdx.x * 16 - 2, by = blockIdx.y * 16 - 2;
    int tid = threadIdx.y * 16 + threadIdx.x;
    for (int i = tid; i < 16 * 400; i += 256) {
        int cc = i / 400, r = i - cc * 400;
        int sy = r / 20, sx = r - sy * 20;
        int iy = by + sy, ix = bx + sx, ch = cbase + cc;
        sm[i] = (iy >= 0 && iy < IH && ix >= 0 && ix < IW && ch < C)
                    ? x[((size_t)iy * IW + ix) * C + ch] : 0.0f;
    }
    __syncthreads();
    int ox = blockIdx.x * 16 + threadIdx.x, oy = blockIdx.y * 16 + threadIdx.y;
    if (ox >= OW || oy >= OH) return;
    for (int c = 0; c < 16; c++) {
        int ch = cbase + c;
        if (ch >= C) break;
        float acc = b[ch];
        const float *wp = w + ch * 25;
#pragma unroll
        for (int dy = 0; dy < 5; dy++)
#pragma unroll
            for (int dx = 0; dx < 5; dx++)
                acc = fmaf(sm[c * 400 + (threadIdx.y + dy) * 20 + threadIdx.x + dx], wp[dy * 5 + dx], acc);
        out[((size_t)oy * OW + ox) * C + ch] = actf(acc, ACT_RELU);
    }
}

// ---------------------------------------------------------------- direct conv (NHWC)
}

#define PPT 8

template <int K, int S, int P, int D, int ACT>
__device__ __forceinline__ void conv_direct_body(const float * __restrict__ x,
                              const float * __restrict__ w,
                              const float * __restrict__ b, float * __restrict__ out,
                              int IW, int IH, int IC, int OW, int OH, int OC) {
    int oc = blockIdx.y * blockDim.x + threadIdx.x;
    bool oc_ok = oc < OC;
    size_t OP = (size_t)OH * OW;

    float acc[PPT];
#pragma unroll
    for (int j = 0; j < PPT; j++) acc[j] = oc_ok ? b[oc] : 0.0f;

#pragma unroll
    for (int t = 0; t < K * K; t++) {
        int kh = t / K, kw = t - kh * K;
        const float * wr = w + ((size_t)t * IC) * OC + oc;
        const float * xr[PPT];
        bool valid[PPT];
#pragma unroll
        for (int j = 0; j < PPT; j++) {
            int p = (int)blockIdx.x * PPT + j;
            int py = p / OW;
            int px = p - py * OW;
            int iy = py * S + kh * D - P;
            int ix = px * S + kw * D - P;
            valid[j] = oc_ok && p < (int)OP && iy >= 0 && iy < IH && ix >= 0 && ix < IW;
            xr[j] = x + ((size_t)(iy >= 0 ? iy : 0) * IW + (ix >= 0 ? ix : 0)) * IC;
        }
#pragma unroll 4
        for (int ic = 0; ic < IC; ic++) {
            float wv = wr[(size_t)ic * OC];
#pragma unroll
            for (int j = 0; j < PPT; j++)
                if (valid[j]) acc[j] = fmaf(wv, xr[j][ic], acc[j]);
        }
    }
#pragma unroll
    for (int j = 0; j < PPT; j++) {
        int p = (int)blockIdx.x * PPT + j;
        if (oc_ok && p < (int)OP) out[(size_t)p * OC + oc] = actf(acc[j], ACT);
    }
}

extern "C" {

#define DEF_CONV(NAME, K, S, P, D, ACT)                                                    \
    __global__ void NAME(const float * __restrict__ x, const float * __restrict__ w,        \
                         const float * __restrict__ b, float * __restrict__ out,            \
                         int IW, int IH, int IC, int OW, int OH, int OC) {                  \
        conv_direct_body<K, S, P, D, ACT>(x, w, b, out, IW, IH, IC, OW, OH, OC);            \
    }

DEF_CONV(k_cv3s2p1_relu, 3, 2, 1, 1, ACT_RELU)
DEF_CONV(k_cv2s1p0_relu, 2, 1, 0, 1, ACT_RELU)
DEF_CONV(k_cv3s2p1_silu, 3, 2, 1, 1, ACT_SILU)
DEF_CONV(k_cv3s1p1_d2_relu, 3, 1, 1, 2, ACT_RELU)
DEF_CONV(k_cv3s1p1_d4_relu, 3, 1, 1, 4, ACT_RELU)
DEF_CONV(k_cv3s1p1_d1_none, 3, 1, 1, 1, ACT_NONE)

}

// depthwise, NHWC, weights [K*K][C]
template <int K, int S, int P, int D, int ACT>
__device__ __forceinline__ void conv_dw_body(const float * __restrict__ x, const float * __restrict__ w,
                          const float * __restrict__ b, float * __restrict__ out,
                          int IW, int IH, int C, int OW, int OH) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t n = (size_t)OH * OW * C;
    if (idx >= n) return;
    int c = (int)(idx % C);
    size_t p = idx / C;
    int py = (int)(p / OW), px = (int)(p % OW);
    float acc = b[c];
#pragma unroll
    for (int t = 0; t < K * K; t++) {
        int kh = t / K, kw = t - kh * K;
        int iy = py * S + kh * D - P;
        int ix = px * S + kw * D - P;
        if (iy >= 0 && iy < IH && ix >= 0 && ix < IW)
            acc = fmaf(w[(size_t)t * C + c], x[((size_t)iy * IW + ix) * C + c], acc);
    }
    out[idx] = actf(acc, ACT);
}

extern "C" {

#define DEF_DW(NAME, K, S, P, D, ACT)                                                      \
    __global__ void NAME(const float * __restrict__ x, const float * __restrict__ w,        \
                         const float * __restrict__ b, float * __restrict__ out,            \
                         int IW, int IH, int C, int OW, int OH) {                           \
        conv_dw_body<K, S, P, D, ACT>(x, w, b, out, IW, IH, C, OW, OH);                     \
    }

DEF_DW(k_dw3s2p1_none, 3, 2, 1, 1, ACT_NONE)
DEF_DW(k_dw5s1p2_relu, 5, 1, 2, 1, ACT_RELU)

// depthwise 5x5 pad-2, NHWC, four channels per thread with float4 taps.
__global__ void k_dw5v(const float * __restrict__ x, const float * __restrict__ w,
                       const float * __restrict__ b, float * __restrict__ out,
                       int IW, int IH, int C, int OW, int OH) {
    int cg = C >> 2;
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long)OW * OH * cg) return;
    int c4 = (int)(idx % cg);
    long p = idx / cg;
    int py = (int)(p / OW), px = (int)(p - (long)py * OW);
    const float * xb = x + (size_t)c4 * 4;
    const float * wb = w + (size_t)c4 * 4;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int t = 0; t < 25; t++) {
        int iy = py + (t / 5) - 2, ix = px + (t % 5) - 2;
        float4 xv = make_float4(0.f, 0.f, 0.f, 0.f);
        if (iy >= 0 && iy < IH && ix >= 0 && ix < IW)
            xv = *((const float4 *)(xb + ((size_t)iy * IW + ix) * C));
        float4 wv = *((const float4 *)(wb + (size_t)t * C));
        acc.x += xv.x * wv.x; acc.y += xv.y * wv.y;
        acc.z += xv.z * wv.z; acc.w += xv.w * wv.w;
    }
    float4 bv = *((const float4 *)(b + (size_t)c4 * 4));
    float4 o;
    o.x = fmaxf(acc.x + bv.x, 0.f);
    o.y = fmaxf(acc.y + bv.y, 0.f);
    o.z = fmaxf(acc.z + bv.z, 0.f);
    o.w = fmaxf(acc.w + bv.w, 0.f);
    *((float4 *)(out + ((size_t)p * C + (size_t)c4 * 4))) = o;
}

// ---------------------------------------------------------------- attention

// q,k,v [T, H, 32] (D=32). Flash-style: K/V tiles in smem, 32 queries per block,
// 8 warps x 4 queries, online softmax so K/V are never re-read from global.
__global__ void k_attn2(const float * __restrict__ q, const float * __restrict__ k,
                        const float * __restrict__ v, float * __restrict__ out,
                        int T, int H, float scale) {
    const int KC = 128;
    __shared__ float Ks[KC * 32];
    __shared__ float Vs[KC * 32];
    int tid = threadIdx.x;
    int warp = tid >> 5, lane = tid & 31;
    int h = blockIdx.y;
    int qb = blockIdx.x * 32 + warp * 4;
    float qv[4], acc[4], mx[4], sm[4];
    bool ok[4];
    for (int i = 0; i < 4; i++) {
        ok[i] = (qb + i) < T;
        qv[i] = ok[i] ? q[((size_t)(qb + i) * H + h) * 32 + lane] : 0.0f;
        acc[i] = 0.0f; mx[i] = __int_as_float(0xff800000); sm[i] = 0.0f;
    }
    for (int c0 = 0; c0 < T; c0 += KC) {
        int nk = min(KC, T - c0);
        for (int idx = tid; idx < nk * 32; idx += 256) {
            int r = idx >> 5, d = idx & 31;
            size_t g = ((size_t)(c0 + r) * H + h) * 32 + d;
            Ks[idx] = k[g];
            Vs[idx] = v[g];
        }
        __syncthreads();
        for (int i = 0; i < nk; i++) {
            float kd = Ks[(i << 5) + lane];
            float vd = Vs[(i << 5) + lane];
            float s0 = qv[0] * kd, s1 = qv[1] * kd, s2 = qv[2] * kd, s3 = qv[3] * kd;
            for (int o = 16; o > 0; o >>= 1) {
                s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, o);
                s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, o);
                s2 += __shfl_xor_sync(0xFFFFFFFFu, s2, o);
                s3 += __shfl_xor_sync(0xFFFFFFFFu, s3, o);
            }
            float ss[4] = {s0 * scale, s1 * scale, s2 * scale, s3 * scale};
            for (int t = 0; t < 4; t++) {
                if (ss[t] > mx[t]) {
                    float corr = expf(mx[t] - ss[t]);
                    sm[t] = sm[t] * corr + 1.0f;
                    acc[t] = fmaf(corr, acc[t], vd);
                    mx[t] = ss[t];
                } else {
                    float e = expf(ss[t] - mx[t]);
                    sm[t] += e;
                    acc[t] = fmaf(e, vd, acc[t]);
                }
            }
        }
        __syncthreads();
    }
    for (int i = 0; i < 4; i++)
        if (ok[i]) out[((size_t)(qb + i) * H + h) * 32 + lane] = acc[i] / sm[i];
}

// q,k,v [T, H, 32] (D=32). One warp per query, 4 warps per block.
__global__ void k_attn(const float * __restrict__ q, const float * __restrict__ k,
                       const float * __restrict__ v, float * __restrict__ out,
                       int T, int H, float scale) {
    extern __shared__ float sh[];
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int qi = blockIdx.x * 4 + warp;
    int h = blockIdx.y;
    if (qi >= T) return;
    float * sc = sh + (size_t)warp * T;

    float qv = q[((size_t)qi * H + h) * 32 + lane];
    for (int j = 0; j < T; j++) {
        float p = qv * k[((size_t)j * H + h) * 32 + lane];
        for (int o = 16; o > 0; o >>= 1) p += __shfl_down_sync(0xffffffff, p, o);
        if (lane == 0) sc[j] = p * scale;
    }
    __syncwarp();
    // softmax (lane 0), then broadcast via shared
    if (lane == 0) {
        float mx = sc[0];
        for (int j = 1; j < T; j++) mx = fmaxf(mx, sc[j]);
        float sum = 0.0f;
        for (int j = 0; j < T; j++) { sc[j] = expf(sc[j] - mx); sum += sc[j]; }
        float inv = 1.0f / sum;
        for (int j = 0; j < T; j++) sc[j] *= inv;
    }
    __syncwarp();
    float acc = 0.0f;
    for (int j = 0; j < T; j++) acc = fmaf(sc[j], v[((size_t)j * H + h) * 32 + lane], acc);
    out[((size_t)qi * H + h) * 32 + lane] = acc;
}

// ---------------------------------------------------------------- deformable attention (V4)

__device__ __forceinline__ float quad_extent(const float * r, int off) {
    float a = r[off + 0] - 0.5f, b = r[off + 2] - 0.5f;
    float c = r[off + 4] - 0.5f, d = r[off + 6] - 0.5f;
    float mx = fmaxf(fmaxf(a, b), fmaxf(c, d));
    float mn = fminf(fminf(a, b), fminf(c, d));
    return mx - mn;
}

// 2x bilinear upsample, ggml semantics: source coordinate (i+0.5)/2-0.5 with the
// base index clamped afterwards, so the first sample blends pixels 0 and 1.
__global__ void k_up_bilinear(const float * __restrict__ in, float * __restrict__ out,
                              int H, int W, int C) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int OH = H * 2, OW = W * 2;
    if (idx >= OH * OW * C) return;
    int c = idx % C;
    int p = idx / C;
    int y = p / OW, x = p % OW;
    float fy = (y + 0.5f) * 0.5f - 0.5f;
    float fx = (x + 0.5f) * 0.5f - 0.5f;
    int y0 = (int)floorf(fy), y1 = y0 + 1;
    int x0 = (int)floorf(fx), x1 = x0 + 1;
    float ty = fminf(fmaxf(fy - (float)y0, 0.0f), 1.0f);
    float tx = fminf(fmaxf(fx - (float)x0, 0.0f), 1.0f);
    y0 = max(0, min(y0, H - 1)); y1 = max(0, min(y1, H - 1));
    x0 = max(0, min(x0, W - 1)); x1 = max(0, min(x1, W - 1));
    float a = in[((size_t)y0 * W + x0) * C + c];
    float b = in[((size_t)y0 * W + x1) * C + c];
    float cc = in[((size_t)y1 * W + x0) * C + c];
    float d = in[((size_t)y1 * W + x1) * C + c];
    out[idx] = a * (1 - tx) * (1 - ty) + b * tx * (1 - ty) + cc * (1 - tx) * ty + d * tx * ty;
}

// mask logits -> inverse_sigmoid(cxcywh) for one query per block.
// feat [40000, 32] (200x200 C-last), q [nq, 32] -> out [nq, 4]
__global__ void k_mask_box(const float * __restrict__ feat, const float * __restrict__ q,
                           float * __restrict__ out, int nq) {
    const int HW = 200;
    const int PIX = HW * HW;
    __shared__ int sb[4];
    int qi = blockIdx.x;
    if (qi >= nq) return;
    if (threadIdx.x == 0) { sb[0] = HW; sb[1] = HW; sb[2] = -1; sb[3] = -1; }
    __syncthreads();
    const float * qv = q + (size_t)qi * 32;
    int lx0 = HW, ly0 = HW, lx1 = -1, ly1 = -1;
    for (int p = threadIdx.x; p < PIX; p += blockDim.x) {
        const float * f = feat + (size_t)p * 32;
        float acc = 0.0f;
        for (int c = 0; c < 32; c++) acc = fmaf(f[c], qv[c], acc);
        if (acc > 0.0f) {
            int y = p / HW, x = p % HW;
            lx0 = min(lx0, x); lx1 = max(lx1, x);
            ly0 = min(ly0, y); ly1 = max(ly1, y);
        }
    }
    atomicMin(&sb[0], lx0);
    atomicMin(&sb[1], ly0);
    atomicMax(&sb[2], lx1);
    atomicMax(&sb[3], ly1);
    __syncthreads();
    if (threadIdx.x != 0) return;
    float bx0 = 0.0f, by0 = 0.0f, bx1 = 0.0f, by1 = 0.0f;
    if (sb[2] >= 0) {
        bx0 = (float)sb[0];
        by0 = (float)sb[1];
        bx1 = (float)sb[2] + 1.0f;
        by1 = (float)sb[3] + 1.0f;
    }
    const float inv = 1.0f / (float)HW;
    bx0 *= inv; bx1 *= inv; by0 *= inv; by1 *= inv;
    float cx = (bx0 + bx1) * 0.5f, cy = (by0 + by1) * 0.5f;
    float bw = bx1 - bx0, bh = by1 - by0;
    out[(size_t)qi * 4 + 0] = invsig(cx);
    out[(size_t)qi * 4 + 1] = invsig(cy);
    out[(size_t)qi * 4 + 2] = invsig(bw);
    out[(size_t)qi * 4 + 3] = invsig(bh);
}

// 128-wide global pointer -> q [nq,64] and k [nq,64]
__global__ void k_split_gp(const float * __restrict__ gp, float * __restrict__ q,
                           float * __restrict__ k, int nq) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nq * 64) return;
    int t = idx / 64, c = idx % 64;
    q[idx] = gp[(size_t)t * 128 + c];
    k[idx] = gp[(size_t)t * 128 + 64 + c];
}

// val [13125, 256]; off [300,192]; aw [300,96]; ref [300,rd] (rd = 10 quad or 4 cxcywh)
__global__ void k_deform(const float * __restrict__ val, const float * __restrict__ off,
                         const float * __restrict__ awr, const float * __restrict__ ref,
                         float * __restrict__ out, int nq, int rd) {
    const int LVL_W[3] = {100, 50, 25};
    const int LVL_H[3] = {100, 50, 25};
    const int LVL_START[3] = {0, 10000, 12500};

    int q = blockIdx.x;
    if (q >= nq) return;
    int h = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (h >= 8 || lane >= 32) return;

    const float * rq = ref + (size_t)q * rd;
    float cx = rq[0], cy = rq[1];
    float w = rd == 4 ? rq[2] : quad_extent(rq, 2);
    float hh = rd == 4 ? rq[3] : quad_extent(rq, 3);

    float acc = 0.0f;
    const float * a = awr + (size_t)q * 96 + h * 12;
    float amax = a[0];
    for (int i = 1; i < 12; i++) amax = fmaxf(amax, a[i]);
    float wsum = 0.0f, wv[12];
    for (int i = 0; i < 12; i++) { wv[i] = expf(a[i] - amax); wsum += wv[i]; }
    for (int i = 0; i < 12; i++) wv[i] /= wsum;

    for (int l = 0; l < 3; l++) {
        int W = LVL_W[l], H = LVL_H[l], st = LVL_START[l];
        for (int p = 0; p < 4; p++) {
            int o = (((h * 3 + l) * 4 + p) * 2);
            float ox = off[(size_t)q * 192 + o];
            float oy = off[(size_t)q * 192 + o + 1];
            float lx = cx + ox * 0.25f * w * 0.5f;
            float ly = cy + oy * 0.25f * hh * 0.5f;
            float fx = lx * W - 0.5f;
            float fy = ly * H - 0.5f;
            int x0 = (int)floorf(fx), y0 = (int)floorf(fy);
            float tx = fx - x0, ty = fy - y0;
            float wt = wv[l * 4 + p];
            float cw[4] = {(1 - tx) * (1 - ty), tx * (1 - ty), (1 - tx) * ty, tx * ty};
            int xs[4] = {x0, x0 + 1, x0, x0 + 1};
            int ys[4] = {y0, y0, y0 + 1, y0 + 1};
            for (int kk = 0; kk < 4; kk++) {
                int xx = xs[kk], yy = ys[kk];
                if (xx < 0 || xx >= W || yy < 0 || yy >= H || cw[kk] == 0.0f) continue;
                const float * vv = val + ((size_t)(st + yy * W + xx) * 256) + h * 32;
                acc = fmaf(wt * cw[kk], vv[lane], acc);
            }
        }
    }
    out[(size_t)q * 256 + h * 32 + lane] = acc;
}

// ---------------------------------------------------------------- V4 order / s2r helpers

// rel_dir[i,j] = raw[i,j] - raw[j,i]
__global__ void k_rel_dir(float * __restrict__ out, const float * __restrict__ raw, int N) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= N || j >= N) return;
    out[(size_t)i * N + j] = raw[(size_t)i * N + j] - raw[(size_t)j * N + i];
}

// adj = sigmoid(roor); adj /= max(rowsum,1)
__global__ void k_adj(const float * __restrict__ roor, float * __restrict__ adj, int N) {
    int i = blockIdx.x;
    if (i >= N) return;
    float s = 0.0f;
    for (int j = threadIdx.x; j < N; j += blockDim.x) {
        float v = 1.0f / (1.0f + expf(-roor[(size_t)i * N + j]));
        adj[(size_t)i * N + j] = v;
        s += v;
    }
    __shared__ float sh[32];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffff, s, o);
    if (lane == 0) sh[warp] = s;
    __syncthreads();
    int nw = blockDim.x >> 5;
    if (warp == 0) {
        s = (lane < nw) ? sh[lane] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffff, s, o);
        if (lane == 0) sh[0] = fmaxf(s, 1.0f);
    }
    __syncthreads();
    float inv = 1.0f / sh[0];
    for (int j = threadIdx.x; j < N; j += blockDim.x) adj[(size_t)i * N + j] *= inv;
}

// closure = adj + 0.5*a2 + 0.25*a3 ; prop = closure - closure^T ; rel = a*prop + dir
__global__ void k_s2r_finalize(float * __restrict__ rel, const float * __restrict__ dir,
                               const float * __restrict__ adj, const float * __restrict__ a2,
                               const float * __restrict__ a3, float a, int N) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= N || j >= N) return;
    float c = adj[(size_t)i * N + j] + 0.5f * a2[(size_t)i * N + j] + 0.25f * a3[(size_t)i * N + j];
    float ct = adj[(size_t)j * N + i] + 0.5f * a2[(size_t)j * N + i] + 0.25f * a3[(size_t)j * N + i];
    rel[(size_t)i * N + j] = a * (c - ct) + dir[(size_t)i * N + j];
}

// roor = raw - eye (eye value 1e4 on the diagonal)
__global__ void k_roor(float * __restrict__ roor, const float * __restrict__ raw, int N) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= N || j >= N) return;
    roor[(size_t)i * N + j] = raw[(size_t)i * N + j] * 0.125f - (i == j ? 1e4f : 0.0f);
}

}
