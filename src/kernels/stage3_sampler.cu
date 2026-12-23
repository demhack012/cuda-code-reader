// Stage 3: symbol size, projective refinement against the known border/alignment pattern,
// module sampling and local thresholds. One block per candidate.
#include "common.cuh"

namespace dmgpu {

static __constant__ dm::SymbolInfo cSym[dm::kNumSizes] = {DM_SYMBOL_TABLE};
constexpr int kHyp = dm::kNumSizes + 6;  // rectangles are also tried with swapped arms (mirrored)
constexpr int kWarps = 17, kFitThreads = kWarps * 32;  // one warp per corner perturbation + the unperturbed quad

struct Quad { float2 c[4]; };                       // P0, end of columns arm, opposite corner, end of rows arm
struct Hom { float a, b, c, d, e, f, g, h; };       // unit square -> image, exact closed form of the 8x8 system

__device__ __forceinline__ Hom homography(const Quad& q) {
    const float2 p0 = q.c[0], p1 = q.c[1], p2 = q.c[2], p3 = q.c[3];
    const float2 s = p0 - p1 + p2 - p3, d1 = p1 - p2, d2 = p3 - p2;
    const float inv = 1.f / cross(d1, d2);
    const float g = cross(s, d2) * inv, h = cross(d1, s) * inv;
    return Hom{p1.x - p0.x + g * p1.x, p3.x - p0.x + h * p3.x, p0.x, p1.y - p0.y + g * p1.y, p3.y - p0.y + h * p3.y, p0.y, g, h};
}
__device__ __forceinline__ float2 map(const Hom& H, float u, float v) {
    const float w = 1.f / (H.g * u + H.h * v + 1.f);
    return make_float2((H.a * u + H.b * v + H.c) * w, (H.d * u + H.e * v + H.f) * w);
}
__device__ __forceinline__ int levelFor(float modulePx) { return modulePx < 5.2f ? 0 : modulePx < 10.4f ? 1 : modulePx < 20.8f ? 2 : 3; }

// Recovery: the damaged arm also hides where the intact arm ends, so its corner is tried e modules further out.
constexpr int kExt = 9;
__device__ __forceinline__ float extension(int i) { return -1.f + .375f * i; }
__device__ __forceinline__ Quad extend(Quad q, int miss, float e, int R, int C) {  // miss 1: bottom row, 2: left column
    if (miss == 1) { q.c[0] = q.c[0] + (q.c[0] - q.c[3]) * (e / R); q.c[1] = q.c[1] + (q.c[1] - q.c[2]) * (e / R); }
    if (miss == 2) { q.c[0] = q.c[0] + (q.c[0] - q.c[1]) * (e / C); q.c[3] = q.c[3] + (q.c[3] - q.c[2]) * (e / C); }
    return q;
}

struct Ctx { const Params& P; Hom H; int R, C, l; float f; };
// (c, h): module coordinates, h counted upwards from the bottom row; result in grey levels.
__device__ __forceinline__ float at(const Ctx& k, float c, float h) { return px(k.P, k.l, map(k.H, c / k.C, h / k.R) * k.f); }

// Mean agreement of one clock track with "even modules dark". side 0: top row, side 1: right column.
// Taps at +-0.3 modules make a three-times-too-coarse grid (24 read as 8) score negative.
__device__ __forceinline__ float clockScore(const Ctx& k, int side, float inv) {
    const int n = side ? k.R : k.C, lane = threadIdx.x & 31;
    float s = 0;
    for (int i = lane; i < n; i += 32) {
        auto T = [&](float t) { return side ? at(k, k.C - .5f, t) : at(k, t, k.R - .5f); };
        float v = .5f * (T(i + .2f) + T(i + .8f));
        float nb = i == 0 ? T(1.5f) : i == n - 1 ? T(n - 1.5f) : .5f * (T(i - .5f) + T(i + 1.5f));
        s += clampf((i & 1 ? v - nb : nb - v) * inv * 1.2f, -1.f, 1.f);
    }
    return sumWarp(s) / n;
}

struct Pat { float c, h; int e; };  // e: +1 dark, -1 light
__device__ __forceinline__ int patCount(int R, int C, const dm::SymbolInfo& s) { return 4 * (R + C) + 2 * (s.nRegCols - 1) * R + 2 * (s.nRegRows - 1) * C; }
__device__ __forceinline__ Pat pattern(int i, int R, int C, const dm::SymbolInfo& s) {
    if (i < C) return {i + .5f, .5f, 1};                 i -= C;   // solid bottom arm
    if (i < R) return {.5f, i + .5f, 1};                 i -= R;   // solid left arm
    if (i < C) return {i + .5f, R - .5f, i & 1 ? -1 : 1}; i -= C;  // top clock
    if (i < R) return {C - .5f, i + .5f, i & 1 ? -1 : 1}; i -= R;  // right clock
    if (i < C) return {i + .5f, -.5f, -1};               i -= C;   // one module of quiet zone all round
    if (i < R) return {-.5f, i + .5f, -1};               i -= R;
    if (i < C) return {i + .5f, R + .5f, -1};            i -= C;
    if (i < R) return {C + .5f, i + .5f, -1};            i -= R;
    const int nv = 2 * (s.nRegCols - 1) * R;
    if (i < nv) {                                                  // vertical alignment bars: clock | solid
        int b = i / (2 * R), r = i % (2 * R); float x = (b + 1) * (s.regCols + 2);
        return r < R ? Pat{x - .5f, r + .5f, r & 1 ? -1 : 1} : Pat{x + .5f, r - R + .5f, 1};
    }
    i -= nv;                                                       // horizontal bars, counted from the bottom: clock below solid
    int b = i / (2 * C), r = i % (2 * C); float y = (b + 1) * (s.regRows + 2);
    return r < C ? Pat{r + .5f, y - .5f, r & 1 ? -1 : 1} : Pat{r - C + .5f, y + .5f, 1};
}

// Contrast between pattern modules that must be light and dark (one warp).
__device__ __forceinline__ float patternScore(const Ctx& k, const dm::SymbolInfo& s, int stride, float sgn, int miss, float* dark = nullptr, float* light = nullptr) {
    const int n = patCount(k.R, k.C, s);
    float sd = 0, sl = 0, nd = 0, nl = 0;
    for (int i = (threadIdx.x & 31) * stride; i < n; i += 32 * stride) {
        Pat p = pattern(i, k.R, k.C, s);
        if ((miss == 1 && p.h < 1.f) || (miss == 2 && p.c < 1.f)) continue;  // the damaged arm says nothing
        const float o = (i / stride) & 2 ? .28f : -.28f;           // alternate the diagonal
        float v = at(k, p.c + .28f, p.h + o) + at(k, p.c - .28f, p.h - o);
        if (p.e > 0) { sd += v; nd += 2; } else { sl += v; nl += 2; }
    }
    sd = sumWarp(sd); sl = sumWarp(sl); nd = sumWarp(nd); nl = sumWarp(nl);
    sd /= fmaxf(nd, 1.f); sl /= fmaxf(nl, 1.f);
    if (dark) { *dark = sd; *light = sl; }
    return sgn * (sl - sd);
}

// 3a: score all 30 sizes (+6 swapped) of every corner against both clock tracks.
constexpr int kSizeWarps = 4;
__global__ void kSize(Params P) {
    __shared__ float hs[kHyp];
    __shared__ int he[kHyp];
    const int id = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (id >= P.cnt->lc) return;  // the grid has one block per list slot
    const LCand L = P.lc[id];
    const float inv = L.pol / L.contrast;
    const Quad q0 = {{L.p0, L.pA, L.p3, L.pB}}, q0s = {{L.p0, L.pB, L.p3, L.pA}};
    const float lA = .5f * (len(L.pA - L.p0) + len(L.p3 - L.pB)), lB = .5f * (len(L.pB - L.p0) + len(L.p3 - L.pA));
    const Hom H0 = homography(q0), H1 = homography(q0s);
    for (int h = warp; h < kHyp; h += kSizeWarps) {
        const bool sw = h >= dm::kNumSizes;
        const dm::SymbolInfo s = cSym[sw ? h - 6 : h];
        const float mA = (sw ? lB : lA) / s.cols, mB = (sw ? lA : lB) / s.rows, m = fminf(mA, mB);
        float v = -1;
        if (m > 1.8f && fmaxf(mA, mB) < 2.2f * m) {            // foreshortening bounds the module aspect
            const int l = levelFor(m);
            Ctx k{P, sw ? H1 : H0, s.rows, s.cols, l, 1.f / (1 << l)};
            if (L.miss) {  // squares only; the clock across the intact arm does not depend on the extension
                if (s.rows != s.cols) { if (lane == 0) hs[h] = v; continue; }
                const float a = clockScore(k, L.miss - 1, inv); int be = 0;
                if (a > .25f) for (int e = 0; e < kExt; ++e) {
                    const Ctx x{P, homography(extend(q0, L.miss, extension(e), s.rows, s.cols)), s.rows, s.cols, l, k.f};
                    const float b = clockScore(x, 2 - L.miss, inv);
                    if (b > .2f && .5f * (a + b) > v) { v = .5f * (a + b); be = e; }
                }
                if (lane == 0) { hs[h] = v; he[h] = be; }
                continue;
            }
            const float a = clockScore(k, 0, inv);
            if (a > .1f) { const float b = clockScore(k, 1, inv); if (b > .1f) v = .5f * (a + b); }
        }
        if (lane == 0) hs[h] = v;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int b = 0; for (int h = 1; h < kHyp; ++h) if (hs[h] > hs[b]) b = h;
        if (hs[b] >= .3f) P.fits[atomicAdd(&P.cnt->fits, 1)] = Fit{id, L.miss ? b | he[b] << 8 : b, hs[b]};
    }
}

// 3b: refine, sample and threshold the best corner of each group of near-identical ones.
__global__ void kFit(Params P) {
    __shared__ float ps[20];
    __shared__ Quad sq;
    __shared__ int sOff, sSlot, sDup;
    __shared__ float sFinder, sDark, sLight;
    const int id = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, nf = P.cnt->fits;
    if (id == 0 && tid == 0) *P.outCnt = *P.cnt;
    if (id >= nf) return;
    const Fit F = P.fits[id];
    const LCand L = P.lc[F.corner];
    if (tid == 0) sDup = 0;
    __syncthreads();
    {
        const float m = fminf(len(L.pA - L.p0), len(L.pB - L.p0)), t0 = 2.f + .06f * m, t1 = 3.f + .08f * m;
        for (int j = tid; j < nf; j += kFitThreads) {
            const Fit G = P.fits[j];
            if (j == id || !(G.score > F.score || (G.score == F.score && j < id))) continue;
            const LCand& o = P.lc[G.corner];
            if (o.pol == L.pol && len(o.p0 - L.p0) < t0 && len(o.pA - L.pA) < t1 && len(o.pB - L.pB) < t1 && len(o.p3 - L.p3) < t1) sDup = 1;
        }
    }
    __syncthreads();
    if (sDup) return;
    const float sgn = float(L.pol), inv = sgn / L.contrast;
    const Quad q0 = {{L.p0, L.pA, L.p3, L.pB}}, q0s = {{L.p0, L.pB, L.p3, L.pA}};
    const float lA = .5f * (len(L.pA - L.p0) + len(L.p3 - L.pB)), lB = .5f * (len(L.pB - L.p0) + len(L.p3 - L.pA));
    const int best = F.hyp & 255;
    if (tid == 0) sq = best >= dm::kNumSizes ? q0s : q0;
    __syncthreads();
    const dm::SymbolInfo S = cSym[best >= dm::kNumSizes ? best - 6 : best];
    const int R = S.rows, C = S.cols;
    const int miss = L.miss && best >= dm::kNumSizes ? 3 - L.miss : L.miss;
    if (tid == 0 && miss) sq = extend(sq, miss, extension(F.hyp >> 8), R, C);
    __syncthreads();
    const float mod = fminf(best >= dm::kNumSizes ? lB : lA, 1e9f) / C;
    const int l = levelFor(fminf(mod, (best >= dm::kNumSizes ? lA : lB) / R));
    const float f = 1.f / (1 << l);
    const int stride = (patCount(R, C, S) / 256) | 1;

    // --- refine the four corners: each moves along both arms, all eight axes per sweep ---
    float step = fmaxf(.5f, .008f * max(R, C));  // modules
    for (int it = 0; it < 6; ++it, step *= .62f) {
        const Quad q = sq;
        const float2 eu = (q.c[1] - q.c[0]) * (step / C), ev = (q.c[3] - q.c[0]) * (step / R);
        {
            const int e = warp; Quad t = q;
            if (e < 16) { const float2 d = e & 1 ? ev : eu; t.c[e >> 2] = t.c[e >> 2] + d * (e & 2 ? -1.f : 1.f); }
            Ctx k{P, homography(t), R, C, l, f};
            float v = patternScore(k, S, stride, sgn, miss);
            if (lane == 0) ps[e] = v;
        }
        __syncthreads();
        if (tid == 0) {
            Quad t = q;
            for (int c = 0; c < 4; ++c) for (int a = 0; a < 2; ++a) {
                float p = ps[c * 4 + a] - ps[16], m = ps[c * 4 + a + 2] - ps[16], g = 0;
                if (p > 0 || m > 0) { float curv = p + m; g = curv < 0 ? clampf(.5f * (m - p) / curv, -1.f, 1.f) : (p > m ? 1.f : -1.f); }
                else if (p + m < 0) g = .5f * (m - p) / (p + m);
                t.c[c] = t.c[c] + (a ? ev : eu) * (.8f * g);
            }
            sq = t;
        }
        __syncthreads();
    }
    const Hom H = homography(sq);
    Ctx k{P, H, R, C, l, f};
    if (tid == 0) sSlot = -1;
    if (warp == 0) {
        float d, b; patternScore(k, S, stride, sgn, miss, &d, &b);
        if (lane == 0) { sDark = d; sLight = b; }
    } else if (warp == 1) {
        float a = .5f * (clockScore(k, 0, inv) + clockScore(k, 1, inv));
        if (lane == 0) sFinder = a;
    }
    __syncthreads();
    const float globalRange = sgn * (sLight - sDark);
    if (sFinder < .35f || globalRange < 6.f) return;
    if (tid == 0) sSlot = atomicAdd(&P.cnt->cand, 1);
    __syncthreads();
    const int slot = sSlot;
    if (slot >= kMaxCand) return;

    // --- module samples: 5 taps inside each module, row 0 = top ---
    const int n = R * C;
    uint8_t* g = P.scratch + size_t(slot) * 4 * dm::kMaxModules, *z = g + dm::kMaxModules, *rlo = z + dm::kMaxModules, *rhi = rlo + dm::kMaxModules;
    for (int i = tid; i < n; i += kFitThreads) {
        const float c = i % C + .5f, h = R - 1 - i / C + .5f; const float o = .2f;
        float v = at(k, c, h) + at(k, c - o, h - o) + at(k, c + o, h - o) + at(k, c - o, h + o) + at(k, c + o, h + o);
        g[i] = uint8_t(v * .2f + .5f);
    }
    __syncthreads();
    // --- local threshold from the 7x7 neighbourhood (separable min/max); 128 +- confidence, > 128 = dark ---
    for (int i = tid; i < n; i += kFitThreads) {
        const int r = i / C, c = i % C; int lo = 255, hi = 0;
        for (int x = max(c - 3, 0); x <= min(c + 3, C - 1); ++x) { int v = g[r * C + x]; lo = min(lo, v); hi = max(hi, v); }
        rlo[i] = lo; rhi[i] = hi;
    }
    __syncthreads();
    const float mid = .5f * (sLight + sDark);
    for (int i = tid; i < n; i += kFitThreads) {
        const int r = i / C, c = i % C; int lo = 255, hi = 0;
        for (int y = max(r - 3, 0); y <= min(r + 3, R - 1); ++y) { lo = min(lo, (int)rlo[y * C + c]); hi = max(hi, (int)rhi[y * C + c]); }
        float rng = hi - lo, thr = .5f * (hi + lo);
        if (rng < .4f * globalRange) { thr = mid; rng = globalRange; }
        z[i] = uint8_t(clampf(128.f + 254.f * sgn * (thr - g[i]) / rng, 1.f, 255.f));
    }
    __syncthreads();
    if (tid == 0) sOff = atomicAdd(&P.cnt->pool, (n + 15) & ~15);
    __syncthreads();
    if (sOff + n > kPool) return;
    for (int i = tid; i < (n + 15) / 16; i += kFitThreads)
        reinterpret_cast<uint4*>(P.outPool + sOff)[i] = reinterpret_cast<const uint4*>(z)[i];
    if (tid == 0) {
        CandOut o{};
        for (int c = 0; c < 4; ++c) { o.quad[2 * c] = sq.c[c].x; o.quad[2 * c + 1] = sq.c[c].y; }
        o.sizeIdx = best >= dm::kNumSizes ? best - 6 : best; o.swapped = best >= dm::kNumSizes;
        o.offset = sOff; o.inverse = L.pol < 0; o.finder = sFinder; o.contrast = globalRange; o.rank = slot; o.miss = miss;
        P.outCand[slot] = o;
    }
}

void launchSize(const Params& P, cudaStream_t s) { kSize<<<kMaxL, kSizeWarps * 32, 0, s>>>(P); }
void launchArmSize(const Params& P, cudaStream_t s) { kSize<<<kMaxArmL, kSizeWarps * 32, 0, s>>>(P); }
void launchFit(const Params& P, cudaStream_t s) { kFit<<<kMaxL, kFitThreads, 0, s>>>(P); }

}  // namespace dmgpu
