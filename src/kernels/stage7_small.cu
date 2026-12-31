// Stage 7: DataMatrix codes with modules of about 1.6 - 4 px, also under glare and film.
//
// At 2 px per module there are no clean edges to follow, so this stage works on grey values to the end:
//   7a  the picture minus its local mean, divided by its local spread (glare and film vary slowly)
//   7b  the angle of the texture in every 8 x 8 cell: a code has edges in two perpendicular directions
//   7c  L corners along that angle: two marked legs with the other tone outside
//   7d  symbol size and the four corners that fit the L and both clock tracks best
//   7e  many slightly shifted grids per fit; Reed-Solomon (errors + erasures, one warp per grid) picks the right one
// The approach follows dm_small.cpp of PVSCodeReader; angle estimate and Reed-Solomon search are new here.
#include "geometry.cuh"
#include "small.cuh"

namespace dmgpu {

namespace {
constexpr float kClip = 2.5f;                       // range of the normalised picture
constexpr float kModMin = 1.6f, kModMax = 4.3f;     // px per module
constexpr int kLegs = 9;
__device__ __forceinline__ int legLength(int i) { static constexpr int l[kLegs] = {24, 29, 35, 41, 48, 56, 66, 78, 92}; return l[i]; }

// normalised picture, light positive
__device__ __forceinline__ float nv(const SmallParams& S, float2 p) { return kClip * tex2D<float>(S.norm, p.x, p.y); }
__device__ __forceinline__ float2 polar(float a) { float s, c; sincosf(a, &s, &c); return make_float2(c, s); }
__device__ __forceinline__ int sizeN(int k) { return 10 + 2 * k; }
}  // namespace

// ------------------------------------------------------------------------------------------------ 7a normalise
// Everything is done on the logarithm: glare adds and film dims, both then shift a region as a whole.
__device__ __forceinline__ float logPx(const Params& P, float x, float y) { return logf(255.f * tex2D<float>(P.tex[0], x, y) + 12.f); }
// mean of the blocks along a row of pixels, interpolated: value for px i (0..3) of block bx from the three blocks c around it
__device__ __forceinline__ float across(const float* c, int i) { const float f = (i + .5f) / 4 - .5f; return f < 0 ? c[1] * (1 + f) + c[0] * -f : c[1] * (1 - f) + c[2] * f; }
__device__ __forceinline__ void rows(const SmallParams& S, const float* m, int bx, float y, float* c) {
    const float fy = clampf(y / 4 - .5f, 0.f, S.bh - 1.f); const int y0 = min(int(fy), S.bh - 1), y1 = min(y0 + 1, S.bh - 1); const float t = fy - y0;
    for (int i = 0; i < 3; ++i) { const int x = min(max(bx + i - 1, 0), S.bw - 1); c[i] = m[y0 * S.bw + x] * (1 - t) + m[y1 * S.bw + x] * t; }
}
__global__ void kSmallBlocks(Params P, SmallParams S, int pass) {   // of 4 x 4 px: mean, then mean square of what the blurred mean leaves
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x == 0 && y == 0 && !pass) *S.cnt = SmallCounters{};
    if (x >= S.bw || y >= S.bh) return;
    float a = 0;
    for (int j = 0; j < 4; ++j) {
        float c[3] = {}; if (pass) rows(S, S.mean, x, y * 4 + j + .5f, c);
        for (int i = 0; i < 4; ++i) { const float v = logPx(P, x * 4 + i + .5f, y * 4 + j + .5f) - (pass ? across(c, i) : 0.f); a += pass ? v * v : v; }
    }
    (pass ? S.spread : S.mean)[y * S.bw + x] = a / 16;
}
__global__ void kSmallBlur(SmallParams S, int pass, int vertical) {  // sigma 1.25 blocks = 5 px
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= S.bw || y >= S.bh) return;
    static constexpr float K[5] = {.3191f, .2317f, .0887f, .0179f, .0019f};
    float* m = pass ? S.spread : S.mean; const float* in = vertical ? S.blurred : m; float* out = vertical ? m : S.blurred;
    float s = in[y * S.bw + x] * K[0];
    for (int i = 1; i < 5; ++i) s += K[i] * (vertical ? in[max(y - i, 0) * S.bw + x] + in[min(y + i, S.bh - 1) * S.bw + x] : in[y * S.bw + max(x - i, 0)] + in[y * S.bw + min(x + i, S.bw - 1)]);
    out[y * S.bw + x] = s;
}
__global__ void kSmallNorm(Params P, SmallParams S) {      // one thread per 4 x 1 px
    const int bx = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (bx >= S.bw || y >= P.h[0]) return;
    float m[3], v[3]; rows(S, S.mean, bx, y + .5f, m); rows(S, S.spread, bx, y + .5f, v);
    signed char o[4];
    for (int i = 0; i < 4; ++i) o[i] = (signed char)(rintf(127.f / kClip * clampf((logPx(P, bx * 4 + i + .5f, y + .5f) - across(m, i)) / (sqrtf(fmaxf(across(v, i), 1e-5f)) + .03f), -kClip, kClip)));
    surf2Dwrite<char4>(make_char4(o[0], o[1], o[2], o[3]), S.normSurf, bx * 4, y, cudaBoundaryModeZero);
}

// ------------------------------------------------------------------------------------------------ 7b texture angle
// Per 8 x 8 cell: energy, 4-fold direction moment and the number of light/dark changes along x and y.
__global__ void kSmallCells(Params P, SmallParams S) {
    const int cx = blockIdx.x * 4 + (threadIdx.x >> 5 & 3), cy = blockIdx.y * 2 + (threadIdx.x >> 7), lane = threadIdx.x & 31;
    if (cx >= S.cw || cy >= S.ch) return;
    {   // camera noise fills the normalised range as well where nothing else is: a code spreads over some grey levels
        const int b = min(cy * 2 + 1, S.bh - 1) * S.bw + min(cx * 2 + 1, S.bw - 1);
        if (sqrtf(S.spread[b]) * __expf(S.mean[b]) < kSmallMinSpread) { if (lane == 0) { S.cells[cy * S.cw + cx] = make_float4(0, 0, 0, 0); S.changes[cy * S.cw + cx] = make_float2(0, 0); } return; }
    }
    float c4 = 0, s4 = 0, e = 0, nx = 0, ny = 0;
    for (int i = lane; i < 64; i += 32) {
        const float2 p = make_float2(cx * 8 + (i & 7) + .5f, cy * 8 + (i >> 3) + .5f);
        const float v = nv(S, p), a = nv(S, make_float2(p.x - 1, p.y)), b = nv(S, make_float2(p.x, p.y - 1));
        const float gx = nv(S, make_float2(p.x + 1, p.y)) - a, gy = nv(S, make_float2(p.x, p.y + 1)) - b, m = gx * gx + gy * gy;
        if (m > .05f) { const float x2 = gx * gx, y2 = gy * gy; c4 += (x2 * x2 - 6 * x2 * y2 + y2 * y2) / m; s4 += 4 * gx * gy * (x2 - y2) / m; e += m; }
        nx += (v > 0) != (a > 0) && fabsf(v - a) > .35f; ny += (v > 0) != (b > 0) && fabsf(v - b) > .35f;
    }
    c4 = sumWarp(c4); s4 = sumWarp(s4); e = sumWarp(e); nx = sumWarp(nx); ny = sumWarp(ny);
    if (lane == 0) { S.cells[cy * S.cw + cx] = make_float4(c4, s4, e, 0); S.changes[cy * S.cw + cx] = make_float2(nx / 64, ny / 64); }
}

// Inside a code that was read already?
__device__ __forceinline__ bool taken(const SmallParams& S, float2 p) {
    for (int i = 0; i < S.hint->done; ++i) { const float4 d = S.hint->area[i]; if (fabsf(p.x - d.x) < d.z && fabsf(p.y - d.y) < d.z) return true; }
    return false;
}
// Smallest of the two change densities over n x n points of the parallelogram p, p + a, p + a + b.
__device__ __forceinline__ float density(const SmallParams& S, float2 p, float2 a, float2 b, int n) {
    float2 d = make_float2(0, 0);
    for (int i = 0; i < n * n; ++i) {
        const float2 q = p + a * ((i % n + .5f) / n) + b * ((i / n + .5f) / n); const int x = int(q.x) >> 3, y = int(q.y) >> 3;
        if (x >= 0 && y >= 0 && x < S.cw && y < S.ch) d = d + S.changes[y * S.cw + x];
    }
    return fminf(d.x, d.y) / (n * n);
}

// ------------------------------------------------------------------------------------------------ 7c corners
__device__ __forceinline__ float line(const SmallParams& S, float2 p, float2 d, int n) {  // mean of n px along d
    float s = 0; const int k = n / 2;
    for (int i = 0; i < k; i += 4) {  // four samples at a time: a thread waits long for each texture fetch
        float v[4]; for (int j = 0; j < 4; ++j) v[j] = nv(S, p + d * (2 * min(i + j, k - 1) + .5f));
        for (int j = 0; j < 4; ++j) if (i + j < k) s += v[j];
    }
    return s / k;
}
// One warp per cell and pair of orientations: the best of 16 corner positions, tested with the shortest legs.
__global__ void kSmallSeeds(Params P, SmallParams S) {
    const int g = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), cell = g >> 1, lane = threadIdx.x & 31;
    const int cx = cell % S.cw, cy = cell / S.cw;
    if (cell >= S.cw * S.ch) return;
    { const float2 d = S.changes[cell]; if (fmaxf(d.x, d.y) == 0.f) return; }
    if (taken(S, make_float2(cx * 8 + 4.f, cy * 8 + 4.f))) return;
    // the angle over 5 x 5 cells
    float c4 = 0, s4 = 0, e = 0; float2 ch = make_float2(0, 0); int n = 0;
    for (int i = lane; i < 32; i += 32) if (i < 25) {
        const int x = cx + i % 5 - 2, y = cy + i / 5 - 2;
        if (x >= 0 && y >= 0 && x < S.cw && y < S.ch) { const float4 c = S.cells[y * S.cw + x]; c4 = c.x; s4 = c.y; e = c.z; if (abs(x - cx) < 2 && abs(y - cy) < 2) { ch = S.changes[y * S.cw + x]; n = 1; } }
    }
    c4 = sumWarp(c4); s4 = sumWarp(s4); e = sumWarp(e); ch.x = sumWarp(ch.x); ch.y = sumWarp(ch.y); const float cnt = sumWarp(float(n));
    if (e < 1.f || fminf(ch.x, ch.y) < .06f * cnt) return;
    const float th = .25f * atan2f(s4, c4);
    const int o = (g & 1) * 2 + (lane >> 4), k = lane & 15;
    const float2 u = polar(th + o * 1.5707963f), r = rot90(u);
    // the corner lies 14 px back along both legs, so every corner position belongs to one textured cell
    const float2 p = make_float2(cx * 8 + 1 + 2 * (k & 3), cy * 8 + 1 + 2 * (k >> 2)) - (u + r) * 14.f;
    auto onward = [&](float2 p, float2 d, float2 side, float sg) { float m = -9; for (int i = -1; i <= 1; ++i) m = fmaxf(m, sg * line(S, p + d * 12.f + side * (1.5f * i), d, 12)); return m > .15f; };
    float v = 0;
    if (p.x > 6 && p.y > 6 && p.x < P.w[0] - 6 && p.y < P.h[0] - 6) {
        const float a = line(S, p, u, 12), b = line(S, p, r, 12), s = a > 0 ? 1.f : -1.f;
        // marked for at least 24 px (the far half may lean): leaves out most text
        if (a * s > .2f && b * s > .2f && onward(p, u, r, s) && onward(p, r, u, s)) {
            const float ca = s * (a - line(S, p - r * 3.f, u, 12)), cb = s * (b - line(S, p - u * 3.f, r, 12));
            v = s * fmaxf(fminf(ca, cb) * .6f + .2f * (ca + cb) + .4f, .02f);  // glare may touch the outside here: longer legs decide
        }
    }
    // the best position of each polarity
    for (int pol = -1; pol <= 1; pol += 2) {
        const float m = fmaxf(v * pol, 0.f); float b = m; for (int i = 8; i; i >>= 1) b = fmaxf(b, __shfl_xor_sync(~0u, b, i));
        int first = b > 0 && m == b ? k : 99; for (int i = 8; i; i >>= 1) first = min(first, __shfl_xor_sync(~0u, first, i));
        const bool emit = first == k; const int i = warpAppend(emit, &S.cnt->seeds);
        if (emit && i < kMaxSmallSeeds) S.seeds[i] = SmallCorner{p, u, 0, 0, pol};
    }
}

// Mean of the marked leg and its contrast against the pixels 3 px outside; the far half may lean 2 px either way.
__device__ __forceinline__ float leg(const SmallParams& S, float sg, float2 p, float2 d, float2 in, int s, float& on) {
    const int n = s / 2; const float a = sg * line(S, p, d, n), ao = sg * line(S, p - in * 3.f, d, n); float best = -9, bon = 0;
    for (int k = -1; k <= 1; ++k) {
        const float2 f = p + d * float(n) + in * (2.f * k); const float b = sg * line(S, f, d, n), c = b - sg * line(S, f - in * 3.f, d, n);
        if (c > best) { best = c; bon = b; }
    }
    on = .5f * (a + bon); return .5f * (a - ao + best);
}
__global__ void kSmallCorners(Params P, SmallParams S) {
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    float best = .5f; int len = 0; SmallCorner c{};
    if (id < min(S.cnt->seeds, kMaxSmallSeeds)) {
        c = S.seeds[id]; const float2 r = rot90(c.u); const float sg = c.pol;
        for (int i = 0; i < kLegs; ++i) {
            const int s = legLength(i); const float2 e = c.p + (c.u + r) * float(s);
            if (e.x < 6 || e.y < 6 || e.x > P.w[0] - 6 || e.y > P.h[0] - 6) break;
            float a, b; const float ca = leg(S, sg, c.p, c.u, r, s, a); if (a < .22f) break;
            const float cb = leg(S, sg, c.p, r, c.u, s, b); if (b < .22f) break;
            const float v = fminf(ca, cb) * .6f + .2f * (ca + cb); if (v * 1.4f <= best) continue;
            const float d = density(S, c.p, c.u * float(s), r * float(s), 6), t = d < .06f ? 0 : v * fminf(1.4f, d / .13f) * fminf(1.f, .6f + s / 120.f);
            if (t > best) { best = t; len = s; }
        }
    }
    const bool emit = len > 0; const int i = warpAppend(emit, &S.cnt->corners);
    if (emit && i < kMaxSmallCorners) { c.score = best; c.len = len; S.corners[i] = c; }
}
// The best corner per 16 px tile, direction and polarity; then those without a better one close by, in order of their score.
__device__ __forceinline__ int tileKey(const SmallCorner& c) { return (fabsf(c.u.x) > fabsf(c.u.y) ? c.u.x > 0 : 2 + (c.u.y > 0)) * 2 + (c.pol > 0); }
__device__ __forceinline__ uint32_t tileValue(const SmallCorner& c, int id) { return uint32_t(clampf(c.score, 0.f, 3.9f) * 16384.f) << 16 | uint32_t(id); }
__global__ void kSmallTiles(SmallParams S) {
    const int id = blockIdx.x * blockDim.x + threadIdx.x; if (id >= min(S.cnt->corners, kMaxSmallCorners)) return;
    const SmallCorner c = S.corners[id]; atomicMax(&S.tiles[((int(c.p.y) >> 4) * S.tw + (int(c.p.x) >> 4)) * 8 + tileKey(c)], tileValue(c, id));
}
__global__ void kSmallKeep(SmallParams S) {
    const int id = blockIdx.x * blockDim.x + threadIdx.x; bool keep = false; uint32_t v = 0;
    if (id < min(S.cnt->corners, kMaxSmallCorners)) {
        const SmallCorner c = S.corners[id]; const int tx = int(c.p.x) >> 4, ty = int(c.p.y) >> 4, k = tileKey(c); v = tileValue(c, id); keep = S.tiles[(ty * S.tw + tx) * 8 + k] == v;
        for (int i = 0; keep && i < 9; ++i) {
            const int x = tx + i % 3 - 1, y = ty + i / 3 - 1; if (x < 0 || y < 0 || x >= S.tw || y >= S.th) continue;
            const uint32_t o = S.tiles[(y * S.tw + x) * 8 + k]; if (o <= v) continue;
            const float2 d = S.corners[o & 0xffff].p - c.p; keep = dot(d, d) >= 25.f;
        }
    }
    const int i = warpAppend(keep, &S.cnt->kept); if (keep && i < kMaxSmallCorners) S.kept[i] = v;
}
__global__ void kSmallPick(SmallParams S) {
    const int id = blockIdx.x * blockDim.x + threadIdx.x, n = min(S.cnt->kept, kMaxSmallCorners); if (id == 0) S.cnt->picked = min(n, kMaxSmallFits); if (id >= n) return;
    const uint32_t v = S.kept[id]; int rank = 0; for (int j = 0; j < n && rank < kMaxSmallFits; ++j) rank += S.kept[j] > v;
    if (rank < kMaxSmallFits) S.picked[rank] = S.corners[v & 0xffff];
}

// ------------------------------------------------------------------------------------------------ 7d fit
namespace {
struct Tpl { float u, v, w; };                      // module position in the unit square (v downwards), signed weight
// L modules weight 1, clocks 2 (only they tell the size), one ring outside: beyond the L .5, beyond the clocks .25
__device__ __forceinline__ Tpl tpl(int i, int N) {
    const int side = i / N, k = i % N; const float t = (k + .5f) / N, a = .5f / N;
    switch (side) {
        case 0: return {t, 1 - a, 1.f};
        case 1: return {a, t, k < N - 1 ? 1.f : 0.f};
        case 2: return {t, a, k == 0 ? 0.f : k & 1 ? -2.f : 2.f};
        case 3: return {1 - a, t, k == 0 || k == N - 1 ? 0.f : k & 1 ? 2.f : -2.f};
        case 4: return {-a, t, -.5f};
        case 5: return {t, 1 + a, -.5f};
        case 6: return {t, -a, -.25f};
        default: return {1 + a, t, -.25f};
    }
}
// Quads here: top left, top right, bottom right, bottom left (the L's corner).
// geometry.cuh maps (0,0) (1,0) (1,1) (0,1) to the corners in that order.
__device__ __forceinline__ float tplScore(const SmallParams& S, const Quad& q, int N, float sg, bool inner) {  // one warp
    const Hom H = homography(q); float s = 0, w = 0, in = 0;
    for (int i = threadIdx.x & 31; i < 8 * N; i += 128) {  // four fetches at a time
        float v[4], g[4]; for (int j = 0; j < 4; ++j) { const int k = i + 32 * j; const Tpl t = tpl(k < 8 * N ? k : 0, N); g[j] = k < 8 * N ? t.w : 0.f; v[j] = nv(S, map(H, t.u, t.v)); }
        for (int j = 0; j < 4; ++j) { s += g[j] * clampf(sg * v[j], -2.f, 2.f); w += fabsf(g[j]); }
    }
    s = sumWarp(s) / sumWarp(w);
    if (inner) {  // a grid on the module centres sees the full contrast of the data
        const int n = N - 2; for (int i = threadIdx.x & 31; i < n * n; i += 128) {
            float v[4]; for (int j = 0; j < 4; ++j) { const int k = min(i + 32 * j, n * n - 1); v[j] = nv(S, map(H, (k % n + 1.5f) / N, (k / n + 1.5f) / N)); }
            for (int j = 0; j < 4; ++j) if (i + 32 * j < n * n) in += fabsf(v[j]);
        }
        s += sumWarp(in) / (n * n);
    }
    return s;
}
__device__ __forceinline__ float sideLen(const Quad& q) { float s = 0; for (int k = 0; k < 4; ++k) s += len(q.c[k] - q.c[(k + 1) & 3]); return s / 4; }
// The two directions' light/dark changes per px, the smaller one (whole block of 256 threads; cnt: shared, 2 ints).
__device__ __forceinline__ void countChanges(const SmallParams& S, const Quad& q, int* cnt) {
    const int t = threadIdx.x; if (t >= 192) return;  // 2 directions x 12 rows x 8 pieces
    const Hom H = homography(q); const int dir = t & 1, row = (t >> 1) % 12, piece = (t >> 1) / 12, n = max(8, int(sideLen(q)));
    const int a = piece * n / 8, b = (piece + 1) * n / 8; float last = 0; int c = 0;
    for (int i = max(a - 1, 0); i < b; ++i) {
        const float x = .08f + .84f * (i + .5f) / n, y = .08f + .84f * (row + .5f) / 12, v = nv(S, dir ? map(H, y, x) : map(H, x, y));
        if (i > max(a - 1, 0) && (v > 0) != (last > 0)) ++c; last = v;
    }
    if (c) atomicAdd(&cnt[dir], c);
}
struct Move { Quad q; float s; };
// Eight coordinates moved at once by parabolas through three scores each; a worse result is undone.
__device__ __forceinline__ void climb(const SmallParams& S, Move& best, Quad& cur, float* ps, int N, float sg, float step, int rounds, bool inner) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (threadIdx.x == 0) { cur = best.q; best.s = -9; } __syncthreads();
    for (int it = 0; it <= rounds; ++it) {
        for (int e = warp; e < 17; e += 8) {
            Quad t = cur; if (e < 16) { float2& c = t.c[e >> 2]; (e & 1 ? c.y : c.x) += e & 2 ? -step : step; }
            const float v = tplScore(S, t, N, sg, inner); if (lane == 0) ps[e] = v;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            if (ps[16] > best.s) { best.s = ps[16]; best.q = cur; }
            int m = 16; for (int e = 0; e < 16; ++e) if (ps[e] > ps[m]) m = e;
            if (m < 16 && ps[m] > best.s) { best.s = ps[m]; best.q = cur; float2& c = best.q.c[m >> 2]; (m & 1 ? c.y : c.x) += m & 2 ? -step : step; }
            for (int c = 0; c < 4; ++c) for (int a = 0; a < 2; ++a) {
                const float p = ps[c * 4 + a] - ps[16], n = ps[c * 4 + a + 2] - ps[16]; float g = 0;
                if (p > 0 || n > 0) { const float k = p + n; g = k < 0 ? clampf(.5f * (n - p) / k, -1.f, 1.f) : p > n ? 1.f : -1.f; } else if (p + n < 0) g = .5f * (n - p) / (p + n);
                (a ? cur.c[c].y : cur.c[c].x) += .8f * g * step;
            }
        }
        __syncthreads(); step *= .7f;
    }
}
}  // namespace

__global__ void kSmallFit(SmallParams S) {
    constexpr int kShift = 7, kLean = 9, kPos = kShift * kShift;
    __shared__ float lv[kPos * kLean * 2]; __shared__ float posS[kPos]; __shared__ float4 posV[kPos]; __shared__ int top[4];
    __shared__ float bs[8][kSmallSizes]; __shared__ float2 bv[8][kSmallSizes]; __shared__ int cnt[2], order[3]; __shared__ float coarse[3];
    const int id = blockIdx.x, t = threadIdx.x, warp = t >> 5, lane = t & 31;
    if (id >= min(S.cnt->picked, kMaxSmallFits)) return;
    const SmallCorner c = S.picked[id]; const float2 u = c.u, r = rot90(u); const float sg = c.pol, w = c.len / 48.f;
    // each leg alone for every corner shift and lean, then the best pair per shift
    for (int i = t; i < kPos * kLean * 2; i += 256) {
        const int which = i & 1, le = (i >> 1) % kLean, k = (i >> 1) / kLean; const float lean = -.12f + .03f * le;
        const float2 p = c.p + u * ((k % kShift - 3) * .8f) + r * ((k / kShift - 3) * .8f), d = which ? r : u, in = which ? u : r; float v = 0;
        for (int j = 0; j < 16; j += 4) {
            float a[4], b[4]; for (int m = 0; m < 4; ++m) { const float s = (j + m + .5f) / 16 * c.len; const float2 q = p + d * s; a[m] = nv(S, q + in * (w + lean * s)); b[m] = nv(S, q + in * (lean * s - 1.2f * w)); }
            for (int m = 0; m < 4; ++m) v += clampf(sg * a[m], -2.f, 2.f) - clampf(sg * b[m], -2.f, 2.f);
        }
        lv[i] = v;
    }
    __syncthreads();
    if (t < kPos) {
        int a = 0, b = 0; for (int l = 1; l < kLean; ++l) { if (lv[(t * kLean + l) * 2] > lv[(t * kLean + a) * 2]) a = l; if (lv[(t * kLean + l) * 2 + 1] > lv[(t * kLean + b) * 2 + 1]) b = l; }
        posS[t] = lv[(t * kLean + a) * 2] + lv[(t * kLean + b) * 2 + 1]; posV[t] = make_float4((t % kShift - 3) * .8f, (t / kShift - 3) * .8f, -.12f + .03f * a, -.12f + .03f * b);
    }
    __syncthreads();
    if (t < kPos) { int k = 0; for (int j = 0; j < kPos; ++j) k += posS[j] > posS[t] || (posS[j] == posS[t] && j < t); if (k < 4) top[k] = t; }
    if (t == 0) cnt[0] = cnt[1] = 0;
    __syncthreads();
    auto quad = [&](int i, float s) {
        const float4 v = posV[top[i]]; const float2 p = c.p + u * v.x + r * v.y, a = (u + r * v.z) * s, b = (r + u * v.w) * s;
        return Quad{{p + a, p + a + b, p + b, p}};
    };
    countChanges(S, quad(0, c.len), cnt);
    for (int k = warp, i = 0; i < kSmallSizes; ++i) if (lane == 0) bs[k][i] = -9;
    __syncthreads();
    const float m0 = .40f / fmaxf(.02f, min(cnt[0], cnt[1]) / (12 * .84f * c.len));  // a code changes about 0.4 times per module
    __syncthreads();
    // every size with every length by the whole finder, one warp each
    int job = 0;
    for (int k = 0; k < kSmallSizes; ++k) {
        const int N = sizeN(k); float b = -9; float2 bx = make_float2(0, 0);
        for (float s = fmaxf(c.len * .85f, kModMin * N); s <= fminf(c.len * 2.2f, kModMax * N); s += fmaxf(1.f, s * .02f)) {
            if (s < .5f * m0 * N || s > 1.6f * m0 * N) continue;
            for (int i = 0; i < 2; ++i) if ((job++ & 7) == warp) { const float v = tplScore(S, quad(i, s), N, sg, false); if (v > b) { b = v; bx = make_float2(s, i); } }
        }
        if (lane == 0) { bs[warp][k] = b; bv[warp][k] = bx; }
    }
    __syncthreads();
    if (t < kSmallSizes) for (int k = 1; k < 8; ++k) if (bs[k][t] > bs[0][t]) { bs[0][t] = bs[k][t]; bv[0][t] = bv[k][t]; }
    __syncthreads();
    if (t == 0) { float top0 = 0; for (int i = 0; i < 3; ++i) { int b = 0; for (int k = 1; k < kSmallSizes; ++k) if (bs[0][k] > bs[0][b]) b = k; order[i] = bs[0][b] > (i ? .7f * top0 : .15f) ? b : -1; coarse[i] = bs[0][b]; if (!i) top0 = bs[0][b]; bs[0][b] = -9; } }
    __syncthreads();
    if (t == 0) for (int i = 0; i < 3; ++i) if (order[i] >= 0) {
        const int k = order[i], o = atomicAdd(&S.cnt->hyps, 1); const Quad q = quad(int(bv[0][k].y), bv[0][k].x);
        SmallFit f; for (int j = 0; j < 4; ++j) f.c[j] = q.c[j]; f.score = coarse[i]; f.size = k; f.pol = c.pol; f.read = kSmallUnread; S.hyps[o] = f;
    }
}
__global__ void kSmallHypRank(SmallParams S) {
    const int id = blockIdx.x * blockDim.x + threadIdx.x, n = S.cnt->hyps; if (id >= n) return;
    const float v = S.hyps[id].score; int rank = 0; for (int j = 0; j < n; ++j) { const float o = S.hyps[j].score; rank += o > v || (o == v && j < id); }
    if (rank < kMaxSmallClimb) S.hypOrder[rank] = id;
}
// The best sizes of all corners: four free corners.
__global__ void kSmallClimb(SmallParams S) {
    __shared__ Move mv; __shared__ Quad cur; __shared__ float ps[17]; __shared__ int cnt[2];
    if (blockIdx.x >= min(S.cnt->hyps, kMaxSmallClimb)) return;
    const SmallFit h = S.hyps[S.hypOrder[blockIdx.x]]; const int N = sizeN(h.size);
    if (threadIdx.x == 0) { for (int i = 0; i < 4; ++i) mv.q.c[i] = h.c[i]; cnt[0] = cnt[1] = 0; } __syncthreads();
    climb(S, mv, cur, ps, N, h.pol, .8f, 6, false); countChanges(S, mv.q, cnt); __syncthreads();
    if (threadIdx.x) return;
    const float per = min(cnt[0], cnt[1]) / (12 * .84f * N), m = sideLen(mv.q) / N;
    // half or double the true size does not change 0.4 times per module
    const float sc = mv.s * clampf(1.f - 1.2f * fabsf(logf(fmaxf(per, 1e-3f) / .40f)), .3f, 1.f);
    if (sc < kSmallMinFit || m < 1.5f || m > 4.6f) return;
    SmallFit f = h; for (int i = 0; i < 4; ++i) f.c[i] = mv.q.c[i]; f.score = sc; S.fits[atomicAdd(&S.cnt->fits, 1)] = f;
}

// Codes of one frame often share size and shape (a stack of boxes). The shapes of the codes read so far are looked for in
// every textured cell, upright and upside down, by the whole finder: this also finds codes whose L corner lies under glare.
__global__ void kSmallActive(SmallParams S) {               // cells where the middle of a code may be
    const int cell = blockIdx.x * blockDim.x + threadIdx.x, cx = cell % S.cw, cy = cell / S.cw; bool on = false;
    if (cell < S.cw * S.ch && fminf(S.changes[cell].x, S.changes[cell].y) >= .04f) {
        float2 d = make_float2(0, 0);                       // texture all around it
        for (int i = 0; i < 9; ++i) { const int x = cx + i % 3 - 1, y = cy + i / 3 - 1; if (x >= 0 && y >= 0 && x < S.cw && y < S.ch) d = d + S.changes[y * S.cw + x]; }
        on = fminf(d.x, d.y) >= 9 * .06f && !taken(S, make_float2(cx * 8 + 4.f, cy * 8 + 4.f));
    }
    const int i = warpAppend(on, &S.cnt->active); if (on) S.active[i] = cell;
}
constexpr int kGuidedBlocks = 256;
__global__ void kSmallGuided(Params P, SmallParams S) {    // one warp per cell: 16 places, upright and upside down
    const int t = threadIdx.x, lane = t & 31, k = lane & 15, warp = blockIdx.x * (blockDim.x >> 5) + (t >> 5); const float z = lane < 16 ? 1.f : -1.f;
    if (S.hint->size < 0) return;
    const int N = sizeN(S.hint->size), n = S.cnt->active; const float sg = S.hint->pol; Quad q0; for (int i = 0; i < 4; ++i) q0.c[i] = S.hint->shape[i] * z;
    const Hom H = homography(q0);
    for (int job = warp; job < n; job += kGuidedBlocks * (blockDim.x >> 5)) {
        const int cell = S.active[job]; const float2 o = make_float2((cell % S.cw) * 8 + 1 + 2 * (k & 3), (cell / S.cw) * 8 + 1 + 2 * (k >> 2)); float s = 0, w = 0;
        for (int pass = 0; pass < 4; ++pass) {              // every fourth module first: most places end there
            for (int i = "\0\2\1\3"[pass]; i < 6 * N; i += 16) {
                float v[4], g[4]; for (int j = 0; j < 4; ++j) { const int m = i + 4 * j; const Tpl p = tpl(m < 6 * N ? m : 0, N); g[j] = m < 6 * N ? p.w : 0.f; v[j] = nv(S, o + map(H, p.u, p.v)); }
                for (int j = 0; j < 4; ++j) { s += g[j] * clampf(sg * v[j], -2.f, 2.f); w += fabsf(g[j]); }
            }
            if (s < (pass ? .19f : .14f) * w) break;
        }
        s /= w; float best = s; for (int i = 16; i; i >>= 1) best = fmaxf(best, __shfl_xor_sync(~0u, best, i));
        if (best < .20f) continue;
        int first = s == best ? lane : 99; for (int i = 16; i; i >>= 1) first = min(first, __shfl_xor_sync(~0u, first, i));
        if (lane == first) { const int i = atomicAdd(&S.cnt->corners, 1); if (i < kMaxSmallCorners) S.corners[i] = SmallCorner{o, make_float2(z, 0), best, 0, int(sg)}; }
    }
}
__global__ void kSmallRefit(SmallParams S) {
    __shared__ Move mv; __shared__ Quad cur; __shared__ float ps[17]; __shared__ int pv[8];
    const int id = blockIdx.x, t = threadIdx.x; if (id >= min(S.cnt->picked, kMaxSmallFits)) return;
    const SmallCorner c = S.picked[id]; const int N = sizeN(S.hint->size);
    // Boxes at the side of a stack are seen narrower or sheared: the best of 48 such starts, 8 warps at a time.
    const float2 right = (S.hint->shape[2] - S.hint->shape[3]) * (.5f * c.u.x), up = (S.hint->shape[0] - S.hint->shape[3]) * (.5f * c.u.x);
    auto start = [&](int v) {
        const float2 r = right * (v & 1 ? .91f : 1.f), h = up * (v & 2 ? .94f : 1.f) + right * (((v >> 2) % 3 - 1) * .08f), o = c.p + right * ((v / 12 & 1) * -.045f) + up * ((v / 24) * -.045f);
        return Quad{{o - r + h, o + r + h, o + r - h, o - r - h}};
    };
    float b = -9; int bv = 0; for (int v = t >> 5; v < 48; v += 8) { const float x = tplScore(S, start(v), N, c.pol, false); if (x > b) { b = x; bv = v; } }
    if ((t & 31) == 0) { ps[t >> 5] = b; pv[t >> 5] = bv; } __syncthreads();
    if (t == 0) { int m = 0; for (int i = 1; i < 8; ++i) if (ps[i] > ps[m]) m = i; pv[0] = pv[m]; }
    __syncthreads(); const int chosen = pv[0]; __syncthreads();
    // and the mean shape itself: under strong glare the freer choice is easily misled
    for (int k = 0; k < 2; ++k) {
        if (t == 0) { if (k) mv.q = start(chosen); else for (int i = 0; i < 4; ++i) mv.q.c[i] = c.p + S.hint->shape[i] * c.u.x; }
        __syncthreads(); climb(S, mv, cur, ps, N, c.pol, 1.2f, 5, false);
        if (t == 0) { SmallFit f; for (int j = 0; j < 4; ++j) f.c[j] = mv.q.c[j]; f.score = mv.s; f.size = S.hint->size; f.pol = c.pol; f.read = kSmallUnread; S.fits[atomicAdd(&S.cnt->fits, 1)] = f; }
        __syncthreads();
    }
}

// Order of the fits, best first; doubles are left out.
__global__ void kSmallRank(SmallParams S) {
    const int id = blockIdx.x * blockDim.x + threadIdx.x, n = min(S.cnt->fits, 2 * kMaxSmallFits);
    if (id < kMaxSmallTried) S.order[id] = -1;
    __syncthreads();
    if (id >= n) return;
    auto better = [&](int j, int i) { const float a = S.fits[j].score, b = S.fits[i].score; return a > b || (a == b && j < i); };
    int rank = 0;
    for (int j = 0; j < n; ++j) if (better(j, id)) {
        ++rank; if (S.fits[j].size != S.fits[id].size || S.fits[j].pol != S.fits[id].pol) continue;
        float d = 0; for (int k = 0; k < 4; ++k) d = fmaxf(d, len(S.fits[j].c[k] - S.fits[id].c[k])); if (d < .7f) return;
    }
    if (rank < kMaxSmallTried && S.fits[id].score > kSmallMinTry) S.order[rank] = id;
}

// The fits that will be decoded once more, now with the contrast of the data as well.
__global__ void kSmallRefine(SmallParams S) {
    __shared__ Move mv; __shared__ Quad cur; __shared__ float ps[17]; const int id = S.order[blockIdx.x]; if (id < 0) return;
    const int N = sizeN(S.fits[id].size); if (threadIdx.x == 0) for (int i = 0; i < 4; ++i) mv.q.c[i] = S.fits[id].c[i];
    __syncthreads(); const float step = .4f * sideLen(mv.q) / N; __syncthreads();
    climb(S, mv, cur, ps, N, S.fits[id].pol, step, 5, true);
    if (threadIdx.x == 0) for (int i = 0; i < 4; ++i) S.fits[id].c[i] = mv.q.c[i];
}

// ------------------------------------------------------------------------------------------------ 7e decode
namespace {
struct Gf { const uint8_t* ex; const uint8_t* lg; __device__ __forceinline__ int mul(int a, int b) const { return a && b ? ex[lg[a] + lg[b]] : 0; } };
__device__ __forceinline__ int xorWarp(int v) { for (int o = 16; o; o >>= 1) v ^= __shfl_xor_sync(~0u, v, o); return v; }
__device__ __forceinline__ uint32_t mix(uint32_t h) { h ^= h >> 16; h *= 0x7feb352du; h ^= h >> 15; h *= 0x846ca68bu; return h ^ h >> 16; }
__device__ __forceinline__ float2 gauss2(uint32_t seed) {
    const float a = sqrtf(-2 * logf((mix(seed) + 1.f) * 2.3283064e-10f)); return polar(6.2831853f * (mix(seed ^ 0x9e3779b9u) * 2.3283064e-10f)) * a;
}
// Errors-and-erasures decoding up to the number of errors (Blahut); lane i holds coefficient i of every polynomial.
// s: syndrome i + 1 in lane i. Returns the errors besides the k erased places, -1 = more than maxErr or no solution.
__device__ int locate(const Gf& G, int s, int n, int ne, const uint8_t* era, int k, int maxErr) {
    const int i = threadIdx.x & 31; int L = i == 0, B, len = k;
    for (int e = 0; e < k; ++e) { const int a = __shfl_sync(~0u, L, (i - 1) & 31); L ^= G.mul(i ? a : 0, G.ex[n - 1 - era[e]]); }
    B = L;
    for (int r = k + 1; r <= ne; ++r) {
        const int from = r - 1 - i, v = __shfl_sync(~0u, s, from & 31), d = xorWarp(from >= 0 ? G.mul(L, v) : 0);
        int xb = __shfl_sync(~0u, B, (i - 1) & 31); if (i == 0) xb = 0;
        if (d) {
            const int T = L ^ G.mul(d, xb);
            if (2 * len <= r + k - 1) { B = G.mul(L, G.ex[255 - G.lg[d]]); len = r + k - len; L = T; if (len - k > maxErr) return -1; continue; }
            L = T;
        }
        B = xb;
    }
    // all roots must be places of the code
    int roots = 0;
    for (int first = 0; first < n; first += 32) {
        const int p = first + i, x = (255 + p + 1 - n) % 255; int v = 0;
        for (int j = len; j >= 0; --j) { const int cj = __shfl_sync(~0u, L, j); v = (v ? G.ex[G.lg[v] + x] : 0) ^ cj; }
        roots += p < n && v == 0;
    }
    return int(sumWarp(float(roots))) == len ? len - k : -1;
}
}  // namespace

__global__ void kSmallDecode(Params P, SmallParams S) {
    constexpr int kW = 2, kPad = kSmallMaxN + 4;     // warps; stride of the padded sample grid
    __shared__ uint8_t ex[512], lg[256]; __shared__ int16_t known[80];
    // 16 bits per value: the less shared memory a block needs, the more blocks run at the same time. Grey levels x 64, x 16.
    __shared__ int16_t e[kW][kPad * kPad], v[kW][kSmallMaxN * kSmallMaxN]; __shared__ int16_t rowMean[kW][kSmallMaxN * kSmallMaxN]; __shared__ float rowSq[kW][kSmallMaxN * kSmallMaxN]; __shared__ uint8_t cw[kW][80], era[kW][32]; __shared__ float rel[kW][80], wgt[kW][6], inv[kW][kSmallMaxN];
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31, trial0 = blockIdx.x / kMaxSmallTried * kW, id = S.order[blockIdx.x % kMaxSmallTried];  // first grids of all fits first
    if (id < 0) return;
    __shared__ int skip; if (t == 0) skip = S.fits[id].read < trial0; __syncthreads();  // an earlier grid of this fit was read; the first one that
    // can be read always runs, so the result does not depend on the order of the blocks
    if (skip) return;
    const SmallFit f = S.fits[id];
    const SmallSymbol& Y = S.tables->sym[f.size]; const int N = sizeN(f.size), nc = Y.nd + Y.ne, ne = Y.ne, trial = blockIdx.x / kMaxSmallTried * kW + warp; const float sg = f.pol;
    const bool hinted = S.hint->size == f.size; if (S.hint->size >= 0 && !hinted) return;
    for (int i = t; i < 512; i += 64) ex[i] = S.tables->ex[i];
    for (int i = t; i < 256; i += 64) lg[i] = S.tables->lg[i];
    for (int i = t; i < 80; i += 64) known[i] = hinted ? S.hint->value[i] : int16_t(-1);
    __syncthreads();
    const Gf G{ex, lg};
    Quad q; for (int k = 0; k < 4; ++k) q.c[k] = f.c[k];
    const float m = sideLen(q) / N;
    if (trial) for (int k = 0; k < 4; ++k) q.c[k] = q.c[k] + gauss2((k * 1000003u + trial) * 31u + S.hint->round * 7919u) * (m * (.15f + .25f * trial / 300));
    const Hom H = homography(q);
    // grey values on the grid with a border of two modules; four gathers make a cubic interpolation
    const int W = N + 4;
    for (int i = lane; i < W * W; i += 32) {
        const float2 p = map(H, (i % W - 1.5f) / N, (i / W - 1.5f) / N); const float x = clampf(p.x, 2.f, P.w[0] - 2.f) - .5f, y = clampf(p.y, 2.f, P.h[0] - 2.f) - .5f, fx = floorf(x), fy = floorf(y);
        auto wt = [](float t, float* c) { constexpr float A = -.75f; c[0] = ((A * (t + 1) - 5 * A) * (t + 1) + 8 * A) * (t + 1) - 4 * A; c[1] = ((A + 2) * t - (A + 3)) * t * t + 1; const float u = 1 - t; c[2] = ((A + 2) * u - (A + 3)) * u * u + 1; c[3] = 1 - c[0] - c[1] - c[2]; };
        float cx[4], cy[4], s = 0; wt(x - fx, cx); wt(y - fy, cy);
        for (int j = 0; j < 4; ++j) {
            const int a = (j & 1) * 2, b = (j >> 1) * 2; const float4 g = tex2Dgather<float4>(P.tex[0], fx + a, fy + b, 0);  // w z / x y = upper left, upper right / lower left, lower right
            s += cy[b] * (cx[a] * g.w + cx[a + 1] * g.z) + cy[b + 1] * (cx[a] * g.x + cx[a + 1] * g.y);
        }
        e[warp][i] = int16_t(rintf(64 * 255.f * s * sg));
    }
    __syncwarp();
    // blur undone by the neighbours' share, then local mean and spread removed in module space
    static constexpr float kShare[4] = {.45f, .3f, .3f, .6f}, kSigma[4] = {1.5f, 2.f, 1.1f, 2.f};
    {
        const int cfg = (trial & 7) == 7 ? 1 + (trial >> 3) % 3 : 0;  // the first is right nearly always
        const float k = kShare[cfg], g0 = -.5f / (kSigma[cfg] * kSigma[cfg]); const int R = cfg == 2 ? 3 : 5;
        if (lane < 6) wgt[warp][lane] = __expf(g0 * lane * lane);
        // sum of the weights that lie inside the symbol, per row or column
        if (lane < N) { float w = 0; for (int x = max(lane - R, 0); x <= min(lane + R, N - 1); ++x) w += __expf(g0 * (x - lane) * (x - lane)); inv[warp][lane] = 1.f / w; }
        for (int i = lane; i < N * N; i += 32) { const int16_t* a = &e[warp][(i / N + 2) * W + i % N + 2]; v[warp][i] = int16_t(rintf((a[0] * (1 + 4 * k) - k * (a[-1] + a[1] + a[-W] + a[W])) * .25f)); }
        __syncwarp();
        for (int i = lane; i < N * N; i += 32) {
            const int c = i % N, r = i / N; float s = 0, q2 = 0;
            for (int x = max(c - R, 0); x <= min(c + R, N - 1); ++x) { const float g = wgt[warp][abs(x - c)], z = v[warp][r * N + x], y = g * z; s += y; q2 += y * z; }
            rowMean[warp][i] = int16_t(rintf(s * inv[warp][c])); rowSq[warp][i] = q2 * inv[warp][c];
        }
        __syncwarp();
        // codewords and their least certain bit
        for (int i = lane; i < 80; i += 32) { cw[warp][i] = 0; rel[warp][i] = 9; }
        __syncwarp();
        for (int j = lane; j < nc; j += 32) {
            int b = 0; float low = 9;
            if (known[j] >= 0) { b = known[j]; } else
            for (int z = 0; z < 8; ++z) {
                const int i = Y.bit[j * 8 + z], c = i % N, r = i / N; float s = 0, q2 = 0;
                for (int y = max(r - R, 0); y <= min(r + R, N - 1); ++y) { const float g = wgt[warp][abs(y - r)]; s += g * rowMean[warp][y * N + c]; q2 += g * rowSq[warp][y * N + c]; }
                s *= inv[warp][r]; const float x = (v[warp][i] - s) * rsqrtf(fmaxf(q2 * inv[warp][r] - s * s, 256.f)); b = b << 1 | (x > 0); low = fminf(low, fabsf(x));
            }
            cw[warp][j] = b; rel[warp][j] = low;
        }
        __syncwarp();
        // the least certain codewords, in order
        for (int j = lane; j < nc; j += 32) { int k2 = 0; for (int i = 0; i < nc; ++i) k2 += rel[warp][i] < rel[warp][j] || (rel[warp][i] == rel[warp][j] && i < j); if (k2 < 32) era[warp][k2] = j; }
        __syncwarp();
        int s = 0;  // syndrome lane + 1
        for (int j = 0; j < nc; ++j) s = (s ? G.ex[(G.lg[s] + lane + 1) % 255] : 0) ^ cw[warp][j];
        if (lane >= ne) s = 0;
        for (int l = 0; l < kSmallLevels; ++l) {
            const int er = S.hint->erase[f.size][l], maxErr = S.hint->maxErr[f.size][l]; if (maxErr < 0) continue;
            const int err = locate(G, s, nc, ne, era[warp], er, maxErr); if (err < 0) continue;
            if (lane == 0 && atomicMin(&S.fits[id].read, trial) > trial) {
                const int o = atomicAdd(&S.cnt->out, 1);
                if (o < kMaxSmallOut) {
                    SmallOut& z = S.out[o]; for (int i = 0; i < 4; ++i) { z.quad[2 * i] = q.c[i].x; z.quad[2 * i + 1] = q.c[i].y; }
                    for (int i = 0; i < nc; ++i) z.cw[i] = cw[warp][i]; for (int i = 0; i < er; ++i) z.erased[i] = era[warp][i];
                    z.erasures = er; z.pol = f.pol; z.score = f.score; z.trial = trial; z.fit = id; z.size = f.size + 1;
                }
            }
            return;
        }
    }
}
// Tells the host how much there is (mapped memory).
__global__ void kSmallDone(SmallParams S) { *S.outCnt = *S.cnt; }

__global__ void kSmallReset(SmallParams S) { *S.cnt = SmallCounters{}; }

using PP = const Params&; using SP = const SmallParams&; using ST = cudaStream_t;
void launchSmallNorm(PP P, SP S, ST s) {
    const dim3 blk(32, 8), g((S.bw + 31) / 32, (S.bh + 7) / 8);
    for (int k = 0; k < 2; ++k) { kSmallBlocks<<<g, blk, 0, s>>>(P, S, k); kSmallBlur<<<g, blk, 0, s>>>(S, k, 0); kSmallBlur<<<g, blk, 0, s>>>(S, k, 1); }
    kSmallNorm<<<dim3((S.bw + 31) / 32, (P.h[0] + 7) / 8), blk, 0, s>>>(P, S);
}
void launchSmallCells(PP P, SP S, ST s) { kSmallCells<<<dim3((S.cw + 3) / 4, (S.ch + 1) / 2), 256, 0, s>>>(P, S); }
void launchSmallSeeds(PP P, SP S, ST s) { kSmallSeeds<<<(S.cw * S.ch * 2 + 3) / 4, 128, 0, s>>>(P, S); }
void launchSmallCorners(PP P, SP S, ST s) { kSmallCorners<<<kMaxSmallSeeds / 128, 128, 0, s>>>(P, S); }
void launchSmallPick(PP, SP S, ST s) {
    cudaMemsetAsync(S.tiles, 0, sizeof(uint32_t) * 8 * S.tw * S.th, s);
    kSmallTiles<<<kMaxSmallCorners / 128, 128, 0, s>>>(S); kSmallKeep<<<kMaxSmallCorners / 128, 128, 0, s>>>(S); kSmallPick<<<kMaxSmallCorners / 128, 128, 0, s>>>(S);
}
void launchSmallFit(PP, SP S, ST s) { kSmallFit<<<kMaxSmallFits, 256, 0, s>>>(S); }
void launchSmallClimb(PP, SP S, ST s) { kSmallHypRank<<<(3 * kMaxSmallFits + 127) / 128, 128, 0, s>>>(S); kSmallClimb<<<kMaxSmallClimb, 256, 0, s>>>(S); }
void launchSmallRank(PP, SP S, ST s) { kSmallRank<<<1, 2 * kMaxSmallFits, 0, s>>>(S); kSmallRefine<<<kMaxSmallTried, 256, 0, s>>>(S); }
void launchSmallGuided(PP P, SP S, ST s) { kSmallReset<<<1, 1, 0, s>>>(S); kSmallActive<<<(S.cw * S.ch + 255) / 256, 256, 0, s>>>(S); kSmallGuided<<<kGuidedBlocks, 128, 0, s>>>(P, S); }
void launchSmallRefit(PP, SP S, ST s) { kSmallRefit<<<kMaxSmallFits, 256, 0, s>>>(S); }
static void decode(PP P, SP S, ST s, int grids) { kSmallDecode<<<kMaxSmallTried * (grids / 2), 64, 0, s>>>(P, S); kSmallDone<<<1, 1, 0, s>>>(S); }
void launchSmallDecode(PP P, SP S, ST s) { decode(P, S, s, S.trials); }
void launchSmallDecodeMore(PP P, SP S, ST s) { decode(P, S, s, 2 * S.trials); }  // few candidates are left then

}  // namespace dmgpu
