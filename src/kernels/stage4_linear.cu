// Linear barcodes: areas whose gradients all share one direction, then one scan line per area across the bars.
#include "common.cuh"

namespace dmgpu {

constexpr float kStep = .75f;        // sample distance along the line, level pixels
constexpr int kSamples = 2048, kChunk = 128, kMid = kSamples / 2;

// One thread per 2x2 cells of every level. Scan lines of the same barcode are thinned to one per ~14 px height.
__global__ void kScanSeeds(Params P) {
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    int l = 0, base = 0;
    while (l < kLevels - 1 && g - base >= (P.cx[l] >> 1) * (P.cy[l] >> 1)) { base += (P.cx[l] >> 1) * (P.cy[l] >> 1); ++l; }
    const int tw = P.cx[l] >> 1, th = P.cy[l] >> 1, q = g - base;
    bool ok = q < tw * th;
    Scan s{};
    if (ok) {
        const int cx = (q % tw) * 2, cy = (q / tw) * 2; float xx = 0, yy = 0, xy = 0;
        for (int dy = -1; dy <= 2; ++dy) for (int dx = -1; dx <= 2; ++dx) {
            const int x = min(max(cx + dx, 0), P.cx[l] - 1), y = min(max(cy + dy, 0), P.cy[l] - 1);
            const float4 J = P.cellJ[P.cell0[l] + y * P.cx[l] + x]; xx += J.x; yy += J.y; xy += J.z;
        }
        const float tr = xx + yy, df = sqrtf((xx - yy) * (xx - yy) + 4 * xy * xy);
        ok = tr > 256 * 60.f && df > .72f * tr;
        if (ok) {
            const float a = .5f * atan2f(2 * xy, xx - yy);        // gradient direction = scan direction
            s = Scan{make_float2(cx * 8 + 8.f, cy * 8 + 8.f), make_float2(cosf(a), sinf(a)), l};
            ok = s.p.x < P.w[l] - 4 && s.p.y < P.h[l] - 4;
            // Cheap look along the line: several alternations close by, not a lone edge.
            float ref = px(P, l, s.p - s.d * 18.f); int turns = 0, dir = 0;
            for (int i = 1; i <= 36 && ok; i += 4) {
                float v[4]; for (int k = 0; k < 4; ++k) v[k] = px(P, l, s.p + s.d * (float(i + k) - 18.f));
                for (int k = 0; k < 4; ++k) {                     // ref follows the extreme of the current run
                    if (dir >= 0 && v[k] < ref - 12.f) { ++turns; dir = -1; ref = v[k]; }
                    else if (dir <= 0 && v[k] > ref + 12.f) { ++turns; dir = 1; ref = v[k]; }
                    else if (dir > 0 ? v[k] > ref : dir < 0 && v[k] < ref) ref = v[k];
                }
            }
            ok = ok && turns >= 5;
        }
    }
    if (ok) {
        const float2 t = rot90(s.d); const int an = int(floorf(atan2f(s.d.y, s.d.x) * (16.f / 3.14159265f) + .5f)) & 15;
        const int rho = int(floorf(dot(s.p, t) / 14.f)), along = int(floorf(dot(s.p, s.d) / 256.f));
        const uint32_t tag = (uint32_t(rho) * 73856093u ^ uint32_t(along) * 19349663u ^ uint32_t(an + 16 * l) * 83492791u) | 1u;
        ok = atomicCAS(&P.aux[(tag * 2654435761u) >> 18], 0u, tag) != tag;
    }
    const int k = warpAppend(ok, &P.cnt->scans);
    if (ok && k < kMaxScans) P.scans[k] = s;
}

// One block per scan line. The line grows from its seed in both directions until the texture ends.
// Dense lines cross one row of a stacked code: they average over 2 px instead of 9 and are returned only if they contain
// something like a PDF417 codeword.
// A fixed number of blocks takes jobs until none is left. Starting a block for every possible job costs time even if there
// is nothing to do.
constexpr int kWorkers = 128;
template <class F> __device__ __forceinline__ void workOn(int* next, int n, F job) {
    __shared__ int sJob;
    while (true) {
        if (threadIdx.x == 0) sJob = *next < n ? atomicAdd(next, 1) : n;
        __syncthreads();
        const int id = sJob; if (id >= n) return;
        job(id);
        __syncthreads();
    }
}

enum { kCoarse, kFine, kProbe };
template <int Mode> __device__ __forceinline__ void scanLine(const Params& P, const Scan s, int id) {
    constexpr bool Dense = Mode != kCoarse;
    __shared__ float v[kSamples];
    __shared__ uint32_t bits[kSamples / 32]; __shared__ uint16_t pre[kSamples / 32];
    __shared__ float pos[kMaxScanEdges]; __shared__ int sLo, sHi, sGo, sN, sOff, sDev, sTap, sVar; __shared__ float sJ[3];
    const int t = threadIdx.x; int dev = 0; const int l = s.level; const float2 u = rot90(s.d);
    const float W = P.w[l], H = P.h[l];
    if (t == 0) { sLo = kMid; sHi = kMid; sTap = 0; sVar = 0; sJ[0] = sJ[1] = sJ[2] = 0; }
    for (int side = 0; side < 2; ++side) for (int c = 0; c < kMid / kChunk; ++c) {
        const int i0 = side ? kMid - (c + 1) * kChunk : kMid + c * kChunk, i = i0 + t;
        const float2 p = s.p + s.d * ((i - kMid) * kStep);
        if (Dense) v[i] = (px(P, l, p - u) + px(P, l, p) + px(P, l, p + u)) * (1.f / 3.f);
        else {
            float b[7], a = 0; for (int k = 0; k < 7; ++k) { b[k] = px(P, l, p + u * (1.5f * (k - 3))); a += b[k]; }  // averages along the bars
            v[i] = a * (1.f / 7.f); dev += int(fabsf(b[0] + b[1] - b[5] - b[6]) * 4.f);
        }
        __syncthreads();
        // the outer 44 samples (33 px) decide whether the texture goes on
        if (t == 0) {
            float m0 = 1e9f, m1 = -1e9f; const int b = side ? i0 : i0 + kChunk - 44;
            for (int k = 0; k < 44; ++k) { m0 = fminf(m0, v[b + k]); m1 = fmaxf(m1, v[b + k]); }
            if (side) sLo = i0; else sHi = i0 + kChunk;
            const float2 e = s.p + s.d * (((side ? i0 : i0 + kChunk) - kMid) * kStep);
            sGo = m1 - m0 > 14.f && e.x > 0 && e.y > 0 && e.x < W && e.y < H;
        }
        __syncthreads();
        if (!sGo) break;
    }
    __syncthreads();
    const int lo = sLo, hi = sHi;
    if (hi - lo < 100) return;
    for (int i = t; i < kSamples / 32; i += blockDim.x) bits[i] = 0;
    __syncthreads();
    // Edges are the steepest points; threshold relative to the steepest one within 36 px, alternating by construction.
    auto grad = [&](int i) { return v[min(i + 1, hi - 1)] - v[max(i - 1, lo)]; };
    for (int i = lo + t; i < hi; i += blockDim.x) {
        const float g = grad(i), a = fabsf(g);
        if (a < 5.f || i < lo + 1 || i >= hi - 1) continue;
        const float s1 = g > 0 ? 1.f : -1.f;
        if (!(a > s1 * grad(i - 1) && a >= s1 * grad(i + 1))) continue;
        float top = a; for (int k = max(i - 48, lo); k < min(i + 48, hi); k += 1) top = fmaxf(top, fabsf(grad(k)));
        const float thr = fmaxf(5.f, .16f * top);
        bool ok = a >= thr;
        for (int d = -1; d <= 1 && ok; d += 2) for (int k = i + d; k >= lo && k < hi; k += d) {
            const float q = s1 * grad(k);
            if (q < -thr) break;                                 // next edge of the other kind
            if (q > a || (q == a && d < 0)) { ok = false; break; }
        }
        if (ok) atomicOr(&bits[i >> 5], 1u << (i & 31));
    }
    __syncthreads();
    if (t == 0) {
        int n = 0; for (int k = 0; k < kSamples / 32; ++k) { pre[k] = uint16_t(n); n += __popc(bits[k]); }
        sN = n; sOff = n >= (Dense ? 20 : P.minScanEdges) && n <= kMaxScanEdges ? (Dense ? 0 : atomicAdd(&P.cnt->edges, n)) : kEdgePool;
        if (sOff + n > kEdgePool) sN = 0;
    }
    __syncthreads();
    const int n = sN; if (!n) return;
    for (int i = lo + t; i < hi; i += blockDim.x) {
        const uint32_t b = bits[i >> 5]; if (!(b >> (i & 31) & 1)) continue;
        const int k = pre[i >> 5] + __popc(b & ((1u << (i & 31)) - 1));
        const float g = grad(i), a = fabsf(g), s1 = g > 0 ? 1.f : -1.f, m = s1 * grad(i - 1), q = s1 * grad(i + 1), den = m - 2 * a + q;
        pos[k] = i + (den < 0 ? clampf(.5f * (m - q) / den, -.6f, .6f) : 0.f);
        if (k == 0) sGo = g < 0;
    }
    if (t == 0) sDev = 0;
    __syncthreads();
    if (P.stacked) {
        auto word = [&](int k) {  // distances of like edges are whole modules, and the cluster is 0, 3 or 6 in either direction
            if (k < 0 || k + 8 >= n) return false;
            const float m = (pos[k + 8] - pos[k]) / 17.f; int E[7];
            for (int j = 0; j < 7; ++j) { const float e = (pos[k + j + 2] - pos[k + j]) / m; E[j] = int(e + .5f); if (E[j] < 2 || E[j] > 9 || fabsf(e - E[j]) > .38f) return false; }
            return (E[0] - E[1] + E[4] - E[5] + 18) % 3 == 0 || (E[6] - E[5] + E[2] - E[1] + 18) % 3 == 0;
        };
        auto rowMark = [&](int k, float m) {  // six elements, ten modules: beside the words of MicroPDF417
            if (k < 0 || k + 6 >= n || fabsf(pos[k + 6] - pos[k] - 10 * m) > 1.2f * m) return false;
            const float w = (pos[k + 6] - pos[k]) * .1f; for (int j = 0; j < 5; ++j) { const float e = (pos[k + j + 2] - pos[k + j]) / w; if (e < 1.6f || fabsf(e - floorf(e + .5f)) > .38f) return false; }
            return true;
        };
        int seen = 0;
        for (int k = t; k + 8 < n; k += blockDim.x) if (word(k)) {
            const float S = pos[k + 8] - pos[k], m = S / 17.f; bool ok = false;
            // the wide first bar of a start (8) or stop pattern (7) at its place next to the word, in either direction
            if (k >= 8 && fabsf(pos[k] - pos[k - 8] - S) < 1.2f * m) ok = fabsf(pos[k - 7] - pos[k - 8] - 8 * m) < 1.2f * m;
            if (!ok && k + 16 < n && fabsf(pos[k + 16] - pos[k + 8] - S) < 1.2f * m) ok = fabsf(pos[k + 16] - pos[k + 15] - 8 * m) < 1.2f * m || fabsf(pos[k + 9] - pos[k + 8] - 7 * m) < 1.f * m;
            if (!ok && k >= 9) ok = fabsf(pos[k] - pos[k - 1] - 7 * m) < 1.f * m && fabsf(pos[k] - pos[k - 9] - 18 * m) < 1.3f * m;
            if (!ok) { const bool a = rowMark(k - 6, m), b = rowMark(k + 8, m); ok = (a && b) || (a && word(k + 8)) || (b && word(k - 8)); }
            if (ok) seen |= 2 << (k & 1);
        }
        if (seen) atomicOr(&sDev, seen);
        __syncthreads();
    }
    if (!Dense && P.stacked) {  // a codeword, or rows of different content under the averaging window: look closer
        int var = 0; for (int i = lo + t; i < hi - 8; i += blockDim.x) var += int(fabsf(v[i + 8] - v[i]) * 8.f);
        atomicAdd(&sTap, dev); atomicAdd(&sVar, var);
        // direction of the gradients along the whole line: one patch is not exact enough to stay within a row
        for (int i = lo + 11 * t; i < hi; i += 11 * blockDim.x) {
            const float2 p = s.p + s.d * ((i - kMid) * kStep); const int x = int(p.x) >> 3, y = int(p.y) >> 3;
            if (x < 0 || y < 0 || x >= P.cx[l] || y >= P.cy[l]) continue;
            const float4 J = P.cellJ[P.cell0[l] + y * P.cx[l] + x]; atomicAdd(&sJ[0], J.x); atomicAdd(&sJ[1], J.y); atomicAdd(&sJ[2], J.z);
        }
        __syncthreads();
        if (t == 0 && (sDev || sTap > .12f * sVar)) {
            // one level per module size (an element of a codeword has 2.1 modules on average)
            const float len = (pos[n - 1] - pos[0]) * kStep, m = len / ((n - 1) * 2.1f);
            const int k = (l && m < 2.2f) || (l < kLevels - 1 && m > 6.f) ? kMaxScans : atomicAdd(&P.cnt->bundles, 1);
            if (k < kMaxScans) P.bundles[k] = Bundle{s.p + s.d * ((.5f * (pos[0] + pos[n - 1]) - kMid) * kStep), len, l, sJ[0], sJ[1], sJ[2], s.d, sDev, sTap / (sVar + 1.f)};
        }
    }
    if (Dense) {
        if (!sDev) return;
        if (Mode == kProbe) { if (t == 0) P.bundles[id].words = sDev; return; }
        if (t == 0) { sOff = atomicAdd(&P.cnt->edges, n); sN = sOff + n > kEdgePool ? kMaxDenseOut : atomicAdd(&P.cnt->denseOut, 1); }
        __syncthreads();
        if (sN >= kMaxDenseOut) return;
        id = kMaxScans + sN;
    }
    for (int k = t; k < n; k += blockDim.x) P.outEdges[sOff + k] = uint16_t(pos[k] * 32.f + .5f);
    if (t == 0) {
        const float f = float(1 << l); const float2 o = (s.p - s.d * (kMid * kStep)) * f, d = s.d * (kStep * f / 32.f);
        P.outScan[id] = ScanOut{o.x, o.y, d.x, d.y, (Dense ? 2.f : 10.f) * f, n, sOff, sGo, sDev};
    }
}

__global__ void kScans(Params P) {
    if (blockIdx.x == 0 && threadIdx.x == 0) P.outCnt->scans = P.cnt->scans;
    workOn(&P.cnt->jobs[0], min(P.cnt->scans, kMaxScans), [&](int id) { scanLine<kCoarse>(P, P.scans[id], id); });
}

// One narrow line per place tells text and other textures from rows of codewords.
__global__ void kProbes(Params P) {
    workOn(&P.cnt->jobs[1], min(P.cnt->bundles, kMaxScans), [&](int id) { const Bundle B = P.bundles[id]; if (!B.words) scanLine<kProbe>(P, Scan{B.c, B.d, B.level}, id); });
}

// Direction of the gradients from all lines close by together, and one bundle per 14 px strip. One warp per line.
__global__ void kBundles(Params P) {
    const int i = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5), lane = threadIdx.x & 31, nb = min(P.cnt->bundles, kMaxScans);
    if (i >= nb) return;
    const Bundle B = P.bundles[i]; const float w = 1.f / (B.xx + B.yy + 1.f), c2 = (B.xx - B.yy) * w, s2 = 2 * B.xy * w, r = rsqrtf(c2 * c2 + s2 * s2 + 1e-9f);
    float C = 0, S = 0, words = 0, count = 0, taps = 0;                                           // cosine and sine of twice the angle
    for (int j = lane; j < nb; j += 32) {
        const Bundle& q = P.bundles[j]; const float2 e = q.c - B.c; if (q.level != B.level || dot(e, e) > B.len * B.len || q.len < .5f * B.len) continue;
        const float v = 1.f / (q.xx + q.yy + 1.f), a = (q.xx - q.yy) * v, b = 2 * q.xy * v; if ((a * c2 + b * s2) * r < .94f * sqrtf(a * a + b * b)) continue;
        C += a; S += b; const bool in = q.taps > .18f && q.taps < 1.05f; words += in && q.words; ++count; taps += in;
    }
    // Change along the bars, as a share of the change across them: about .13 in linear codes, .6 in stacked ones, 1.15 in text.
    words = sumWarp(words); count = sumWarp(count); taps = sumWarp(taps);
    if (words < 2 || taps < .45f * count) return;
    C = sumWarp(C); S = sumWarp(S);
    if (lane) return;
    const float ang = .5f * atan2f(S, C); const float2 c = B.c, d = make_float2(cosf(ang), sinf(ang)), up = rot90(d); const bool flat = fabsf(d.x) > fabsf(d.y);
    // Places are compared where the line crosses a common column (or row), so that a slightly different angle does no harm,
    // and each bundle moves to the middle of its strip. So the strips cover the symbol without gaps.
    const float c0 = flat ? c.x : c.y, c1 = flat ? c.y : c.x, d0 = flat ? d.x : d.y, d1 = flat ? d.y : d.x, cell = exp2f(floorf(log2f(B.len) - 1.f)), pitch = 14.f / fabsf(d0);
    const float at = floorf(c0 / cell + .5f), side = (c1 + (at * cell - c0) * d1 / d0) / pitch, strip = floorf(side); const float2 mv = up * ((strip + .5f - side) * 14.f * copysignf(1.f, flat ? up.y : up.x));
    const uint32_t tag = (uint32_t(int(strip)) * 73856093u ^ uint32_t(int(at)) * 19349663u ^ uint32_t(int(cell) * 16 + B.level * 2 + flat + 7) * 83492791u) | 1u;
    if (atomicCAS(&P.aux[(tag * 2654435761u) >> 18], 0u, tag) == tag) return;
    const int k = atomicAdd(&P.cnt->strips, 1);
    if (k < kMaxStrips) { Strip& q = P.strips[k]; q.c = c + mv; q.d = d; q.len = B.len; q.level = B.level; }
}

// The rows need not be at right angles to the bars, and the gradients of thin slanted bars are off by up to 3 degrees. With
// the right angle the row boundaries, where the image changes along the bars, fall on few of the parallel lines.
constexpr int kOffsets = 13; constexpr float kAngle = .75f * 3.14159265f / 180.f;
__device__ __forceinline__ float2 turn(float2 d, float a) { const float c = cosf(a), s = sinf(a); return make_float2(d.x * c - d.y * s, d.x * s + d.y * c); }
__device__ __forceinline__ void rowAngles(const Params& P, Strip& B) {
    __shared__ float D[kAngles * kOffsets];
    const int t = threadIdx.x;
    if (t < kAngles * kOffsets) {
        const float2 u = rot90(B.d), d = turn(B.d, (t / kOffsets - kAngles / 2) * kAngle) * (fminf(.94f * B.len, 240.f) / 48.f); float a = 0;
        const float2 o = B.c + u * (1.5f * (t % kOffsets - kOffsets / 2));
        for (int k = 0; k < 48; ++k) { const float2 p = o + d * (k - 23.5f); a += fabsf(px(P, B.level, p + u * 1.25f) - px(P, B.level, p - u * 1.25f)); }
        D[t] = a * (1.f / 48.f);
    }
    __syncthreads();
    if (t < kAngles) {
        float a = 0, b = 0; for (int k = 0; k < kOffsets; ++k) { const float v = D[t * kOffsets + k]; a += v; b += v * v; }
        B.score[t] = b - a * a / kOffsets;
    }
}
__global__ void kRows(Params P) { workOn(&P.cnt->jobs[2], min(P.cnt->strips, kMaxStrips), [&](int id) { rowAngles(P, P.strips[id]); }); }

// Seven dense lines per strip, with the angle that suits the strips close by best. One warp per strip.
__global__ void kSpread(Params P) {
    const int i = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5), lane = threadIdx.x & 31, ns = min(P.cnt->strips, kMaxStrips);
    if (i >= ns) return;
    const Strip& B = P.strips[i]; float sum[kAngles] = {}, gap = 1e9f; const float2 u0 = rot90(B.d);
    for (int j = lane; j < ns; j += 32) {
        const Strip& q = P.strips[j]; const float2 e = q.c - B.c;
        if (q.level != B.level || dot(e, e) > B.len * B.len || q.len < .5f * B.len || dot(q.d, B.d) < .9995f) continue;
        const float v = dot(e, u0); if (v > 5) gap = fminf(gap, v);
        for (int k = 0; k < kAngles; ++k) sum[k] += q.score[k];
    }
    int b = 0; for (int k = 0; k < kAngles; ++k) { sum[k] = sumWarp(sum[k]); if (sum[k] > sum[b]) b = k; }
    for (int o = 16; o; o >>= 1) gap = fminf(gap, __shfl_xor_sync(~0u, gap, o));
    float a = b; if (b > 0 && b < kAngles - 1) { const float den = sum[b - 1] - 2 * sum[b] + sum[b + 1]; if (den < 0) a += .5f * (sum[b - 1] - sum[b + 1]) / den; }
    const float2 d = turn(B.d, (a - kAngles / 2) * kAngle);
    // Strips without a seed of their own, between two others, are filled in.
    const int extra = gap < 64 ? int(gap * (1.f / 14.f) - .25f) : 0, lines = 7 * (1 + extra); int slot = 0;
    if (lane == 0) slot = atomicAdd(&P.cnt->dense, lines);
    slot = __shfl_sync(~0u, slot, 0);
    for (int j = lane; j < lines; j += 32) if (slot + j < kMaxDense) P.dense[slot + j] = Scan{B.c + rot90(d) * (2.f * (j - 3)), d, B.level};
}
__global__ void kDense(Params P) { workOn(&P.cnt->jobs[3], min(P.cnt->dense, kMaxDense), [&](int id) { scanLine<kFine>(P, P.dense[id], 0); }); }

__global__ void kDone(int* flag) { *flag = 1; }  // runs after everything before it has reached host memory
__global__ void kDenseDone(Params P) { P.outCnt->denseOut = min(P.cnt->denseOut, kMaxDenseOut); __threadfence_system(); P.done[2] = 1; }
void launchScansDone(const Params& P, cudaStream_t s) { kDone<<<1, 1, 0, s>>>(P.done); }
void launchDenseDone(const Params& P, cudaStream_t s) { kDenseDone<<<1, 1, 0, s>>>(P); }
void launchQrDone(const Params& P, cudaStream_t s) { kDone<<<1, 1, 0, s>>>(P.done + 1); }
void launchScanSeeds(const Params& P, cudaStream_t s) { kScanSeeds<<<(P.cell0[kLevels] / 4 + 127) / 128, 128, 0, s>>>(P); }
void launchScans(const Params& P, cudaStream_t s) { kScans<<<kWorkers, kChunk, 0, s>>>(P); }
void launchDense(const Params& P, cudaStream_t s) { if (!P.stacked) return; kProbes<<<kWorkers, kChunk, 0, s>>>(P); kBundles<<<kMaxScans / 8, 256, 0, s>>>(P); kRows<<<kWorkers / 2, 224, 0, s>>>(P); kSpread<<<kMaxStrips / 8, 256, 0, s>>>(P); kDense<<<kWorkers, kChunk, 0, s>>>(P); }

}  // namespace dmgpu
