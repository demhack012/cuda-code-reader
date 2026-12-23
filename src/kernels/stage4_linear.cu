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
__global__ void kScans(Params P) {
    __shared__ float v[kSamples];
    __shared__ uint32_t bits[kSamples / 32]; __shared__ uint16_t pre[kSamples / 32];
    __shared__ int sLo, sHi, sGo, sN, sOff;
    const int t = threadIdx.x, id = blockIdx.x;
    if (id == 0 && t == 0) P.outCnt->scans = P.cnt->scans;
    if (id >= min(P.cnt->scans, kMaxScans)) return;
    const Scan s = P.scans[id]; const int l = s.level; const float2 u = rot90(s.d);
    const float W = P.w[l], H = P.h[l];
    if (t == 0) { sLo = kMid; sHi = kMid; }
    for (int side = 0; side < 2; ++side) for (int c = 0; c < kMid / kChunk; ++c) {
        const int i0 = side ? kMid - (c + 1) * kChunk : kMid + c * kChunk, i = i0 + t;
        const float2 p = s.p + s.d * ((i - kMid) * kStep);
        float a = 0; for (int k = -3; k <= 3; ++k) a += px(P, l, p + u * (1.5f * k));  // averages along the bars
        v[i] = a * (1.f / 7.f);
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
        sN = n; sOff = n >= P.minScanEdges && n <= kMaxScanEdges ? atomicAdd(&P.cnt->edges, n) : kEdgePool;
        if (sOff + n > kEdgePool) sN = 0;
    }
    __syncthreads();
    const int n = sN; if (!n) return;
    for (int i = lo + t; i < hi; i += blockDim.x) {
        const uint32_t b = bits[i >> 5]; if (!(b >> (i & 31) & 1)) continue;
        const int k = pre[i >> 5] + __popc(b & ((1u << (i & 31)) - 1));
        const float g = grad(i), a = fabsf(g), s1 = g > 0 ? 1.f : -1.f, m = s1 * grad(i - 1), q = s1 * grad(i + 1), den = m - 2 * a + q;
        const float pos = i + (den < 0 ? clampf(.5f * (m - q) / den, -.6f, .6f) : 0.f);
        P.outEdges[sOff + k] = uint16_t(pos * 32.f + .5f);
        if (k == 0) {
            const float f = float(1 << l); const float2 o = (s.p - s.d * (kMid * kStep)) * f, d = s.d * (kStep * f / 32.f);
            P.outScan[id] = ScanOut{o.x, o.y, d.x, d.y, 10.f * f, n, sOff, g < 0};
        }
    }
}

__global__ void kDone(int* flag) { *flag = 1; }  // runs after everything before it has reached host memory
void launchScansDone(const Params& P, cudaStream_t s) { kDone<<<1, 1, 0, s>>>(P.done); }
void launchQrDone(const Params& P, cudaStream_t s) { kDone<<<1, 1, 0, s>>>(P.done + 1); }
void launchScanSeeds(const Params& P, cudaStream_t s) { kScanSeeds<<<(P.cell0[kLevels] / 4 + 127) / 128, 128, 0, s>>>(P); }
void launchScans(const Params& P, cudaStream_t s) { kScans<<<kMaxScans, kChunk, 0, s>>>(P); }

}  // namespace dmgpu
