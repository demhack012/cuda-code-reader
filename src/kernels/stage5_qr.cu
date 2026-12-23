// QR codes: finder patterns from edge seeds, triples of finders, version and grid fit, module samples.
#include "geometry.cuh"

namespace dmgpu {

// Walks from p along d and records where the signal (sgn * (grey - thr)) changes sign, starting dark.
__device__ __forceinline__ int crossings(const Params& P, int l, float2 p, float2 d, float thr, float sgn, float step, float maxS, float* x, int need) {
    float prev = 0; int n = 0; bool dark = true;
    for (float s = 0; s <= maxS; s += 6 * step) {  // six samples at a time: the walk waits for texture fetches
        float v[6]; for (int k = 0; k < 6; ++k) v[k] = sgn * (px(P, l, p + d * (s + k * step)) - thr);
        if (s == 0) { if (v[0] > 0) return 0; prev = v[0]; }
        for (int k = 0; k < 6; ++k) {
            if ((v[k] > 0) == dark) { x[n++] = s + step * (k - v[k] / (v[k] - prev)); dark = !dark; if (n == need) return n; }
            prev = v[k];
        }
    }
    return n;
}

// One thread per edge seed: taken as the outer edge of a finder, the profile inwards must read 1:1:3:1:1, then the
// profile across it must as well.
__global__ void kFinders(Params P) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, ns = min(P.cnt->seeds, kMaxSeeds);
    if ((i & ~31) >= ns) return;
    bool ok = i < ns; Finder F{}; float2 key = {};
    if (ok) {
        const Seed s = P.seeds[i]; const int l = s.level;
        const float2 q = make_float2(s.x, s.y), nn = unit(make_float2(s.nx, s.ny));
        ok = false;
        for (int pol = 1; pol >= -1 && !ok; pol -= 2) {
            float2 n = nn * float(pol), t = rot90(n), p = q;
            const float sg = float(pol);
            const float a0 = px(P, l, p - n * 1.6f), b0 = px(P, l, p + n * 1.2f), con = sg * (a0 - b0);
            if (con < 14.f) continue;
            const float thr = .5f * (a0 + b0);
            // direction from the edge position 2 px to either side
            auto off = [&](float2 c) { const float a = px(P, l, c - n), b = px(P, l, c + n), m = px(P, l, c); return clampf(2.f * (m - thr) / (sg * fmaxf(sg * (a - b), 8.f)), -1.5f, 1.5f); };
            const float o1 = off(p - t * 2.f), o2 = off(p + t * 2.f), o0 = off(p);
            if (fabsf(o2 - o1) < 1.6f) { n = unit(n - t * ((o2 - o1) * .25f)); t = rot90(n); }
            p = p + n * (o0 + .35f);
            float x[5];
            if (crossings(P, l, p, n, thr, sg, .6f, 7.f, x, 1) < 1) continue;
            const float m0 = x[0] + .35f;
            if (m0 < 1.1f || m0 > (l == kLevels - 1 ? 6.f : 4.8f)) continue;  // larger ones are found on the next level
            if (crossings(P, l, p, n, thr, sg, fmaxf(.5f, .22f * m0), 9.f * m0 + 3.f, x, 5) < 5) continue;
            for (float& v : x) v += .35f;
            const float M = x[4] / 7.f;
            if (M < 1.35f || fabsf(x[1] - 2 * M) > .75f * M || fabsf(x[2] - x[1] - 3 * M) > .8f * M || fabsf(x[4] - x[2] - 2 * M) > .75f * M ||
                x[0] < .35f * M || x[1] - x[0] < .35f * M || x[3] - x[2] < .35f * M || x[4] - x[3] < .35f * M) continue;
            float2 c = p + n * (x[4] * .5f - .35f);
            float mt = 0, mn = M; bool good = true;
            for (int k = 0; k < 2 && good; ++k) {                 // the axes are measured properly in kAxes
                const float2 d = k & 1 ? n : t; float a[3], b[3]; const float st = fmaxf(.5f, .22f * M), mx = 6.f * M;
                good = crossings(P, l, c, d, thr, sg, st, mx, a, 3) == 3 && crossings(P, l, c, d * -1.f, thr, sg, st, mx, b, 3) == 3;
                if (!good) break;
                const float w = (a[2] + b[2]) / 7.f;
                good = w > .55f * M && w < 1.8f * M && fabsf(a[0] + b[0] - 3 * w) < .9f * w && fabsf(a[1] + b[1] - 5 * w) < .9f * w && fabsf(a[2] - b[2]) < 3.f * w;
                c = c + d * (.5f * (a[2] - b[2]));
                if (k & 1) mn = w; else mt = w;
            }
            if (!good) continue;
            const float f = float(1 << l);
            F = Finder{c * f, n, mn * f, mt * f, thr, con, pol, l}; key = F.c; ok = true;
        }
    }
    if (ok) {
        const float g = 2.f * fmaxf(F.mu, F.mv); const int sc = int(floorf(2.f * log2f(g)));
        const float cell = exp2f(.5f * sc);
        const uint32_t tag = (uint32_t(int(key.x / cell)) * 73856093u ^ uint32_t(int(key.y / cell)) * 19349663u ^ uint32_t(sc) * 83492791u) | 1u;
        ok = atomicCAS(&P.aux[kAuxHash / 2 + ((tag * 2654435761u) >> 18)], 0u, tag) != tag;
    }
    const int k = warpAppend(ok, &P.cnt->finders);
    if (ok && k < kMaxFinders) P.finders[k] = F;
}

// Finds the axes of each finder: its diagonal reads 1:1:3:1:1 too, so the profile through the centre is taken at 32
// angles and the narrowest one wins. One warp per finder; mu = 0 marks those that fail.
__global__ void kAxes(Params P) {
    const int i = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5), lane = threadIdx.x & 31, n = min(P.cnt->finders, kMaxFinders);
    if (i >= n) return;
    Finder F = P.finders[i];
    const float f = float(1 << F.level), ang = lane * (1.5707963f / 32.f), big = fmaxf(F.mu, F.mv) / f, sg = float(F.pol);
    const float2 u = make_float2(cosf(ang), sinf(ang)), v = rot90(u), c = F.c * (1.f / f);
    float e[4][3]; bool ok = true;
    for (int k = 0; k < 4 && ok; ++k) ok = crossings(P, F.level, c, (k & 1 ? v : u) * (k & 2 ? -1.f : 1.f), F.thr, sg, fmaxf(.4f, .15f * big), 6.5f * big, e[k], 3) == 3;
    const float w = ok ? e[0][2] + e[1][2] + e[2][2] + e[3][2] : 1e6f;
    int key = (int(w * 64.f) << 5) | lane;
    for (int o = 16; o; o >>= 1) key = min(key, __shfl_xor_sync(~0u, key, o));
    if (lane != (key & 31)) return;
    for (int k = 0; k < 4 && ok; ++k) {                           // every arm on its own: 1.5, 2.5 and 3.5 modules
        const float q = e[k][2] / 3.5f, r = (e[k][2] + e[(k + 2) & 3][2]) / 7.f, r2 = (e[(k + 1) & 3][2] + e[(k + 3) & 3][2]) / 7.f;
        ok = q > .7f * r && q < 1.4f * r && r < 1.7f * r2 && fabsf(e[k][0] - 1.5f * r) < .7f * r + .3f && fabsf(e[k][1] - 2.5f * r) < .7f * r + .3f;
    }
    F.mu = ok ? (e[0][2] + e[2][2]) * f / 7.f : 0.f;
    if (ok) {
        F.mv = (e[1][2] + e[3][2]) * f / 7.f; F.u = u;
        F.c = F.c + u * (.5f * f * (e[0][2] - e[2][2])) + v * (.5f * f * (e[1][2] - e[3][2]));
    }
    P.finders[i] = F;
}
// Keeps one of each group of coinciding finders.
__global__ void kUnique(Params P) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, n = min(P.cnt->finders, kMaxFinders);
    if (i >= n) return;
    const Finder F = P.finders[i]; if (F.mu == 0) return;
    const float m = 2.f * fmaxf(F.mu, F.mv);
    for (int j = 0; j < i; ++j) { const Finder& G = P.finders[j]; const float2 d = G.c - F.c; if (dot(d, d) < m * m && G.pol == F.pol && G.mu > 0) return; }
    const int k = atomicAdd(&P.cnt->unique, 1);
    if (k < kMaxUnique) P.unique[k] = F;
}

__device__ __forceinline__ float moduleAlong(const Finder& F, float2 d) {  // unit d; 0 unless d follows one of the axes
    const float a = fabsf(dot(F.u, d)), b = fabsf(cross(F.u, d));
    return a > .92f ? F.mu : b > .92f ? F.mv : 0.f;
}
// Every finder as the top left one, all ordered pairs as the other two.
__global__ void kGroup(Params P) {
    const int i = blockIdx.x, n = min(P.cnt->unique, kMaxUnique);
    if (i >= n) return;
    const Finder F = P.unique[i];
    for (int q = threadIdx.x; q < n * n; q += blockDim.x) {
        const int j = q / n, k = q % n;
        if (j == i || k == i || j == k) continue;
        const Finder A = P.unique[j], B = P.unique[k];
        if (A.pol != F.pol || B.pol != F.pol) continue;
        const float2 a = A.c - F.c, b = B.c - F.c; const float la = len(a), lb = len(b), cr = cross(a, b);
        if (cr < .85f * la * lb) continue;
        const float2 ua = a * (1.f / la), ub = b * (1.f / lb);
        const float m1 = moduleAlong(F, ua), m2 = moduleAlong(A, ua), m3 = moduleAlong(F, ub), m4 = moduleAlong(B, ub);
        if (m1 == 0 || m2 == 0 || m3 == 0 || m4 == 0) continue;
        if (fmaxf(m1, m2) > 1.6f * fminf(m1, m2) || fmaxf(m3, m4) > 1.6f * fminf(m3, m4)) continue;
        const float da = la / sqrtf(m1 * m2), db = lb / sqrtf(m3 * m4);
        if (fmaxf(da, db) > 1.2f * fminf(da, db) + 1.f || fminf(da, db) < 11.5f || fmaxf(da, db) > 185.f) continue;
        const int c = atomicAdd(&P.cnt->qr, 1);
        if (c < kMaxQr) P.qr[c] = QrCand{i, j, k};
    }
}

struct Pt { float c, r; int e; };  // module coordinates from the top left, e: +1 dark, -1 light
__device__ __forceinline__ int qrPatCount(int v) { const int n = dm::qrAlignCount(v); return 192 + 2 * (dm::qrDim(v) - 16) + 25 * n * n; }
__device__ __forceinline__ Pt qrPat(int i, int v, int D) {
    if (i < 192) {                                                        // finders with their separators
        const int k = i >> 6, x = i & 7, y = i >> 3 & 7, m = max(abs(x - 3), abs(y - 3)); const int e = m == 3 || m <= 1 ? 1 : -1;
        return k == 0 ? Pt{x + .5f, y + .5f, e} : k == 1 ? Pt{D - x - .5f, y + .5f, e} : Pt{x + .5f, D - y - .5f, e};
    }
    i -= 192; const int n = D - 16;
    if (i < 2 * n) { const float a = 8.5f + i % n; const int e = i % n & 1 ? -1 : 1; return i < n ? Pt{a, 6.5f, e} : Pt{6.5f, a, e}; }
    i -= 2 * n; const int na = dm::qrAlignCount(v), k = i / 25, a = k / na, b = k % na, x = i % 25 % 5 - 2, y = i % 25 / 5 - 2;
    if (dm::qrAlignSkip(na, a, b)) return {0, 0, 0};
    return {dm::qrAlignPos(v, a) + x + .5f, dm::qrAlignPos(v, b) + y + .5f, max(abs(x), abs(y)) == 1 ? -1 : 1};
}

constexpr int kQrWarps = 17, kQrThreads = kQrWarps * 32, kVer = 5;
__global__ void kQrFit(Params P) {
    __shared__ float ps[20], hs[2 * kVer], hg[2 * kVer];
    __shared__ Quad sq; __shared__ int sKey, sOff, sSlot; __shared__ float sDark, sLight;
    const int id = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (id == 0 && tid == 0) { P.outCnt->seeds = P.cnt->seeds; P.outCnt->finders = P.cnt->finders; P.outCnt->unique = P.cnt->unique; P.outCnt->qr = P.cnt->qr; }
    if (id >= min(P.cnt->qr, kMaxQr)) return;
    const QrCand Q = P.qr[id];
    const Finder F = P.unique[Q.i], A = P.unique[Q.j], B = P.unique[Q.k];
    const float2 a = A.c - F.c, b = B.c - F.c; const float la = len(a), lb = len(b);
    const float2 ua = a * (1.f / la), ub = b * (1.f / lb);
    const float ma1 = moduleAlong(F, ua), ma2 = moduleAlong(A, ua), mb1 = moduleAlong(F, ub), mb2 = moduleAlong(B, ub);
    const float est = 7.f + .5f * (la / sqrtf(ma1 * ma2) + lb / sqrtf(mb1 * mb2));
    const int v0 = max(1, min(40, int(rintf((est - 17.f) * .25f)))), sgn = F.pol;
    const float con = (F.contrast + A.contrast + B.contrast) / 3.f, inv = sgn / con, m = .25f * (ma1 + ma2 + mb1 + mb2);
    const int l = levelFor(m * .92f); const float f = 1.f / (1 << l);

    // --- version: the timing pattern along both sides, for 5 versions and 32 perspective strengths ---
    if (warp < 2 * kVer) {
        const int side = warp / kVer, v = v0 + warp % kVer - kVer / 2; float best = -1, g = 0;
        if (v >= 1 && v <= 40) {
            const int D = dm::qrDim(v); const float N = D - 7;
            const float g0 = side ? sqrtf(mb1 / mb2) - 1.f : sqrtf(ma1 / ma2) - 1.f;   // module sizes at the two ends
            g = clampf(g0, -.3f, .3f) * .5f + (lane - 15.5f) * (.16f / 15.5f);
            const float2 along = side ? b : a, in = (side ? a : b) * (3.f / N), o = F.c + in;
            auto T = [&](float i) { const float s = (i - 3.5f) / N; return px(P, l, (o + along * (s * (1.f + g) / (1.f + g * s))) * f); };
            float s = 0, p0 = T(7.5f), p1 = T(8.5f); const int n = D - 16;
            for (int i = 0; i < n; i += 6) {
                float q[6]; for (int k = 0; k < 6; ++k) q[k] = T(9.5f + i + k);
                for (int k = 0; k < 6 && i + k < n; ++k) { const float d = (p1 - .5f * (p0 + q[k])) * inv; s += clampf((i + k) & 1 ? d : -d, -1.f, 1.f); p0 = p1; p1 = q[k]; }
            }
            best = s / n - (D < 45 ? .6f * fabsf(g - .5f * clampf(g0, -.3f, .3f)) : 0.f);  // few modules say little about g
        }
        int key = (int(fmaxf(best, 0.f) * 4000.f) << 5) | lane;
        for (int o = 16; o; o >>= 1) key = max(key, __shfl_xor_sync(~0u, key, o));
        g = __shfl_sync(~0u, g, key & 31);
        if (lane == 0) { hs[warp] = (key >> 5) / 4000.f; hg[warp] = g; }
    }
    __syncthreads();
    if (tid == 0) { int k = 0; for (int i = 1; i < kVer; ++i) if (hs[i] + hs[i + kVer] > hs[k] + hs[k + kVer]) k = i; sKey = k; }
    __syncthreads();
    const int k0 = sKey; const float tScore = .5f * (hs[k0] + hs[k0 + kVer]);
    if (hs[k0] < .22f || hs[k0 + kVer] < .22f || tScore < .3f) return;
    const int ver = v0 + k0 - kVer / 2, D = dm::qrDim(ver); const float N = D - 7, g = hg[k0], h = hg[k0 + kVer];
    // homography on finder-centre coordinates, then the four symbol corners
    const float2 c0 = F.c, vA = A.c * (1 + g) - c0, vB = B.c * (1 + h) - c0;
    auto M = [&](float c, float r) { const float u = (c - 3.5f) / N, v = (r - 3.5f) / N; return (vA * u + vB * v + c0) * (1.f / (1 + g * u + h * v)); };
    if (tid == 0) sq = Quad{{M(0, 0), M(D, 0), M(D, D), M(0, D)}};
    __syncthreads();

    // --- bottom right alignment pattern: 16x16 offsets of half a module ---
    if (ver >= 2) {
        const Quad q = sq; const Hom H0 = homography(q); const float iD = 1.f / D;
        int key = 0; float ox = 0, oy = 0;
        if (tid < 256) {
            ox = ((tid & 15) - 7.5f) * .5f; oy = ((tid >> 4) - 7.5f) * .5f; float d = 0, w = 0;
            for (int i = 0; i < 25; ++i) { const int x = i % 5 - 2, y = i / 5 - 2; const float p = px(P, l, map(H0, (D - 6.5f + ox + x) * iD, (D - 6.5f + oy + y) * iD) * f); if (max(abs(x), abs(y)) == 1) w += p; else d += p; }
            const float sc = (w / 8 - d / 17) * inv - .012f * sqrtf(ox * ox + oy * oy);
            key = (int(fmaxf(sc, 0.f) * 4000.f) << 10) | tid;
        }
        for (int o = 16; o; o >>= 1) key = max(key, __shfl_xor_sync(~0u, key, o));
        if (tid == 0) sKey = 0;
        __syncthreads();
        if (lane == 0) atomicMax(&sKey, key);
        __syncthreads();
        if (tid == 0 && (sKey >> 10) > 1400) {
            const int t = sKey & 1023; ox = ((t & 15) - 7.5f) * .5f; oy = ((t >> 4) - 7.5f) * .5f;
            const float w = (D - 6.5f) * iD, z = 1.f / (w * w);
            sq.c[2] = sq.c[2] + (map(H0, (D - 6.5f + ox) * iD, (D - 6.5f + oy) * iD) - map(H0, (D - 6.5f) * iD, (D - 6.5f) * iD)) * z;
        }
        __syncthreads();
    }

    // --- refine the corners against all function patterns, as for DataMatrix ---
    const int np = qrPatCount(ver), stride = (np / 256) | 1;
    const float tmid = (F.thr + A.thr + B.thr) / 3.f;
    auto score = [&](const Hom& H, float* dk, float* lt) {
        float sd = 0, sl = 0, nd = 0, nl = 0;
        for (int i = lane * stride; i < np; i += 32 * stride) {
            const Pt p = qrPat(i, ver, D); if (!p.e) continue;
            const float o = (i / stride) & 1 ? .25f : -.25f;
            const float v = px(P, l, map(H, (p.c + .25f) / D, (p.r + o) / D) * f) + px(P, l, map(H, (p.c - .25f) / D, (p.r - o) / D) * f);
            if (p.e > 0) { sd += v; nd += 2; } else { sl += v; nl += 2; }
        }
        // Nothing known fixes the bottom right corner of version 1 (and little does elsewhere): there the data modules
        // must be clearly dark or light at their centres.
        float sh = 0;
        for (int i = lane; i < 144; i += 32) {
            const float c = 8.5f + (i % 12) * (D - 9) / 11, r = 8.5f + (i / 12) * (D - 9) / 11, o = i & 1 ? .22f : -.22f;
            sh += fabsf(px(P, l, map(H, (c + .22f) / D, (r + o) / D) * f) - tmid) + fabsf(px(P, l, map(H, (c - .22f) / D, (r - o) / D) * f) - tmid);
        }
        sh = sumWarp(sh) / 288.f;
        sd = sumWarp(sd) / fmaxf(sumWarp(nd), 1.f); sl = sumWarp(sl) / fmaxf(sumWarp(nl), 1.f);
        if (dk) { *dk = sd; *lt = sl; }
        return sgn * (sl - sd) + sh;
    };
    float step = fmaxf(.45f, .008f * D);
    for (int it = 0; it < 6; ++it, step *= .62f) {
        const Quad q = sq; const float2 eu = (q.c[1] - q.c[0]) * (step / D), ev = (q.c[3] - q.c[0]) * (step / D);
        Quad t = q; if (warp < 16) { const float2 d = warp & 1 ? ev : eu; t.c[warp >> 2] = t.c[warp >> 2] + d * (warp & 2 ? -1.f : 1.f); }
        const float v = score(homography(t), nullptr, nullptr);
        if (lane == 0) ps[warp] = v;
        __syncthreads();
        if (tid == 0) for (int c = 0; c < 4; ++c) for (int e = 0; e < 2; ++e) {
            const float p = ps[c * 4 + e] - ps[16], n = ps[c * 4 + e + 2] - ps[16]; float z = 0;
            if (p > 0 || n > 0) { const float cu = p + n; z = cu < 0 ? clampf(.5f * (n - p) / cu, -1.f, 1.f) : (p > n ? 1.f : -1.f); }
            else if (p + n < 0) z = .5f * (n - p) / (p + n);
            sq.c[c] = sq.c[c] + (e ? ev : eu) * (.8f * z);
        }
        __syncthreads();
    }
    const Hom H = homography(sq);
    if (warp == 0) { float d, w; score(H, &d, &w); if (lane == 0) { sDark = d; sLight = w; } }
    __syncthreads();
    const float range = sgn * (sLight - sDark), mid = .5f * (sLight + sDark);
    if (range < 6.f || range < .3f * con) return;
    if (tid == 0) sSlot = atomicAdd(&P.cnt->qrOut, 1);
    __syncthreads();
    const int slot = sSlot; if (slot >= kMaxQrOut) return;

    // --- samples and 7x7 local thresholds, as for DataMatrix ---
    const int n = D * D; uint8_t* z0 = P.qrScratch + size_t(slot) * 4 * kQrStride, *z = z0 + kQrStride, *rl = z + kQrStride, *rh = rl + kQrStride;
    for (int i = tid; i < n; i += kQrThreads) {
        const float c = i % D + .5f, r = i / D + .5f, o = .2f, q = 1.f / D; float v = 2 * px(P, l, map(H, c * q, r * q) * f);
        for (int k = 0; k < 4; ++k) v += px(P, l, map(H, (c + (k & 1 ? o : -o)) * q, (r + (k & 2 ? o : -o)) * q) * f);
        z0[i] = uint8_t(v / 6.f + .5f);
    }
    __syncthreads();
    for (int i = tid; i < n; i += kQrThreads) {
        const int r = i / D, c = i % D; int lo = 255, hi = 0;
        for (int x = max(c - 3, 0); x <= min(c + 3, D - 1); ++x) { const int v = z0[r * D + x]; lo = min(lo, v); hi = max(hi, v); }
        rl[i] = uint8_t(lo); rh[i] = uint8_t(hi);
    }
    __syncthreads();
    for (int i = tid; i < n; i += kQrThreads) {
        const int r = i / D, c = i % D; int lo = 255, hi = 0;
        for (int y = max(r - 3, 0); y <= min(r + 3, D - 1); ++y) { lo = min(lo, int(rl[y * D + c])); hi = max(hi, int(rh[y * D + c])); }
        float rng = hi - lo, thr = .5f * (hi + lo); if (rng < .4f * range) { thr = mid; rng = range; }
        z[i] = uint8_t(clampf(128.f + 254.f * sgn * (thr - z0[i]) / rng, 1.f, 255.f));
    }
    __syncthreads();
    if (tid == 0) sOff = atomicAdd(&P.cnt->qrPool, (n + 15) & ~15);
    __syncthreads();
    if (sOff + n > kPool) return;
    for (int i = tid; i < (n + 15) / 16; i += kQrThreads) reinterpret_cast<uint4*>(P.outQrPool + sOff)[i] = reinterpret_cast<const uint4*>(z)[i];
    if (tid == 0) {
        QrOut o{}; for (int c = 0; c < 4; ++c) { o.quad[2 * c] = sq.c[c].x; o.quad[2 * c + 1] = sq.c[c].y; }
        o.dim = D; o.offset = sOff; o.inverse = sgn < 0; o.score = tScore; P.outQr[slot] = o;
    }
}

void launchFinders(const Params& P, cudaStream_t s) { kFinders<<<kMaxSeeds / 256, 256, 0, s>>>(P); }
void launchQrGroup(const Params& P, cudaStream_t s) { kAxes<<<kMaxFinders / 8, 256, 0, s>>>(P); kUnique<<<kMaxFinders / 128, 128, 0, s>>>(P); kGroup<<<kMaxUnique, 128, 0, s>>>(P); }
void launchQrFit(const Params& P, cudaStream_t s) { kQrFit<<<kMaxQr, kQrThreads, 0, s>>>(P); }

}  // namespace dmgpu
