// Micro QR, rMQR and Aztec: one target pattern, the format information next to it gives the size, then the grid is
// grown from the target outwards and refined against all fixed modules inside it.
#include "geometry.cuh"

namespace dmgpu {

// Aztec: even runs of one module each from the outer edge of the inner dark ring to beyond the opposite one. The next
// dark ring may touch dark message modules, so only its inner edge, 3.5 modules from the centre, is used.
__global__ void kBulls(Params P) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, ns = min(P.cnt->seeds, kMaxSeeds);
    if ((i & ~31) >= ns || !(P.anchorKinds & 4)) return;
    bool ok = i < ns; Finder F{};
    if (ok) {
        const Seed s = P.seeds[i]; const int l = s.level; const float2 q = make_float2(s.x, s.y), nn = unit(make_float2(s.nx, s.ny));
        ok = false;
        for (int pol = 1; pol >= -1 && !ok; pol -= 2) {
            float2 n = nn * float(pol); const float sg = float(pol), a0 = px(P, l, q - n * 1.6f), b0 = px(P, l, q + n * 1.2f), con = sg * (a0 - b0);
            if (con < 14.f) continue;
            const float thr = .5f * (a0 + b0); float x[6]; const float2 p = q + n * .6f;
            if (crossings(P, l, p, n, thr, sg, .5f, 7.f, x, 1) < 1) continue;
            const float m0 = x[0] + .6f; if (m0 < 1.2f || m0 > (l == kLevels - 1 ? 9.f : 6.f)) continue;
            if (crossings(P, l, p, n, thr, sg, fmaxf(.5f, .25f * m0), 8.f * m0 + 3.f, x, 6) < 6) continue;
            const float M = (x[5] - x[0]) / 5.f; bool even = M > 1.3f;
            for (int k = 0; k < 5 && even; ++k) even = fabsf(x[k] - x[0] - k * M) < .5f * M;
            if (!even) continue;
            float2 c = p + n * (.5f * (x[1] + x[2])); const float2 t = rot90(n); float mt = 0, mn = M; bool good = true;
            for (int k = 0; k < 2 && good; ++k) {                 // both ways through the centre: edges at 0.5 to 3.5 modules
                const float2 d = k ? n : t; float a[4], b[4]; const float st = fmaxf(.4f, .22f * M), mx = 9.f * M;
                good = crossings(P, l, c, d, thr, sg, st, mx, a, 4) == 4 && crossings(P, l, c, d * -1.f, thr, sg, st, mx, b, 4) == 4;
                if (!good) break;
                const float w = (a[3] + b[3]) / 7.f; good = w > .5f * M && w < 2.f * M && fabsf(a[3] - b[3]) < 2.f * w;
                for (int j = 0; j < 3 && good; ++j) good = fabsf(a[j] + b[j] - (2 * j + 1) * w) < .8f * w;
                c = c + d * (.5f * (a[3] - b[3])); if (k) mn = w; else mt = w;
            }
            if (!good || fmaxf(mn, mt) > 1.9f * fminf(mn, mt)) continue;
            const float f = float(1 << l); F = Finder{c * f, n, mn * f, mt * f, thr, con, pol, l}; ok = true;
        }
    }
    if (ok) {  // one per place
        const float g = 4.f * fmaxf(F.mu, F.mv); const int sc = int(floorf(2.f * log2f(g))); const float cell = exp2f(.5f * sc);
        const uint32_t tag = (uint32_t(int(F.c.x / cell)) * 73856093u ^ uint32_t(int(F.c.y / cell)) * 19349663u ^ uint32_t(sc + 100) * 83492791u) | 1u;
        ok = atomicCAS(&P.aux[kAuxHash / 2 + ((tag * 2654435761u) >> 18)], 0u, tag) != tag;
    }
    const int k = warpAppend(ok, &P.cnt->bulls);
    if (ok && k < kMaxBulls) P.bulls[k] = F;
}

// MaxiCode: three dark rings around a light centre, edges at .577 + .785 k hexagon widths. The CPU does the rest.
__global__ void kRings(Params P) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, ns = min(P.cnt->seeds, kMaxSeeds);
    if ((i & ~31) >= ns) return;
    bool ok = i < ns; Finder F{};
    if (ok) {
        const Seed s = P.seeds[i]; const float2 q0 = make_float2(s.x, s.y), nn = unit(make_float2(s.nx, s.ny)); ok = false;
        for (int pol = 1; pol >= -1 && !ok; pol -= 2) {
            int l = s.level; const float2 n = nn * float(pol); const float sg = float(pol), a0 = px(P, l, q0 - n * 1.4f), b0 = px(P, l, q0 + n * 1.1f), con = sg * (a0 - b0);
            if (con < 14.f) continue;
            const float thr = .5f * (a0 + b0); float x[6]; float2 p = q0 + n * .6f;
            if (crossings(P, l, p, n, thr, sg, .5f, 7.f, x, 1) < 1) continue;
            float w0 = x[0] + .6f; if (w0 > 2.6f && l < kLevels - 1) { ++l; w0 *= .5f; p = q0 * .5f + n * .6f; }  // wide rings: less noise one level up
            if (w0 < 1.f || w0 > (l == kLevels - 1 ? 9.f : 6.f)) continue;
            const int got = crossings(P, l, p, n, thr, sg, fmaxf(.4f, .22f * w0), 9.f * w0 + 3.f, x, 6);
            for (int k = 0; k < 3 && !ok && 2 * k + 1 < got; ++k) {  // the seed is on the first, second or third ring
                float2 c = p + n * (.5f * (x[2 * k] + x[2 * k + 1])); const float M = (x[2 * k] + x[2 * k + 1] + 1.2f) / (2.f * (1.362f + 1.57f * k)); if (M < 1.6f) continue;
                float m[2]; bool good = true;
                for (int a = 0; a < 2 && good; ++a) {
                    const float2 d = a ? n : rot90(n); float e[2][5]; const float st = fmaxf(.35f, .16f * M), mx = 7.f * M;
                    good = crossings(P, l, c, d, thr, -sg, st, mx, e[0], 5) == 5 && crossings(P, l, c, d * -1.f, thr, -sg, st, mx, e[1], 5) == 5; if (!good) break;
                    m[a] = (e[0][4] + e[1][4]) / 7.43f; good = m[a] > .5f * M && m[a] < 2.f * M;
                    for (int j = 0; j < 4 && good; ++j) good = fabsf(e[0][j] + e[1][j] - 2.f * (.577f + .785f * j) * m[a]) < .55f * m[a];
                    c = c + d * (.5f * (e[0][4] - e[1][4]));
                }
                if (!good || fmaxf(m[0], m[1]) > 1.9f * fminf(m[0], m[1])) continue;
                int bad = 0;                                                // dark and light rings all around
                for (int i = 0; i < 64; ++i) { const float w = .392699f * (i & 15) + .2f, r = .97f + .785f * (i >> 4); bad += (sg * (px(P, l, c + n * (cosf(w) * r * m[1]) + rot90(n) * (sinf(w) * r * m[0])) - thr) < 0) != !(i >> 4 & 1); }
                if (bad > 14) continue;
                const float f = float(1 << l); F = Finder{c * f, n, m[1] * f, m[0] * f, thr, con, pol, l}; ok = true;
            }
        }
    }
    if (ok) {
        const float g = 4.f * sqrtf(F.mu * F.mv); const uint32_t tag = (uint32_t(int(F.c.x / g)) * 73856093u ^ uint32_t(int(F.c.y / g)) * 19349663u ^ 0x5bd1e995u) | 1u;
        ok = atomicCAS(&P.aux[kAuxHash / 2 + ((tag * 2654435761u) >> 18)], 0u, tag) != tag;
    }
    const int k = warpAppend(ok, &P.cnt->targets);
    if (ok && k < kMaxTargets) P.outTargets[k] = F;
}

// Han Xin: a 3 x 3 block with two lines beside it in two directions a quarter turn apart. u: the direction from which
// the other one follows by rot90.
__global__ void kHanXin(Params P) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, ns = min(P.cnt->seeds, kMaxSeeds);
    if ((i & ~31) >= ns) return;
    bool ok = i < ns; Finder F{};
    if (ok) {
        const Seed s = P.seeds[i]; const float2 q0 = make_float2(s.x, s.y), nn = unit(make_float2(s.nx, s.ny)); ok = false;
        for (int way = 0; way < 4 && !ok; ++way) {                  // both polarities, one level up (less noise) and on this one
            const int pol = way & 1 ? -1 : 1, up = way < 2; int l = s.level; if (up && l == kLevels - 1) continue;
            const float2 n = nn * float(pol), t = rot90(n); const float sg = float(pol), a0 = px(P, l, q0 - n * 1.4f), b0 = px(P, l, q0 + n * 1.1f), con = sg * (a0 - b0);
            if (con < 14.f) continue;
            const float thr = .5f * (a0 + b0); float x[5]; float2 p = q0 + n * .6f; if (up) { ++l; p = q0 * .5f + n * .6f; }
            if (crossings(P, l, p, n, thr, sg, .5f, 16.f, x, 1) < 1) continue;
            // one module wide: outermost line, the block comes last; three wide: the block comes first
            if (crossings(P, l, p, n, thr, sg, fmaxf(.4f, .2f * fminf(x[0] + .6f, 6.f)), 8.f * (x[0] + .6f) + 3.f, x, 5) < 5) continue;
            const float M = (x[4] + .6f) / 7.f;
            if (M < 1.2f || M > (l == kLevels - 1 ? 14.f : 5.f)) continue;
            bool first = true, last = true; for (int k = 0; k < 4; ++k) { const float e = x[k] + .6f; last &= fabsf(e - (k + 1) * M) < .6f * M; first &= fabsf(e - (k + 3) * M) < .6f * M; }
            if (!first && !last) continue;
            float2 c = p + n * ((first ? 1.5f : 5.5f) * M - .6f); float a[2][5]; const float st = fmaxf(.35f, .2f * M), mx = 7.5f * M; int arm = -1; bool good = true;
            for (int k = 0; k < 2 && good; ++k) good = crossings(P, l, c, t * (k ? -1.f : 1.f), thr, sg, st, mx, a[k], 1) == 1 && a[k][0] < 3.4f * M;
            if (!good || fabsf(a[0][0] + a[1][0] - 3.f * M) > 1.2f * M) continue;
            const float mt = (a[0][0] + a[1][0]) / 3.f; c = c + t * (.5f * (a[0][0] - a[1][0]));
            for (int k = 0; k < 2; ++k) {
                if (crossings(P, l, c, t * (k ? -1.f : 1.f), thr, sg, st, mx, a[k], 5) < 5) continue;
                bool even = true; for (int j = 0; j < 5; ++j) even &= fabsf(a[k][j] - (1.5f + j) * a[k][4] / 5.5f) < .5f * mt; if (even && a[k][4] < 5.5f * 1.4f * mt && a[k][4] > 5.5f * .7f * mt) arm = k;
            }
            if (arm < 0 || mt > 1.8f * M || M > 1.8f * mt) continue;
            const float2 a1 = first ? n : n * -1.f, a2 = t * (arm ? -1.f : 1.f); const float f = float(1 << l);
            // The whole 7 x 7 pattern must be there, in any of the four orientations and roughly at this angle.
            const float2 u0 = dot(rot90(a1), a2) > 0 ? a1 : a2; const float mm = sqrtf(M * a[arm][4] / 5.5f); float2 best = u0; int least = 99;
            for (int k = 0; k < 11; ++k) {
                const float w = .06f * (k - 5); const float2 e = u0 * cosf(w) + rot90(u0) * sinf(w);
                for (int d = 0; d < 4; ++d) {
                    const float2 g = d == 0 ? e : d == 1 ? rot90(e) : d == 2 ? e * -1.f : rot90(e) * -1.f, h = rot90(g); int bad = 0;
                    for (int i = 0; i < 49 && bad < least; ++i) { const int x = i % 7 - 1, y = i / 7 - 1, r = max(x, y); bad += (sg * (px(P, l, c + g * (x * mm) + h * (y * mm)) - thr) < 0) != (r < 2 || r == 3 || r == 5); }
                    if (bad < least) { least = bad; best = g; }
                }
            }
            if (least > 13) continue;
            F = Finder{c * f, best, M * f, a[arm][4] / 5.5f * f, thr, con, pol, l, 1}; ok = true;
        }
    }
    if (ok) {
        const float g = 2.f * sqrtf(F.mu * F.mv); const uint32_t tag = (uint32_t(int(F.c.x / g)) * 73856093u ^ uint32_t(int(F.c.y / g)) * 19349663u ^ 0x2545f491u) | 1u;
        ok = atomicCAS(&P.aux[kAuxHash / 2 + ((tag * 2654435761u) >> 18)], 0u, tag) != tag;
    }
    const int k = warpAppend(ok, &P.cnt->targets);
    if (ok && k < kMaxTargets) P.outTargets[k] = F;
}

// DotCode: one thread per pixel of a level, looks for small round spots with light all around.
__global__ void kDots(Params P, int l) {
    const int id = blockIdx.x * blockDim.x + threadIdx.x, w = P.w[l], x = id % w, y = id / w; bool ok = false; float4 out = {};
    if (x > 3 && y > 3 && x < w - 4 && y < P.h[l] - 4) {
        const float2 p = make_float2(x + .5f, y + .5f); const float v = px(P, l, p);
        for (int way = 0; way < 2 && !ok; ++way) {
            const float sg = way ? -1.f : 1.f; int around = 0;
            for (int k = 0; k < 8; ++k) around += sg * (px(P, l, p + make_float2(cosf(.7853982f * k), sinf(.7853982f * k)) * 3.6f) - v) > 12.f;
            if (around < 4) continue;
            auto smooth = [&](float2 q) { return sg * (px(P, l, q + make_float2(-.5f, -.5f)) + px(P, l, q + make_float2(.5f, -.5f)) + px(P, l, q + make_float2(-.5f, .5f)) + px(P, l, q + make_float2(.5f, .5f))); };
            const float s = smooth(p); bool lowest = true;
            for (int k = 0; k < 9 && lowest; ++k) if (k != 4) { const float o = smooth(p + make_float2(float(k % 3 - 1), float(k / 3 - 1))); lowest = k < 4 ? s < o : s <= o; }
            if (!lowest) continue;
            float g[16][11], light = 0; const float dark = .25f * s; bool some = true;
            for (int d = 0; d < 16; ++d) {
                const float2 dir = make_float2(cosf(.392699f * d), sinf(.392699f * d)); float hi = -1e9f;
                for (int k = 0; k < 11; ++k) { g[d][k] = sg * px(P, l, p + dir * (.5f + .5f * k)); hi = fmaxf(hi, g[d][k]); } light += hi;
            }
            light /= 16.f; if (light - dark < 14.f) continue;
            const float thr = .5f * (dark + light); float sum = 0, lo = 99.f, hi = 0; float2 shift = {}; int found = 0;
            for (int d = 0; d < 16 && some; ++d) {
                int k = 0; while (k < 8 && g[d][k] < thr) ++k; if (k == 8) continue;
                const float before = k ? g[d][k - 1] : dark, r = .5f * k + .5f * (thr - before) / fmaxf(g[d][k] - before, 1.f); ++found; sum += r; lo = fminf(lo, r); hi = fmaxf(hi, r); shift = shift + make_float2(cosf(.392699f * d), sinf(.392699f * d)) * r;
            }
            const float r = sum / fmaxf(1.f, float(found));
            if (found < 12 || r < .8f || r > 3.3f || (l < 2 && r > 2.7f) || hi > 2.4f * fmaxf(lo, .5f)) continue;
            const float2 c = found == 16 ? p + shift * .125f : p; const float f = float(1 << l); out = make_float4(c.x * f, c.y * f, sg * r * f, 0); ok = true;
        }
    }
    const int k = warpAppend(ok, &P.cnt->dots); if (ok && k < kMaxDots) P.outDots[k] = out;
}

// The rings look alike along the diagonal, so the axes are where they are narrowest (see kAxes). One warp per bullseye.
__global__ void kBullAxes(Params P) {
    const int i = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (i >= min(P.cnt->bulls, kMaxBulls)) return;
    Finder F = P.bulls[i]; const float f = float(1 << F.level), ang = lane * (1.5707963f / 32.f), big = fmaxf(F.mu, F.mv) / f;
    const float2 u = make_float2(cosf(ang), sinf(ang)), v = rot90(u), c = F.c * (1.f / f); float e[4][4]; bool ok = true;
    for (int k = 0; k < 4 && ok; ++k) ok = crossings(P, F.level, c, (k & 1 ? v : u) * (k & 2 ? -1.f : 1.f), F.thr, float(F.pol), fmaxf(.35f, .15f * big), 6.5f * big, e[k], 4) == 4;
    int key = (int((ok ? e[0][3] + e[1][3] + e[2][3] + e[3][3] : 1e6f) * 64.f) << 5) | lane;
    for (int o = 16; o; o >>= 1) key = min(key, __shfl_xor_sync(~0u, key, o));
    if (lane != (key & 31)) return;
    for (int k = 0; k < 4 && ok; ++k) {
        const float w = (e[k][3] + e[(k + 2) & 3][3]) / 7.f, q = e[k][3] / 3.5f; ok = q > .7f * w && q < 1.4f * w;
        for (int j = 0; j < 3 && ok; ++j) ok = fabsf(e[k][j] - (j + .5f) * w) < .5f * w + .35f;
    }
    F.mu = ok ? (e[0][3] + e[2][3]) * f / 7.f : 0.f;
    if (ok) { F.mv = (e[1][3] + e[3][3]) * f / 7.f; F.u = u; F.c = F.c + u * (.5f * f * (e[0][3] - e[2][3])) + v * (.5f * f * (e[1][3] - e[3][3])); }
    P.bulls[i] = F;
}

__device__ __forceinline__ Quad orient(const Quad& q, int o) {  // o: 0-3 quarter turns, +4 mirrored
    Quad r; for (int k = 0; k < 4; ++k) r.c[k] = q.c[(o & 4 ? o - k : o + k) & 3]; return r;
}

constexpr int kAWarps = 17, kAThreads = kAWarps * 32;
struct Window { float x0, y0, x1, y1; };                        // part of the grid that sq covers, modules
struct Grid { Hom H; Window w; };
__device__ __forceinline__ float2 at(const Grid& g, float c, float r) { return map(g.H, (c - g.w.x0) / (g.w.x1 - g.w.x0), (r - g.w.y0) / (g.w.y1 - g.w.y0)); }

__global__ __launch_bounds__(kAThreads) void kAnchors(Params P) {
    __shared__ float ps[20]; __shared__ Quad sq; __shared__ int sBest, sOff, sSlot; __shared__ float sDark, sLight, sFit;
    const int id = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int nu = P.anchorKinds & 3 ? min(P.cnt->unique, kMaxUnique) : 0, nb = min(P.cnt->bulls, kMaxBulls);
    if (id >= nu + nb) return;
    const AnchorTables& T = *P.anchors; const bool bull = id >= nu;
    const Finder F = bull ? P.bulls[id - nu] : P.unique[id];
    if (bull && F.mu == 0) return;
    if (bull) for (int j = 0; j < id - nu; ++j) if (P.bulls[j].mu > 0) { const float2 d = P.bulls[j].c - F.c; if (dot(d, d) < 9.f * F.mu * F.mv && P.bulls[j].pol == F.pol) return; }
    if (!bull && P.finders[id].pol == 0) return;                  // part of a QR code; the entry is free for this mark by now
    const float m = sqrtf(F.mu * F.mv), sgn = float(F.pol); const int l = levelFor(m); const float f = 1.f / (1 << l);
    const float con = F.contrast, tmid0 = F.thr;

    // Contrast between fixed modules (points i0..i1-1) plus sharpness of the data modules in the window.
    auto score = [&](const Quad& q, const Window& w, const AnchorPoint* pt, int n, float tmid, bool data, float* dk, float* lt, float* fit) {
        const Grid g{homography(q), w}; const int stride = (n / 320) | 1;  // odd, so that alternating modules stay mixed
        float sd = 0, sl = 0, nd = 0, nl = 0, okc = 0;
        for (int i = lane * stride; i < n; i += 32 * stride) {
            const AnchorPoint p = pt[i]; const float c = p.c - .5f, r = p.r - .5f, o = (i / stride) & 1 ? .24f : -.24f;
            const float v = px(P, l, at(g, c + .24f, r + o) * f) + px(P, l, at(g, c - .24f, r - o) * f);
            if (p.e > 0) { sd += v; nd += 2; } else { sl += v; nl += 2; }
            if (fit) okc += (sgn * (tmid - .5f * v) > 0) == (p.e > 0);
        }
        float sh = 0;
        if (data) {
            const float W = w.x1 - w.x0, Hh = w.y1 - w.y0;
            for (int i = lane; i < 160; i += 32) {
                const float c = w.x0 + floorf(((i * 7) % 160 + .5f) / 160.f * W) + .5f, r = w.y0 + floorf((i + .5f) / 160.f * Hh) + .5f, o = i & 1 ? .22f : -.22f;
                sh += fabsf(px(P, l, at(g, c + .22f, r + o) * f) - tmid) + fabsf(px(P, l, at(g, c - .22f, r - o) * f) - tmid);
            }
            sh = sumWarp(sh) / 320.f;
        }
        nd = sumWarp(nd); nl = sumWarp(nl); sd = sumWarp(sd) / fmaxf(nd, 1.f); sl = sumWarp(sl) / fmaxf(nl, 1.f);
        if (dk) { *dk = sd; *lt = sl; } if (fit) *fit = sumWarp(okc) * 2.f / (nd + nl);
        return sgn * (sl - sd) + sh;
    };
    // Every corner moves along both sides of the window; step in modules.
    auto refine = [&](const Window& w, const AnchorPoint* pt, int n, float tmid, bool data, float step, int rounds) {
        for (int it = 0; it < rounds; ++it, step *= .6f) {
            const Quad q = sq; const float2 eu = (q.c[1] - q.c[0]) * (step / (w.x1 - w.x0)), ev = (q.c[3] - q.c[0]) * (step / (w.y1 - w.y0));
            Quad t = q; if (warp < 16) { const float2 d = warp & 1 ? ev : eu; t.c[warp >> 2] = t.c[warp >> 2] + d * (warp & 2 ? -1.f : 1.f); }
            const float v = score(t, w, pt, n, tmid, data, nullptr, nullptr, nullptr);
            if (lane == 0) ps[warp] = v;
            __syncthreads();
            if (tid == 0) for (int c = 0; c < 4; ++c) for (int e = 0; e < 2; ++e) {
                const float a = ps[c * 4 + e] - ps[16], b = ps[c * 4 + e + 2] - ps[16]; float z = 0;
                if (a > 0 || b > 0) { const float cu = a + b; z = cu < 0 ? clampf(.5f * (b - a) / cu, -1.f, 1.f) : (a > b ? 1.f : -1.f); }
                else if (a + b < 0) z = .5f * (b - a) / (a + b);
                sq.c[c] = sq.c[c] + (e ? ev : eu) * (.8f * z);
            }
            __syncthreads();
        }
    };

    // --- the target itself: 7x7 finder with its light border, or the inner 9x9 of the bullseye ---
    const float half = bull ? 4.5f : 3.5f; const float2 u = F.u * (half * F.mu), v = rot90(F.u) * (half * F.mv);
    if (tid == 0) sq = Quad{{F.c - u - v, F.c + u - v, F.c + u + v, F.c - u + v}};
    __syncthreads();
    const AnchorLayout& L0 = T.layout[bull ? 36 : 0];             // both kinds of finder and of bullseye agree in this part
    const Window w0{L0.ax - half, L0.ay - half, L0.ax + half, L0.ay + half};
    int n0 = 0; while (n0 < L0.count && T.points[L0.first + n0].reach <= (bull ? 4 : 7)) ++n0;
    if (n0 == 0) return;
    if (warp == 0) { const float v = score(sq, w0, T.points + L0.first, n0, tmid0, false, nullptr, nullptr, nullptr); if (lane == 0) sFit = v; }
    __syncthreads();
    if (sFit < .3f * con) return;                                 // most finders in clutter end here
    refine(w0, T.points + L0.first, n0, tmid0, false, .4f, 5);
    if (warp == 0) { float d, w, q; score(sq, w0, T.points + L0.first, n0, tmid0, false, &d, &w, &q); if (lane == 0) { sDark = d; sLight = w; } }
    __syncthreads();
    if (sgn * (sLight - sDark) < .5f * con || sgn * (sLight - sDark) < 12.f) return;
    const float mid0 = .5f * (sLight + sDark); const Quad q0 = sq;

    // --- format information: eight orientations (one per warp), all words ---
    for (int kind = bull ? 2 : 0; kind < (bull ? 4 : 2); ++kind) {
        if (!bull && !(P.anchorKinds >> kind & 1)) continue;
        __syncthreads();
        if (tid == 0) sBest = 0x7FFFFFFF;
        __syncthreads();
        if (warp < 8) {
            const Grid g{homography(orient(q0, warp)), bull ? Window{-4.5f, -4.5f, 4.5f, 4.5f} : w0}; int best = 0x7FFFFFFF;
            auto dark = [&](float c, float r) { return uint64_t(sgn * (mid0 - px(P, l, at(g, c, r) * f)) > 0); };
            if (kind < 2) {
                const int nb = kind ? 18 : 15; uint32_t w = 0; int bad = 0; float c = 0, r = 0;
                if (lane < nb) {
                    if (kind == 0) { c = lane < 8 ? 1 + lane : 8; r = lane < 8 ? 8 : 15 - lane; }
                    else if (lane < 3) { c = 11; r = 3 - lane; } else { c = 10 - (lane - 3) / 5; r = 5 - (lane - 3) % 5; }
                    w = uint32_t(dark(c + .5f, r + .5f)) << (nb - 1 - lane);
                }
                else if (lane < nb + (kind ? 3 : 6)) {            // the timing pattern next to the finder must fit as well
                    const int k = lane - nb; c = k < 3 ? 8 + k : 0; r = k < 3 ? 0 : 5 + k; bad = int(dark(c + .5f, r + .5f)) != (k != 1 && k != 4);
                }
                for (int o = 16; o; o >>= 1) { w |= __shfl_xor_sync(~0u, w, o); bad += __shfl_xor_sync(~0u, bad, o); }
                for (int i = lane; i < (kind ? 64 : 32); i += 32) { const int d = bad + __popc(w ^ (kind ? T.rmqrWord[i] : T.microWord[i])); if ((kind ? T.rmqr[i] : T.micro[i]) >= 0) best = min(best, d << 24 | warp << 16 | i); }
                if ((best >> 24) > 3) best = 0x7FFFFFFF;
            } else {
                const bool full = kind == 3; const int R = full ? 7 : 5, n = full ? 10 : 7, nb = 4 * n; uint64_t w = 0; int bad = 0;
                for (int i = lane; i < nb + 12; i += 32) {
                    float c, r; int want = -1; const int s = i < nb ? i / n : (i - nb) / 3, k = i < nb ? i % n : (i - nb) % 3;
                    float a = i < nb ? (full ? (k < 5 ? k - 5 : k - 4) : k - 3) : 0, b = -float(R);  // position on the top side, turned below
                    if (i >= nb) { a = k == 0 ? -float(R) : k == 1 ? -float(R) : 1.f - R; b = k == 0 ? 1.f - R : -float(R); want = 0x0167 >> (4 * s + k) & 1; }
                    c = a; r = b; for (int t = 0; t < s; ++t) { const float z = c; c = -r; r = z; }
                    const uint64_t d = dark(c, r); if (want < 0) w |= d << (nb - 1 - i); else bad += int(d) != want;
                }
                for (int o = 16; o; o >>= 1) { w |= uint64_t(__shfl_xor_sync(~0u, uint32_t(w >> 32), o)) << 32 | __shfl_xor_sync(~0u, uint32_t(w), o); bad += __shfl_xor_sync(~0u, bad, o); }
                if (bad <= 2) {
                    if (full) {  // light ring 5 and dark ring 6 tell it from the compact type
                        float s = 0; for (int k = lane; k < 88; k += 32) { const int ring = k < 40 ? 5 : 6, len = 2 * ring, q = k < 40 ? k : k - 40, sd = q / len; float c = q % len - ring, r = -ring; for (int t = 0; t < sd; ++t) { const float z = c; c = -r; r = z; } s += int(dark(c, r)) == (ring == 6); }
                        if (sumWarp(s) < 76) bad = 9;
                    }
                    if (bad <= 2) for (int i = lane; i < (full ? 65536 : 256); i += 32) best = min(best, (__popcll(w ^ (full ? T.fullWord[i] : uint64_t(T.compactWord[i]))) + bad) << 24 | warp << 16 | i);
                    if ((best >> 24) > (full ? 7 : 5)) best = 0x7FFFFFFF;
                }
            }
            for (int o = 16; o; o >>= 1) best = min(best, __shfl_xor_sync(~0u, best, o));
            if (lane == 0) atomicMin(&sBest, best);
        }
        __syncthreads();
        const int best = sBest; if (best == 0x7FFFFFFF) continue;
        const int info = best & 0xFFFF, o = best >> 16 & 7;
        int layout;
        if (kind < 2) layout = kind ? T.rmqr[info] : T.micro[info];
        else {
            const bool full = kind == 3; const int n = full ? (info >> 11) + 1 : (info >> 6) + 1, nd = (full ? info & 2047 : info & 63) + 1, size = n <= 2 ? 6 : n <= 8 ? 8 : n <= 22 ? 10 : 12;
            if (nd + 3 > ((full ? 112 : 88) + 16 * n) * n / size) continue;
            layout = (full ? 40 : 36) + n - 1;
        }
        const AnchorLayout& L = T.layout[layout]; const AnchorPoint* pt = T.points + L.first;
        if (tid == 0) sq = orient(q0, o);
        __syncthreads();

        // --- grow the window by about half its size at a time ---
        float reach = bull ? 4.5f : 7.f; Window w{L.ax - half, L.ay - half, L.ax + half, L.ay + half}; int n = 0; bool good = true;
        const float full = bull ? .5f * L.w : float(max(L.w, L.h));
        while (reach < full && good) {
            const float next = fminf(full, reach * (bull ? 1.35f : 1.2f) + 1.f), z = bull ? floorf(next) + .5f : floorf(next); reach = z > full ? full : z;
            const Window W = bull ? Window{L.ax - reach, L.ay - reach, L.ax + reach, L.ay + reach} : Window{0, 0, fminf(reach, float(L.w)), fminf(reach, float(L.h))};
            if (tid == 0) { const Grid g{homography(sq), w}; sq = Quad{{at(g, W.x0, W.y0), at(g, W.x1, W.y0), at(g, W.x1, W.y1), at(g, W.x0, W.y1)}}; }
            __syncthreads();
            w = W; const int lim = bull ? int(reach) : (reach >= full ? 255 : int(reach)); while (n < L.count && pt[n].reach <= lim) ++n;
            if (kind == 1 && L.w > 2 * L.h) {                     // along a strip the grid may slip by whole modules
                Quad q = sq; const float d = (warp - 8) * .25f; const float2 a = (q.c[1] - q.c[0]) * (d / (w.x1 - w.x0)), b = (q.c[2] - q.c[3]) * (d / (w.x1 - w.x0));
                q.c[1] = q.c[1] + a; q.c[2] = q.c[2] + b;
                const float v = score(q, w, pt, n, mid0, true, nullptr, nullptr, nullptr) - .02f * con * fabsf(d);
                if (lane == 0) ps[warp] = v;
                __syncthreads();
                if (tid == 0) { int k = 8; for (int i = 0; i < 17; ++i) if (ps[i] > ps[k]) k = i; const float e = (k - 8) * .25f; const Quad o = sq; sq.c[1] = o.c[1] + (o.c[1] - o.c[0]) * (e / (w.x1 - w.x0)); sq.c[2] = o.c[2] + (o.c[2] - o.c[3]) * (e / (w.x1 - w.x0)); }
                __syncthreads();
            }
            refine(w, pt, n, mid0, true, .42f, reach >= full ? 6 : 4);
            if (warp == 0) { float d, t, q; score(sq, w, pt, n, mid0, false, &d, &t, &q); if (lane == 0) { sDark = d; sLight = t; } }
            __syncthreads();
            good = sgn * (sLight - sDark) > .35f * con;
        }
        if (!good) continue;
        const float mid = .5f * (sLight + sDark), range = sgn * (sLight - sDark);
        if (warp == 0) { float d, t, q; score(sq, w, pt, L.count, mid, false, &d, &t, &q); if (lane == 0) sFit = q; }
        __syncthreads();
        if (sFit < .8f) continue;
        if (tid == 0) sSlot = atomicAdd(&P.cnt->qrOut, 1);
        __syncthreads();
        const int slot = sSlot; if (slot >= kMaxQrOut) return;

        // --- samples and 7x7 local thresholds, as for QR ---
        const Grid g{homography(sq), w}; const int D = L.w, H = L.h, N = D * H; uint8_t* z0 = P.qrScratch + size_t(slot) * 4 * kQrStride, *z = z0 + kQrStride, *rl = z + kQrStride, *rh = rl + kQrStride;
        for (int i = tid; i < N; i += kAThreads) {
            const float c = i % D + .5f, r = i / D + .5f, e = .2f; float s = 2 * px(P, l, at(g, c, r) * f);
            for (int k = 0; k < 4; ++k) s += px(P, l, at(g, c + (k & 1 ? e : -e), r + (k & 2 ? e : -e)) * f);
            z0[i] = uint8_t(s / 6.f + .5f);
        }
        __syncthreads();
        for (int i = tid; i < N; i += kAThreads) {
            const int r = i / D, c = i % D; int lo = 255, hi = 0; for (int x = max(c - 3, 0); x <= min(c + 3, D - 1); ++x) { const int s = z0[r * D + x]; lo = min(lo, s); hi = max(hi, s); }
            rl[i] = uint8_t(lo); rh[i] = uint8_t(hi);
        }
        __syncthreads();
        for (int i = tid; i < N; i += kAThreads) {
            const int r = i / D, c = i % D; int lo = 255, hi = 0; for (int y = max(r - 3, 0); y <= min(r + 3, H - 1); ++y) { lo = min(lo, int(rl[y * D + c])); hi = max(hi, int(rh[y * D + c])); }
            float rng = hi - lo, thr = .5f * (hi + lo); if (rng < .4f * range) { thr = mid; rng = range; }
            z[i] = uint8_t(clampf(128.f + 254.f * sgn * (thr - z0[i]) / rng, 1.f, 255.f));
        }
        __syncthreads();
        if (tid == 0) sOff = atomicAdd(&P.cnt->qrPool, (N + 15) & ~15);
        __syncthreads();
        if (sOff + N > kPool) return;
        for (int i = tid; i < (N + 15) / 16; i += kAThreads) reinterpret_cast<uint4*>(P.outQrPool + sOff)[i] = reinterpret_cast<const uint4*>(z)[i];
        if (tid == 0) {
            QrOut q{}; for (int c = 0; c < 4; ++c) { q.quad[2 * c] = sq.c[c].x; q.quad[2 * c + 1] = sq.c[c].y; }
            q.dim = D; q.offset = sOff; q.inverse = sgn < 0; q.score = sFit; q.layout = layout; q.info = info; P.outQr[slot] = q;
        }
        __syncthreads();
    }
}

void launchAnchors(const Params& P, cudaStream_t s) {
    if (!P.anchorKinds) return;
    if (P.anchorKinds & 8) kRings<<<kMaxSeeds / 256, 256, 0, s>>>(P);
    if (P.anchorKinds & 16) kHanXin<<<kMaxSeeds / 256, 256, 0, s>>>(P);
    if (P.anchorKinds & 32) for (int l = 0; l < 3; ++l) kDots<<<(P.w[l] * P.h[l] + 255) / 256, 256, 0, s>>>(P, l);
    if (!(P.anchorKinds & 7)) return;
    if (P.anchorKinds & 4) { kBulls<<<kMaxSeeds / 256, 256, 0, s>>>(P); kBullAxes<<<kMaxBulls / 8, 256, 0, s>>>(P); }
    kAnchors<<<kMaxUnique + kMaxBulls, kAThreads, 0, s>>>(P);
}

}  // namespace dmgpu
