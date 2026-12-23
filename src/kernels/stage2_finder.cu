// Stage 2: grow straight edges from seeds, pair them into L corners, find the two clock sides.
#include "common.cuh"

namespace dmgpu {

// Edge profile across the line at p: contrast (light minus dark side) and offset of the edge along n.
__device__ __forceinline__ float edgeAt(const Params& P, int l, float2 p, float2 n, float& off) {
    float a = px(P, l, p - n * 1.5f), b = px(P, l, p), c = px(P, l, p + n * 1.5f), d = a - c;
    off = clampf(2.f * (b - .5f * (a + c)) / fmaxf(fabsf(d), 1.f), -1.5f, 1.5f);
    return d;
}

// 2a: reject seeds that are not on a locally straight edge, in 1D-barcode-like texture, or noise.
__global__ void kRefine(Params P) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, n = min(P.cnt->seeds, kMaxSeeds);
    if ((i & ~31) >= n) return;
    bool ok = i < n;
    Seed s{};
    if (ok) {
        s = P.seeds[i];
        const int l = s.level;
        float2 p = make_float2(s.x, s.y), nn = unit(make_float2(s.nx, s.ny)), t = make_float2(nn.y, -nn.x);
        float sw = 0, ss = 0, sd = 0, sss = 0, ssd = 0, csum = 0; int good = 0;
        for (int k = -3; k <= 3; ++k) {
            float o, q = 2.5f * k, c = edgeAt(P, l, p + t * q, nn, o);
            if (c > 8.f) { ++good; sw += c; ss += c * q; sd += c * o; sss += c * q * q; ssd += c * q * o; csum += c; }
            if (k == 0 && good < 3) break;
        }
        ok = good >= 5;
        if (ok) {
            float det = sw * sss - ss * ss, b = det > 1.f ? (sw * ssd - ss * sd) / det : 0.f, a = (sd - b * ss) / sw;
            ok = fabsf(b) < .5f;
            p = p + nn * a; t = unit(t + nn * b); nn = rot90(t);
            float c0 = csum / good; int g2 = 0;
            for (int k = -4; k <= 4 && ok; ++k) {
                float o, c = edgeAt(P, l, p + t * (2.f * k), nn, o);
                g2 += c > .5f * c0 && fabsf(o) < 1.1f;
            }
            ok = ok && g2 >= 6;
        }
        if (ok) {  // neighbourhood isotropy over 40x40 level pixels
            float xx = 0, yy = 0, xy = 0; int cx = s.x >> 3, cy = s.y >> 3;
            for (int dy = -2; dy <= 2; dy += 2) for (int dx = -2; dx <= 2; dx += 2) {
                int X = min(max(cx + dx, 0), P.cx[l] - 1), Y = min(max(cy + dy, 0), P.cy[l] - 1);
                float4 J = P.cellJ[P.cell0[l] + Y * P.cx[l] + X]; xx += J.x; yy += J.y; xy += J.z;
            }
            float tr = xx + yy;
            ok = 4.f * (xx * yy - xy * xy) > .06f * tr * tr;
        }
        s.nx = int8_t(rintf(nn.x * 127.f)); s.ny = int8_t(rintf(nn.y * 127.f));
        s.x = uint16_t(clampf(p.x, 0.f, 8000.f) * 8.f); s.y = uint16_t(clampf(p.y, 0.f, 8000.f) * 8.f);  // 1/8 px from here on
    }
    if (ok) {  // one seed per edge and 16 px stretch: first come, first served
        const int cx = s.x >> 7, cy = s.y >> 7, an = int(floorf((atan2f((float)s.ny, (float)s.nx) + 3.14159265f) * (24.f / 6.2831853f)));
        const int rho = int(floorf(.5f * (s.x * .125f * s.nx + s.y * .125f * s.ny) / 127.f));
        const uint32_t tag = (uint32_t(cx) * 73856093u ^ uint32_t(cy) * 19349663u ^ uint32_t(an + 32 * s.level) * 83492791u ^ uint32_t(rho) * 2654435761u) | 1u;
        ok = atomicCAS(&P.hash[kHash + ((tag >> 8) & (kHash - 1))], 0u, tag) != tag;
    }
    int j = warpAppend(ok, &P.cnt->refined);
    if (ok && j < kMaxRaw) P.refined[j] = s;
}

__device__ __forceinline__ uint32_t hashKey(int x, int y, int a, int l) {
    return (uint32_t(x) * 73856093u ^ uint32_t(y) * 19349663u ^ uint32_t((a & 15) + 16 * l) * 83492791u) & (kHash - 1);
}
__device__ __forceinline__ int angleBin(float2 t) { return int(floorf((atan2f(t.y, t.x) + 3.14159265f) * (16.f / 6.2831853f))) & 15; }

// 2b: extend in both directions with continuous least-squares refits; tolerate gaps (chips, dot-peen).
__global__ void kGrow(Params P) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, m = min(P.cnt->refined, kMaxRaw), n = min(m, kGrowCap);
    if ((i & ~31) >= n) return;
    bool ok = i < n;
    Seg g{};
    if (ok) {
        Seed s = P.refined[m > n ? int(int64_t(i) * m / n) : i];  // over the cap: evenly thinned, long edges have many seeds
        const int l = s.level;
        const float W = P.w[l], H = P.h[l];
        float2 p = make_float2(s.x * .125f, s.y * .125f), nn = unit(make_float2(s.nx, s.ny)), t = make_float2(nn.y, -nn.x);
        float o, cref = fmaxf(edgeAt(P, l, p, nn, o), 10.f);
        float al = 0, be = 0, sw = 1e-3f, ss = 0, sd = 0, sss = 1e-3f, ssd = 0, end[2] = {0, 0};
        int cnt = 0;
        for (int side = 0; side < 2; ++side) {
            const float dir = side ? -1.f : 1.f;
            float q = side ? -1.f : 0.f, last = 0; int run = 0, good = 0;
            float step = 1.f;
            // Four steps are fetched at a time along the current line: the walk is bound by texture
            // latency, so the few probes wasted past the end are cheaper than waiting for each one.
            for (int it = 0; it < 260;) {
                const float L = fabsf(q) + fabsf(end[0]);
                step = fmaxf(1.f, L * (1.f / 40.f));
                const float inc = dir * (run || !it ? step : fmaxf(step, 1.7f));  // hurry through gaps
                float d4[4], o4[4]; bool in4[4];
                for (int k = 0; k < 4; ++k) {
                    const float u = q + inc * k; const float2 c = p + t * u + nn * (al + be * u);
                    in4[k] = c.x >= 1 && c.y >= 1 && c.x <= W - 1 && c.y <= H - 1;
                    d4[k] = edgeAt(P, l, c, nn, o4[k]);
                }
                const float al0 = al, be0 = be;
                bool stop = false;
                for (int k = 0; k < 4 && !stop; ++k, ++it, q += inc) {
                    const float d = d4[k];
                    if (!in4[k]) { stop = true; break; }
                    if (d > .4f * cref && fabsf(o4[k]) < 1.3f) {
                        ++good;
                        if (++run >= 2 || fabsf(q) < 3.f) last = q;
                        cref += .06f * (d - cref);
                        const float lat = al0 + be0 * q + o4[k];
                        sw += 1; ss += q; sd += lat; sss += q * q; ssd += q * lat;
                        ++cnt;
                    } else {
                        run = 0;
                        // arms are solid; clock tracks and checkerboards are not
                        stop = fabsf(q - last) > fminf(fmaxf(3.f, .15f * L), 28.f) || (it > 12 && good * 3 < it * 2);
                    }
                }
                if (stop) break;
                if (cnt >= 8) {
                    const float det = sw * sss - ss * ss;
                    if (det > 1.f) { be = (sw * ssd - ss * sd) / det; al = (sd - be * ss) / sw; }
                }
            }
            if (step > 1.f) {  // locate the end inside the last coarse step
                const float base = last, inc = fmaxf(1.f, step * .125f);
                for (float e = inc; e < step; e += inc) {
                    const float u = base + dir * e; const float2 c = p + t * u + nn * (al + be * u);
                    if (edgeAt(P, l, c, nn, o) > .4f * cref && fabsf(o) < 1.3f) last = u; else break;
                }
            }
            end[side] = last;
        }
        float2 a = p + t * end[1] + nn * (al + be * end[1]), b = p + t * end[0] + nn * (al + be * end[0]);
        g = Seg{a.x, a.y, b.x, b.y, cref, l};
        // Shortest arm: 10 modules of 2.5 px, partly eaten by noise; coarser levels only add symbols
        // that are at least twice as big.
        ok = end[0] - end[1] >= (l ? 19.f : 17.f) && cnt > .6f * fminf(end[0] - end[1], 40.f);
    }
    int j = warpAppend(ok, &P.cnt->raw);
    if (ok && j < kMaxRaw) {
        P.raw[j] = g;
        float2 a = make_float2(g.ax, g.ay), d = make_float2(g.bx, g.by) - a;
        atomicMax(&P.hash[hashKey(int(g.ax) >> 2, int(g.ay) >> 2, angleBin(d), g.level)], uint32_t(fminf(len(d) * 16.f, 65535.f)) << 16 | uint32_t(j));
    }
}

// 2c: keep one segment per physical edge (the longest among near-identical ones).
__global__ void kDedup(Params P) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, n = min(P.cnt->raw, kMaxRaw);
    if ((i & ~31) >= n) return;
    bool ok = i < n;
    Seg g{};
    if (ok) {
        g = P.raw[i];
        float2 a = make_float2(g.ax, g.ay), b = make_float2(g.bx, g.by);
        uint32_t me = uint32_t(fminf(len(b - a) * 16.f, 65535.f)) << 16 | uint32_t(i);
        int bin = angleBin(b - a), cx = int(g.ax) >> 2, cy = int(g.ay) >> 2;
        for (int k = 0; k < 27 && ok; ++k) {
            uint32_t v = P.hash[hashKey(cx + k % 3 - 1, cy + (k / 3) % 3 - 1, bin + k / 9 - 1, g.level)];
            if (v > me) {
                const Seg& q = P.raw[v & 0xffff];
                float2 da = make_float2(q.ax, q.ay) - a, db = make_float2(q.bx, q.by) - b;
                if (q.level == g.level && dot(da, da) < 16.f && dot(db, db) < 30.f) ok = false;
            }
        }
    }
    int j = warpAppend(ok, &P.cnt->segs);
    if (ok && j < kMaxSegs) {
        P.segs[j] = g;
        const int l = g.level, x = min(max(int(g.bx) / kEndCell, 0), P.ex[l] - 1), y = min(max(int(g.by) / kEndCell, 0), P.ey[l] - 1);
        P.next[j] = atomicExch(&P.head[P.end0[l] + y * P.ex[l] + x], j + 1);
    }
}

// 2d: a corner is the start of segment i meeting the end of segment j at 55..125 degrees.
__global__ void kPairs(Params P) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, n = min(P.cnt->segs, kMaxSegs);
    if (i >= n) return;
    const Seg s = P.segs[i];
    const float2 a = make_float2(s.ax, s.ay), b = make_float2(s.bx, s.by), ti = unit(b - a);
    const float li = len(b - a), reach = 3.f + .15f * li;
    const int l = s.level, cx = int(a.x) / kEndCell, cy = int(a.y) / kEndCell;
    for (int cell = 0, j = 0; ; j = P.next[j - 1]) {  // ends within the 3x3 buckets around the start
        while (!j) {
            if (cell == 9) return;
            const int x = cx + cell % 3 - 1, y = cy + cell / 3 - 1; ++cell;
            if (x >= 0 && y >= 0 && x < P.ex[l] && y < P.ey[l]) j = P.head[P.end0[l] + y * P.ex[l] + x];
        }
        const Seg q = P.segs[j - 1];
        const float2 e = make_float2(q.bx, q.by), da = e - a;
        const float2 c = make_float2(q.ax, q.ay), v = c - e;  // from the corner outwards
        const float lj = len(v);
        const float2 tj = unit(v);
        const float cr = cross(ti, tj);
        if (fabsf(cr) < .8f) continue;
        const float u = cross(da, tj) / cr;                    // corner = a + ti*u
        const float2 p0 = a + ti * u;
        if (fabsf(u) > reach || len(p0 - e) > 3.f + .15f * lj) continue;
        const float2 pi = b, pj = c;
        const float Li = len(pi - p0), Lj = len(pj - p0);
        if (fmaxf(Li, Lj) > 19.f * fminf(Li, Lj) || fmaxf(s.contrast, q.contrast) > 3.5f * fminf(s.contrast, q.contrast)) continue;
        int k = atomicAdd(&P.cnt->pairs, 1);
        if (k >= kMaxPairs) return;
        // cross > 0: dark sides face each other (dark-on-light). Non-mirrored symbols have
        // cross(columns arm, rows arm) < 0 in y-down image coordinates.
        const bool normal = cr > 0;
        P.pairs[k] = Pair{p0, normal ? pj : pi, normal ? pi : pj, .5f * (s.contrast + q.contrast), int16_t(s.level), int16_t(normal ? 1 : -1)};
    }
}

struct Side { float2 p, d; float mean; };

__device__ __forceinline__ int argMax(float v, int group) {  // value * 2000 << 5 | lane, over 16 or 32 lanes
    int key = (int(fmaxf(v, 0.f) * 2000.f) << 5) | (threadIdx.x & 31);
    for (int s = group >> 1; s; s >>= 1) key = max(key, __shfl_xor_sync(~0u, key, s));
    return key;
}
// Finds the outer edge of a clock track: a line starting near p (arm end), running along d,
// light outside (+o) and alternating inside, so the mean outside-inside step is about half the
// contrast. Lanes scan slopes. Coarse pass: near part, three start offsets sharing five taps.
// Half a warp per side.
__device__ __forceinline__ bool clockCoarse(const Params& P, int l, float2 p, float2 d, float L, float2 o, float inv, float& slope, float& off) {
    const float T = fminf(L, 48.f), e = 1.25f;
    slope = ((threadIdx.x & 15) - 7.5f) * (.27f / 7.5f);
    float m0 = 0, m1 = 0, m2 = 0;
    for (int i = 0; i < 12; ++i) {
        const float t = (i + .5f) * T / 12.f; const float2 c = p + d * t + o * (slope * t);
        const float a = px(P, l, c - o * (2 * e)), b = px(P, l, c - o * e), z = px(P, l, c), f = px(P, l, c + o * e), g = px(P, l, c + o * (2 * e));
        m0 += clampf(inv * (z - a), -1.f, 1.f); m1 += clampf(inv * (f - b), -1.f, 1.f); m2 += clampf(inv * (g - z), -1.f, 1.f);
    }
    float best = m1; off = 0;
    if (m0 > best) { best = m0; off = -e; }
    if (m2 > best) { best = m2; off = e; }
    const int key = argMax(best, 16), w = key & 31;
    slope = __shfl_sync(~0u, slope, w); off = __shfl_sync(~0u, off, w);
    return __all_sync(~0u, (key >> 5) > int(.16f * 12 * 2000));
}
__device__ __forceinline__ bool clockFine(const Params& P, int l, float2 p, float2 d, float L, float2 o, float inv, float slope, float off, Side& out) {
    slope += ((threadIdx.x & 31) - 15.5f) * (.036f / 15.5f);
    const float2 b = p + o * off;
    float m = 0;
    for (int i = 0; i < 36; ++i) {
        const float t = (i + .5f) * L / 36.f; const float2 c = b + d * t + o * (slope * t);
        m += clampf(inv * (px(P, l, c + o * 1.3f) - px(P, l, c - o * 1.3f)), -1.f, 1.f);
    }
    const int key = argMax(m, 32);
    out.mean = (key >> 5) / 72000.f;
    out.p = b; out.d = d + o * __shfl_sync(~0u, slope, key & 31);
    return out.mean > .15f;
}

__global__ void kClock(Params P) {  // one warp per corner
    const int i = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (i >= min(P.cnt->pairs, kMaxPairs)) return;
    const Pair q = P.pairs[i];
    const int l = q.level, lane = threadIdx.x & 31;
    const float2 vA = q.pA - q.p0, vB = q.pB - q.p0, dA = unit(vA), dB = unit(vB);
    const float LA = len(vA), LB = len(vB);
    // Alignment bars inside large symbols continue past the corner; a real L corner does not.
    float ext = 0;
    for (int k = 2; k <= 4; ++k)
        ext += clampf(q.pol * (px(P, l, q.p0 - dA * (float)k - dB * 1.5f) - px(P, l, q.p0 - dA * (float)k + dB * 1.3f)) / q.contrast, 0.f, 1.f)
             + clampf(q.pol * (px(P, l, q.p0 - dB * (float)k - dA * 1.5f) - px(P, l, q.p0 - dB * (float)k + dA * 1.3f)) / q.contrast, 0.f, 1.f);
    // Quiet zone diagonally outside the corner, arm inside it (rejects checkerboards).
    const float2 dg = dA + dB;
    if (ext > 3.6f || q.pol * (px(P, l, q.p0 - dg * 1.5f) - px(P, l, q.p0 + dg * 1.2f)) < .25f * q.contrast) return;
    Side s1, s2;
    const float inv = q.pol / q.contrast;
    float sl1, of1, sl2, of2;
    const bool h = lane < 16;
    float sl, of;
    if (!clockCoarse(P, l, h ? q.pA : q.pB, h ? dB : dA, h ? LB : LA, h ? dA : dB, inv, sl, of)) return;
    sl1 = __shfl_sync(~0u, sl, 0); of1 = __shfl_sync(~0u, of, 0); sl2 = __shfl_sync(~0u, sl, 16); of2 = __shfl_sync(~0u, of, 16);
    if (!clockFine(P, l, q.pA, dB, LB, dA, inv, sl1, of1, s1) || !clockFine(P, l, q.pB, dA, LA, dB, inv, sl2, of2, s2)) return;
    const float cr = cross(s1.d, s2.d);
    if (fabsf(cr) < .3f) return;
    if (lane) return;
    const float u = cross(s2.p - s1.p, s2.d) / cr;
    const float2 p3 = s1.p + s1.d * u;
    auto tent = [](float m) { return m < .55f ? m : 1.1f - m; };  // a fully solid side is a box, not a clock
    const float sc = tent(s1.mean) + tent(s2.mean) - .06f * ext;
    if (sc < .3f) return;
    const float f = float(1 << l);
    int k = atomicAdd(&P.cnt->lc, 1);
    if (k >= kMaxL) return;
    P.lc[k] = LCand{q.p0 * f, q.pA * f, q.pB * f, p3 * f, q.contrast, sc * (1.f + .12f * log2f(fminf(LA, LB) * f / 16.f)), q.pol, 0};
}

// Recovery: one arm of the L is smeared, chipped or missing. Every long edge is taken as the intact arm, with the
// corner at either end. The clock side at its far end gives the direction of the missing arm, a scan for the
// opposite clock side gives its length (square symbols, up to perspective). One warp per hypothesis.
__global__ void kArmReset(Params P) { P.cnt->lc = P.cnt->fits = P.cnt->pool = P.cnt->cand = 0; }
__global__ void kArms(Params P) {
    const int i = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (i >= 2 * min(P.cnt->segs, kMaxSegs)) return;
    const Seg s = P.segs[i >> 1];
    const int l = s.level;
    const float2 a = make_float2(s.ax, s.ay), b = make_float2(s.bx, s.by);
    const float L = len(b - a), f = float(1 << l);
    if (L < 24.f) return;
    const float2 n = rot90(unit(b - a));                          // into the symbol for dark-on-light
    for (int pol = 1; pol >= -1; pol -= 2) {
        const float2 in = n * float(pol), p0 = i & 1 ? b : a, pe = i & 1 ? a : b, d = unit(pe - p0);
        const float inv = pol / s.contrast;
        {   // Quiet zone along the outside of the arm, solid bar along its inside: data edges have neither.
            const float2 c = p0 + d * ((lane + .5f) * L / 32.f);
            const float o1 = px(P, l, c - in * 1.6f), o2 = px(P, l, c - in * fmaxf(2.4f, .028f * L)), i1 = px(P, l, c + in * 1.4f);
            const bool ok = inv * (o1 - i1) > .5f && fabsf(o2 - o1) < .35f * s.contrast;
            if (__popc(__ballot_sync(~0u, ok)) < 26) continue;
        }
        float sl, of; Side s1, s2;
        if (!clockCoarse(P, l, pe, in, L, d, inv, sl, of) || !clockFine(P, l, pe, in, L, d, inv, sl, of, s1)) continue;
        // Opposite side: strongest light-outside step among 32 widths.
        const float w = L * .72f * powf(1.95f, lane / 31.f), t = fmaxf(1.3f, .012f * L);
        const float2 q = p0 + s1.d * w;
        float m = 0;
        for (int k = 0; k < 36; ++k) { const float2 c = q + d * ((k + .5f) * L / 36.f); m += clampf(inv * (px(P, l, c + in * t) - px(P, l, c - in * t)), -1.f, 1.f); }
        const int key = argMax(m, 32);
        if ((key >> 5) < int(.12f * 36 * 2000)) continue;
        const float2 pb = p0 + s1.d * __shfl_sync(~0u, w, key & 31);
        if (!clockCoarse(P, l, pb, d, L, in, inv, sl, of) || !clockFine(P, l, pb, d, L, in, inv, sl, of, s2)) continue;
        const float cr = cross(s1.d, s2.d);
        if (fabsf(cr) < .3f || lane) continue;
        const float2 p3 = s1.p + s1.d * (cross(s2.p - s1.p, s2.d) / cr);
        auto tent = [](float v) { return v < .55f ? v : 1.1f - v; };
        const float sc = tent(s1.mean) + tent(s2.mean);
        if (sc < .5f) continue;
        const int k = atomicAdd(&P.cnt->lc, 1);
        if (k >= kMaxArmL) return;
        const bool rows = cross(d, in) > 0;                       // the intact arm is the rows arm (see kPairs)
        P.lc[k] = LCand{p0 * f, (rows ? s2.p : pe) * f, (rows ? pe : s2.p) * f, p3 * f, s.contrast, sc, pol, rows ? 1 : 2};
    }
}

void launchRefine(const Params& P, cudaStream_t s) { kRefine<<<kMaxSeeds / 256, 256, 0, s>>>(P); }
void launchGrow(const Params& P, cudaStream_t s) { kGrow<<<kGrowCap / 256, 256, 0, s>>>(P); }
void launchDedup(const Params& P, cudaStream_t s) { kDedup<<<kMaxRaw / 128, 128, 0, s>>>(P); }
void launchPairs(const Params& P, cudaStream_t s) { kPairs<<<kMaxSegs / 128, 128, 0, s>>>(P); }
void launchClock(const Params& P, cudaStream_t s) { kClock<<<kMaxPairs / 8, 256, 0, s>>>(P); }
void launchArms(const Params& P, cudaStream_t s) { kArmReset<<<1, 1, 0, s>>>(P); kArms<<<2 * kMaxSegs / 8, 256, 0, s>>>(P); }
}  // namespace dmgpu
