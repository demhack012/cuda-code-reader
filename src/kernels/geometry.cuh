// Projective mapping shared by the DataMatrix and QR samplers.
#pragma once
#include "common.cuh"

namespace dmgpu {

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

}  // namespace dmgpu
