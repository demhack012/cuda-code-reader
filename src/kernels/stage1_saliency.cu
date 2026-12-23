// Stage 1: box pyramid (1a), oriented edge seeds + per-cell structure tensor (1b).
#include "common.cuh"

namespace dmgpu {

// One block turns 128x32 input pixels into 64x16, 32x8 and 16x4 pixels of the coarser levels. In the
// same pass the input is re-stored block-linear: the later stages walk along arbitrary directions,
// and with pitch-linear texels every step across rows costs a DRAM sector. The wide block with 16
// bytes per thread matters when the input is pinned host memory: long contiguous reads reach full
// PCIe bandwidth, 32-byte rows only three quarters of it.
__global__ void kPyramid(Params P) {
    const int t = threadIdx.x, bx = blockIdx.x, by = blockIdx.y;
    if (bx == 0 && by == 0 && t == 0) *P.cnt = Counters{};
    {   // Clears hash | seed tags | end buckets on the side: with host input this kernel waits for PCIe anyway.
        const int g = (by * gridDim.x + bx) * 256 + t, n = (2 * kHash + P.end0[kLevels] + 3) / 4;
        for (int i = g; i < n; i += gridDim.x * gridDim.y * 256) reinterpret_cast<uint4*>(P.hash)[i] = make_uint4(0, 0, 0, 0);
    }
    __shared__ uint4 in4[256];                       // 128 bytes x 32 rows
    __shared__ uint16_t half[1024];                  // 2x2 sums, 64 x 16
    {
        const int wx = t & 7, wy = t >> 3, y = min(by * 32 + wy, P.h[0] - 1), x = min(bx * 128 + wx * 16, (P.w[0] - 1) & ~15);
        const uint4 v = *reinterpret_cast<const uint4*>(P.img + size_t(y) * P.pitch + x);
        in4[t] = v;
        surf2Dwrite<uint4>(v, P.surf[0], bx * 128 + wx * 16, by * 32 + wy, cudaBoundaryModeZero);
    }
    __syncthreads();
    const uint8_t* q = reinterpret_cast<const uint8_t*>(in4);
    {
        const int cx = (t & 15) * 4, cy = t >> 4; uint32_t o = 0;
        for (int k = 0; k < 4; ++k) {
            const int i = cy * 256 + (cx + k) * 2, a = q[i] + q[i + 1] + q[i + 128] + q[i + 129];
            half[cy * 64 + cx + k] = uint16_t(a); o |= uint32_t((a + 2) >> 2) << (8 * k);
        }
        surf2Dwrite<uint32_t>(o, P.surf[1], bx * 64 + cx, by * 16 + cy, cudaBoundaryModeZero);
    }
    __syncthreads();
    if (t < 64) {
        const int cx = (t & 7) * 4, cy = t >> 3; uint32_t o = 0;
        for (int k = 0; k < 4; ++k) {
            const uint16_t* h = half + cy * 128 + (cx + k) * 2;
            o |= uint32_t((h[0] + h[1] + h[64] + h[65] + 8) >> 4) << (8 * k);
        }
        surf2Dwrite<uint32_t>(o, P.surf[2], bx * 32 + cx, by * 8 + cy, cudaBoundaryModeZero);
    } else if (t < 80) {
        const int u = t - 64, cx = (u & 3) * 4, cy = u >> 2; uint32_t o = 0;
        for (int k = 0; k < 4; ++k) {
            int a = 0;
            for (int j = 0; j < 4; ++j) for (int i = 0; i < 4; ++i) a += half[(cy * 4 + j) * 64 + (cx + k) * 4 + i];
            o |= uint32_t((a + 32) >> 6) << (8 * k);
        }
        surf2Dwrite<uint32_t>(o, P.surf[3], bx * 16 + cx, by * 4 + cy, cudaBoundaryModeZero);
    }
}

// Each 8x8 cell of each level is probed on a 4x4 lattice (16 lanes). The strongest gradient of
// every signed quadrant becomes a seed, so an L arm survives next to equally strong data edges.
__global__ void kSeeds(Params P) {
    const int g = blockIdx.x * blockDim.x + threadIdx.x, cell = g >> 4, k = g & 15;
    int l = 0;
    while (l < kLevels - 1 && cell >= P.cell0[l + 1]) ++l;
    const bool in = cell < P.cell0[kLevels];
    // Cells are numbered in 64x64 px tiles: neighbouring seeds then end up in the same warp and
    // block of the following stages, whose edge walks share cached texels.
    const int c = in ? cell - P.cell0[l] : 0, tile = c >> 6, tw = P.cx[l] >> 3;
    const int cx = (tile % tw) * 8 + (c & 7), cy = (tile / tw) * 8 + (c >> 3 & 7);
    const int x = cx * 8 + 2 * (k & 3), y = cy * 8 + 2 * (k >> 2);
    float gx = 0, gy = 0;
    if (in && x >= 2 && y >= 2 && x < P.w[l] - 2 && y < P.h[l] - 2) {
        const float X = x + 1.f, Y = y + 1.f, d = .8f;
        float a = tex2D<float>(P.tex[l], X - d, Y - d), b = tex2D<float>(P.tex[l], X + d, Y - d);
        float e = tex2D<float>(P.tex[l], X - d, Y + d), f = tex2D<float>(P.tex[l], X + d, Y + d);
        gx = 127.5f * (b + f - a - e); gy = 127.5f * (e + f - a - b);
    }
    float jxx = gx * gx, jyy = gy * gy, jxy = gx * gy;
    const float mag = sqrtf(jxx + jyy);
    const int sector = (gx + gy > 0) | (gx - gy > 0) << 1;
    const int key = (int(mag * 16.f) << 4) | k;
    int best = 0, mine = 0;
    for (int s = 0; s < 4; ++s) {
        int v = s == sector ? key : 0;
        for (int o = 8; o; o >>= 1) v = max(v, __shfl_xor_sync(~0u, v, o));
        best = max(best, v);
        if (s == sector) mine = v;
    }
    for (int o = 8; o; o >>= 1) { jxx += __shfl_xor_sync(~0u, jxx, o); jyy += __shfl_xor_sync(~0u, jyy, o); jxy += __shfl_xor_sync(~0u, jxy, o); }
    if (in && k == 0) P.cellJ[P.cell0[l] + cy * P.cx[l] + cx] = make_float4(jxx, jyy, jxy, 0);
    bool emit = in && mine == key && mag > 12.f && mag * 16.f * 16.f > .3f * best;
    int i = warpAppend(emit, &P.cnt->seeds);
    if (emit && i < kMaxSeeds) {
        float r = -127.f / mag;
        P.seeds[i] = Seed{uint16_t(x + 1), uint16_t(y + 1), int8_t(gx * r), int8_t(gy * r), uint8_t(l), uint8_t(fminf(mag, 255.f))};
    }
}

// Same kernel reading the image from pinned host memory: the PCIe transfer overlaps with the work.
void launchPyramidHost(const Params& P, cudaStream_t s) { Params Q = P; Q.img = P.hostImg; launchPyramid(Q, s); }
void launchPyramid(const Params& P, cudaStream_t s) {
    kPyramid<<<dim3((P.w[0] + 127) / 128, (P.h[0] + 31) / 32), 256, 0, s>>>(P);
}
void launchSeeds(const Params& P, cudaStream_t s) {
    kSeeds<<<(P.cell0[kLevels] * 16 + 127) / 128, 128, 0, s>>>(P);
}

}  // namespace dmgpu
