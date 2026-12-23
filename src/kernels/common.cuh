// Shared types of the detector kernels.
//
// Coordinates are "continuous": pixel (i,j) covers [i,i+1)x[j,j+1), so level l coordinates are
// level 0 coordinates divided by 2^l and can be passed to tex2D unchanged.
#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include "../decoder/iso16022_tables.h"
#include "../decoder/qr_tables.h"

namespace dmgpu {

inline constexpr int kLevels = 4;               // 1x, 1/2, 1/4, 1/8 box pyramid; level 0 is always searched
inline constexpr int kMaxSeeds = 196608;
inline constexpr int kMaxRaw = 65536;           // grown segments before de-duplication (16-bit ids)
inline constexpr int kGrowCap = 8192;  // edge walks per frame: bounds the time spent in dense clutter
inline constexpr int kMaxSegs = 16384;
inline constexpr int kMaxPairs = 3072;
inline constexpr int kMaxL = 640;
inline constexpr int kMaxArmL = 4096;            // corners of the recovery pass (one arm proves less, so there are more)
inline constexpr int kMaxCand = 256;            // candidates returned per frame
inline constexpr int kHash = 1 << 17;
inline constexpr int kEndCell = 32;             // level pixels per bucket of the segment-end grid
inline constexpr int kPool = 1 << 20;           // bytes of module samples returned per frame

inline constexpr int kAuxHash = 1 << 15;         // tags for thinning scan lines and QR finders
inline constexpr int kMaxScans = 640;           // barcode scan lines per frame
inline constexpr int kMaxStrips = 256, kMaxDense = 7 * kMaxStrips, kMaxDenseOut = 896;  // closer lines through stacked codes: tried, returned
inline constexpr int kMaxScanEdges = 512;       // edges kept per scan line
inline constexpr int kEdgePool = 1 << 17;       // edge positions returned per frame
inline constexpr int kMaxFinders = 1024, kMaxUnique = 192, kMaxQr = 160, kMaxQrOut = 96, kMaxBulls = 256, kMaxTargets = 192, kMaxDots = 6000;

inline constexpr int kQrStride = (dm::kQrMaxModules + 15) & ~15;  // samples are copied 16 bytes at a time

struct Seed { uint16_t x, y; int8_t nx, ny; uint8_t level, mag; };      // level pixel position, unit normal to dark *127
struct Seg { float ax, ay, bx, by; float contrast; int level; };        // a->b with the dark side on rot90(b-a) = (-ty, tx)
struct Pair { float2 p0, pA, pB; float contrast; int16_t level, pol; }; // A = columns arm, B = rows arm, level coordinates
struct LCand { float2 p0, pA, pB, p3; float contrast, score; int pol, miss; };  // miss: damaged arm, 0 none, 1 columns, 2 rows
// level 0 coordinates

struct Fit { int corner, hyp; float score; };                            // corner with its best symbol size

struct CandOut {
    float quad[8];       // P0 (L corner), end of columns arm, opposite corner, end of rows arm
    int sizeIdx;         // < 0: nothing emitted
    int swapped;         // arms swapped (mirrored rectangular symbol)
    int offset;          // into the sample pool
    int inverse;
    float finder;        // clock + L agreement, about 0..1
    float contrast;
    int rank;
    int miss;            // damaged arm: 0 none, 1 bottom row, 2 left column of the sampled grid
};
struct Counters { int seeds, raw, segs, pairs, lc, pool, refined, cand, fits, scans, scanOut, edges, finders, unique, qr, qrOut, qrPool, bulls, bundles, strips, dense, denseOut, targets, dots, jobs[6]; };

struct Scan { float2 p, d; int level; };                                 // point inside a barcode and unit scan direction, level pixels
struct Bundle { float2 c; float len; int level; float xx, yy, xy; float2 d; int words; float taps; };     // line through a stacked code: middle, length, sum of tensors
inline constexpr int kAngles = 17;
struct Strip { float2 c, d; float len; int level; float score[kAngles]; };  // 14 px of a stacked code
struct ScanOut { float ox, oy, dx, dy, height; int n, offset, firstDark, words; };  // words: 2 / 4 = PDF417-like words start at even / odd edges. position = o + d * edge; n = 0: nothing emitted
struct Finder { float2 c, u; float mu, mv, thr, contrast; int pol, level, kind; };  // kind of a target for the CPU: 0 MaxiCode, 1 Han Xin corner. centre, axis, module size along u and rot90(u), level 0 px
struct QrCand { int i, j, k; };                                          // finders at top left, top right, bottom left
struct QrOut { float quad[8]; int dim, offset, inverse; float score; int layout, info; };  // corners TL TR BR BL; dim = 0: nothing emitted
// layout -1: QR. Otherwise see decoder/anchor_codes.h; info = decoded format information.

struct AnchorPoint { uint8_t c, r; int8_t e; uint8_t reach; };           // same as dm::LayoutPoint
struct AnchorLayout { int w, h, first, count; float ax, ay; };           // points first..first+count-1
struct AnchorTables {                                                    // device memory, shared by all slots
    AnchorLayout layout[72]; int16_t micro[32], rmqr[64];                // format information -> layout
    uint32_t microWord[32], rmqrWord[64], compactWord[256]; uint64_t fullWord[65536]; AnchorPoint points[1];
};

struct Params {
    cudaTextureObject_t tex[kLevels];                   // block-linear copies written by the pyramid kernel
    cudaSurfaceObject_t surf[kLevels];
    int w[kLevels], h[kLevels];
    int cx[kLevels], cy[kLevels], cell0[kLevels + 1];   // 8x8 cell grid
    int ex[kLevels], ey[kLevels], end0[kLevels + 1];    // segment-end buckets
    const uint8_t* img; int pitch;                      // pitch-linear input image
    int minScanEdges;                                   // scan lines with fewer edges are dropped
    const uint8_t* hostImg;                             // device address of the pinned staging image
    float4* cellJ;                                      // structure tensor per cell
    Counters* cnt;
    Seed* seeds; Seg* raw; Seg* segs; uint32_t* hash;
    Seed* refined;
    int* head; int* next;                               // bucket lists of segment ends (index + 1, 0 = empty)
    Pair* pairs; LCand* lc; Fit* fits;
    uint8_t* scratch;                                   // kMaxCand * 4 * kMaxModules
    CandOut* outCand; uint8_t* outPool; Counters* outCnt; // mapped host memory
    uint32_t* aux; int auxClear;                          // aux hash; auxClear: words the pyramid kernel zeroes from hash on
    Scan* scans; Scan* dense; Bundle* bundles; Strip* strips; int stacked;  // stacked: look for PDF417 rows
    ScanOut* outScan;                                     // kMaxScans, then kMaxDenseOut
    uint16_t* outEdges;
    int* done;       // mapped host memory: finished: [0] scan lines, [1] QR branch, [2] dense lines
    Finder* finders; Finder* unique; QrCand* qr; uint8_t* qrScratch; QrOut* outQr; uint8_t* outQrPool;
    Finder* bulls; const AnchorTables* anchors; int anchorKinds;  // kinds: 1 Micro QR, 2 rMQR, 4 Aztec, 8 MaxiCode, 16 Han Xin, 32 DotCode
    float4* outDots;     // mapped host memory: x, y, radius (negative: light dot); radius 0: nothing emitted
    Finder* outTargets;  // mapped host memory: targets that the CPU reads itself; mu = 0: nothing emitted
};

void launchPyramid(const Params&, cudaStream_t);
void launchPyramidHost(const Params&, cudaStream_t);
void launchSeeds(const Params&, cudaStream_t);
void launchRefine(const Params&, cudaStream_t);
void launchGrow(const Params&, cudaStream_t);
void launchDedup(const Params&, cudaStream_t);
void launchPairs(const Params&, cudaStream_t);
void launchClock(const Params&, cudaStream_t);
void launchArms(const Params&, cudaStream_t);        // recovery pass: corners from a single intact arm
void launchSize(const Params&, cudaStream_t);
void launchArmSize(const Params&, cudaStream_t);
void launchFit(const Params&, cudaStream_t);
void launchScanSeeds(const Params&, cudaStream_t);
void launchScans(const Params&, cudaStream_t);
void launchDense(const Params&, cudaStream_t);
void launchScansDone(const Params&, cudaStream_t);
void launchDenseDone(const Params&, cudaStream_t);
void launchQrDone(const Params&, cudaStream_t);
void launchFinders(const Params&, cudaStream_t);
void launchQrGroup(const Params&, cudaStream_t);
void launchQrFit(const Params&, cudaStream_t);
void launchAnchors(const Params&, cudaStream_t);

#ifdef __CUDACC__
__device__ __forceinline__ float2 operator+(float2 a, float2 b) { return make_float2(a.x + b.x, a.y + b.y); }
__device__ __forceinline__ float2 operator-(float2 a, float2 b) { return make_float2(a.x - b.x, a.y - b.y); }
__device__ __forceinline__ float2 operator*(float2 a, float s) { return make_float2(a.x * s, a.y * s); }
__device__ __forceinline__ float dot(float2 a, float2 b) { return a.x * b.x + a.y * b.y; }
__device__ __forceinline__ float cross(float2 a, float2 b) { return a.x * b.y - a.y * b.x; }
__device__ __forceinline__ float len(float2 a) { return sqrtf(dot(a, a)); }
__device__ __forceinline__ float2 unit(float2 a) { return a * rsqrtf(dot(a, a) + 1e-12f); }
__device__ __forceinline__ float2 rot90(float2 a) { return make_float2(-a.y, a.x); }
__device__ __forceinline__ float clampf(float v, float a, float b) { return fminf(fmaxf(v, a), b); }
__device__ __forceinline__ float px(const Params& P, int l, float2 p) { return 255.f * tex2D<float>(P.tex[l], p.x, p.y); }
__device__ __forceinline__ float sumWarp(float v) { for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o); return v; }

// One atomicAdd per warp; returns this lane's slot (valid only if want).
__device__ __forceinline__ int warpAppend(bool want, int* counter) {
    unsigned m = __ballot_sync(~0u, want);
    if (!m) return 0;
    int lane = threadIdx.x & 31, lead = __ffs(m) - 1, base = 0;
    if (lane == lead) base = atomicAdd(counter, __popc(m));
    base = __shfl_sync(~0u, base, lead);
    return base + __popc(m & ((1u << lane) - 1));
}
#endif
}  // namespace dmgpu
