// Types of stage 7 (DataMatrix codes with very small modules).
#pragma once
#include "common.cuh"

namespace dmgpu {

inline constexpr int kSmallSizes = 9, kSmallMaxN = 26;    // 10 x 10 ... 26 x 26, one data region; same order as dm::kSymbols
inline constexpr int kMaxSmallSeeds = 131072, kMaxSmallCorners = 16384;
inline constexpr int kMaxSmallFits = 128, kMaxSmallClimb = 128;                  // corners fitted, best first; up to two sizes each are kept
inline constexpr int kMaxSmallTried = 40;                  // fits decoded, best first
inline constexpr int kMaxSmallOut = 512;                   // grids returned per pass; the earliest one of a fit counts
inline constexpr int kSmallUnread = 1 << 20;
inline constexpr int kSmallLevels = 3;                     // numbers of erased codewords tried
inline constexpr int kMaxSmallDone = 96;
inline constexpr float kSmallMinSpread = 3.f;              // local spread of a code, grey levels
inline constexpr float kSmallMinTry = .36f;                // finder score worth decoding; the weakest read of the tuning set had .42
inline constexpr float kSmallMinFit = .30f;                // finder score: 1 = every finder module one local spread off the mean

struct SmallCorner { float2 p, u; float score; int len, pol; };          // the L's corner, unit direction of the left leg (upwards), leg length; pol 1: light marks
struct SmallFit { float2 c[4]; float score; int size, pol, read; };      // top left, top right, bottom right, bottom left
struct SmallCounters { int seeds, corners, kept, picked, fits, out, active, hyps; };
struct SmallSymbol { int nd, ne; uint16_t bit[8 * 80]; };                // module of every codeword bit, highest bit first
struct SmallTables { uint8_t ex[512], lg[256]; SmallSymbol sym[kSmallSizes]; };
// What the host asks of the decoder; copied to the device before each decoding pass.
struct SmallHint {
    int size;                                              // >= 0: only this size, with the known codewords
    int pol, round; float2 shape[4];                       // mean look of the codes read so far: top left, top right, bottom right, bottom left around the middle
    int16_t value[80];                                     // -1: unknown
    int done; float4 area[kMaxSmallDone];                  // codes read already: middle, half the size of the square to leave out
    int erase[kSmallSizes][kSmallLevels], maxErr[kSmallSizes][kSmallLevels];  // maxErr < 0: level not used
};
struct SmallOut { float quad[8]; uint8_t cw[80], erased[32]; int erasures, size, pol, trial, fit; float score; };  // size: 1 + index, 0 = nothing emitted

struct SmallParams {
    int bw, bh, cw, ch;                                    // 4 x 4 px blocks, 8 x 8 px cells
    int trials;                                            // shifted grids per fit
    cudaTextureObject_t norm; cudaSurfaceObject_t normSurf;
    float* mean; float* spread; float* blurred; float4* cells; float2* changes;
    SmallCounters* cnt; SmallCorner* seeds; SmallCorner* corners; int* active; uint32_t* kept; uint32_t* tiles; int tw, th; SmallCorner* picked; SmallFit* hyps; int* hypOrder; SmallFit* fits; int* order;
    const SmallTables* tables; SmallHint* hint;
    SmallOut* out; SmallCounters* outCnt;                  // mapped host memory
};
void launchSmallNorm(const Params&, const SmallParams&, cudaStream_t);
void launchSmallCells(const Params&, const SmallParams&, cudaStream_t);
void launchSmallSeeds(const Params&, const SmallParams&, cudaStream_t);
void launchSmallCorners(const Params&, const SmallParams&, cudaStream_t);
void launchSmallPick(const Params&, const SmallParams&, cudaStream_t);
void launchSmallClimb(const Params&, const SmallParams&, cudaStream_t);
void launchSmallFit(const Params&, const SmallParams&, cudaStream_t);
void launchSmallRank(const Params&, const SmallParams&, cudaStream_t);
void launchSmallGuided(const Params&, const SmallParams&, cudaStream_t);
void launchSmallRefit(const Params&, const SmallParams&, cudaStream_t);
void launchSmallDecodeMore(const Params&, const SmallParams&, cudaStream_t);
void launchSmallDecode(const Params&, const SmallParams&, cudaStream_t);

}  // namespace dmgpu
