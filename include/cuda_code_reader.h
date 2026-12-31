// Public API: detection and decoding of DataMatrix, QR and linear codes on CUDA.
#pragma once
#include "dm_decoder.h"

#include <cstdint>
#include <memory>
#include <string_view>
#include <vector>

namespace cuda_code_reader {

using dm::Format;
using dm::formatBit;
using dm::kAllFormats;
using dm::kDefaultFormats;
using dm::kWeakFormats;
using dm::formatName;

struct Detection {
    dm::DecodeResult message;   // format, payload bytes, GS1 flag, RS statistics
    float quad[8];              // x,y of the corners. DataMatrix: L corner, end of columns arm, opposite corner, end of
                                // rows arm. QR: top left, top right, bottom right, bottom left. Linear: any order around it
    int rows, cols;             // modules; 1 x 0 for linear codes
    bool inverse, mirrored;
    float finder;               // finder/clock agreement, about 0..1
    Format format() const { return message.format; }
    std::string_view text() const { return message.text(); }
    const char* aim() const { return message.aim(); }  // "]d2" GS1, "]d1" otherwise
    void center(float& x, float& y) const {
        x = (quad[0] + quad[2] + quad[4] + quad[6]) / 4; y = (quad[1] + quad[3] + quad[5] + quad[7]) / 4;
    }
};

struct FrameStats { int seeds, refined, segments, edges, pairs, corners, candidates, emitted; double cpuDecodeUs; int scans, finders, qrGroups, qrGrids; double qrUs, linearUs, recoveryUs, smallUs; };

struct FrameResult {
    std::vector<Detection> codes;  // capacity is reserved once; no per-frame allocation
    FrameStats stats{};
};

struct StageTime { const char* name; double us; };

struct Candidate { float quad[8]; int sizeIdx; float finder; bool inverse; };
struct QrFinder { float x, y, moduleU, moduleV; int level; };
struct Segment { float ax, ay, bx, by, contrast; int level; };

// One context serves one image size. Every slot owns its image buffer, stream and CUDA graph, so
// two slots give overlapped (double-buffered) streaming. Not thread safe; use one per thread.
class PipelineContext {
public:
    PipelineContext(int width, int height, int slots = 2);
    ~PipelineContext();
    PipelineContext(const PipelineContext&) = delete;
    PipelineContext& operator=(const PipelineContext&) = delete;

    // Pinned write-combined staging image: write rows at hostPitch(); do not read from it.
    uint8_t* hostInput(int slot);
    int hostPitch() const;
    // Device image of a slot, for producers that already write to GPU memory.
    uint8_t* deviceInput(int slot);
    int devicePitch() const;

    // Frames with fewer than minCodes decoded codes get a second pass inside wait() that also finds codes with one
    // damaged finder arm (smeared, chipped, cut off). Default 1: only frames where nothing was read. 0 = off, which
    // keeps code-free clutter frames under 1 ms (up to about 5 ms with it on).
    void setRecovery(int minCodes);

    // Frames that still have fewer than minCodes decoded codes after that are searched for DataMatrix codes with modules
    // of about 1.6 - 4 px (10x10 .. 26x26), also white on dark and under glare or film. For a stack of boxes set both
    // this and setRecovery() to the number of codes expected. Default 1, 0 = off.
    void setSmallCodes(int minCodes);

    // Between frames the GPU would fall into a slow state, and the next frame then takes several milliseconds. A tiny
    // Direct3D job every periodMs of a pause keeps it awake (about 1 W more). On by default with 5 ms; 0 = off. Returns
    // false if it could not be started (not on Windows, or no Direct3D on this GPU).
    bool setKeepAwake(int periodMs);

    // Bits of formatBit(), kDefaultFormats at first: only these are searched for. Rebuilds the GPU graphs, so not while a frame is in flight.
    void setFormats(unsigned formats);

    void submitHost(int slot);    // async upload of hostInput + GPU stages
    void submitDevice(int slot);  // GPU stages on deviceInput as is
    const FrameResult& wait(int slot);

    // Convenience: copies a pageable image into the staging buffer, then submitHost + wait.
    const FrameResult& process(const uint8_t* img, int width, int height, int pitch);

    // Diagnostics. Runs the same kernels one at a time (outside the graph) between CUDA events.
    std::vector<StageTime> profile(int slot);
    double uploadOnly(int slot);  // us, CUDA events
    std::vector<Segment> debugSegments(int slot);
    std::vector<Candidate> debugCandidates(int slot);  // fitted grids handed to the CPU
    std::vector<Candidate> debugCorners(int slot);     // L corners before fitting (sizeIdx = -1)
    std::vector<Candidate> debugSmall(int slot, bool fits);  // small modules: corners (finder = leg contrast) or fitted grids
    std::vector<int> smallCounts(int slot);  // seeds, corners, picked, fits of the last pass
    std::vector<QrFinder> debugFinders(int slot);
    std::vector<uint8_t> debugLevel(int slot, int level, int& w, int& h);

private:
    struct Impl;
    std::unique_ptr<Impl> d;
};

}  // namespace cuda_code_reader
