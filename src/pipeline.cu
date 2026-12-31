// Buffers, texture binding, CUDA graph capture, streaming slots and host-side decoding.
#include "cuda_code_reader.h"
#include "keep_awake.h"
#include "kernels/common.cuh"
#include "kernels/small.cuh"
#include "anchor_codes.h"
#include "databar.h"
#include "pdf417.h"
#include "postal.h"
#include "maxicode.h"
#include "hanxin.h"
#include "dotcode.h"
#include "linear_decoder.h"
#include "qr_decoder.h"

#include <algorithm>
#include <atomic>
#include <emmintrin.h>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>

namespace cuda_code_reader {
using namespace dmgpu;

#define CU(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) throw std::runtime_error(std::string(#x " failed: ") + cudaGetErrorString(e_)); } while (0)

namespace {
struct Stage { const char* name; void (*run)(const Params&, cudaStream_t); };
const Stage kCommon[] = {{"1a pyramid", launchPyramid}, {"1b seeds+tensor", launchSeeds}};
const Stage kMatrix[] = {{"2a refine seeds", launchRefine},
    {"2b grow edges", launchGrow}, {"2c dedup", launchDedup},         {"2d corners", launchPairs},
    {"2e clock sides", launchClock}, {"3a size", launchSize}, {"3b fit+sample", launchFit}};

const Stage kLinear[] = {{"4a scan seeds", launchScanSeeds}, {"4b scan lines", launchScans}, {"4c signal", launchScansDone}, {"4d dense lines", launchDense}, {"4e signal", launchDenseDone}};
const Stage kQr[] = {{"5a finders", launchFinders}, {"5b groups", launchQrGroup}, {"5c QR fit+sample", launchQrFit}, {"5d single targets", launchAnchors}, {"5e signal", launchQrDone}};
constexpr unsigned kDmBit = dm::formatBit(dm::Format::DataMatrix), kQrBit = dm::formatBit(dm::Format::QRCode), kTargetBits = kQrBit | dm::kAnchorFormats | dm::formatBit(dm::Format::MaxiCode) | dm::formatBit(dm::Format::HanXin) | dm::formatBit(dm::Format::DotCode), kLinearBits = dm::kLinearFormats, kPairBits = dm::formatBit(dm::Format::DataBar) | dm::formatBit(dm::Format::DataBarExpanded);

struct SmallStage { const char* name; void (*run)(const Params&, const SmallParams&, cudaStream_t); };
const SmallStage kSmallFirst[] = {{"7a normalise", launchSmallNorm}, {"7b angle", launchSmallCells}, {"7c seeds", launchSmallSeeds}, {"7c corners", launchSmallCorners}, {"7c pick", launchSmallPick},
    {"7d sizes", launchSmallFit}, {"7d fit", launchSmallClimb}, {"7d rank", launchSmallRank}, {"7e decode", launchSmallDecode}};
// Once more with what the codes read tell about the others.
const SmallStage kSmallAgain[] = {{"7f same shape", launchSmallGuided}, {"7f pick", launchSmallPick}, {"7f fit", launchSmallRefit}, {"7f rank", launchSmallRank}, {"7f decode", launchSmallDecodeMore}};

// Second pass over the edges already on the device, only for frames with too few codes.
const Stage kRecovery[] = {{"R arms", launchArms}, {"R size", launchArmSize}, {"R fit+sample", launchFit}};

// Small modules: grids tried per fit (even), and the evidence a read needs. About 10^5 attempts per frame at 2^-40 each.
constexpr int kSmallTrials = 64;
constexpr int kSmallRounds = 3;       // searches with the shape of the codes already read
constexpr float kSmallEvidence = 40.f;
// Check codewords of all grids retried in a frame. A failed retry takes 4-5 us per check codeword.
constexpr int kRetryBudget = 120;
// Share of wrong border modules up to which a grid is worth a retry.
constexpr float kRetryBorder = .12f;
// Limits for the first, plain attempt. Decodable symbols of the tuning corpus stay below .112 border
// errors and above .52 finder score; checkerboards and text mostly do not.
constexpr float kFirstBorder = .15f, kFirstFinder = .45f;
// A code with one bad arm usually has bad modules next to it as well; the evidence rule still decides.
constexpr float kRecoveryBorder = .25f;
constexpr int kFirstBudget = 400;  // check codewords of failed first attempts per frame (about 1 us each)

struct Worker { dm::DecodeScratch scratch; uint8_t mods[dm::kMaxModules], conf[dm::kMaxModules], soft[dm::kQrMaxModules]; };
struct LinearRead { dm::LinearResult r; float ax, ay, bx, by, dx, dy, len, lo, hi, pad; int votes, addOnVotes; };  // a->b along the code, lo..hi across it

struct Slot {
    uint8_t* host = nullptr; bool fromHost = false;
    uint8_t* dev = nullptr;
    cudaArray_t arr[kLevels] = {};
    Params P{};
    cudaStream_t stream = nullptr, side[2] = {};  // side: only used to describe the parallel graph branches
    cudaGraph_t graph[5] = {};        // [0] image already on the device, [1] image in pinned host memory
    cudaGraphExec_t exec[5] = {};              // [2] recovery pass, [3] small modules, [4] their decoder once more with known codewords
    SmallParams S{}; cudaArray_t normArr = nullptr; SmallHint* hint = nullptr; SmallOut* small = nullptr; SmallCounters* smallCnt = nullptr;
    CandOut* cand = nullptr;
    uint8_t* pool = nullptr;
    Counters* cnt = nullptr;
    Finder* targets = nullptr; float4* dots = nullptr; QrOut* qr = nullptr; uint8_t* qrPool = nullptr;
    ScanOut* scan = nullptr; uint16_t* edges = nullptr;
    volatile int* done = nullptr;
    FrameResult result;
    std::vector<CandOut> lastCand;  // diagnostics
    std::vector<void*> devMem;
    template <class T> T* alloc(size_t n) { T* p; CU(cudaMalloc(&p, n * sizeof(T))); devMem.push_back(p); return p; }
};

bool insideQuad(const float* q, float x, float y) {
    int pos = 0, neg = 0;
    for (int i = 0; i < 4; ++i) {
        int j = (i + 1) & 3;
        float c = (q[2 * j] - q[2 * i]) * (y - q[2 * i + 1]) - (q[2 * j + 1] - q[2 * i + 1]) * (x - q[2 * i]);
        (c > 0 ? pos : neg)++;
    }
    return pos == 0 || neg == 0;
}
float quadArea(const float* q) {
    float a = 0;
    for (int i = 0; i < 4; ++i) { int j = (i + 1) & 3; a += q[2 * i] * q[2 * j + 1] - q[2 * j] * q[2 * i + 1]; }
    return std::fabs(a) * .5f;
}
}  // namespace

struct PipelineContext::Impl {
    int w, h, pitch = 0;
    std::vector<Slot> slots;
    Worker work;
    dm::DecodeResult tmp;
    FrameResult* result = nullptr;  // of the slot being decoded

    // The GPU only writes candidates it emits, so slots are marked empty again after each frame.
    static void clearOut(Slot& s) {
        for (int i = 0; i < kMaxCand; ++i) s.cand[i].sizeIdx = -1;
        for (int i = 0; i < kMaxQrOut; ++i) s.qr[i].dim = 0;
        for (int i = 0; i < kMaxTargets; ++i) s.targets[i].mu = 0;
        for (int i = 0; i < kMaxDots && s.dots[i].z != 0; ++i) s.dots[i].z = 0;
        for (int i = 0; i < kMaxScans + kMaxDenseOut; ++i) s.scan[i].n = 0;
        for (int i = 0; i < kMaxSmallOut; ++i) s.small[i].size = 0;
    }
    unsigned formats = kDefaultFormats;
    AnchorTables* anchors = nullptr;  // device memory
    void loadAnchors();
    std::vector<Stage> stages;
    std::vector<LinearRead> reads; std::vector<dm::PairSeen> pairs; std::vector<dm::PdfLine> pdf; std::vector<dm::PdfGroup> pdfGroups;  // pairs: pieces of DataBar symbols
    std::vector<ScanOut> scanCopy; std::vector<uint16_t> edgeCopy;
    void selectStages();
    void capture(Slot& s);
    void releaseGraphs(Slot& s) { for (int k = 0; k < 5; ++k) if (s.exec[k]) { cudaGraphExecDestroy(s.exec[k]); cudaGraphDestroy(s.graph[k]); s.exec[k] = nullptr; } }
    void decodeQrCodes(Slot& s);
    void decodeLinearCodes(Slot& s);
    void decodeStacked(Slot& s);
    void decodeTargets(Slot& s);
    const dm::GrayImage& image(Slot& s);
    std::vector<uint8_t> pixels; dm::GrayImage gray{}; bool haveImage = false;  // copy of the frame for types measured by the CPU
    bool covered(const float* q) const;
    void init(Slot& s);
    void run(Slot& s, bool host);
    void decode(Slot& s, bool recovery);
    std::unique_ptr<KeepAwake> awake;
    int recoverBelow = 1, smallBelow = 1;
    SmallTables* smallTables = nullptr;  // device memory
    void loadSmallTables(); void initSmall(Slot& s); void setHint(SmallHint& h, int size, const int16_t* known);
    void readSmall(Slot& s); void decodeSmall(Slot& s, const SmallHint& h);
    struct Words { int size; uint8_t cw[80]; float quad[8]; int pol; }; std::vector<SmallOut> smallCopy; std::vector<Words> words;  // corrected codewords of the small codes read
    bool strict = false;  // decoding the recovery pass
    bool tryDecode(const uint8_t* z, int idx, float finder, bool thorough);
    bool attempt(const uint8_t* z, int n, int idx, int shift, bool erasures, float finder);
};

void PipelineContext::Impl::loadAnchors() {
    std::vector<dm::LayoutPoint> pts; auto T = std::make_unique<AnchorTables>();
    static_assert(sizeof(dm::LayoutPoint) == sizeof(AnchorPoint) && sizeof T->layout / sizeof *T->layout == dm::kNumLayouts);
    for (int i = 0; i < dm::kNumLayouts; ++i) { const dm::Layout& L = dm::anchorLayout(i); T->layout[i] = {L.w, L.h, int(pts.size()), int(L.points.size()), L.ax, L.ay}; pts.insert(pts.end(), L.points.begin(), L.points.end()); }
    for (int i = 0; i < 32; ++i) { T->micro[i] = int16_t(dm::anchorLayoutOf(0, i)); T->microWord[i] = uint32_t(dm::anchorInfoWord(0, i)); }
    for (int i = 0; i < 64; ++i) { T->rmqr[i] = int16_t(dm::anchorLayoutOf(1, i)); T->rmqrWord[i] = uint32_t(dm::anchorInfoWord(1, i)); }
    for (int i = 0; i < 256; ++i) T->compactWord[i] = uint32_t(dm::anchorInfoWord(2, i));
    for (int i = 0; i < 65536; ++i) T->fullWord[i] = dm::anchorInfoWord(3, i);
    const size_t head = offsetof(AnchorTables, points);
    CU(cudaMalloc(&anchors, head + pts.size() * sizeof(AnchorPoint)));
    CU(cudaMemcpy(anchors, T.get(), head, cudaMemcpyHostToDevice)); CU(cudaMemcpy(reinterpret_cast<char*>(anchors) + head, pts.data(), pts.size() * sizeof(AnchorPoint), cudaMemcpyHostToDevice));
}

// ---- small modules (stage 7) ----
void PipelineContext::Impl::loadSmallTables() {
    auto T = std::make_unique<SmallTables>(); std::memset(T.get(), 0, sizeof *T);
    for (int i = 0, x = 1; i < 255; ++i) { T->ex[i] = T->ex[i + 255] = uint8_t(x); T->lg[x] = uint8_t(i); x <<= 1; if (x & 256) x ^= 0x12D; }
    T->ex[510] = 1; T->ex[511] = 2;
    for (int k = 0; k < kSmallSizes; ++k) {
        const dm::SymbolInfo& y = dm::kSymbols[k]; T->sym[k].nd = y.dataCw; T->sym[k].ne = y.eccCw;
        std::memcpy(T->sym[k].bit, dm::placementMap(k), (y.dataCw + y.eccCw) * 8 * sizeof(uint16_t));
    }
    CU(cudaMalloc(&smallTables, sizeof *T)); CU(cudaMemcpy(smallTables, T.get(), sizeof *T, cudaMemcpyHostToDevice));
}
void PipelineContext::Impl::initSmall(Slot& s) {
    SmallParams& S = s.S; S.bw = (w + 3) / 4; S.bh = (h + 3) / 4; S.cw = (w + 7) / 8; S.ch = (h + 7) / 8; S.trials = kSmallTrials; S.tables = smallTables;
    auto fmt = cudaCreateChannelDesc<signed char>(); CU(cudaMallocArray(&s.normArr, &fmt, S.bw * 4, h, cudaArraySurfaceLoadStore));
    cudaResourceDesc r{}; r.resType = cudaResourceTypeArray; r.res.array.array = s.normArr;
    cudaTextureDesc t{}; t.addressMode[0] = t.addressMode[1] = cudaAddressModeClamp; t.filterMode = cudaFilterModeLinear; t.readMode = cudaReadModeNormalizedFloat;
    CU(cudaCreateTextureObject(&S.norm, &r, &t, nullptr)); CU(cudaCreateSurfaceObject(&S.normSurf, &r));
    S.mean = s.alloc<float>(size_t(S.bw) * S.bh); S.spread = s.alloc<float>(size_t(S.bw) * S.bh); S.blurred = s.alloc<float>(size_t(S.bw) * S.bh); S.cells = s.alloc<float4>(size_t(S.cw) * S.ch); S.changes = s.alloc<float2>(size_t(S.cw) * S.ch);
    S.cnt = s.alloc<SmallCounters>(1); S.seeds = s.alloc<SmallCorner>(kMaxSmallSeeds); S.corners = s.alloc<SmallCorner>(kMaxSmallCorners); S.active = s.alloc<int>(size_t(S.cw) * S.ch); S.kept = s.alloc<uint32_t>(kMaxSmallCorners); S.tw = w / 16 + 1; S.th = h / 16 + 1; S.tiles = s.alloc<uint32_t>(size_t(8) * S.tw * S.th);
    S.picked = s.alloc<SmallCorner>(kMaxSmallFits); S.fits = s.alloc<SmallFit>(2 * kMaxSmallFits); S.hyps = s.alloc<SmallFit>(3 * kMaxSmallFits); S.hypOrder = s.alloc<int>(kMaxSmallClimb); S.order = s.alloc<int>(kMaxSmallTried); S.hint = s.alloc<SmallHint>(1);
    CU(cudaHostAlloc(&s.hint, sizeof(SmallHint), cudaHostAllocMapped));
    CU(cudaHostAlloc(&s.small, sizeof(SmallOut) * kMaxSmallOut, cudaHostAllocMapped)); CU(cudaHostGetDevicePointer((void**)&S.out, s.small, 0));
    CU(cudaHostAlloc(&s.smallCnt, sizeof(SmallCounters), cudaHostAllocMapped)); CU(cudaHostGetDevicePointer((void**)&S.outCnt, s.smallCnt, 0)); *s.smallCnt = {};
    setHint(*s.hint, -1, nullptr); words.reserve(256); smallCopy.reserve(kMaxSmallOut);
}
// How many wrong codewords each decoding attempt may correct: the rest must leave kSmallEvidence bits.
void PipelineContext::Impl::setHint(SmallHint& h, int size, const int16_t* known) {
    h.done = 0;
    if (result) for (const Detection& d : result->codes) if (h.done < kMaxSmallDone) { float x, y; d.center(x, y); h.area[h.done++] = make_float4(x, y, .42f * std::sqrt(quadArea(d.quad)), 0); }
    h.size = size; h.round = 0; h.pol = 0; std::memset(h.shape, 0, sizeof h.shape);
    for (int i = 0; i < 80; ++i) h.value[i] = known ? known[i] : int16_t(-1);
    for (int k = 0; k < kSmallSizes; ++k) {
        const int ne = dm::kSymbols[k].eccCw; int n = dm::kSymbols[k].dataCw + ne;
        if (k == size) for (int i = 0; i < 80; ++i) n -= h.value[i] >= 0;
        const int e[kSmallLevels] = {0, ne / 4, ne / 2};
        for (int l = 0; l < kSmallLevels; ++l) {
            int t = -1; while (t + 1 <= (ne - e[l]) / 2 && n > e[l] + t + 1 && dm::evidence(n, e[l], t + 1, ne) >= kSmallEvidence) ++t;
            h.erase[k][l] = e[l]; h.maxErr[k][l] = t;
        }
    }
}
void PipelineContext::Impl::decodeSmall(Slot& s, const SmallHint& h) {
    // Blocks finish in any order: take the earliest grid of each fit, the best fits first.
    const int n = std::min(s.smallCnt->out, kMaxSmallOut); int first[2 * kMaxSmallFits]; std::fill(std::begin(first), std::end(first), -1); smallCopy.clear();
    for (int i = 0; i < n; ++i) { const SmallOut& o = s.small[i]; if (o.size && (first[o.fit] < 0 || o.trial < s.small[first[o.fit]].trial)) first[o.fit] = i; }
    for (int i : first) if (i >= 0) smallCopy.push_back(s.small[i]);
    for (int i = 0; i < n; ++i) s.small[i].size = 0;
    std::sort(smallCopy.begin(), smallCopy.end(), [](const SmallOut& a, const SmallOut& b) { return a.score != b.score ? a.score > b.score : a.quad[1] != b.quad[1] ? a.quad[1] < b.quad[1] : a.quad[0] < b.quad[0]; });
    for (SmallOut& o : smallCopy) {
        if (!o.size) continue;
        const int k = o.size - 1; const float* c = o.quad;
        const float q[8] = {c[6], c[7], c[4], c[5], c[2], c[3], c[0], c[1]};
        if (covered(q) || !dm::decodeBlock(k, o.cw, o.erased, o.erasures, h.size == k ? h.value : nullptr, tmp) || tmp.evidenceBits < kSmallEvidence) continue;
        Words w{k}; std::memcpy(w.cw, o.cw, sizeof w.cw); std::memcpy(w.quad, o.quad, sizeof w.quad); w.pol = o.pol; words.push_back(w);
        result->codes.emplace_back(); Detection& d = result->codes.back(); d.message = tmp; std::memcpy(d.quad, q, sizeof q);
        d.rows = d.cols = dm::kSymbols[k].rows; d.inverse = o.pol > 0; d.mirrored = false; d.finder = std::min(1.f, o.score);
    }
}
void PipelineContext::Impl::readSmall(Slot& s) {
    words.clear(); setHint(*s.hint, -1, nullptr);
    CU(cudaGraphLaunch(s.exec[3], s.stream)); CU(cudaStreamSynchronize(s.stream));
    decodeSmall(s, *s.hint);
    // Codes of a stack of boxes have the same size and nearly the same shape, and differ in a few codewords only (serial
    // number). The others are looked for with that shape. What all codes read have in common is taken as known; a read must
    // still prove itself with its remaining codewords.
    size_t before = 0;
    for (int round = 1; round <= kSmallRounds && words.size() > before && (round == 1 || words.size() >= before + 2 || int(result->codes.size()) < smallBelow); ++round) {
        before = words.size();
        int count[kSmallSizes][2] = {}, k = 0, pol = 0; for (const Words& w : words) ++count[w.size][w.pol > 0];
        for (int i = 0; i < kSmallSizes; ++i) for (int p = 0; p < 2; ++p) if (count[i][p] > count[k][pol]) { k = i; pol = p; }
        int16_t known[80]; int same = 0, seen = 0; const int nd = dm::kSymbols[k].dataCw; SmallHint& h = *s.hint;
        for (int i = 0; i < 80; ++i) known[i] = -1;
        for (const Words& w : words) if (w.size == k) { for (int i = 0; i < nd; ++i) if (!seen) known[i] = w.cw[i]; else if (known[i] != w.cw[i]) known[i] = -1; ++seen; }
        for (int i = 0; i < nd; ++i) same += known[i] >= 0;
        setHint(h, k, seen >= 2 && same >= nd / 4 ? known : nullptr);
        h.round = round; h.pol = pol ? 1 : -1; int z = 0; float ux = 1, uy = 0; for (float2& c : h.shape) c = make_float2(0, 0);
        for (const Words& w : words) {
            if (w.size != k || (w.pol > 0) != (pol > 0)) continue;
            const float x = (w.quad[0] + w.quad[2] + w.quad[4] + w.quad[6]) / 4, y = (w.quad[1] + w.quad[3] + w.quad[5] + w.quad[7]) / 4;
            if (!z) { ux = w.quad[2] - w.quad[0]; uy = w.quad[3] - w.quad[1]; }
            // codes upside down count the other way round; those turned further are left to the general search
            const float g = ((w.quad[2] - w.quad[0]) * ux + (w.quad[3] - w.quad[1]) * uy) / (ux * ux + uy * uy); if (std::fabs(g) < .9f) continue;
            for (int j = 0; j < 4; ++j) { h.shape[j].x += (w.quad[2 * j] - x) * (g > 0 ? 1.f : -1.f); h.shape[j].y += (w.quad[2 * j + 1] - y) * (g > 0 ? 1.f : -1.f); }
            ++z;
        }
        for (float2& c : h.shape) c = make_float2(c.x / z, c.y / z);
        CU(cudaGraphLaunch(s.exec[4], s.stream)); CU(cudaStreamSynchronize(s.stream));
        decodeSmall(s, h);
    }
}

void PipelineContext::Impl::init(Slot& s) {
    CU(cudaStreamCreateWithFlags(&s.stream, cudaStreamNonBlocking));
    for (auto& st : s.side) CU(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    Params& P = s.P;
    size_t pit;
    CU(cudaMallocPitch((void**)&s.dev, &pit, w, h));
    CU(cudaMemset2D(s.dev, pit, 0, w, h));
    P.img = s.dev; P.pitch = pitch = int(pit);
    for (int l = 0; l < kLevels; ++l) {
        P.w[l] = w >> l; P.h[l] = h >> l;
        auto fmt = cudaCreateChannelDesc<unsigned char>();
        CU(cudaMallocArray(&s.arr[l], &fmt, (P.w[l] + 15) & ~15, P.h[l], l ? cudaArraySurfaceLoadStore : cudaArraySurfaceLoadStore | cudaArrayTextureGather));
        cudaResourceDesc r{}; r.resType = cudaResourceTypeArray; r.res.array.array = s.arr[l];
        cudaTextureDesc t{}; t.addressMode[0] = t.addressMode[1] = cudaAddressModeClamp;
        t.filterMode = cudaFilterModeLinear; t.readMode = cudaReadModeNormalizedFloat; t.normalizedCoords = 0;
        CU(cudaCreateTextureObject(&P.tex[l], &r, &t, nullptr));
        CU(cudaCreateSurfaceObject(&P.surf[l], &r));
        P.cx[l] = (P.w[l] + 63) / 64 * 8; P.cy[l] = (P.h[l] + 63) / 64 * 8;
        P.cell0[l + 1] = P.cell0[l] + P.cx[l] * P.cy[l];
        P.ex[l] = P.w[l] / kEndCell + 1; P.ey[l] = P.h[l] / kEndCell + 1;
        P.end0[l + 1] = P.end0[l] + P.ex[l] * P.ey[l];
    }
    CU(cudaHostAlloc(&s.host, size_t(pitch) * h, cudaHostAllocWriteCombined | cudaHostAllocMapped));
    CU(cudaHostGetDevicePointer((void**)&P.hostImg, s.host, 0));
    std::memset(s.host, 0, size_t(pitch) * h);
    P.cellJ = s.alloc<float4>(P.cell0[kLevels]);
    P.cnt = s.alloc<Counters>(1);
    P.seeds = s.alloc<Seed>(kMaxSeeds); P.refined = s.alloc<Seed>(kMaxRaw);
    P.raw = s.alloc<Seg>(kMaxRaw); P.segs = s.alloc<Seg>(kMaxSegs); P.auxClear = 2 * kHash + P.end0[kLevels] + kAuxHash; P.hash = s.alloc<uint32_t>(P.auxClear + 4); P.aux = P.hash + 2 * kHash + P.end0[kLevels];
    P.pairs = s.alloc<Pair>(kMaxPairs); P.lc = s.alloc<LCand>(kMaxArmL); P.fits = s.alloc<Fit>(kMaxArmL); P.head = reinterpret_cast<int*>(P.hash + 2 * kHash); P.next = s.alloc<int>(kMaxSegs);
    P.scratch = s.alloc<uint8_t>(size_t(kMaxCand) * 4 * dm::kMaxModules);
    // Results go straight to mapped, cacheable pinned memory: only what was written crosses PCIe.
    CU(cudaHostAlloc(&s.cand, sizeof(CandOut) * kMaxCand, cudaHostAllocMapped));
    CU(cudaHostAlloc(&s.pool, kPool, cudaHostAllocMapped));
    CU(cudaHostAlloc(&s.cnt, sizeof(Counters), cudaHostAllocMapped));
    CU(cudaHostGetDevicePointer((void**)&P.outCand, s.cand, 0));
    CU(cudaHostGetDevicePointer((void**)&P.outPool, s.pool, 0));
    CU(cudaHostGetDevicePointer((void**)&P.outCnt, s.cnt, 0));
    P.scans = s.alloc<Scan>(kMaxScans); P.dense = s.alloc<Scan>(kMaxDense); P.bundles = s.alloc<Bundle>(kMaxScans); P.strips = s.alloc<Strip>(kMaxStrips); P.finders = s.alloc<Finder>(kMaxFinders); P.unique = s.alloc<Finder>(kMaxUnique); P.qr = s.alloc<QrCand>(kMaxQr); P.bulls = s.alloc<Finder>(kMaxBulls);
    P.qrScratch = s.alloc<uint8_t>(size_t(kMaxQrOut) * 4 * kQrStride);
    CU(cudaHostAlloc(&s.scan, sizeof(ScanOut) * (kMaxScans + kMaxDenseOut), cudaHostAllocMapped)); CU(cudaHostGetDevicePointer((void**)&P.outScan, s.scan, 0));
    CU(cudaHostAlloc(&s.edges, sizeof(uint16_t) * kEdgePool, cudaHostAllocMapped)); CU(cudaHostGetDevicePointer((void**)&P.outEdges, s.edges, 0));
    CU(cudaHostAlloc(&s.qr, sizeof(QrOut) * kMaxQrOut, cudaHostAllocMapped)); CU(cudaHostGetDevicePointer((void**)&P.outQr, s.qr, 0));
    CU(cudaHostAlloc(&s.dots, sizeof(float4) * kMaxDots, cudaHostAllocMapped)); CU(cudaHostGetDevicePointer((void**)&P.outDots, s.dots, 0)); std::memset(s.dots, 0, sizeof(float4) * kMaxDots);
    CU(cudaHostAlloc(&s.targets, sizeof(Finder) * kMaxTargets, cudaHostAllocMapped)); CU(cudaHostGetDevicePointer((void**)&P.outTargets, s.targets, 0));
    CU(cudaHostAlloc(&s.qrPool, kPool, cudaHostAllocMapped)); CU(cudaHostGetDevicePointer((void**)&P.outQrPool, s.qrPool, 0));
    CU(cudaHostAlloc((void**)&s.done, 3 * sizeof(int), cudaHostAllocMapped)); CU(cudaHostGetDevicePointer((void**)&P.done, (void*)s.done, 0)); s.done[0] = s.done[1] = s.done[2] = 0;
    std::memset(s.cnt, 0, sizeof(Counters));
    s.result.codes.reserve(kMaxCand);
    initSmall(s);
    clearOut(s);
    capture(s);
}

void PipelineContext::Impl::selectStages() {
    stages.assign(std::begin(kCommon), std::end(kCommon));
    if (formats & kDmBit) stages.insert(stages.end(), std::begin(kMatrix), std::end(kMatrix));
    if (formats & kLinearBits) stages.insert(stages.end(), std::begin(kLinear), std::end(kLinear));
    if (formats & kTargetBits) stages.insert(stages.end(), std::begin(kQr), std::end(kQr));
}

// The three searches share only the first two stages. Each mostly waits for texture fetches, so they run side by side.
void PipelineContext::Impl::run(Slot& s, bool host) {
    (host ? launchPyramidHost : launchPyramid)(s.P, s.stream); launchSeeds(s.P, s.stream);
    struct Branch { unsigned bits; const Stage* a; const Stage* b; };
    const Branch all[3] = {{kDmBit, std::begin(kMatrix), std::end(kMatrix)}, {kTargetBits, std::begin(kQr), std::end(kQr)}, {kLinearBits, std::begin(kLinear), std::end(kLinear)}};
    cudaEvent_t fork, join; CU(cudaEventCreateWithFlags(&fork, cudaEventDisableTiming)); CU(cudaEventCreateWithFlags(&join, cudaEventDisableTiming));
    CU(cudaEventRecord(fork, s.stream));
    cudaStream_t used[3]; int n = 0;
    for (const Branch& b : all) if (formats & b.bits) {
        cudaStream_t st = n ? s.side[n - 1] : s.stream; used[n++] = st;
        if (st != s.stream) CU(cudaStreamWaitEvent(st, fork, 0));
        for (const Stage* k = b.a; k != b.b; ++k) k->run(s.P, st);
    }
    for (int i = 1; i < n; ++i) { CU(cudaEventRecord(join, used[i])); CU(cudaStreamWaitEvent(s.stream, join, 0)); }
    cudaEventDestroy(fork); cudaEventDestroy(join);
}

void PipelineContext::Impl::capture(Slot& s) {
    releaseGraphs(s);
    s.P.anchorKinds = !!(formats & dm::formatBit(dm::Format::MicroQRCode)) | !!(formats & dm::formatBit(dm::Format::RMQRCode)) << 1 | !!(formats & dm::formatBit(dm::Format::Aztec)) << 2 | !!(formats & dm::formatBit(dm::Format::MaxiCode)) << 3 | !!(formats & dm::formatBit(dm::Format::HanXin)) << 4 | !!(formats & dm::formatBit(dm::Format::DotCode)) << 5; s.P.anchors = anchors;
    s.P.stacked = !!(formats & dm::kStackedFormats);
    s.P.minScanEdges = formats & dm::formatBit(dm::Format::Pharmacode) ? 12 : formats & kPairBits ? 16 : 24;
    for (int k = 0; k < 5; ++k) {
        CU(cudaStreamBeginCapture(s.stream, cudaStreamCaptureModeThreadLocal));
        if (k < 2) run(s, k == 1); else if (k == 2) for (const Stage& st : kRecovery) st.run(s.P, s.stream);
        else { CU(cudaMemcpyAsync(s.S.hint, s.hint, sizeof(SmallHint), cudaMemcpyHostToDevice, s.stream)); if (k == 3) for (const SmallStage& st : kSmallFirst) st.run(s.P, s.S, s.stream); else for (const SmallStage& st : kSmallAgain) st.run(s.P, s.S, s.stream); }
        CU(cudaStreamEndCapture(s.stream, &s.graph[k]));
        CU(cudaGraphInstantiate(&s.exec[k], s.graph[k], 0));
    }
    CU(cudaGetLastError());
}

PipelineContext::PipelineContext(int width, int height, int slots) : d(new Impl) {
    if (width < 64 || height < 64 || width > 8000 || height > 8000) throw std::invalid_argument("image size must be 64..8000");
    cudaSetDeviceFlags(cudaDeviceScheduleSpin);  // no effect if the application already created a context
    d->w = width; d->h = height;
    d->slots.resize(std::max(1, slots));
    dm::decoderWarmup(); dm::qrWarmup();
    d->reads.reserve(kMaxScans); d->scanCopy.resize(kMaxScans + kMaxDenseOut); d->edgeCopy.resize(kEdgePool); d->selectStages();
    d->loadAnchors(); d->loadSmallTables();
    for (Slot& s : d->slots) d->init(s);
    setKeepAwake(5);
}

PipelineContext::~PipelineContext() {
    for (Slot& s : d->slots) cudaStreamSynchronize(s.stream);
    cudaFree(d->anchors); cudaFree(d->smallTables);
    for (Slot& s : d->slots) {
        cudaStreamSynchronize(s.stream);
        d->releaseGraphs(s); cudaStreamDestroy(s.stream); for (auto st : s.side) cudaStreamDestroy(st);
        for (int l = 0; l < kLevels; ++l) { cudaDestroyTextureObject(s.P.tex[l]); cudaDestroySurfaceObject(s.P.surf[l]); cudaFreeArray(s.arr[l]); }
        cudaDestroyTextureObject(s.S.norm); cudaDestroySurfaceObject(s.S.normSurf); cudaFreeArray(s.normArr); cudaFreeHost(s.hint); cudaFreeHost(s.small); cudaFreeHost(s.smallCnt);
        cudaFree(s.dev);
        for (void* p : s.devMem) cudaFree(p);
        cudaFreeHost(s.host); cudaFreeHost(s.cand); cudaFreeHost(s.pool); cudaFreeHost(s.cnt); cudaFreeHost(s.qr); cudaFreeHost(s.qrPool); cudaFreeHost(s.targets); cudaFreeHost(s.dots); cudaFreeHost(s.scan); cudaFreeHost(s.edges); cudaFreeHost((void*)s.done);
    }
}

uint8_t* PipelineContext::hostInput(int slot) { return d->slots[slot].host; }
uint8_t* PipelineContext::deviceInput(int slot) { return d->slots[slot].dev; }
int PipelineContext::hostPitch() const { return d->pitch; }
int PipelineContext::devicePitch() const { return d->pitch; }

void PipelineContext::submitHost(int slot) {
    if (d->awake) d->awake->frame();
    Slot& s = d->slots[slot]; s.done[0] = s.done[1] = s.done[2] = 0;
    static const bool dma = std::getenv("DM_DMA") != nullptr;  // separate DMA copy, for comparison
    if (dma) { CU(cudaMemcpyAsync(s.dev, s.host, size_t(d->pitch) * d->h, cudaMemcpyHostToDevice, s.stream)); submitDevice(slot); return; }
    s.fromHost = true; CU(cudaGraphLaunch(s.exec[1], s.stream));
    cudaStreamQuery(s.stream);
}
void PipelineContext::submitDevice(int slot) {
    if (d->awake) d->awake->frame();
    Slot& s = d->slots[slot]; s.done[0] = s.done[1] = s.done[2] = 0;
    s.fromHost = false; CU(cudaGraphLaunch(s.exec[0], s.stream));
    cudaStreamQuery(s.stream);  // nudges the WDDM command queue so work starts before wait()
}
const FrameResult& PipelineContext::wait(int slot) {
    Slot& s = d->slots[slot];
    s.result.codes.clear(); d->result = &s.result; d->haveImage = false; s.result.stats.qrUs = s.result.stats.linearUs = s.result.stats.recoveryUs = 0;
    // Barcodes and QR codes are usually ready before the DataMatrix search ends: they are decoded in the meantime.
    using Us = std::chrono::duration<double, std::micro>;
    bool todo[3] = {(d->formats & kLinearBits) != 0, (d->formats & kTargetBits) != 0, (d->formats & dm::kStackedFormats) != 0}; double early = 0;
    for (unsigned n = 0; todo[0] || todo[1] || todo[2]; ++n) {
        bool any = false;
        const bool idle = n % 64 == 63 && cudaStreamQuery(s.stream) != cudaErrorNotReady;  // finished or failed: do not rely on the flags
        for (int k = 0; k < 3; ++k) if (todo[k] && (s.done[k] || idle)) {
            if (idle) CU(cudaStreamSynchronize(s.stream));
            std::atomic_thread_fence(std::memory_order_acquire);
            const auto t = std::chrono::steady_clock::now(); if (k == 2) d->decodeStacked(s); else if (k) { d->decodeQrCodes(s); d->decodeTargets(s); } else d->decodeLinearCodes(s);
            const double us = Us(std::chrono::steady_clock::now() - t).count(); (k == 1 ? s.result.stats.qrUs : s.result.stats.linearUs) += us; early += us; todo[k] = false; any = true;
        }
        if (!any) _mm_pause();
    }
    CU(cudaStreamSynchronize(s.stream));
    auto t = std::chrono::steady_clock::now();
    d->decode(s, false);
    if (int(s.result.codes.size()) < d->recoverBelow && (d->formats & kDmBit)) {
        const auto r = std::chrono::steady_clock::now();
        CU(cudaGraphLaunch(s.exec[2], s.stream));
        CU(cudaStreamSynchronize(s.stream));
        d->decode(s, true);
        s.result.stats.recoveryUs = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - r).count();
    }
    if (int(s.result.codes.size()) < d->smallBelow && (d->formats & kDmBit)) {
        const auto r = std::chrono::steady_clock::now();
        d->readSmall(s);
        s.result.stats.smallUs = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - r).count();
    }
    s.result.stats.cpuDecodeUs = early + Us(std::chrono::steady_clock::now() - t).count();
    return s.result;
}
const FrameResult& PipelineContext::process(const uint8_t* img, int width, int height, int pitch) {
    if (width != d->w || height != d->h) throw std::invalid_argument("image size differs from the context");
    for (int y = 0; y < height; ++y) std::memcpy(hostInput(0) + size_t(y) * d->pitch, img + size_t(y) * pitch, width);
    submitHost(0);
    return wait(0);
}

bool PipelineContext::Impl::attempt(const uint8_t* z, int n, int idx, int shift, bool erasures, float finder) {
    // Weak finder patterns must be compensated by stronger evidence from the code itself.
    // A recovery read has only one finder arm; the weakest true one seen had 60 bits.
    const float need = strict ? 40.f : erasures ? 30.f : finder > .8f ? 16.f : 24.f;
    const int t = 128 + shift;
    uint8_t *mods = work.mods, *conf = work.conf;
    for (int i = 0; i < n; ++i) mods[i] = z[i] > t;
    if (erasures) for (int i = 0; i < n; ++i) conf[i] = uint8_t(std::min(255, 2 * std::abs(int(z[i]) - t)));
    const uint8_t* c = erasures ? conf : nullptr;
    for (int tr = 0; tr < (erasures ? 1 : 2); ++tr)
        if (dm::decodeModules(idx, mods, c, tr != 0, work.scratch, tmp) && tmp.padValid && tmp.evidenceBits >= need) return true;
    return false;
}

bool PipelineContext::Impl::tryDecode(const uint8_t* z, int idx, float finder, bool thorough) {
    const dm::SymbolInfo& S = dm::kSymbols[idx];
    const int R = S.rows, C = S.cols, n = R * C;
    uint8_t* soft = work.soft;
    if (!thorough) return attempt(z, n, idx, 0, false, finder);
    // Neighbour-compensated samples undo blur and print gain that shifts isolated modules.
    for (int r = 0; r < R; ++r) for (int c = 0; c < C; ++c) {
        const int i = r * C + c, v = z[i];
        int nb = (r ? z[i - C] : v) + (r < R - 1 ? z[i + C] : v) + (c ? z[i - 1] : v) + (c < C - 1 ? z[i + 1] : v);
        soft[i] = uint8_t(std::clamp(v + (4 * v - nb) / 8, 0, 255));
    }
    if (attempt(soft, n, idx, 0, false, finder)) return true;
    for (int sh : {-28, 28}) if (attempt(z, n, idx, sh, false, finder)) return true;
    return attempt(z, n, idx, 0, true, finder) || attempt(soft, n, idx, 0, true, finder);
}

bool PipelineContext::Impl::covered(const float* q) const {
    const float x = (q[0] + q[2] + q[4] + q[6]) / 4, y = (q[1] + q[3] + q[5] + q[7]) / 4;
    for (const Detection& d : result->codes) if (insideQuad(d.quad, x, y)) return true;
    return false;
}

void PipelineContext::Impl::decodeQrCodes(Slot& s) {
    if (!(formats & kTargetBits)) return;
    int order[kMaxQrOut], n = 0;
    for (int i = 0; i < kMaxQrOut; ++i) if (s.qr[i].dim && (s.qr[i].layout >= 0 || formats & kQrBit)) order[n++] = i;
    std::sort(order, order + n, [&](int a, int b) { if ((s.qr[a].layout < 0) != (s.qr[b].layout < 0)) return s.qr[a].layout < 0; return s.qr[a].score > s.qr[b].score; });
    int budget = 40000;  // modules sampled again with other thresholds
    for (int pass = 0; pass < 2; ++pass) for (int i = 0; i < n; ++i) {
        if (order[i] < 0) continue;
        const QrOut& q = s.qr[order[i]]; const uint8_t* z = s.qrPool + q.offset; const int D = q.dim, H = q.layout < 0 ? D : dm::anchorLayout(q.layout).h;
        if (covered(q.quad)) { order[i] = -1; continue; }
        auto good = [&](const uint8_t* v, int shift) { budget -= pass * D * H; if (q.layout >= 0) return dm::decodeAnchor(v, q.layout, q.info, shift, q.score, tmp); return dm::decodeQr(v, D, shift, tmp) && tmp.evidenceBits >= (tmp.padValid ? 24.f : 40.f); };
        bool ok;
        if (!pass) ok = good(z, 0);
        else {
            if (budget <= 0) break;
            uint8_t* soft = work.soft;  // see tryDecode
            for (int r = 0; r < H; ++r) for (int c = 0; c < D; ++c) {
                const int k = r * D + c, v = z[k], nb = (r ? z[k - D] : v) + (r < H - 1 ? z[k + D] : v) + (c ? z[k - 1] : v) + (c < D - 1 ? z[k + 1] : v);
                soft[k] = uint8_t(std::clamp(v + (4 * v - nb) / 8, 0, 255));
            }
            ok = good(soft, 0) || good(z, -28) || good(z, 28);
        }
        if (!ok) continue;
        order[i] = -1;
        result->codes.emplace_back(); Detection& d = result->codes.back();
        d.message = tmp; std::memcpy(d.quad, q.quad, sizeof d.quad); d.rows = H; d.cols = D; d.inverse = q.inverse != 0; d.mirrored = tmp.mirrored; d.finder = q.score;
    }
}

// The staging buffer is write-combined memory: normal reads from it are very slow, streaming loads are not.
const dm::GrayImage& PipelineContext::Impl::image(Slot& s) {
    if (haveImage) return gray;
    const size_t bytes = size_t(pitch) * h; pixels.resize(bytes + 32);
    uint8_t* to = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(pixels.data()) + 31) & ~uintptr_t(31));
    if (s.fromHost) for (size_t i = 0; i < bytes; i += 32) _mm256_store_si256(reinterpret_cast<__m256i*>(to + i), _mm256_stream_load_si256(reinterpret_cast<const __m256i*>(s.host + i)));
    else CU(cudaMemcpy(to, s.dev, bytes, cudaMemcpyDeviceToHost));
    gray = {to, w, h, pitch}; haveImage = true; return gray;
}

// Types whose target the GPU finds and whose modules are read here.
void PipelineContext::Impl::decodeTargets(Slot& s) {
    if (formats & dm::formatBit(dm::Format::DotCode)) {
        std::vector<dm::Dot> dots; std::vector<dm::DotCodeResult> found; for (int i = 0; i < kMaxDots && s.dots[i].z != 0; ++i) dots.push_back({s.dots[i].x, s.dots[i].y, std::fabs(s.dots[i].z), s.dots[i].z < 0});
        dm::findDotCodes([&]() -> const dm::GrayImage& { return image(s); }, dots, found);
        for (const dm::DotCodeResult& f : found) {
            if (covered(f.quad)) continue;
            Detection d; d.message = f.message; std::memcpy(d.quad, f.quad, sizeof d.quad); d.rows = f.height; d.cols = f.width; d.inverse = f.inverse; d.mirrored = f.message.mirrored; d.finder = 1; result->codes.push_back(d);
        }
    }
    if (!(formats & (dm::formatBit(dm::Format::MaxiCode) | dm::formatBit(dm::Format::HanXin)))) return;
    std::vector<dm::HanXinCorner> corners;
    for (int i = 0; i < kMaxTargets; ++i) {
        const Finder& f = s.targets[i]; if (f.mu <= 0) continue;
        if (f.kind == 1) { bool twice = false; for (const auto& c : corners) twice |= std::hypot(c.x - f.c.x, c.y - f.c.y) < c.module; dm::HanXinCorner c{f.c.x, f.c.y, f.u.x, f.u.y, std::sqrt(f.mu * f.mv), f.pol < 0}; if (!twice && dm::alignHanXin(image(s), c)) corners.push_back(c); continue; }
        bool known = false; for (const Detection& d : result->codes) known |= insideQuad(d.quad, f.c.x, f.c.y);
        for (int j = 0; j < i; ++j) known |= s.targets[j].pol == f.pol && std::hypot(f.c.x - s.targets[j].c.x, f.c.y - s.targets[j].c.y) < .3f * f.mu && std::fabs(s.targets[j].mu * s.targets[j].mv / (f.mu * f.mv) - 1) < .15f;  // tried already
        if (known) continue;
        Detection d; if (!dm::decodeMaxiCode(image(s), f.c.x, f.c.y, std::sqrt(f.mu * f.mv), f.pol < 0, tmp, d.quad)) continue;
        d.message = tmp; d.rows = 33; d.cols = 30; d.inverse = f.pol < 0; d.mirrored = false; d.finder = 1; result->codes.push_back(d);
    }
    auto hx = std::make_unique<dm::HanXinResult>();
    while (corners.size() >= 3 && dm::findHanXin(image(s), corners, *hx)) {
        if (covered(hx->quad)) continue;
        Detection d; d.message = hx->message; std::memcpy(d.quad, hx->quad, sizeof d.quad); d.rows = d.cols = hx->size; d.inverse = hx->inverse; d.mirrored = hx->mirrored; d.finder = 1; result->codes.push_back(d);
    }
}

// PDF417 and MicroPDF417, from the dense lines.
void PipelineContext::Impl::decodeStacked(Slot& s) {
    const int nd = std::min(s.cnt->denseOut, kMaxDenseOut), ns = std::min(s.cnt->scans, kMaxScans); if (!nd) return;
    pdf.clear(); float e[kMaxScanEdges]; int lo = kEdgePool, hi = 0;
    std::memcpy(scanCopy.data(), s.scan + kMaxScans, nd * sizeof(ScanOut)); std::memcpy(scanCopy.data() + nd, s.scan, ns * sizeof(ScanOut));
    for (int i = 0; i < nd + ns; ++i) if (scanCopy[i].n) { lo = std::min(lo, scanCopy[i].offset); hi = std::max(hi, scanCopy[i].offset + scanCopy[i].n); }
    if (hi > lo) std::memcpy(edgeCopy.data() + lo, s.edges + lo, (hi - lo) * sizeof(uint16_t));
    for (int i = 0; i < nd + ns && pdf.size() < 4000; ++i) {
        const ScanOut& o = scanCopy[i]; if (!o.n || !o.words) continue;
        for (int k = 0; k < o.n; ++k) e[k] = edgeCopy[o.offset + k];
        dm::addPdfLines(pdf, e, o.n, o.firstDark != 0, o.ox, o.oy, o.dx, o.dy, formats, o.words >> 1, i < nd);
    }
    dm::groupPdf(pdf, pdfGroups); dm::PdfResult b{&tmp}; auto& codes = result->codes;
    for (dm::PdfGroup& g : pdfGroups) {
        if (!dm::decodePdf(pdf, pdfGroups, g, b)) continue;
        // Its error correction leaves no doubt, so whatever a single row looked like as a linear code goes.
        codes.erase(std::remove_if(codes.begin(), codes.end(), [&](const Detection& d) { float x, y; d.center(x, y); return (kLinearBits & ~dm::kStackedFormats & dm::formatBit(d.message.format)) && insideQuad(b.quad, x, y); }), codes.end());
        if (covered(b.quad)) continue;
        codes.emplace_back(); Detection& d = codes.back();
        d.message = tmp; std::memcpy(d.quad, b.quad, sizeof d.quad); d.rows = b.rows; d.cols = b.cols; d.inverse = b.inverse; d.mirrored = false; d.finder = 1;
    }
}

void PipelineContext::Impl::decodeLinearCodes(Slot& s) {
    if (!(formats & kLinearBits & ~dm::kStackedFormats)) return;
    reads.clear(); pairs.clear();
    float e[kMaxScanEdges]; dm::LinearResult r[4];
    // Freshly written by the GPU, so nothing is cached: one block copy is much faster than scattered reads.
    const int ns = std::min(s.cnt->scans, kMaxScans); int ne = 0;
    std::memcpy(scanCopy.data(), s.scan, ns * sizeof(ScanOut));
    for (int i = 0; i < ns; ++i) if (scanCopy[i].n) ne = std::max(ne, scanCopy[i].offset + scanCopy[i].n);
    std::memcpy(edgeCopy.data(), s.edges, ne * sizeof(uint16_t));
    for (int i = 0; i < ns; ++i) {
        const ScanOut& o = scanCopy[i];
        if (!o.n) continue;
        const uint16_t* E = edgeCopy.data() + o.offset; const float L = std::sqrt(o.dx * o.dx + o.dy * o.dy);
        // A line across a barcode that already has its votes only extends it: same ends, same number of edges.
        bool known = false;
        for (LinearRead& t : reads) {
            if (t.votes < 2) continue;
            const float c = (o.dx * t.dx + o.dy * t.dy) / L; if (std::fabs(c) < .996f) continue;
            const float mx = .5f * (t.ax + t.bx) - o.ox, my = .5f * (t.ay + t.by) - o.oy, mid = (mx * o.dx + my * o.dy) / (L * L), half = .5f * t.len / L;
            const float v = -(o.ox + o.dx * mid - .5f * (t.ax + t.bx)) * t.dy + (o.oy + o.dy * mid - .5f * (t.ay + t.by)) * t.dx;
            const float gap = v < t.lo ? t.lo - v : v > t.hi ? v - t.hi : 0; if (gap > std::max(60.f, .3f * t.len)) continue;
            const float tol = .02f * half + 2.f / L; const int n = t.r.last - t.r.first;
            const uint16_t* a = std::lower_bound(E, E + o.n, uint16_t(std::clamp(mid - half - tol, 0.f, 65535.f)));
            // digits of an add-on may follow; keep reading until two lines agree on them
            const bool retail = t.r.format == dm::Format::EAN13 || t.r.format == dm::Format::EAN8 || t.r.format == dm::Format::UPCE;
            if (retail && t.addOnVotes < 2 && ((a > E && a - E >= 14 && a[0] - a[-1] < .3f * (a[n] - a[0])) || (a + n + 14 < E + o.n && a[n + 1] - a[n] < .3f * (a[n] - a[0])))) continue;
            if (a + n >= E + o.n || std::fabs(*a - (mid - half)) > tol || std::fabs(a[n] - (mid + half)) > tol) continue;
            ++t.votes; t.lo = std::min(t.lo, v); t.hi = std::max(t.hi, v); known = true; break;
        }
        if (known) continue;
        for (int k = 0; k < o.n; ++k) e[k] = E[k];
        if (formats & kPairBits) {
            dm::BarPair p[64]; const int n = dm::findBarPairs(e, o.n, o.firstDark != 0, p, 64);
            for (int j = 0; j < n; ++j) {
                if (pairs.size() >= 4000) break;
                const float a = e[p[j].first], b = e[p[j].last], c = .5f * (a + b), f = (b > a ? 1.f : -1.f) / L;
                dm::addBarPair(pairs, {p[j], o.ox + o.dx * c, o.oy + o.dy * c, o.dx * f, o.dy * f, std::fabs(b - a) * L, p[j].module * L, 0, 0, 1});
            }
        }
        {
            const int n = dm::decodeLinear(e, o.n, o.firstDark != 0, formats, r, 4, o.dx > .02f * L || (o.dx > -.02f * L && o.dy > 0));
            for (int j = 0; j < n; ++j) {
                LinearRead q{r[j]}; const float a = e[r[j].first], b = e[r[j].last];
                q.ax = o.ox + o.dx * a; q.ay = o.oy + o.dy * a; q.bx = o.ox + o.dx * b; q.by = o.oy + o.dy * b; q.len = (b - a) * L; q.dx = o.dx / L; q.dy = o.dy / L; q.pad = o.height * .5f; q.lo = q.hi = 0; q.votes = 1; q.addOnVotes = q.r.addOn[0] != 0;
                bool merged = false;
                for (LinearRead& t : reads) {  // same text on a parallel line close by: same barcode
                    if (t.r.format != q.r.format || t.r.view() != q.r.view()) continue;
                    const float mx = .5f * (q.ax + q.bx - t.ax - t.bx), my = .5f * (q.ay + q.by - t.ay - t.by), u = mx * t.dx + my * t.dy, v = -mx * t.dy + my * t.dx;
                    const float gap = v < t.lo ? t.lo - v : v > t.hi ? v - t.hi : 0;
                    if (std::fabs(u) > .3f * t.len || gap > std::max(60.f, .3f * t.len)) continue;
                    if (q.addOnVotes) { if (!t.addOnVotes) std::memcpy(t.r.addOn, q.r.addOn, sizeof t.r.addOn); t.addOnVotes += !std::strcmp(t.r.addOn, q.r.addOn); }
                    if (v < t.lo - 3 || v > t.hi + 3) ++t.votes;
                    t.lo = std::min(t.lo, v); t.hi = std::max(t.hi, v); t.pad = std::max(t.pad, q.pad); merged = true; break;
                }
                if (!merged) reads.push_back(q);
            }
        }
    }
    if (formats & dm::kPostalFormats) {
        struct Mail { dm::DecodeResult m; float quad[8]; bool inverse; int votes; }; std::vector<Mail> mail;
        for (int i = 0; i < ns; ++i) {
            const ScanOut& o = scanCopy[i]; if (o.n < 24) continue;
            { const float m = .5f * (edgeCopy[o.offset] + edgeCopy[o.offset + o.n - 1]); bool known = false; for (const Mail& t : mail) known |= t.votes >= 2 && insideQuad(t.quad, o.ox + o.dx * m, o.oy + o.dy * m); if (known) continue; }
            for (int k = 0; k < o.n; ++k) e[k] = edgeCopy[o.offset + k];
            const float f = o.dx < 0 ? -1.f : 1.f; if (f < 0) { std::reverse(e, e + o.n); for (int k = 0; k < o.n; ++k) e[k] = -e[k]; }  // left to right
            Mail q{}; if (!dm::decodePostal([&]() -> const dm::GrayImage& { return image(s); }, e, o.n, (o.firstDark != 0) != (f < 0 && !(o.n & 1)) , o.ox, o.oy, o.dx * f, o.dy * f, formats, q.m, q.quad, q.inverse)) continue;
            q.votes = 1; bool merged = false; const float x = (q.quad[0] + q.quad[4]) / 2, y = (q.quad[1] + q.quad[5]) / 2;
            for (Mail& t : mail) if (t.m.format == q.m.format && t.m.text() == q.m.text() && insideQuad(t.quad, x, y)) { ++t.votes; merged = true; break; }
            if (!merged) mail.push_back(q);
        }
        std::stable_sort(mail.begin(), mail.end(), [](const Mail& a, const Mail& b) { return a.votes > b.votes; });
        for (const Mail& t : mail) {
            // KIX has no check of its own.
            const bool sure = t.m.format != dm::Format::RoyalMail;
            if ((!sure && t.votes < 2) || covered(t.quad)) continue;
            Detection d; d.message = t.m; std::memcpy(d.quad, t.quad, sizeof d.quad); d.rows = 1; d.cols = 0; d.inverse = t.inverse; d.mirrored = false; d.finder = 1; result->codes.push_back(d);
        }
    }
    for (dm::DataBarResult b; !pairs.empty() && dm::assembleDataBar(pairs, formats, b);) {
        if (covered(b.quad)) continue;
        Detection d; std::memcpy(d.quad, b.quad, sizeof d.quad); std::memcpy(d.message.payload, b.r.text, b.r.len);
        d.message.payloadLen = b.r.len; d.message.format = b.r.format; d.message.isGs1 = true; d.rows = 1; d.cols = 0; d.inverse = b.r.inverse; d.mirrored = false; d.finder = 1;
        result->codes.push_back(d);
    }
    std::sort(reads.begin(), reads.end(), [](const LinearRead& a, const LinearRead& b) { const bool wa = dm::kWeakFormats & dm::formatBit(a.r.format), wb = dm::kWeakFormats & dm::formatBit(b.r.format); if (wa != wb) return wb; return a.votes != b.votes ? a.votes > b.votes : a.len > b.len; });
    auto enough = [](const LinearRead& t) {
        return t.votes >= (t.r.format == dm::Format::Pharmacode ? 4 : t.r.format == dm::Format::UPCE || (dm::kWeakFormats & dm::formatBit(t.r.format)) ? 3 : 2) ||
            // One line is enough only for a clean Code 128: the other checks are too weak on their own.
            (t.r.format == dm::Format::Code128 && t.r.error < .35f && t.r.len >= 3);
    };
    // Glare can wipe out one end of a code; without a check the rest looks complete. A longer read on the same bars wins.
    auto fragment = [&](const LinearRead& t) {
        if (!(dm::kWeakFormats & dm::formatBit(t.r.format))) return false;
        for (const LinearRead& o : reads) if (&o != &t && enough(o) && o.len > 1.05f * t.len && std::fabs(o.dx * t.dx + o.dy * t.dy) > .97f) {
            const float mx = .5f * (t.ax + t.bx - o.ax - o.bx), my = .5f * (t.ay + t.by - o.ay - o.by), u = mx * o.dx + my * o.dy, v = -mx * o.dy + my * o.dx;
            if (std::fabs(u) < .5f * o.len && v > o.lo - .5f * o.len && v < o.hi + .5f * o.len) return true;
        }
        return false;
    };
    for (const LinearRead& t : reads) {
        if (!enough(t) || fragment(t)) continue;
        Detection d; const float nx = -t.dy, ny = t.dx, lo = t.lo - t.pad, hi = t.hi + t.pad;
        const float q[8] = {t.ax + nx * lo, t.ay + ny * lo, t.bx + nx * lo, t.by + ny * lo, t.bx + nx * hi, t.by + ny * hi, t.ax + nx * hi, t.ay + ny * hi};
        bool again = covered(q);  // or a second piece of a barcode that something lies across
        for (const Detection& o : result->codes) if (o.message.format == t.r.format && o.text() == t.r.view()) { float x, y; o.center(x, y); again |= std::hypot(x - .5f * (t.ax + t.bx), y - .5f * (t.ay + t.by)) < .5f * t.len; }
        if (again) continue;
        std::memcpy(d.quad, q, sizeof q); std::memcpy(d.message.payload, t.r.text, t.r.len);
        d.message.payloadLen = t.r.len; d.message.format = t.r.format; d.message.isGs1 = t.r.gs1; if (t.addOnVotes >= 2) std::memcpy(d.message.addOn, t.r.addOn, sizeof t.r.addOn); d.rows = 1; d.cols = 0; d.inverse = t.r.inverse; d.mirrored = false; d.finder = 1;
        result->codes.push_back(d);
    }
}

void PipelineContext::Impl::decode(Slot& s, bool recovery) {
    result = &s.result;
    FrameResult& R = s.result;
    strict = recovery;
    int order[kMaxCand], n = 0;
    float key[kMaxCand];
    for (int i = 0; i < kMaxCand; ++i) {
        const CandOut& c = s.cand[i];
        if (c.sizeIdx < 0) continue;
        key[i] = c.finder * std::sqrt(quadArea(c.quad));  // big symbols first: their inner regions look like small ones
        order[n++] = i;
    }
    R.stats = {s.cnt->seeds, s.cnt->refined, s.cnt->raw, s.cnt->segs, s.cnt->pairs, s.cnt->lc, n, int(0), 0, s.cnt->scans, s.cnt->unique, s.cnt->qr, 0, R.stats.qrUs, R.stats.linearUs, R.stats.recoveryUs, 0};
    for (int i = 0; i < kMaxQrOut; ++i) R.stats.qrGrids += s.qr[i].dim > 0;
    std::sort(order, order + n, [&](int a, int b) { return key[a] > key[b]; });
    // Share of border modules (solid L, alternating clocks) that read wrong in the sampled grid.
    float bad[kMaxCand] = {};
    auto borderErrors = [](const uint8_t* z, int idx, int miss) {
        const int H = dm::kSymbols[idx].rows, W = dm::kSymbols[idx].cols; int bad = 0, n = 2 * (H + W);
        for (int c = 0; c < W; ++c) bad += (miss != 1 && z[(H - 1) * W + c] <= 128) + ((z[c] > 128) != !(c & 1));
        for (int r = 0; r < H; ++r) bad += (miss != 2 && z[r * W] <= 128) + ((z[r * W + W - 1] > 128) != ((r & 1) != 0));
        n -= miss == 1 ? W : miss == 2 ? H : 0;  // a damaged arm is not held against the grid
        return float(bad) / float(n);
    };
    // A frame that overflowed the corner lists is dense clutter and has already used its GPU time.
    int budget = s.cnt->pairs > kMaxPairs || s.cnt->lc > kMaxL ? 0 : kRetryBudget, firstBudget = kFirstBudget;
    int retry[kMaxCand];
    for (int pass = 0; pass < 2; ++pass) {  // one cheap attempt for everything before the expensive retries
        if (pass) {  // cleanest borders first, so that the budget is spent on the likely symbols
            for (int i = 0; i < n; ++i) retry[i] = i;
            std::sort(retry, retry + n, [&](int a, int b) { return bad[a] != bad[b] ? bad[a] < bad[b] : a < b; });
        }
        for (int i = 0; i < n; ++i) {
            const int k = pass ? retry[i] : i;
            if (order[k] < 0) continue;
            const CandOut& c = s.cand[order[k]];
            const uint8_t* z = s.pool + c.offset;
            if (covered(c.quad)) { order[k] = -1; continue; }
            if (!pass) bad[k] = borderErrors(z, c.sizeIdx, c.miss);
            if (bad[k] > (recovery ? kRecoveryBorder : pass ? kRetryBorder : kFirstBorder) || c.finder < kFirstFinder) { order[k] = -1; continue; }
            if (pass) {
                const dm::SymbolInfo& S = dm::kSymbols[c.sizeIdx];
                if (budget <= 0) break;
                budget -= S.eccPerBlock;
            } else if (firstBudget <= 0) continue;
            if (!tryDecode(z, c.sizeIdx, c.finder, pass == 1)) {
                if (!pass) firstBudget -= dm::kSymbols[c.sizeIdx].eccPerBlock;
                continue;
            }
            order[k] = -1;
            R.codes.emplace_back();
            Detection& d = R.codes.back();
            d.message = tmp;
            std::memcpy(d.quad, c.quad, sizeof d.quad);
            d.rows = dm::kSymbols[c.sizeIdx].rows; d.cols = dm::kSymbols[c.sizeIdx].cols;
            d.inverse = c.inverse != 0; d.mirrored = tmp.mirrored || c.swapped; d.finder = c.finder;
        }
    }
    R.stats.emitted = int(R.codes.size());
    s.lastCand.assign(s.cand, s.cand + kMaxCand);
    clearOut(s);
}

void PipelineContext::setRecovery(int minCodes) { d->recoverBelow = minCodes; }
bool PipelineContext::setKeepAwake(int periodMs) {
    d->awake.reset(); if (periodMs <= 0) return true;
    int dev = 0; cudaDeviceProp p; CU(cudaGetDevice(&dev)); CU(cudaGetDeviceProperties(&p, dev));
    d->awake = std::make_unique<KeepAwake>(p.luid, periodMs); if (!d->awake->active()) d->awake.reset();
    return d->awake != nullptr;
}
void PipelineContext::setSmallCodes(int minCodes) { d->smallBelow = minCodes; }
void PipelineContext::setFormats(unsigned formats) {
    if (!(formats & kAllFormats)) throw std::invalid_argument("no format selected");
    d->formats = formats & kAllFormats; d->selectStages();
    for (Slot& s : d->slots) { CU(cudaStreamSynchronize(s.stream)); Impl::clearOut(s); std::memset(s.cnt, 0, sizeof(Counters)); d->capture(s); }
}

std::vector<StageTime> PipelineContext::profile(int slot) {
    Slot& s = d->slots[slot];
    const std::vector<Stage>& kStages = d->stages; const int N = int(kStages.size());
    std::vector<cudaEvent_t> ev(N + 1);
    for (auto& e : ev) CU(cudaEventCreate(&e));
    if (s.fromHost) CU(cudaMemcpyAsync(s.dev, s.host, size_t(d->pitch) * d->h, cudaMemcpyHostToDevice, s.stream));
    CU(cudaEventRecord(ev[0], s.stream));
    for (int i = 0; i < N; ++i) { kStages[i].run(s.P, s.stream); CU(cudaEventRecord(ev[i + 1], s.stream)); }
    CU(cudaStreamSynchronize(s.stream));
    std::vector<StageTime> v;
    if (d->formats & kDmBit) {  // the search for small modules, with the shapes found in the last frame
        SmallHint first; d->setHint(first, -1, nullptr); CU(cudaMemcpy(s.S.hint, &first, sizeof first, cudaMemcpyHostToDevice)); cudaEvent_t a, b; CU(cudaEventCreate(&a)); CU(cudaEventCreate(&b));
        auto time = [&](const SmallStage& st) { CU(cudaEventRecord(a, s.stream)); st.run(s.P, s.S, s.stream); CU(cudaEventRecord(b, s.stream)); CU(cudaStreamSynchronize(s.stream)); float ms; CU(cudaEventElapsedTime(&ms, a, b)); v.push_back({st.name, ms * 1e3}); };
        for (const SmallStage& st : kSmallFirst) time(st);
        CU(cudaMemcpy(s.S.hint, s.hint, sizeof(SmallHint), cudaMemcpyHostToDevice)); if (s.hint->size >= 0) for (const SmallStage& st : kSmallAgain) time(st);
        cudaEventDestroy(a); cudaEventDestroy(b);
    }
    for (int i = 0; i < N; ++i) { float ms; CU(cudaEventElapsedTime(&ms, ev[i], ev[i + 1])); v.push_back({kStages[i].name, ms * 1e3}); }
    for (auto& e : ev) cudaEventDestroy(e);
    Impl::clearOut(s);
    return v;
}
double PipelineContext::uploadOnly(int slot) {
    Slot& s = d->slots[slot];
    cudaEvent_t a, b; CU(cudaEventCreate(&a)); CU(cudaEventCreate(&b));
    CU(cudaEventRecord(a, s.stream));
    CU(cudaMemcpyAsync(s.dev, s.host, size_t(d->pitch) * d->h, cudaMemcpyHostToDevice, s.stream));
    CU(cudaEventRecord(b, s.stream));
    CU(cudaStreamSynchronize(s.stream));
    float ms; CU(cudaEventElapsedTime(&ms, a, b)); cudaEventDestroy(a); cudaEventDestroy(b);
    return ms * 1e3;
}
std::vector<Segment> PipelineContext::debugSegments(int slot) {
    Slot& s = d->slots[slot]; int n = std::min(s.cnt->segs, kMaxSegs);
    std::vector<Seg> g(n); std::vector<Segment> v;
    if (n) CU(cudaMemcpy(g.data(), s.P.segs, n * sizeof(Seg), cudaMemcpyDeviceToHost));
    for (auto& e : g) { float f = float(1 << e.level); v.push_back({e.ax * f, e.ay * f, e.bx * f, e.by * f, e.contrast, e.level}); }
    return v;
}
std::vector<Candidate> PipelineContext::debugCandidates(int slot) {
    std::vector<Candidate> v;
    for (const CandOut& o : d->slots[slot].lastCand)
        if (o.sizeIdx >= 0) { Candidate c; std::memcpy(c.quad, o.quad, sizeof c.quad); c.sizeIdx = o.sizeIdx; c.finder = o.finder; c.inverse = o.inverse != 0; v.push_back(c); }
    return v;
}
std::vector<Candidate> PipelineContext::debugCorners(int slot) {
    Slot& s = d->slots[slot]; const int n = std::min(s.cnt->lc, d->recoverBelow ? kMaxArmL : kMaxL); std::vector<LCand> lc(n); std::vector<Candidate> v;
    if (n) CU(cudaMemcpy(lc.data(), s.P.lc, n * sizeof(LCand), cudaMemcpyDeviceToHost));
    for (const LCand& q : lc) v.push_back({{q.p0.x, q.p0.y, q.pA.x, q.pA.y, q.p3.x, q.p3.y, q.pB.x, q.pB.y}, -1, q.score, q.pol < 0});
    return v;
}
std::vector<Candidate> PipelineContext::debugSmall(int slot, bool fits) {
    Slot& s = d->slots[slot]; std::vector<Candidate> v;
    if (fits) {
        std::vector<SmallFit> f(std::min(s.smallCnt->fits, 2 * kMaxSmallFits)); if (!f.empty()) CU(cudaMemcpy(f.data(), s.S.fits, f.size() * sizeof(SmallFit), cudaMemcpyDeviceToHost));
        for (const SmallFit& q : f) v.push_back({{q.c[3].x, q.c[3].y, q.c[2].x, q.c[2].y, q.c[1].x, q.c[1].y, q.c[0].x, q.c[0].y}, q.size, q.score, q.pol > 0});
    } else {
        std::vector<SmallCorner> f(std::min(s.smallCnt->picked, kMaxSmallFits)); if (!f.empty()) CU(cudaMemcpy(f.data(), s.S.picked, f.size() * sizeof(SmallCorner), cudaMemcpyDeviceToHost));
        for (const SmallCorner& q : f) { const float L = float(q.len), ux = q.u.x * L, uy = q.u.y * L, x = q.p.x, y = q.p.y; v.push_back({{x, y, x - uy, y + ux, x - uy + ux, y + ux + uy, x + ux, y + uy}, -1, q.score, q.pol > 0}); }
    }
    return v;
}
std::vector<int> PipelineContext::smallCounts(int slot) { const SmallCounters& c = *d->slots[slot].smallCnt; return {c.seeds, c.corners, c.picked, c.fits, c.active}; }
std::vector<QrFinder> PipelineContext::debugFinders(int slot) {
    Slot& s = d->slots[slot]; const int n = std::min(s.cnt->unique, kMaxUnique); std::vector<Finder> f(n); std::vector<QrFinder> v;
    if (n) CU(cudaMemcpy(f.data(), s.P.unique, n * sizeof(Finder), cudaMemcpyDeviceToHost));
    for (const Finder& q : f) v.push_back({q.c.x, q.c.y, q.mu, q.mv, q.level});
    return v;
}
std::vector<uint8_t> PipelineContext::debugLevel(int slot, int l, int& w, int& h) {
    const Params& P = d->slots[slot].P; w = P.w[l]; h = P.h[l];
    std::vector<uint8_t> v(size_t(w) * h); CU(cudaMemcpy2DFromArray(v.data(), w, d->slots[slot].arr[l], 0, 0, w, h, cudaMemcpyDeviceToHost)); return v;
}

}  // namespace cuda_code_reader
