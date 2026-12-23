// Buffers, texture binding, CUDA graph capture, streaming slots and host-side decoding.
#include "cuda_gs1_dm.h"
#include "kernels/common.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace cuda_gs1_dm {
using namespace dmgpu;

#define CU(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) throw std::runtime_error(std::string(#x " failed: ") + cudaGetErrorString(e_)); } while (0)

namespace {
struct Stage { const char* name; void (*run)(const Params&, cudaStream_t); };
const Stage kStages[] = {
    {"1a pyramid", launchPyramid}, {"1b seeds+tensor", launchSeeds}, {"2a refine seeds", launchRefine},
    {"2b grow edges", launchGrow}, {"2c dedup", launchDedup},         {"2d corners", launchPairs},
    {"2e clock sides", launchClock}, {"3a size", launchSize}, {"3b fit+sample", launchFit}};

// Second pass over the edges already on the device, only for frames with too few codes.
const Stage kRecovery[] = {{"R arms", launchArms}, {"R size", launchArmSize}, {"R fit+sample", launchFit}};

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

struct Worker { dm::DecodeScratch scratch; uint8_t mods[dm::kMaxModules], conf[dm::kMaxModules], soft[dm::kMaxModules]; };

struct Slot {
    uint8_t* host = nullptr;
    uint8_t* dev = nullptr;
    cudaArray_t arr[kLevels] = {};
    Params P{};
    cudaStream_t stream = nullptr;
    cudaGraph_t graph[3] = {};        // [0] image already on the device, [1] image in pinned host memory
    cudaGraphExec_t exec[3] = {};              // [2] recovery pass
    CandOut* cand = nullptr;
    uint8_t* pool = nullptr;
    Counters* cnt = nullptr;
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

    // The GPU only writes candidates it emits, so slots are marked empty again after each frame.
    static void clearOut(Slot& s) { for (int i = 0; i < kMaxCand; ++i) s.cand[i].sizeIdx = -1; }
    void init(Slot& s);
    void run(Slot& s, bool host) { for (const Stage& st : kStages) (host && &st == kStages ? launchPyramidHost : st.run)(s.P, s.stream); }
    void decode(Slot& s, bool recovery);
    int recoverBelow = 1;
    bool strict = false;  // decoding the recovery pass
    bool tryDecode(const uint8_t* z, int idx, float finder, bool thorough);
    bool attempt(const uint8_t* z, int n, int idx, int shift, bool erasures, float finder);
};

void PipelineContext::Impl::init(Slot& s) {
    CU(cudaStreamCreateWithFlags(&s.stream, cudaStreamNonBlocking));
    Params& P = s.P;
    size_t pit;
    CU(cudaMallocPitch((void**)&s.dev, &pit, w, h));
    CU(cudaMemset2D(s.dev, pit, 0, w, h));
    P.img = s.dev; P.pitch = pitch = int(pit);
    for (int l = 0; l < kLevels; ++l) {
        P.w[l] = w >> l; P.h[l] = h >> l;
        auto fmt = cudaCreateChannelDesc<unsigned char>();
        CU(cudaMallocArray(&s.arr[l], &fmt, (P.w[l] + 15) & ~15, P.h[l], cudaArraySurfaceLoadStore));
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
    P.raw = s.alloc<Seg>(kMaxRaw); P.segs = s.alloc<Seg>(kMaxSegs); P.hash = s.alloc<uint32_t>(2 * kHash + P.end0[kLevels] + 4);
    P.pairs = s.alloc<Pair>(kMaxPairs); P.lc = s.alloc<LCand>(kMaxArmL); P.fits = s.alloc<Fit>(kMaxArmL); P.head = reinterpret_cast<int*>(P.hash + 2 * kHash); P.next = s.alloc<int>(kMaxSegs);
    P.scratch = s.alloc<uint8_t>(size_t(kMaxCand) * 4 * dm::kMaxModules);
    // Results go straight to mapped, cacheable pinned memory: only what was written crosses PCIe.
    CU(cudaHostAlloc(&s.cand, sizeof(CandOut) * kMaxCand, cudaHostAllocMapped));
    CU(cudaHostAlloc(&s.pool, kPool, cudaHostAllocMapped));
    CU(cudaHostAlloc(&s.cnt, sizeof(Counters), cudaHostAllocMapped));
    CU(cudaHostGetDevicePointer((void**)&P.outCand, s.cand, 0));
    CU(cudaHostGetDevicePointer((void**)&P.outPool, s.pool, 0));
    CU(cudaHostGetDevicePointer((void**)&P.outCnt, s.cnt, 0));
    s.result.codes.reserve(kMaxCand);
    clearOut(s);

    for (int k = 0; k < 3; ++k) {
        CU(cudaStreamBeginCapture(s.stream, cudaStreamCaptureModeThreadLocal));
        if (k < 2) run(s, k == 1); else for (const Stage& st : kRecovery) st.run(s.P, s.stream);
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
    dm::decoderWarmup();
    for (Slot& s : d->slots) d->init(s);
}

PipelineContext::~PipelineContext() {
    for (Slot& s : d->slots) {
        cudaStreamSynchronize(s.stream);
        for (int k = 0; k < 3; ++k) { cudaGraphExecDestroy(s.exec[k]); cudaGraphDestroy(s.graph[k]); } cudaStreamDestroy(s.stream);
        for (int l = 0; l < kLevels; ++l) { cudaDestroyTextureObject(s.P.tex[l]); cudaDestroySurfaceObject(s.P.surf[l]); cudaFreeArray(s.arr[l]); }
        cudaFree(s.dev);
        for (void* p : s.devMem) cudaFree(p);
        cudaFreeHost(s.host); cudaFreeHost(s.cand); cudaFreeHost(s.pool); cudaFreeHost(s.cnt);
    }
}

uint8_t* PipelineContext::hostInput(int slot) { return d->slots[slot].host; }
uint8_t* PipelineContext::deviceInput(int slot) { return d->slots[slot].dev; }
int PipelineContext::hostPitch() const { return d->pitch; }
int PipelineContext::devicePitch() const { return d->pitch; }

void PipelineContext::submitHost(int slot) {
    Slot& s = d->slots[slot];
    static const bool dma = std::getenv("DM_DMA") != nullptr;  // separate DMA copy, for comparison
    if (dma) { CU(cudaMemcpyAsync(s.dev, s.host, size_t(d->pitch) * d->h, cudaMemcpyHostToDevice, s.stream)); submitDevice(slot); return; }
    CU(cudaGraphLaunch(s.exec[1], s.stream));
    cudaStreamQuery(s.stream);
}
void PipelineContext::submitDevice(int slot) {
    Slot& s = d->slots[slot];
    CU(cudaGraphLaunch(s.exec[0], s.stream));
    cudaStreamQuery(s.stream);  // nudges the WDDM command queue so work starts before wait()
}
const FrameResult& PipelineContext::wait(int slot) {
    Slot& s = d->slots[slot];
    CU(cudaStreamSynchronize(s.stream));
    auto t = std::chrono::steady_clock::now();
    d->decode(s, false);
    if (int(s.result.codes.size()) < d->recoverBelow) {
        CU(cudaGraphLaunch(s.exec[2], s.stream));
        CU(cudaStreamSynchronize(s.stream));
        d->decode(s, true);
    }
    s.result.stats.cpuDecodeUs = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count();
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

void PipelineContext::Impl::decode(Slot& s, bool recovery) {
    FrameResult& R = s.result;
    strict = recovery;
    if (!recovery) R.codes.clear();
    int order[kMaxCand], n = 0;
    float key[kMaxCand];
    for (int i = 0; i < kMaxCand; ++i) {
        const CandOut& c = s.cand[i];
        if (c.sizeIdx < 0) continue;
        key[i] = c.finder * std::sqrt(quadArea(c.quad));  // big symbols first: their inner regions look like small ones
        order[n++] = i;
    }
    R.stats = {s.cnt->seeds, s.cnt->refined, s.cnt->raw, s.cnt->segs, s.cnt->pairs, s.cnt->lc, n, int(0), 0};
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
    auto covered = [&](const CandOut& c) {
        const float x = (c.quad[0] + c.quad[2] + c.quad[4] + c.quad[6]) / 4, y = (c.quad[1] + c.quad[3] + c.quad[5] + c.quad[7]) / 4;
        for (const Detection& d : R.codes) if (insideQuad(d.quad, x, y)) return true;
        return false;
    };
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
            if (covered(c)) { order[k] = -1; continue; }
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

std::vector<StageTime> PipelineContext::profile(int slot) {
    Slot& s = d->slots[slot];
    constexpr int N = int(std::size(kStages));
    cudaEvent_t ev[N + 1];
    for (auto& e : ev) CU(cudaEventCreate(&e));
    CU(cudaEventRecord(ev[0], s.stream));
    for (int i = 0; i < N; ++i) { kStages[i].run(s.P, s.stream); CU(cudaEventRecord(ev[i + 1], s.stream)); }
    CU(cudaStreamSynchronize(s.stream));
    std::vector<StageTime> v;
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
std::vector<uint8_t> PipelineContext::debugLevel(int slot, int l, int& w, int& h) {
    const Params& P = d->slots[slot].P; w = P.w[l]; h = P.h[l];
    std::vector<uint8_t> v(size_t(w) * h); CU(cudaMemcpy2DFromArray(v.data(), w, d->slots[slot].arr[l], 0, 0, w, h, cudaMemcpyDeviceToHost)); return v;
}

}  // namespace cuda_gs1_dm
