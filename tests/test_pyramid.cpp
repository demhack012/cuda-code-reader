// The GPU pyramid must equal an exact CPU box pyramid, through both input paths and across frames
// (a stale texture cache after a graph relaunch would show up here).
#include "cuda_code_reader.h"
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
int main() {
    int bad = 0, checks = 0;
    std::mt19937 rng(5);
    for (auto [W, H] : {std::pair{2048, 1200}, {1936, 1216}}) {
        cuda_code_reader::PipelineContext c(W, H, 2);
        for (int frame = 0; frame < 6; ++frame) {
            const int slot = frame & 1;
            std::vector<uint8_t> im(size_t(W) * H);
            for (size_t i = 0; i + 4 <= im.size(); i += 4) { const uint32_t r = rng(); std::memcpy(&im[i], &r, 4); }
            for (int y = 0; y < H; ++y) std::memcpy(c.hostInput(slot) + size_t(y) * c.hostPitch(), &im[size_t(y) * W], W);
            for (int path = 0; path < 2; ++path) {
                if (path) { c.uploadOnly(slot); c.submitDevice(slot); } else c.submitHost(slot);
                c.wait(slot);
                for (int l = 0; l < 4; ++l) {
                    int w, h; const auto v = c.debugLevel(slot, l, w, h); const int f = 1 << l;
                    ++checks; int diff = 0;
                    for (int y = 0; y < h; ++y) for (int x = 0; x < w; ++x) {
                        int a = 0;
                        for (int j = 0; j < f; ++j) for (int i = 0; i < f; ++i) a += im[size_t(y * f + j) * W + x * f + i];
                        diff += v[size_t(y) * w + x] != (a + f * f / 2) / (f * f);
                    }
                    if (diff) { ++bad; printf("%dx%d frame %d path %d level %d: %d pixels differ\n", W, H, frame, path, l, diff); }
                }
            }
        }
    }
    printf("pyramid: %d checks, %d failures\n", checks, bad);
    return bad != 0;
}
