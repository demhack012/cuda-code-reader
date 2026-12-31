// Host latency of one frame when frames arrive at a fixed interval: the GPU leaves its performance
// state while idle, which a back-to-back benchmark never shows.  usage: pacing <frame.gray> <w> <h> [keep-awake ms, 0 = off] [one interval, ms]
// See PipelineContext::setKeepAwake. DM_SMALL=n sets setSmallCodes(n) and setRecovery(n).
#include "realtime.h"
#include "cuda_code_reader.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <thread>
#include <vector>
int main(int argc, char** argv) {
    if (argc < 4) return 2;
    enableRealtime();
    using C = std::chrono::steady_clock;
    const int w = atoi(argv[2]), h = atoi(argv[3]), awake = argc > 4 ? atoi(argv[4]) : 5;
    std::vector<uint8_t> im(size_t(w) * h);
    if (!std::ifstream(argv[1], std::ios::binary).read((char*)im.data(), im.size())) return 2;
    cuda_code_reader::PipelineContext p(w, h, 1); if (const char* e = std::getenv("DM_SMALL")) { p.setSmallCodes(atoi(e)); p.setRecovery(atoi(e)); } if (!p.setKeepAwake(awake)) puts("keep-awake not available");
    printf("%-14s %8s %8s %8s us\n", "interval", "P50", "P95", "max");
    for (int ms : {0, 2, 5, 10, 20, 50, 100, 250}) {
        if (argc > 5 && atoi(argv[5]) != ms) continue;
        const int n = ms ? std::clamp(5000 / ms, 24, 500) : 500; std::vector<double> t;
        auto next = C::now();
        const int lead = argc > 5 && ms ? 13000 / ms : 5;  // the GPU needs about 10 s to clock down: a single interval waits for that
        for (int i = -lead; i < n; ++i) {
            next += std::chrono::milliseconds(ms);
            std::this_thread::sleep_until(next);
            for (int y = 0; y < h; ++y) std::memcpy(p.hostInput(0) + size_t(y) * p.hostPitch(), &im[size_t(y) * w], w);
            const auto a = C::now(); p.submitHost(0); p.wait(0);
            if (i >= 0) t.push_back(std::chrono::duration<double, std::micro>(C::now() - a).count());
        }
        std::sort(t.begin(), t.end());
        printf("%8d ms    %8.0f %8.0f %8.0f\n", ms, t[t.size() / 2], t[t.size() * 95 / 100], t.back());
    }
}
