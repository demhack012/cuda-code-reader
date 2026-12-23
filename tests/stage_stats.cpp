// Per-category work counts and stage timings; used to decide what to optimise.
#include "cuda_code_reader.h"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>
using namespace cuda_code_reader;
int main(int argc, char** argv) {
    std::string dir = argc > 1 ? argv[1] : "data/dev", only = argc > 2 ? argv[2] : "";
    std::map<std::pair<int, int>, std::unique_ptr<PipelineContext>> ctx;
    struct Acc { int n = 0; std::vector<double> c[8], t[20], cpu, gpu; }; std::map<std::string, Acc> acc; std::vector<std::string> names, order;
    std::ifstream f(dir + "/manifest.tsv"); std::string l;
    while (std::getline(f, l)) {
        std::istringstream s(l); std::string k, file, suite, cat; int w, h; s >> k; if (k != "F") continue; s >> file >> w >> h >> suite >> cat;
        if (!only.empty() && cat.find(only) == std::string::npos) continue;
        std::vector<char> im(size_t(w) * h); std::ifstream(dir + "/frames/" + file, std::ios::binary).read(im.data(), im.size());
        auto& c = ctx[{w, h}]; if (!c) c = std::make_unique<PipelineContext>(w, h, 1);
        for (int y = 0; y < h; ++y) std::memcpy(c->hostInput(0) + size_t(y) * c->hostPitch(), im.data() + size_t(y) * w, w);
        for (int i = 0; i < 4; ++i) { c->submitHost(0); c->wait(0); }
        c->uploadOnly(0);  // submitHost leaves the device image untouched
        c->submitDevice(0); auto st = c->wait(0).stats;
        if (!acc.count(cat)) order.push_back(cat);
        Acc& a = acc[cat]; ++a.n; int v[8] = {st.seeds, st.refined, st.segments, st.edges, st.pairs, st.corners, st.candidates, st.emitted};
        for (int i = 0; i < 8; ++i) a.c[i].push_back(v[i]); a.cpu.push_back(st.cpuDecodeUs);
        std::vector<double> m[20]; for (int r = 0; r < 5; ++r) { auto p = c->profile(0); names.clear(); for (size_t i = 0; i < p.size(); ++i) { m[i].push_back(p[i].us); names.push_back(p[i].name); } }
        double sum = 0; for (size_t i = 0; i < names.size(); ++i) { std::sort(m[i].begin(), m[i].end()); a.t[i].push_back(m[i][2]); sum += m[i][2]; } a.gpu.push_back(sum);
    }
    auto mx = [](std::vector<double>& v) { return *std::max_element(v.begin(), v.end()); };
    printf("max over frames; %-10s%7s%7s%7s%6s%6s%6s%5s%5s |", "", "seeds", "refin", "raw", "segs", "pairs", "L", "cand", "out");
    for (auto& n : names) printf("%7.6s", n.c_str()); printf("%7s%7s\n", "GPU", "CPU");
    for (auto& c : order) { Acc& a = acc[c]; printf("%-15s%3d ", c.c_str(), a.n); printf("       "); for (int i = 0; i < 8; ++i) printf(i < 3 ? "%7.0f" : i < 6 ? "%6.0f" : "%5.0f", mx(a.c[i])); printf(" |"); for (size_t i = 0; i < names.size(); ++i) printf("%7.0f", mx(a.t[i])); printf("%7.0f%7.0f\n", mx(a.gpu), mx(a.cpu)); }
}
