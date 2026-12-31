// usage: diagnose_small <corpus> [category] [-v]
// Where does the search for small modules lose a code? Truth is used only here, after the pipeline ran.
#include "cuda_code_reader.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
using namespace cuda_code_reader;
struct T { std::string hex; int r, c; float px, q[8]; };
struct Fr { std::string file, cat, suite; int w, h; std::vector<T> t; };
int main(int argc, char** argv) {
    const std::string dir = argv[1], only = argc > 2 && argv[2][0] != '-' ? argv[2] : ""; bool verbose = false; for (int i = 2; i < argc; ++i) verbose |= !std::strcmp(argv[i], "-v");
    std::ifstream f(dir + "/manifest.tsv"); std::string l; std::vector<Fr> fs;
    while (std::getline(f, l)) {
        std::istringstream s(l); std::string k; s >> k;
        if (k == "F") { Fr r; s >> r.file >> r.w >> r.h >> r.suite >> r.cat; fs.push_back(r); }
        else { T t; int g; s >> t.hex >> g >> t.r >> t.c >> t.px; for (float& v : t.q) s >> v; fs.back().t.push_back(t); }
    }
    std::map<std::pair<int, int>, std::unique_ptr<PipelineContext>> ctx; std::map<std::string, std::map<std::string, int>> sum; std::map<int, std::pair<int, int>> bySize; std::vector<double> us; int wrong = 0;
    for (auto& r : fs) {
        if (!only.empty() && r.cat.find(only) == std::string::npos) continue;
        std::vector<char> im(size_t(r.w) * r.h); std::ifstream(dir + "/frames/" + r.file, std::ios::binary).read(im.data(), im.size());
        auto& c = ctx[{r.w, r.h}]; if (!c) { c = std::make_unique<PipelineContext>(r.w, r.h, 1); c->setFormats(formatBit(Format::DataMatrix)); c->setRecovery(1000); c->setSmallCodes(1000); }
        c->process((const uint8_t*)im.data(), r.w, r.h, r.w);  // the first frames of a context are slower
        auto& res = c->process((const uint8_t*)im.data(), r.w, r.h, r.w); us.push_back(res.stats.smallUs);
        const auto cor = c->debugSmall(0, false), fit = c->debugSmall(0, true);
        const auto cn = c->smallCounts(0); if (verbose && r.t.empty()) printf("%s: seeds %d corners %d (last pass)\n", r.file.c_str(), cn[0], cn[1]);
        auto hex = [](std::string_view v) { std::string h; char b[3]; for (char ch : v) { snprintf(b, 3, "%02x", (unsigned char)ch); h += b; } return h; };
        for (auto& d : res.codes) { bool ok = false; for (auto& t : r.t) ok |= hex(d.text()) == t.hex; if (!ok) { ++wrong; printf("WRONG %s evidence %.0f size %d at %.0f,%.0f: %.*s\n", r.file.c_str(), d.message.evidenceBits, d.rows, d.quad[0], d.quad[1], int(d.text().size()), d.text().data()); } }
        int id = 0;
        for (auto& t : r.t) {
            ++id; const float P[8] = {t.q[6], t.q[7], t.q[4], t.q[5], t.q[2], t.q[3], t.q[0], t.q[1]};  // L corner first
            const Detection* hit = nullptr; for (auto& d : res.codes) if (hex(d.text()) == t.hex) hit = &d;
            float bc = 1e9, bf = 1e9, sc = 0, sf = 0; int rc = -1, rf = -1, size = -1;
            for (size_t i = 0; i < cor.size(); ++i) { const float e = std::hypot(cor[i].quad[0] - P[0], cor[i].quad[1] - P[1]), a = (cor[i].quad[6] - cor[i].quad[0]) * (P[6] - P[0]) + (cor[i].quad[7] - cor[i].quad[1]) * (P[7] - P[1]); if (a > 0 && e < bc) { bc = e; rc = int(i); sc = cor[i].finder; } }
            for (size_t i = 0; i < fit.size(); ++i) { float e = 0; for (int k = 0; k < 4; ++k) e = std::max(e, std::hypot(fit[i].quad[2 * k] - P[2 * k], fit[i].quad[2 * k + 1] - P[2 * k + 1])); if (e < bf) { bf = e; rf = 0; for (auto& o : fit) rf += o.finder > fit[i].finder; size = dm::kSymbols[fit[i].sizeIdx].rows; sf = fit[i].finder; } }
            const char* w = hit ? "read" : bc > 2.5f * t.px ? "no corner" : bf > t.px || size != t.r ? "bad fit" : "not decoded"; ++sum[r.cat][w]; auto& b = bySize[int(t.px * 2)]; b.first += hit != nullptr; ++b.second;
            if (verbose) printf("%-20s #%-2d %2dx%-2d %.2f px  %-11s corner off %5.1f px rank %3d score %.2f | fit off %5.2f px rank %3d size %2d score %.2f | %s%.0f\n", r.file.c_str(), id, t.r, t.c, t.px, w, bc, rc, sc, bf, rf, size, sf, hit ? "evidence " : "", hit ? hit->message.evidenceBits : 0.f);
        }
    }
    for (auto& [c, m] : sum) { int n = 0; for (auto& [k, v] : m) n += v; printf("%-14s %4d codes, read %5.1f %%:", c.c_str(), n, 100. * m["read"] / n); for (auto& [k, v] : m) printf("  %s %d", k.c_str(), v); puts(""); }
    for (auto& [k, v] : bySize) printf("%.1f - %.1f px: %d of %d\n", k / 2., k / 2. + .5, v.first, v.second);
    if (verbose) for (auto& [k, c] : ctx) for (auto n = c->smallCounts(0); n.size(); n.clear()) printf("seeds %d corners %d picked %d fits %d active cells %d\n", n[0], n[1], n[2], n[3], n[4]);
    if (verbose) for (auto& [k, c] : ctx) for (int i = 0; i < 1; ++i) { c->profile(0); for (auto& t : c->profile(0)) if (t.name[0] == '7') printf("%s %.2f  ", t.name + 3, t.us / 1e3); puts("ms"); }
    std::sort(us.begin(), us.end()); printf("wrong reads %d; small-module search P50 %.2f, P95 %.2f ms\n", wrong, us[us.size() / 2] / 1e3, us[us.size() * 95 / 100] / 1e3);
}
