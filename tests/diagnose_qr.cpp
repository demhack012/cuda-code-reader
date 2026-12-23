// usage: diagnose_qr <corpus> [category]   For every missed QR code: which finders were found, and did a grid come out?
#include "cuda_code_reader.h"
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
using namespace cuda_code_reader;
int main(int argc, char** argv) {
    const std::string dir = argv[1], only = argc > 2 ? argv[2] : ""; std::ifstream f(dir + "/manifest.tsv"); std::string l;
    struct T { std::string hex; int r, c; float px, q[8]; }; struct Fr { std::string file, cat; int w, h; std::vector<T> t; }; std::vector<Fr> fs;
    while (std::getline(f, l)) { std::istringstream s(l); std::string k, x; s >> k; if (k == "F") { Fr r; s >> r.file >> r.w >> r.h >> x >> r.cat; fs.push_back(r); } else { T t; int g; s >> t.hex >> g >> t.r >> t.c >> t.px; for (float& v : t.q) s >> v; fs.back().t.push_back(t); } }
    std::map<std::pair<int, int>, std::unique_ptr<PipelineContext>> ctx; int why[3] = {};
    for (auto& r : fs) {
        if (!only.empty() && r.cat.find(only) == std::string::npos) continue;
        std::vector<char> im(size_t(r.w) * r.h); std::ifstream(dir + "/frames/" + r.file, std::ios::binary).read(im.data(), im.size());
        auto& c = ctx[{r.w, r.h}]; if (!c) { c = std::make_unique<PipelineContext>(r.w, r.h, 1); c->setFormats(formatBit(Format::QRCode)); }
        auto& res = c->process((const uint8_t*)im.data(), r.w, r.h, r.w); auto fd = c->debugFinders(0);
        for (auto& t : r.t) {
            if (t.r != t.c || t.r < 21 || (t.r - 17) % 4) continue;
            bool hit = false; for (auto& d : res.codes) { std::string h; char b[3]; for (char ch : d.text()) { snprintf(b, 3, "%02x", (unsigned char)ch); h += b; } hit |= h == t.hex; }
            if (hit) continue;
            int n = 0; float m[4] = {};  // corner order TL TR BR BL; BR has no finder
            for (int i = 0; i < 4; ++i) { const float cx = (t.q[0] + t.q[2] + t.q[4] + t.q[6]) / 4, cy = (t.q[1] + t.q[3] + t.q[5] + t.q[7]) / 4, k = 7.f / t.r, x = t.q[2 * i] + (cx - t.q[2 * i]) * k, y = t.q[2 * i + 1] + (cy - t.q[2 * i + 1]) * k;
                for (auto& q : fd) if (std::hypot(q.x - x, q.y - y) < 1.5f * t.px + 1) { m[i] = .5f * (q.moduleU + q.moduleV); ++n; break; } }
            ++why[n < 3 ? 0 : res.stats.qrGrids ? 2 : 1];
            printf("%-24s v%-2d %5.1fpx finders %d [%.1f %.1f %.1f %.1f]  frame: %d finders %d groups %d grids %zu codes, %d seeds\n", r.file.c_str(), (t.r - 17) / 4, t.px, n, m[0], m[1], m[2], m[3], res.stats.finders, res.stats.qrGroups, res.stats.qrGrids, res.codes.size(), res.stats.seeds);
        }
    }
    printf("%d finder missing, %d no grid in frame, %d other\n", why[0], why[1], why[2]);
}
