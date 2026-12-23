// usage: diagnose <corpus> [category] [overlay dir]   (overlays: see overlay.py)
// For every missed code: which stage lost it? Truth is used only here, after the pipeline ran.
#include "cuda_code_reader.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
using namespace cuda_code_reader;
struct T { std::string hex; int r, c; float px, q[8]; };
static float D(float ax, float ay, float bx, float by) { return std::hypot(ax - bx, ay - by); }
int main(int argc, char** argv) {
    std::string dir = argc > 1 ? argv[1] : "data/dev", only = argc > 2 ? argv[2] : "", dump = argc > 3 ? argv[3] : "";
    std::map<std::pair<int, int>, std::unique_ptr<PipelineContext>> ctx; std::map<std::string, int> why;
    std::ifstream f(dir + "/manifest.tsv"); std::string l; struct Fr { std::string file, cat, suite; int w, h; std::vector<T> t; }; std::vector<Fr> fs;
    while (std::getline(f, l)) {
        std::istringstream s(l); std::string k; s >> k;
        if (k == "F") { Fr r; s >> r.file >> r.w >> r.h >> r.suite >> r.cat; fs.push_back(r); }
        else { T t; int g; s >> t.hex >> g >> t.r >> t.c >> t.px; for (float& v : t.q) s >> v; fs.back().t.push_back(t); }
    }
    for (auto& r : fs) {
        if (!only.empty() && r.cat.find(only) == std::string::npos) continue;
        std::vector<char> im(size_t(r.w) * r.h); std::ifstream(dir + "/frames/" + r.file, std::ios::binary).read(im.data(), im.size());
        auto& c = ctx[{r.w, r.h}]; if (!c) { c = std::make_unique<PipelineContext>(r.w, r.h, 1); c->setFormats(formatBit(Format::DataMatrix)); if (std::getenv("DM_RECOVER")) c->setRecovery(std::atoi(std::getenv("DM_RECOVER"))); }
        auto& res = c->process((const uint8_t*)im.data(), r.w, r.h, r.w);
        auto segs = c->debugSegments(0); auto cor = c->debugCorners(0), cand = c->debugCandidates(0);
        if (r.t.empty()) for (auto& d : res.codes) printf("FP   %-22s %dx%d finder %.2f corrected %d erasures %d spare %d pads %d gs1 %d len %d at %.0f,%.0f side %.0f\n", r.file.c_str(), d.rows, d.cols, d.finder, d.message.correctedCw, d.message.erasuresUsed, d.message.minSpare, d.message.numPads, d.message.isGs1, d.message.payloadLen, d.quad[0], d.quad[1], D(d.quad[0], d.quad[1], d.quad[2], d.quad[3]));
        std::ofstream ov;
        for (auto& t : r.t) {
            bool hit = false;
            for (auto& d : res.codes) { std::string h; char b[3]; for (char ch : d.text()) { snprintf(b, 3, "%02x", (unsigned char)ch); h += b; } hit |= h == t.hex; }
            if (hit) continue;
            if (!dump.empty() && !ov.is_open()) {  // everything the pipeline saw on this frame
                ov.open(dump + "/" + r.file + ".tsv"); ov << "I\t" << dir << "/frames/" << r.file << "\t" << r.w << "\t" << r.h << "\n";
                for (auto& g : segs) ov << "S\t" << g.ax << "\t" << g.ay << "\t" << g.bx << "\t" << g.by << "\n";
                auto quad = [&](const char* k, const float* q, int sz) { ov << k; for (int i = 0; i < 8; ++i) ov << "\t" << q[i]; ov << "\t" << (sz < 0 ? 0 : dm::kSymbols[sz].rows) << "\t" << (sz < 0 ? 0 : dm::kSymbols[sz].cols) << "\n"; };
                for (auto& k : cor) quad("L", k.quad, -1);
                for (auto& k : cand) quad("G", k.quad, k.sizeIdx);
            }
            if (ov.is_open()) { ov << "M"; for (float v : t.q) ov << "\t" << v; ov << "\t" << t.r << "\t" << t.c << "\n"; }
            // truth corners TL,TR,BR,BL; normal: P0=BL A=BR opp=TR B=TL, mirrored: P0=BR A=BL opp=TL B=TR
            const int P[2][4] = {{3, 2, 1, 0}, {2, 3, 0, 1}}; auto X = [&](int i) { return t.q[2 * i]; }; auto Y = [&](int i) { return t.q[2 * i + 1]; };
            auto err = [&](const Candidate& k, float* e) { float best = 1e9; for (auto& p : P) for (int sw = 0; sw < 2; ++sw) { int o[4] = {p[0], sw ? p[3] : p[1], p[2], sw ? p[1] : p[3]}; float m = 0, v[4]; for (int i = 0; i < 4; ++i) { v[i] = D(k.quad[2 * i], k.quad[2 * i + 1], X(o[i]), Y(o[i])) / t.px; m = std::max(m, v[i]); } if (m < best) { best = m; if (e) std::copy(v, v + 4, e); } } return best; };
            float bc = 1e9, bl = 1e9, el[4] = {}, ef[4] = {}, fin = 0; int sz = -1;
            for (auto& k : cand) { float e[4], m = err(k, e); if (m < bc) { bc = m; std::copy(e, e + 4, ef); sz = k.sizeIdx; fin = k.finder; } }
            for (auto& k : cor) { float e[4], m = err(k, e); if (m < bl) { bl = m; std::copy(e, e + 4, el); } }
            float cov[4]; for (int i = 0; i < 4; ++i) { int j = (i + 1) & 3; float L = D(X(i), Y(i), X(j), Y(j)), dx = (X(j) - X(i)) / L, dy = (Y(j) - Y(i)) / L; cov[i] = 0;
                for (auto& g : segs) { auto off = [&](float x, float y) { return std::fabs((x - X(i)) * dy - (y - Y(i)) * dx); }; auto al = [&](float x, float y) { return std::clamp((x - X(i)) * dx + (y - Y(i)) * dy, 0.f, L); };
                    if (off(g.ax, g.ay) < .6f * t.px + 1.5f && off(g.bx, g.by) < .6f * t.px + 1.5f) cov[i] = std::max(cov[i], std::fabs(al(g.ax, g.ay) - al(g.bx, g.by)) / L); } }
            std::string w = bc < 1 && sz >= 0 ? (dm::kSymbols[sz].rows * dm::kSymbols[sz].cols == t.r * t.c ? "decode" : "wrong size") : bl < 2.5f ? "fit/size rejected" : (cov[2] > .6f && std::max(cov[1], cov[3]) > .6f) ? "corner/clock" : "L edges";
            ++why[w];
            printf("%-18s %-24s %3dx%-3d %5.1fpx | edge cover T%.2f R%.2f B%.2f L%.2f | L err(mod) %.1f [%.1f %.1f %.1f %.1f] | fit err %.2f [%.2f %.2f %.2f %.2f] size %s finder %.2f\n", w.c_str(), r.file.c_str(), t.r, t.c, t.px, cov[0], cov[1], cov[2], cov[3], bl, el[0], el[1], el[2], el[3], bc, ef[0], ef[1], ef[2], ef[3], sz < 0 ? "-" : (std::to_string(dm::kSymbols[sz].rows) + "x" + std::to_string(dm::kSymbols[sz].cols)).c_str(), fin);
        }
    }
    for (auto& [k, n] : why) printf("%4d %s\n", n, k.c_str());
}
