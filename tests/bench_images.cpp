// Runs both decoders on arbitrary frames listed by prepare_images.py.  usage: bench_images <folder> [codes expected]
#include "realtime.h"
#include "ReadBarcode.h"
#include "cuda_code_reader.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>
using C = std::chrono::steady_clock;
static double ms(C::time_point a) { return std::chrono::duration<double, std::milli>(C::now() - a).count(); }
static void show(const char* n, std::vector<double> t, const std::vector<std::string>& r) {
    std::sort(t.begin(), t.end());
    printf("  %-14s P50 %8.3f  P95 %8.3f ms  (%zu runs)  %zu code(s)\n", n, t[t.size() / 2], t[t.size() * 95 / 100], t.size(), r.size());
    for (auto s : r) { for (char& c : s) if ((unsigned char)c < 32) c = '|'; printf("       %s\n", s.c_str()); }
}
int main(int argc, char** argv) {
    enableRealtime();
    const std::string dir = argv[1]; std::ifstream f(dir + "/list.tsv"); std::string l;
    while (std::getline(f, l)) {
        std::istringstream s(l); std::string file, id, kind; int w, h; s >> file >> w >> h >> id >> kind;
        std::vector<uint8_t> im(size_t(w) * h); std::ifstream(dir + "/" + file, std::ios::binary).read((char*)im.data(), im.size());
        printf("image %s %-6s %dx%d (%.1f MP)\n", id.c_str(), kind.c_str(), w, h, w * h / 1e6);
        {
            const auto o = ZXing::ReaderOptions().formats(ZXing::BarcodeFormat::DataMatrix); std::vector<double> t; std::vector<std::string> r;
            const int n = im.size() > 20e6 ? 5 : 40;
            for (int i = 0; i < n; ++i) { auto a = C::now(); auto v = ZXing::ReadBarcodes(ZXing::ImageView(im.data(), w, h, ZXing::ImageFormat::Lum), o); t.push_back(ms(a)); r.clear(); for (auto& b : v) r.push_back(std::string(b.bytes().begin(), b.bytes().end())); }
            show("zxing-cpp", t, r);
        }
        if (w > 8000 || h > 8000) { printf("  ours           not supported above 8000 px\n"); continue; }
        try {
            cuda_code_reader::PipelineContext p(w, h, 1); if (argc > 2) { p.setRecovery(std::atoi(argv[2])); p.setSmallCodes(std::atoi(argv[2])); } std::vector<double> t; std::vector<std::string> r; int hits = 0; std::map<size_t, int> counts;
            for (int y = 0; y < h; ++y) std::memcpy(p.hostInput(0) + size_t(y) * p.hostPitch(), &im[size_t(y) * w], w);
            for (int i = -50; i < 500; ++i) { auto a = C::now(); p.submitHost(0); auto& q = p.wait(0); if (i < 0) continue; t.push_back(ms(a)); hits += !q.codes.empty(); ++counts[q.codes.size()]; if (!q.codes.empty() || i == 0) { r.clear(); for (auto& d : q.codes) r.push_back(std::string(d.text()) + "   [" + std::to_string(d.rows) + "x" + std::to_string(d.cols) + (d.message.isGs1 ? " GS1" : "") + ", corrected " + std::to_string(d.message.correctedCw) + ", erasures " + std::to_string(d.message.erasuresUsed) + ", evidence " + std::to_string(int(d.message.evidenceBits)) + "]"); } }
            show("ours (GPU+CPU)", t, r); printf("       decoded in %d of 500 runs, %d candidate grids\n", hits, p.process(im.data(), w, h, w).stats.candidates);
            printf("       codes per run:"); for (auto [n, c] : counts) printf("  %zu codes %d times", n, c); puts("");
        } catch (std::exception& e) { printf("  ours           %s\n", e.what()); }
    }
}
