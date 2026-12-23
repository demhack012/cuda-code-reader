// Accuracy + latency benchmark of the CUDA pipeline and the zxing-cpp baseline on one corpus.
// The engines only ever receive (img, width, height, pitch); truth is used for scoring alone.
#include "ReadBarcode.h"
#ifdef HAVE_CUDA_PIPELINE
#include "cuda_code_reader.h"
#endif

#include "realtime.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;
static double usSince(Clock::time_point a) { return std::chrono::duration<double, std::micro>(Clock::now() - a).count(); }

struct Truth { std::string bytes; bool gs1; int rows, cols; float px; float q[8]; };
struct Frame { std::string file, suite, cat; int w, h; std::vector<Truth> codes; };
struct Det { std::string bytes; bool gs1; float x, y; int rows = 0, cols = 0; };

static std::vector<Frame> loadManifest(const std::string& dir) {
    std::vector<Frame> v; std::ifstream f(dir + "/manifest.tsv"); std::string l;
    while (std::getline(f, l)) {
        std::istringstream s(l); std::string t; s >> t;
        if (t == "F") { Frame r; int n; s >> r.file >> r.w >> r.h >> r.suite >> r.cat >> n; v.push_back(r); }
        else { Truth c; std::string hex; s >> hex >> c.gs1 >> c.rows >> c.cols >> c.px; for (float& q : c.q) s >> q;
               for (size_t i = 0; i < hex.size(); i += 2) c.bytes += char(std::stoi(hex.substr(i, 2), nullptr, 16)); v.back().codes.push_back(c); }
    }
    return v;
}
static std::vector<uint8_t> loadFrame(const std::string& dir, const Frame& f) {
    std::vector<uint8_t> d(size_t(f.w) * f.h); std::ifstream in(dir + "/frames/" + f.file, std::ios::binary);
    in.read((char*)d.data(), d.size()); if (!in) { printf("cannot read %s\n", f.file.c_str()); exit(2); } return d;
}

struct Stat { int frames = 0, codes = 0, ok = 0, fp = 0, gs1Wrong = 0; std::vector<double> us; };
static double pct(std::vector<double>& v, double p) { if (v.empty()) return 0; std::sort(v.begin(), v.end()); return v[std::min(v.size() - 1, size_t(p * v.size()))]; }
static double mean(const std::vector<double>& v) { double s = 0; for (double x : v) s += x; return v.empty() ? 0 : s / v.size(); }

// A detection is correct only if payload bytes match exactly and it lies on that code.
// Everything else, including a wrong payload on a real code, is a false positive.
static void score(const Frame& f, const std::vector<Det>& d, Stat& s, std::vector<int>* missed = nullptr, std::vector<int>* fps = nullptr) {
    std::vector<char> hit(f.codes.size(), 0);
    for (size_t k = 0; k < d.size(); ++k) {
        bool m = false;
        for (size_t i = 0; i < f.codes.size() && !m; ++i) {
            const Truth& t = f.codes[i];
            float cx = 0, cy = 0; for (int j = 0; j < 4; ++j) { cx += t.q[2 * j] / 4; cy += t.q[2 * j + 1] / 4; }
            float r = 0.5f * std::hypot(t.q[0] - t.q[4], t.q[1] - t.q[5]);
            if (d[k].bytes == t.bytes && std::hypot(d[k].x - cx, d[k].y - cy) < r) { m = true; if (!hit[i]) { hit[i] = 1; ++s.ok; if (d[k].gs1 != t.gs1) ++s.gs1Wrong; } else { m = true; } }
        }
        if (!m) { ++s.fp; if (fps) fps->push_back(int(k)); }
    }
    ++s.frames; s.codes += int(f.codes.size());
    if (missed) for (size_t i = 0; i < hit.size(); ++i) if (!hit[i]) missed->push_back(int(i));
}

static std::string g_formats = "dm";  // dm, qr, linear, all (default types) or every (with the weak types)
static std::string hex(const std::string& b) { std::string h; char t[3]; for (unsigned char c : b) { snprintf(t, 3, "%02x", c); h += t; } return h; }
static std::vector<Det> runZxing(const uint8_t* img, int w, int h) {
    using F = ZXing::BarcodeFormat;
    static const auto o = [] {  // defaults: try harder, rotate, invert, downscale
        ZXing::BarcodeFormats f; const bool all = g_formats == "all" || g_formats == "every"; std::vector<F> v;
        if (all || g_formats == "dm") v.push_back(F::DataMatrix);
        if (all || g_formats == "qr") v.push_back(F::QRCode);
        if (all) for (F x : {F::MicroQRCode, F::RMQRCode, F::Aztec, F::PDF417, F::MicroPDF417}) v.push_back(x);
        if (all || g_formats == "linear") for (F x : {F::Code128, F::EAN13, F::EAN8, F::UPCE, F::Code39, F::ITF, F::Code93, F::Codabar, F::DataBar, F::DataBarLtd, F::DataBarExp}) v.push_back(x);
        return ZXing::ReaderOptions().formats(ZXing::BarcodeFormats(std::move(v)));
    }();
    std::vector<Det> v;
    ZXing::Barcodes found;
    try { found = ZXing::ReadBarcodes(ZXing::ImageView(img, w, h, ZXing::ImageFormat::Lum), o); }
    catch (const std::exception& e) { fprintf(stderr, "zxing gave up on a frame: %s\n", e.what()); }  // counts as nothing read
    for (auto& r : found) {
        auto p = r.position(); auto c = ZXing::PointF(0, 0); for (int i = 0; i < 4; ++i) c = c + ZXing::PointF(p[i]);
        v.push_back({std::string(r.bytes().begin(), r.bytes().end()), r.symbologyIdentifier() == "]d2" || r.symbologyIdentifier() == "]C1" || r.symbologyIdentifier() == "]Q3", float(c.x / 4), float(c.y / 4)});
    }
    return v;
}

#include "benchmark_cuda.inl"

static int run(int argc, char** argv) {
    enableRealtime();  // applies to both engines
    std::string dir = "data/dev", engine = "both", only, dump; int iters = 1000; bool accuracyOnly = false, latencyOnly = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--data") dir = argv[++i]; else if (a == "--engine") engine = argv[++i]; else if (a == "--formats") g_formats = argv[++i]; else if (a == "--only") only = argv[++i];
        else if (a == "--iters") iters = atoi(argv[++i]); else if (a == "--accuracy") accuracyOnly = true; else if (a == "--latency") latencyOnly = true;
        else if (a == "--dump") dump = argv[++i]; else { printf("unknown option %s\n", a.c_str()); return 2; }
    }
    auto frames = loadManifest(dir);
    if (frames.empty()) { printf("no manifest in %s\n", dir.c_str()); return 2; }
    std::vector<std::string> order; std::map<std::string, Stat> zx, cu; std::map<std::string, std::string> suiteOf;
    std::ofstream miss(dump.empty() ? "NUL" : dump);
    if (!latencyOnly) {
        for (auto& f : frames) {
            if (!only.empty() && f.cat.find(only) == std::string::npos && f.suite != only) continue;
            if (!suiteOf.count(f.cat)) { order.push_back(f.cat); suiteOf[f.cat] = f.suite; }
            auto img = loadFrame(dir, f);
            auto log = [&](const char* e, const std::vector<Det>& d, Stat& s) {
                std::vector<int> m, x; score(f, d, s, &m, &x);
                for (int i : m) miss << e << "\tMISS\t" << f.file << "\t" << f.cat << "\t" << i << "\t" << f.codes[i].rows << "x" << f.codes[i].cols << "\t" << f.codes[i].px << "\n";
                for (int i : x) miss << e << "\tFP\t" << f.file << "\t" << f.cat << "\t" << d[i].x << "," << d[i].y << "\t" << d[i].rows << "x" << d[i].cols << "\t" << hex(d[i].bytes) << "\n";
            };
            if (engine != "cuda") { auto t = Clock::now(); auto d = runZxing(img.data(), f.w, f.h); zx[f.cat].us.push_back(usSince(t)); log("zxing", d, zx[f.cat]); }
            if (engine != "zxing") { double us = 0; auto d = runCuda(img.data(), f.w, f.h, us); cu[f.cat].us.push_back(us); log("cuda", d, cu[f.cat]); }
        }
        printf("%-7s %-14s %5s | %-22s | %-22s |  speedup(P50)\n", "suite", "category", "codes", " cuda%   FP   P50 ms", "zxing%   FP   P50 ms");
        std::map<std::string, Stat> zs, cs; std::vector<std::string> suites;
        auto add = [](Stat& a, const Stat& b) { a.frames += b.frames; a.codes += b.codes; a.ok += b.ok; a.fp += b.fp; a.gs1Wrong += b.gs1Wrong; a.us.insert(a.us.end(), b.us.begin(), b.us.end()); };
        auto line = [&](const std::string& su, const std::string& c, Stat& a, Stat& b) {
            auto cell = [](Stat& s) {  // engines that did not run print "-", never a score
                char t[64];
                if (!s.frames) snprintf(t, 64, "%7s %4s %8s", "-", "-", "-");
                else if (!s.codes) snprintf(t, 64, "%7s %4d %8.3f", "n/a", s.fp, pct(s.us, .5) / 1000);
                else snprintf(t, 64, "%7.2f %4d %8.3f", 100.0 * s.ok / s.codes, s.fp, pct(s.us, .5) / 1000);
                return std::string(t);
            };
            char sp[16] = "-"; if (a.frames && b.frames) snprintf(sp, 16, "%.0fx", pct(b.us, .5) / pct(a.us, .5));
            printf("%-7s %-14s %5d | %s | %s | %s\n", su.c_str(), c.c_str(), std::max(a.codes, b.codes), cell(a).c_str(), cell(b).c_str(), sp);
        };
        for (auto& c : order) { auto& s = suiteOf[c]; if (std::find(suites.begin(), suites.end(), s) == suites.end()) suites.push_back(s); line(s, c, cu[c], zx[c]); add(cs[s], cu[c]); add(zs[s], zx[c]); }
        for (auto& s : suites) line(s, "TOTAL", cs[s], zs[s]);
        for (auto& s : suites) if (cs[s].gs1Wrong || zs[s].gs1Wrong) printf("GS1 flag mismatches in %s: cuda %d zxing %d\n", s.c_str(), cs[s].gs1Wrong, zs[s].gs1Wrong);
        for (auto& s : suites) if (engine != "cuda") printf("zxing %-7s P50 %.2f P95 %.2f P99 %.2f mean %.2f ms\n", s.c_str(), pct(zs[s].us, .5) / 1e3, pct(zs[s].us, .95) / 1e3, pct(zs[s].us, .99) / 1e3, mean(zs[s].us) / 1e3);
    }
    if (engine != "zxing" && !accuracyOnly) return latencyCuda(dir, frames, iters);
    return 0;
}
int main(int argc, char** argv) {
    try { return run(argc, argv); } catch (const std::exception& e) { printf("error: %s\n", e.what()); return 3; }
}
