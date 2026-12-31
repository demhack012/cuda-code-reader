#ifndef HAVE_CUDA_PIPELINE
static std::vector<Det> runCuda(const uint8_t*, int, int, double&) { return {}; }
static int latencyCuda(const std::string&, const std::vector<Frame>&, int) { return 0; }
#else
using cuda_code_reader::PipelineContext;
static PipelineContext& ctxFor(int w, int h) {
    static std::map<std::pair<int, int>, std::unique_ptr<PipelineContext>> m;
    auto& p = m[{w, h}];
    if (!p) { p = std::make_unique<PipelineContext>(w, h, 2); if (std::getenv("DM_RECOVER")) p->setRecovery(std::atoi(std::getenv("DM_RECOVER"))); if (std::getenv("DM_SMALL")) p->setSmallCodes(std::atoi(std::getenv("DM_SMALL")));
        const unsigned D = cuda_code_reader::formatBit(cuda_code_reader::Format::DataMatrix), Q = cuda_code_reader::formatBit(cuda_code_reader::Format::QRCode);
        p->setFormats(g_formats == "dm" ? D : g_formats == "qr" ? Q : g_formats == "linear" ? dm::kLinearFormats & dm::kDefaultFormats : g_formats == "every" ? dm::kAllFormats : g_formats == "nostacked" ? dm::kDefaultFormats & ~dm::kStackedFormats : g_formats == "common" ? dm::kDefaultFormats & ~(dm::kStackedFormats | dm::kAnchorFormats) : dm::kDefaultFormats); }  // see setRecovery
    return *p;
}
static void stage(PipelineContext& c, int slot, const uint8_t* img, int w, int h) {
    for (int y = 0; y < h; ++y) std::memcpy(c.hostInput(slot) + size_t(y) * c.hostPitch(), img + size_t(y) * w, w);
}
static cuda_code_reader::FrameStats g_stats;
static std::vector<Det> runCuda(const uint8_t* img, int w, int h, double& us) {
    PipelineContext& c = ctxFor(w, h);
    stage(c, 0, img, w, h);
    auto t = Clock::now();
    c.submitHost(0);
    const auto& r = c.wait(0);
    us = usSince(t);
    g_stats = r.stats;
    std::vector<Det> v;
    for (auto& d : r.codes) { Det o{std::string(d.text()) + (d.message.addOn[0] ? " " : "") + d.message.addOn, d.message.isGs1, 0, 0, d.rows, d.cols}; d.center(o.x, o.y); v.push_back(o); }
    return v;
}

// Three frame classes per image size; every run cycles through its frames, all pre-loaded in RAM.
static int latencyCuda(const std::string& dir, const std::vector<Frame>& frames, int iters) {
    struct Set { const char* name; std::function<bool(const Frame&)> sel; double devLimit, hostLimit; };
    const Set sets[] = {
        {"typical (1-10 codes)", [](const Frame& f) { return f.cat == "multi_1" || f.cat == "multi_2" || f.cat == "multi_5" || f.cat == "multi_10"; }, 850, 1000},
        {"20 codes", [](const Frame& f) { return f.cat == "multi_20"; }, 850, 1000},
        {"50 codes", [](const Frame& f) { return f.cat == "multi_50"; }, 0, 0},
        {"industrial stress", [](const Frame& f) { return f.suite == "stress"; }, 850, 1000},
        {"clutter, 0 codes", [](const Frame& f) { return f.suite == "neg"; }, 1000, 1000}};
    bool pass = true;
    auto gate = [&](double v, double lim) { if (!lim) return "  -  "; if (v < lim) return "PASS"; pass = false; return "FAIL"; };
    printf("\nLatency in us, %d iterations after 100 warm-up runs, steady_clock\n%-10s %-22s %-7s %7s %7s %7s %7s\n", iters, "image", "frames", "input", "mean", "P50", "P95", "P99");
    for (auto [w, h] : {std::pair{2048, 1200}, {1936, 1216}}) {
        PipelineContext& c = ctxFor(w, h);
        for (const Set& s : sets) {
            std::vector<std::vector<uint8_t>> im;
            for (auto& f : frames) if (f.w == w && f.h == h && s.sel(f)) im.push_back(loadFrame(dir, f));
            if (im.empty()) continue;
            std::vector<double> dev, host, cpu, cq, cl, cr; int differ = 0;
            for (int i = -100; i < iters; ++i) {
                stage(c, 0, im[size_t(i + 100) % im.size()].data(), w, h);
                auto t = Clock::now(); c.submitHost(0); const size_t nHost = c.wait(0).codes.size(); double a = usSince(t);
                c.uploadOnly(0);  // submitHost does not fill the device image: the device run needs this frame there
                t = Clock::now(); c.submitDevice(0); auto& r = c.wait(0); double b = usSince(t);
                differ += r.codes.size() != nHost;
                if (i >= 0) { host.push_back(a); dev.push_back(b); cpu.push_back(r.stats.cpuDecodeUs); cq.push_back(r.stats.qrUs); cl.push_back(r.stats.linearUs); cr.push_back(r.stats.recoveryUs); }
            }
            char res[16]; snprintf(res, 16, "%dx%d", w, h);
            printf("%-10s %-22s %-7s %7.0f %7.0f %7.0f %7.0f  %s\n", res, s.name, "device", mean(dev), pct(dev, .5), pct(dev, .95), pct(dev, .99), gate(pct(dev, .95), s.devLimit));
            printf("%-10s %-22s %-7s %7.0f %7.0f %7.0f %7.0f  %s\n", res, s.name, "host", mean(host), pct(host, .5), pct(host, .95), pct(host, .99), gate(pct(host, .95), s.hostLimit));
            printf("%-10s %-22s %-7s %7.0f %7.0f %7.0f %7.0f\n", res, s.name, " (CPU)", mean(cpu), pct(cpu, .5), pct(cpu, .95), pct(cpu, .99));
            printf("    of which P50/P95: QR %.0f/%.0f | linear %.0f/%.0f | recovery pass %.0f/%.0f\n", pct(cq, .5), pct(cq, .95), pct(cl, .5), pct(cl, .95), pct(cr, .5), pct(cr, .95));
            if (differ) printf("    note: %d of %d runs found a different number of codes through the two inputs (atomic append order)\n", differ, iters + 100);
            // Per-stage CUDA events (kernels launched one by one, not through the graph).
            std::map<std::string, std::vector<double>> st; std::vector<std::string> names; std::vector<double> up, tot;
            for (int i = 0; i < 300; ++i) {
                stage(c, 0, im[size_t(i) % im.size()].data(), w, h); up.push_back(c.uploadOnly(0)); double sum = 0;
                for (auto& t : c.profile(0)) { if (st.find(t.name) == st.end()) names.push_back(t.name); st[t.name].push_back(t.us); sum += t.us; }
                tot.push_back(sum);
            }
            printf("    CUDA events P50/P95: H2D %.0f/%.0f", pct(up, .5), pct(up, .95));
            for (auto& n : names) printf(" | %s %.0f/%.0f", n.c_str(), pct(st[n], .5), pct(st[n], .95));
            printf(" | GPU sum %.0f/%.0f\n", pct(tot, .5), pct(tot, .95));
        }
        {   // The slowest single clutter frame, by median of 40 runs, then measured on its own.
            const Frame* worst = nullptr; double top = 0;
            auto timeHost = [&](const Frame& f, int n) {
                const auto im = loadFrame(dir, f); std::vector<double> t[2];
                for (int i = -10; i < n; ++i) {
                    stage(c, 0, im.data(), w, h);
                    auto a = Clock::now(); c.submitHost(0); c.wait(0); const double x = usSince(a);
                    if (n > 100) c.uploadOnly(0); else if (i == -10) c.uploadOnly(0);
                    a = Clock::now(); c.submitDevice(0); c.wait(0); const double y = usSince(a);
                    if (i >= 0) { t[0].push_back(x); t[1].push_back(y); }
                }
                return std::array<std::vector<double>, 2>{t[0], t[1]};
            };
            for (auto& f : frames) if (f.w == w && f.h == h && f.suite == "neg") { auto t = timeHost(f, 40); const double m = pct(t[0], .5); if (m > top) { top = m; worst = &f; } }
            if (worst) {
                auto t = timeHost(*worst, iters); char res[16]; snprintf(res, 16, "%dx%d", w, h);
                printf("%-10s worst clutter frame: %s\n", res, worst->file.c_str());
                for (int k = 1; k >= 0; --k) printf("%-10s %-22s %-7s %7.0f %7.0f %7.0f %7.0f  %s\n", res, "worst clutter frame", k ? "device" : "host", mean(t[k]), pct(t[k], .5), pct(t[k], .95), pct(t[k], .99), gate(pct(t[k], .95), 1000));
            }
        }
        // Overlapped streaming with two slots.
        std::vector<const Frame*> fs; for (auto& f : frames) if (f.w == w && f.h == h && f.cat.rfind("multi_", 0) == 0 && f.codes.size() <= 20) fs.push_back(&f);
        if (fs.empty()) continue;
        stage(c, 0, loadFrame(dir, *fs[0]).data(), w, h); stage(c, 1, loadFrame(dir, *fs[fs.size() / 2]).data(), w, h);
        c.submitHost(0); c.submitHost(1);
        const int N = 2 * iters; auto t = Clock::now();
        for (int i = 0; i < N; ++i) { c.wait(i & 1); c.submitHost(i & 1); }
        double fps = N / (usSince(t) * 1e-6); c.wait(0); c.wait(1);
        printf("%dx%d double-buffered throughput incl. upload: %.0f FPS  %s\n", w, h, fps, fps > 1000 ? "PASS" : "FAIL"); pass &= fps > 1000;
    }
    printf("latency gates: %s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
#endif
