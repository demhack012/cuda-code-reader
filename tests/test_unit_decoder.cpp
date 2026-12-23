// Stage 4 unit tests. Symbols come from zxing-cpp's zint-based writer; hand-built codeword
// streams (for modes the writer will not force) are cross-checked with zxing-cpp's reader.
#include "dm_decoder.h"
#include "rs_ecc200.h"

#include "CreateBarcode.h"
#include "ReadBarcode.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace dm;
static int g_checks = 0, g_fail = 0;
#define CHECK(c, ...) do { ++g_checks; if (!(c)) { if (++g_fail <= 40) { printf("FAIL %s:%d %s  ", __FILE__, __LINE__, #c); printf(__VA_ARGS__); printf("\n"); } } } while (0)

static std::mt19937 rng(20261223);
static int rnd(int a, int b) { return std::uniform_int_distribution<int>(a, b)(rng); }
static DecodeScratch S;
static DecodeResult R;

struct Sym { int rows = 0, cols = 0; std::vector<uint8_t> m; std::string bytes, aim; };

static bool zxMake(const std::string& text, int version, const char* extra, Sym& s) {
    try {
        std::string o = "version=" + std::to_string(version + 1) + extra;
        auto bc = ZXing::CreateBarcodeFromText(text, ZXing::CreatorOptions(ZXing::BarcodeFormat::DataMatrix, o));
        if (!bc.isValid()) return false;
        auto v = bc.symbol();
        s.rows = v.height(); s.cols = v.width();
        s.m.resize(s.rows * s.cols);
        for (int y = 0; y < s.rows; ++y)
            for (int x = 0; x < s.cols; ++x) s.m[y * s.cols + x] = *v.data(x, y) == 0;
        s.bytes.assign(bc.bytes().begin(), bc.bytes().end());
        s.aim = bc.symbologyIdentifier();
        return s.rows == kSymbols[version].rows && s.cols == kSymbols[version].cols;
    } catch (...) { return false; }
}

// Builds a symbol from data codewords with this project's RS encoder and placement.
static Sym build(int si, std::vector<uint8_t> cw, bool deFacto144 = true) {
    const auto& t = kSymbols[si];
    bool first = true;
    while ((int)cw.size() < t.dataCw) {
        if (first) cw.push_back(129);
        else { int v = 129 + (149 * (int(cw.size()) + 1)) % 253 + 1; cw.push_back(uint8_t(v > 254 ? v - 254 : v)); }
        first = false;
    }
    cw.resize(t.dataCw + t.eccCw);
    for (int b = 0; b < t.blocks; ++b) {
        uint8_t d[256], e[80]; int n = 0;
        for (int k = b; k < t.dataCw; k += t.blocks) d[n++] = cw[k];
        rsEncode(d, n, t.eccPerBlock, e);
        int f = si == kSize144 && deFacto144 ? (b + 2) % 10 : b;
        for (int k = f, j = 0; k < t.eccCw; k += t.blocks) cw[t.dataCw + k] = e[j++];
    }
    Sym s; s.rows = t.rows; s.cols = t.cols; s.m.assign(t.rows * t.cols, 0);
    int rh = t.regRows + 2, rw = t.regCols + 2;
    for (int y = 0; y < t.rows; ++y) for (int x = 0; x < t.cols; ++x) {
        int ry = y % rh, rx = x % rw;
        bool d = false;
        if (rx == 0 || ry == rh - 1) d = true;
        else if (ry == 0) d = rx % 2 == 0;
        else if (rx == rw - 1) d = ry % 2 == 1;
        s.m[y * t.cols + x] = d;
    }
    const uint16_t* map = placementMap(si);
    std::vector<uint8_t> used(t.rows * t.cols, 0);
    for (int k = 0; k < t.dataCw + t.eccCw; ++k)
        for (int b = 0; b < 8; ++b) { s.m[map[k * 8 + b]] = cw[k] >> (7 - b) & 1; used[map[k * 8 + b]] = 1; }
    // Untouched lower-right 2x2 of the data matrix carries a fixed pattern.
    int br = t.rows - 2, bc = t.cols - 2;
    if (!used[br * t.cols + bc]) { s.m[br * t.cols + bc] = 1; s.m[(br - 1) * t.cols + bc - 1] = 1; }
    return s;
}

static std::string zxRead(const Sym& s, std::string* aim = nullptr) {
    const int sc = 4, q = 4;
    int w = (s.cols + 2 * q) * sc, h = (s.rows + 2 * q) * sc;
    std::vector<uint8_t> im(w * h, 255);
    for (int y = 0; y < s.rows * sc; ++y) for (int x = 0; x < s.cols * sc; ++x)
        if (s.m[y / sc * s.cols + x / sc]) im[(y + q * sc) * w + x + q * sc] = 0;
    auto o = ZXing::ReaderOptions().formats(ZXing::BarcodeFormat::DataMatrix);
    auto r = ZXing::ReadBarcodes(ZXing::ImageView(im.data(), w, h, ZXing::ImageFormat::Lum), o);
    if (r.empty()) return "<none>";
    if (aim) *aim = r[0].symbologyIdentifier();
    return std::string(r[0].bytes().begin(), r[0].bytes().end());
}

static bool dec(const Sym& s, const uint8_t* conf = nullptr, bool tr = false) {
    return decodeModules(findSize(s.rows, s.cols), s.m.data(), conf, tr, S, R);
}

static std::string randText(int n, int kind) {
    static const char* sets[] = {"0123456789", "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 ", "abcdefghijklmnopqrstuvwxyz0123456789 ",
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~ "};
    std::string s; const char* a = sets[kind]; int L = (int)strlen(a);
    for (int i = 0; i < n; ++i) s += a[rnd(0, L - 1)];
    return s;
}

static void testAllSizes() {
    for (int v = 0; v < kNumSizes; ++v) {
        int done = 0;
        for (int t = 0; t < 24; ++t) {
            int kind = t % 4, cap = kSymbols[v].dataCw;
            int n = kind == 0 ? cap * 2 : kind == 3 ? cap : cap * 3 / 2;
            if (t >= 8) n = rnd(1, n);
            Sym s;
            std::string txt;
            while (n > 0) { txt = randText(n, kind); if (zxMake(txt, v, "", s)) break; n -= std::max(1, n / 20); }
            if (n <= 0) continue;
            ++done;
            bool ok = dec(s);
            CHECK(ok && R.text() == s.bytes && R.text() == txt && R.correctedCw == 0 && R.padValid && !R.isGs1,
                  "size %dx%d kind %d n %d ok=%d corr=%d pad=%d", s.rows, s.cols, kind, n, ok, R.correctedCw, R.padValid);
            CHECK(std::string(R.aim()) == "]d1" && s.aim == "]d1", "aim %s", s.aim.c_str());
            if (s.rows == s.cols) {  // mirrored symbol
                Sym m = s; int N = s.rows;
                for (int y = 0; y < N; ++y) for (int x = 0; x < N; ++x) m.m[(N - 1 - x) * N + N - 1 - y] = s.m[y * N + x];
                CHECK(dec(m, nullptr, true) && R.text() == txt && R.mirrored, "mirror %d", N);
            }
        }
        CHECK(done >= 20, "size %d only %d symbols", v, done);
        // Own encoder path must be readable by zxing (validates borders, placement and ECC layout).
        std::vector<uint8_t> cw;
        std::string want;
        for (int i = 0; i < kSymbols[v].dataCw - 1; ++i) { int d = rnd(0, 99); cw.push_back(uint8_t(130 + d)); char b[3]; snprintf(b, 3, "%02d", d); want += b; }
        Sym b = build(v, cw);
        CHECK(dec(b) && R.text() == want, "own build %d", v);
        CHECK(zxRead(b) == want, "zxing cannot read own build %dx%d", b.rows, b.cols);
    }
    Sym iso = build(kSize144, {66, 67, 68}, false);
    CHECK(dec(iso) && R.text() == "ABC" && R.correctedCw == 0, "ISO 144 ECC layout");
    Sym df;
    CHECK(zxMake("ABC", kSize144, "", df) && dec(df) && R.text() == "ABC" && R.correctedCw == 0, "de facto 144 ECC layout");
}

static void flip(Sym& s, int si, int cw, int bits) {
    for (int b = 0; b < 8; ++b) if (bits >> b & 1) s.m[placementMap(si)[cw * 8 + b]] ^= 1;
}

static void testRs() {
    // Extra pass: 144x144 in the "de facto" ECC layout (zxing-cpp's writer emits the ISO layout).
    for (int pass = 0; pass <= kNumSizes; ++pass) {
        const bool deFacto = pass == kNumSizes;
        const int v = deFacto ? kSize144 : pass;
        const auto& t = kSymbols[v];
        Sym s; std::string txt;
        if (deFacto) {
            std::vector<uint8_t> cw;
            for (int i = 0; i < 1500; ++i) { char c = char(rnd(32, 126)); txt += c; cw.push_back(uint8_t(c + 1)); }
            s = build(v, cw, true);
        } else
            for (int n = t.dataCw; n > 0; --n) { txt = randText(n, 1); if (zxMake(txt, v, "", s)) break; }
        auto blockOf = [&](int k) { return k < t.dataCw ? k % t.blocks : deFacto ? (k - t.dataCw + 8) % 10 : (k - t.dataCw) % t.blocks; };
        std::vector<std::vector<int>> pos(t.blocks);
        for (int k = 0; k < t.dataCw + t.eccCw; ++k) pos[blockOf(k)].push_back(k);
        for (int trial = 0; trial < 12; ++trial) {
            Sym e = s; int cap = t.eccPerBlock / 2, want = 0;
            for (auto& p : pos) {
                std::shuffle(p.begin(), p.end(), rng);
                int ne = trial < 6 ? cap : rnd(0, cap);
                for (int i = 0; i < ne; ++i) flip(e, v, p[i], rnd(1, 255));
                want += ne;
            }
            CHECK(dec(e) && R.text() == txt && R.correctedCw == want, "RS %dx%d corr %d want %d", t.rows, t.cols, R.correctedCw, want);
        }
        // Beyond capacity: fails without confidence, succeeds with low-confidence flags.
        int beyond = t.eccPerBlock / 2 + std::max(1, t.eccPerBlock / 5);
        if (beyond > t.eccPerBlock - 2) beyond = t.eccPerBlock - 2;
        if (beyond <= t.eccPerBlock / 2) continue;
        for (int trial = 0; trial < 6; ++trial) {
            Sym e = s; std::vector<uint8_t> conf(t.rows * t.cols, 200);
            for (auto& p : pos) {
                std::shuffle(p.begin(), p.end(), rng);
                for (int i = 0; i < beyond; ++i) {
                    int bit = rnd(0, 7); flip(e, v, p[i], 128 >> bit | rnd(0, 255));
                    for (int b = 0; b < 8; ++b) conf[placementMap(v)[p[i] * 8 + b]] = 5;
                }
            }
            bool plain = dec(e);
            CHECK(!plain || R.text() != txt, "decoded beyond capacity without erasures?");
            CHECK(dec(e, conf.data()) && R.text() == txt && R.erasuresUsed > 0, "erasures %dx%d beyond=%d", t.rows, t.cols, beyond);
        }
    }
    // Miscorrection rate on random modules must be negligible with the checks the pipeline applies.
    int accepted = 0;
    for (int i = 0; i < 200000; ++i) {
        Sym s; s.rows = s.cols = 10; s.m.resize(100);
        for (auto& m : s.m) m = rng() & 1;
        if (dec(s) && R.padValid && R.minSpare >= 1) ++accepted;
    }
    CHECK(accepted <= 5, "random 10x10 accepted %d / 200000", accepted);
    printf("  random 10x10 matrices accepted: %d / 200000\n", accepted);
}

// ---- mode streams ----
static void trip(std::vector<uint8_t>& o, int a, int b, int c) { int v = 1600 * a + 40 * b + c + 1; o.push_back(v >> 8); o.push_back(v & 255); }
static void vals(std::vector<uint8_t>& o, std::vector<int> v) { while (v.size() % 3) v.push_back(0); for (size_t i = 0; i < v.size(); i += 3) trip(o, v[i], v[i + 1], v[i + 2]); }
static int c40v(char c, bool text) { return c == ' ' ? 3 : c <= '9' ? c - '0' + 4 : c - (text ? 'a' : 'A') + 14; }
static int fit(size_t n) { for (int i = 0; i < kNumSquare; ++i) if (kSymbols[i].dataCw >= (int)n) return i; return -1; }

static void both(const char* name, const std::vector<uint8_t>& cw, const std::string& want, const char* aim = "]d1") {
    Sym s = build(fit(cw.size()), cw);
    bool ok = dec(s);
    CHECK(ok && R.text() == want && aim == std::string(R.aim()), "%s ok=%d got '%.*s'", name, ok, R.payloadLen, R.payload);
    std::string za, z = zxRead(s, &za);
    CHECK(z == want && za == aim, "%s: zxing disagrees: '%s' %s", name, z.c_str(), za.c_str());
}

static void testModes() {
    both("ascii", {'A' + 1, 'z' + 1, 130 + 42, 1, 128, 130 + 7}, std::string("Az42\0\x7f" "07", 8));
    { std::vector<uint8_t> c = {235, uint8_t(0xE9 - 128 + 1), 66}; both("upper shift", c, "\xE9" "A"); }
    for (bool text : {false, true}) {
        std::vector<uint8_t> c = {uint8_t(text ? 239 : 230)}; std::string w = text ? "hello 123 world9" : "HELLO 123 WORLD9"; std::vector<int> v;
        w += w.substr(0, 2);
        for (char ch : w) v.push_back(c40v(ch, text));
        vals(c, v); c.push_back(254); c.push_back('!' + 1); both(text ? "text" : "c40", c, w + "!");
        // Shift 1 / 2 / 3 / upper shift
        c = {uint8_t(text ? 239 : 230)};
        vals(c, {0, 9, 1, 0, 1, 26, 2, 1, 2, 27, 1, 30, 0, 5}); c.push_back(254); c.push_back(67);
        both(text ? "text shifts" : "c40 shifts", c, std::string(text ? "\t!_A{" : "\t!_a{") + char(133) + "" + std::string() + "B");
    }
    { std::vector<uint8_t> c = {238}; vals(c, {0, 1, 2, 3, 4, 13, 14, 39, 20}); c.push_back(254); c.push_back(131); both("x12", c, "\r*> 09AZG01"); }
    { // EDIFACT with unlatch at every phase
        for (int n = 0; n < 8; ++n) {
            std::string w; std::vector<int> v;
            for (int i = 0; i < n + 1; ++i) { char ch = "AB.12Z?^@ "[i]; w += ch; v.push_back(ch & 63); }
            v.push_back(31); while (v.size() % 4) v.push_back(0);
            std::vector<uint8_t> c = {240}; int need = ((n + 2) * 6 + 7) / 8;
            std::vector<uint8_t> b; for (size_t i = 0; i < v.size(); i += 4) { int x = v[i] << 18 | v[i + 1] << 12 | v[i + 2] << 6 | v[i + 3]; b.push_back(x >> 16); b.push_back(x >> 8); b.push_back(x); }
            b.resize(need); c.insert(c.end(), b.begin(), b.end());
            for (char ch : std::string("END")) c.push_back(ch + 1);
            both("edifact", c, w + "END");
        }
    }
    for (int len : {1, 5, 249, 250, 251, 600}) for (bool toEnd : {false, true}) {
        std::vector<uint8_t> c = {66, 231}; std::string w = "A";
        auto put = [&](int v) { c.push_back(uint8_t(v + (149 * (int(c.size()) + 1)) % 255 + 1)); };
        int total = len;
        if (toEnd) { int si = fit(c.size() + 1 + len); total = kSymbols[si].dataCw - 3; put(0); }
        else if (len < 250) put(len); else { put(249 + len / 250); put(len % 250); }
        for (int i = 0; i < total; ++i) { int b = rnd(0, 255); put(b); w += char(b); }
        if (!toEnd) { c.push_back(67); w += "B"; }
        both("base256", c, w);
    }
    { // mode switching in one symbol
        std::vector<uint8_t> c = {230}; vals(c, {14, 15, 16}); c.push_back(254); c.push_back(239); vals(c, {14, 15, 16}); c.push_back(254);
        c.push_back(238); vals(c, {14, 15, 16}); c.push_back(254); c.push_back(142); both("switch", c, "ABCabcABC12");
    }
    both("macro05", {236, 66, 67}, "[)>\x1E" "05\x1D" "AB\x1E\x04");
    both("macro06", {237, 66, 67}, "[)>\x1E" "06\x1D" "AB\x1E\x04");
    { Sym s = build(4, {241, 27, 66}); CHECK(dec(s) && R.eci == 26 && R.text() == "A", "eci %d", R.eci); }
    { Sym s = build(4, {241, 129, 5, 66}); CHECK(dec(s) && R.eci == 254 + 4 + 127, "eci2 %d", R.eci); }
    // GS1: FNC1 as ASCII 232 and as C40 shift-2 + 27
    std::string w = "0109501101530003" "10AB12\x1D" "21XYZ9";
    std::vector<uint8_t> a = {232};
    for (size_t i = 0; i < 16; i += 2) a.push_back(130 + (w[i] - '0') * 10 + w[i + 1] - '0');
    std::vector<uint8_t> c = a;
    for (int x : {140, 66, 67, 142, 232, 151, 'X' + 1, 'Y' + 1, 'Z' + 1, '9' + 1}) c.push_back(uint8_t(x));
    both("gs1 ascii fnc1", c, w, "]d2");
    c = a; c.push_back(230);
    vals(c, {5, 4, 14, 15, 5, 6, 1, 27, 6, 5, 37, 38, 39, 13, 3}); c.push_back(254);
    both("gs1 c40 fnc1", c, w + " ", "]d2");
    { std::vector<uint8_t> bad = {66, 232, 66}; Sym s = build(4, bad); CHECK(dec(s) && !R.isGs1 && R.text() == "A\x1D" "A", "fnc1 not first"); }
}

static std::string gtin(int seed) {
    std::mt19937 g(seed); std::string s = "0"; for (int i = 0; i < 12; ++i) s += char('0' + g() % 10);
    int sum = 0; for (int i = 0; i < 13; ++i) sum += (s[i] - '0') * (i % 2 ? 1 : 3); return s + char('0' + (10 - sum % 10) % 10);
}

static void testGs1() {
    Gs1Fields f;
    std::string g = gtin(1);
    CHECK(gs1Mod10Valid(g), "gtin");
    // Independent GS1 writer, all sizes that fit
    int made = 0;
    for (int v = 0; v < kNumSizes; ++v) for (int t = 0; t < 6; ++t) {
        std::string gt = gtin(v * 100 + t), batch = randText(rnd(1, 8), 1), ser = randText(rnd(1, 8), 1);
        for (auto* p : {&batch, &ser}) std::replace(p->begin(), p->end(), ' ', '-');
        std::string h = "[01]" + gt + "[17]271231[10]" + batch + "[21]" + ser; Sym s;
        if (!zxMake(h, v, ",gs1", s)) continue;
        ++made;
        std::string want = "01" + gt + "1727123110" + batch + "\x1D" "21" + ser;
        CHECK(dec(s) && R.isGs1 && R.text() == want && R.text() == s.bytes, "gs1 size %d", v);
        parseGs1(R.text(), f);
        CHECK(f.wellFormed && f.count == 4 && !strcmp(f.el[3].ai, "21") && R.text().substr(f.el[3].offset, f.el[3].len) == ser, "gs1 fields");
    }
    CHECK(made > 100, "made %d", made);
    parseGs1("01" + g + "3103001234" "15260229" "37" "12\x1D" "400PO-77\x1D" "8005001234", f);
    CHECK(f.wellFormed && f.count == 6 && !strcmp(f.el[1].ai, "3103") && !strcmp(f.el[4].ai, "400"), "mixed %d", f.count);
    std::string bad = g; bad[13] = bad[13] == '9' ? '0' : bad[13] + 1;
    parseGs1("01" + bad, f); CHECK(!f.wellFormed && f.count == 1 && !f.el[0].valid, "bad check digit");
    parseGs1("17261301", f); CHECK(!f.wellFormed, "bad month");
    parseGs1("17260231", f); CHECK(!f.wellFormed, "Feb 31");
    parseGs1("17260200", f); CHECK(f.wellFormed, "day 00");
    parseGs1("0109501", f); CHECK(!f.wellFormed, "short gtin");
    parseGs1("10ABCDEFGHIJKLMNOPQRSTUV", f); CHECK(!f.wellFormed, "batch > 20");
    parseGs1("4109501101530003" "10X", f); CHECK(f.wellFormed && f.count == 2, "41x");
    parseGs1("05123", f); CHECK(!f.wellFormed, "unknown AI");
    parseGs1("", f); CHECK(!f.wellFormed, "empty");
}

static void testRsPaths() {  // vectorised decoder must agree with the scalar reference, including failures
    int fails = 0, fixes = 0;
    for (int it = 0; it < 60000; ++it) {
        const auto& t = kSymbols[rnd(0, kNumSizes - 1)];
        const int n = t.eccPerBlock, nd = std::max(1, t.dataCw / t.blocks), len = nd + n;
        uint8_t a[256], b[256], c[256], er[80];
        for (int i = 0; i < nd; ++i) a[i] = uint8_t(rng());
        rsEncode(a, nd, n, a + nd); memcpy(c, a, len);
        const int ne = rnd(0, 3) ? 0 : rnd(0, n); std::vector<int> p(len); for (int i = 0; i < len; ++i) p[i] = i;
        std::shuffle(p.begin(), p.end(), rng);
        for (int i = 0; i < ne; ++i) { er[i] = uint8_t(p[i]); a[p[i]] = uint8_t(rng()); }
        const int bad = std::min(len - ne, rnd(0, (n - ne) / 2 + 2));
        for (int i = 0; i < bad; ++i) a[p[ne + i]] ^= uint8_t(rnd(1, 255));
        memcpy(b, a, len);
        const int r1 = rsDecode(a, len, n, er, ne), r2 = rsDecodeScalar(b, len, n, er, ne);
        CHECK(r1 == r2 && !memcmp(a, b, len), "rs paths n=%d ne=%d bad=%d: %d vs %d", n, ne, bad, r1, r2);
        if (2 * bad + ne <= n) { CHECK(r1 >= 0 && !memcmp(a, c, len), "within capacity n=%d ne=%d bad=%d", n, ne, bad); ++fixes; } else fails += r1 < 0;
    }
    printf("  RS cross-check: %d repairable, %d rejected\n", fixes, fails);
}

static void timing() {
    for (int v : {0, 7, 14, 23}) {
        std::vector<uint8_t> cw(kSymbols[v].dataCw - 1, 142); Sym s = build(v, cw), e = s;
        for (int k = 0; k < kSymbols[v].blocks * (kSymbols[v].eccPerBlock / 2); ++k) flip(e, v, k, 255);
        auto run = [&](const Sym& x) { auto a = std::chrono::steady_clock::now(); for (int i = 0; i < 500; ++i) dec(x); return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count() / 500; };
        printf("  %3dx%-3d clean %.2f us, max errors %.2f us\n", s.rows, s.cols, run(s), run(e));
    }
}

int main() {
    decoderWarmup();
    testAllSizes(); printf("sizes: %d checks, %d failures\n", g_checks, g_fail);
    testRs();       printf("+rs: %d checks, %d failures\n", g_checks, g_fail);
    testModes();    printf("+modes: %d checks, %d failures\n", g_checks, g_fail);
    testGs1();      printf("+gs1: %d checks, %d failures\n", g_checks, g_fail);
    testRsPaths();  printf("+rs paths: %d checks, %d failures\n", g_checks, g_fail);
    timing();
    return g_fail != 0;
}
