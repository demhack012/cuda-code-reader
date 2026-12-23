// QR and linear decoder tests on ideal symbols from zxing-cpp's zint-based writer.
#include "anchor_codes.h"
#include "databar.h"
#include "pdf417.h"
#include "postal.h"
#include "maxicode.h"
#include "hanxin.h"
#include "dotcode.h"
#include "linear_decoder.h"
#include "qr_decoder.h"

#include "CreateBarcode.h"

#include <chrono>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

using namespace dm;
using ZXing::BarcodeFormat;
static int g_checks = 0, g_fail = 0;
#define CHECK(c, ...) do { ++g_checks; if (!(c)) { if (++g_fail <= 40) { printf("FAIL %d %s  ", __LINE__, #c); printf(__VA_ARGS__); printf("\n"); } } } while (0)
static std::mt19937 rng(20261224);
static int rnd(int a, int b) { return std::uniform_int_distribution<int>(a, b)(rng); }
static std::string text(int n, const std::string& cs) { std::string s; while (n--) s += cs[rnd(0, int(cs.size()) - 1)]; return s; }
struct Sym { int rows, cols; std::vector<uint8_t> m; std::string bytes, aim; };
static bool make(const std::string& t, BarcodeFormat f, const std::string& opt, Sym& s) {
    try {
        auto b = ZXing::CreateBarcodeFromText(t, ZXing::CreatorOptions(f, opt)); if (!b.isValid()) return false;
        auto v = b.symbol(); s.rows = v.height(); s.cols = v.width(); s.m.resize(s.rows * s.cols);
        for (int y = 0; y < s.rows; ++y) for (int x = 0; x < s.cols; ++x) s.m[y * s.cols + x] = *v.data(x, y) == 0;
        s.bytes.assign(b.bytes().begin(), b.bytes().end()); s.aim = b.symbologyIdentifier(); return true;
    } catch (...) { return false; }
}
extern "C" __declspec(dllimport) int zintref_encode(int, int, int, int, int, const unsigned char*, int, unsigned char*, int, int*, int*, float*, char*);
struct Zint { int rows = 0, cols = 0; std::vector<uint8_t> m; float h[200]; char err[100]; };
static bool zint(int sym, const std::string& t, Zint& z, int mode = 0, int o1 = -1, int o2 = 0, int o3 = 0) {
    static std::vector<uint8_t> buf(1 << 20);
    if (zintref_encode(sym, mode, o1, o2, o3, (const unsigned char*)t.data(), int(t.size()), buf.data(), int(buf.size()), &z.rows, &z.cols, z.h, z.err)) return false;
    z.m.assign(buf.begin(), buf.begin() + z.rows * z.cols); return true;
}
// Edges of one row with print gain and edge noise (in modules), 3 px per module.
static std::vector<float> edgesOf(const uint8_t* m, int n, float gain, float noise) {
    std::vector<float> e;
    for (int x = 0; x <= n; ++x) { const int a = x ? m[x - 1] : 0, b = x < n ? m[x] : 0; if (a != b) e.push_back((x + (b ? -gain : gain) / 2 + std::normal_distribution<float>(0, noise)(rng)) * 3); }
    return e;
}
static const std::string DIG = "0123456789", UP = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789", ANY = UP + "abcdefghijklmnopqrstuvwxyz-./:=&?";
static DecodeResult R;

static void testQr() {
    qrWarmup(); int versions = 0;
    for (int v = 1; v <= 40; ++v) for (const char* ec : {"L", "M", "Q", "H"}) {
        Sym s; bool ok = false;
        for (int n = 7089; n > 0 && !ok; n = n * 9 / 10) ok = make(text(n / 3 + 1, v % 3 == 0 ? DIG : v % 3 == 1 ? UP : ANY), BarcodeFormat::QRCode, std::string("version=") + std::to_string(v) + ",ec_level=" + ec, s) && s.rows == 17 + 4 * v;
        CHECK(ok, "no symbol v%d %s", v, ec); if (!ok) continue;
        ++versions;
        const int D = s.rows; std::vector<uint8_t> z(D * D), t(D * D);
        for (int i = 0; i < D * D; ++i) z[i] = s.m[i] ? 255 : 0;
        CHECK(decodeQr(z.data(), D, 0, R) && R.text() == s.bytes && R.correctedCw == 0 && R.padValid, "v%d %s", v, ec);
        for (int y = 0; y < D; ++y) for (int x = 0; x < D; ++x) t[x * D + y] = z[y * D + x];
        CHECK(decodeQr(t.data(), D, 0, R) && R.text() == s.bytes && R.mirrored, "mirror v%d %s", v, ec);
        // damage: a solid block over about 2 % of the area stays within every level's capacity on larger symbols
        const int b = v < 5 ? 1 : D / 9; for (int y = 0; y < b; ++y) for (int x = 0; x < b; ++x) z[(D / 2 + y) * D + D / 2 + x] ^= 255;
        CHECK(decodeQr(z.data(), D, 0, R) && R.text() == s.bytes, "damaged v%d %s", v, ec);
        for (auto& c : z) c = uint8_t(rng());
        CHECK(!decodeQr(z.data(), D, 0, R), "random modules v%d", v);
    }
    Sym s; CHECK(make("[01]09501101530003[10]ABC123[21]77", BarcodeFormat::QRCode, "gs1", s), "gs1 writer");
    std::vector<uint8_t> z(s.m.size()); for (size_t i = 0; i < z.size(); ++i) z[i] = s.m[i] ? 255 : 0;
    CHECK(decodeQr(z.data(), s.rows, 0, R) && R.text() == s.bytes && R.aim() == s.aim, "gs1 %s", R.aim());
    printf("  %d version/level pairs\n", versions);
}
static void testRs() {
    for (int it = 0; it < 20000; ++it) {  // random error patterns on the all-zero codeword and on shifted sums of it
        const int n = 2 * rnd(4, 15), len = n + rnd(1, 120), e = rnd(0, n / 2); uint8_t a[160] = {}; std::vector<int> p(len);
        for (int i = 0; i < len; ++i) p[i] = i; std::shuffle(p.begin(), p.end(), rng);
        for (int i = 0; i < e; ++i) a[p[i]] = uint8_t(rnd(1, 255));
        const int r = qrRsDecode(a, len, n); bool zero = true; for (int i = 0; i < len; ++i) zero &= a[i] == 0;
        CHECK(r == e && zero, "rs n=%d len=%d e=%d r=%d", n, len, e, r);
    }
}
static void testLinear() {
    struct K { BarcodeFormat f; Format g; const char* opt; }; int per[8] = {}, skipped = 0;
    const K k[] = {{BarcodeFormat::Code128, Format::Code128, ""}, {BarcodeFormat::Code128, Format::Code128, "gs1"}, {BarcodeFormat::EAN13, Format::EAN13, ""}, {BarcodeFormat::UPCA, Format::EAN13, ""},
                   {BarcodeFormat::EAN8, Format::EAN8, ""}, {BarcodeFormat::UPCE, Format::UPCE, ""}, {BarcodeFormat::Code39, Format::Code39, ""}, {BarcodeFormat::ITF, Format::ITF, ""}};
    for (int it = 0; it < 24000; ++it) {
        const int c = it % 8; std::string t;
        switch (c) {
            case 0: t = text(rnd(1, 30), it & 8 ? ANY : it & 16 ? DIG : UP); break;
            case 1: t = "[01]09501101530003[10]" + text(rnd(1, 12), ANY.substr(0, 62)) + "[21]" + text(rnd(1, 8), DIG); break;
            case 2: t = text(12, DIG); break; case 3: t = text(11, DIG); break; case 4: t = text(7, DIG); break; case 5: t = "0" + text(6, DIG); break;
            case 6: t = text(rnd(2, 20), UP + "-. $/+%"); if (t[0] == ' ' || t.back() == ' ') t = "A" + t + "Z"; break; default: t = text(2 * rnd(3, 12), DIG);
        }
        Sym s; if (!make(t, k[c].f, k[c].opt, s)) { if (c == 5) { ++skipped; continue; } CHECK(false, "writer %d '%s'", c, t.c_str()); continue; }
        std::vector<float> e; const float gain = (it % 5 - 2) * .1f, m = 3.f;  // print gain up to +-0.2 module, slight edge noise
        for (int x = 0; x <= s.cols; ++x) { const int a = x ? s.m[x - 1] : 0, b = x < s.cols ? s.m[x] : 0; if (a != b) e.push_back((x + (b ? -gain : gain) / 2 + std::normal_distribution<float>(0, .03f)(rng)) * m); }
        bool fd = true; if (it & 32) { std::vector<float> r; for (size_t i = e.size(); i--;) r.push_back(1000 - e[i]); e = r; }
        LinearResult r[4]; const int n = decodeLinear(e.data(), int(e.size()), fd, kDefaultFormats, r, 4);
        const bool ok = n == 1 && r[0].view() == s.bytes && r[0].format == k[c].g && r[0].first == 0 && r[0].last == int(e.size()) - 1 && r[0].gs1 == (c == 1);
        CHECK(ok, "kind %d '%s' -> n=%d '%.*s'", c, s.bytes.c_str(), n, n ? r[0].len : 0, r[0].text); per[c] += ok;
    }
    int fp = 0, total = 200000; std::gamma_distribution<float> G(2.f, 1.f);
    for (int it = 0; it < total; ++it) { float e[200], x = 0; for (float& v : e) v = x += 1 + G(rng) + (rnd(0, 40) == 0 ? 20 : 0); LinearResult r[4]; fp += decodeLinear(e, 200, true, kDefaultFormats, r, 4) > 0; }
    printf("  linear per kind:"); for (int p : per) printf(" %d", p); printf(" of 3000 (writer refused %d UPC-E); %d of %d random lines decode to something\n", skipped, fp, total);
}
// Linear types that only Zint can draw: every row must give exactly the text, in both directions, with print gain.
struct ZKind { const char* name; int sym; Format f; std::string (*text)(); std::string (*want)(const std::string&); int o2; bool oneWay = false; };
static std::string same(const std::string& s) { return s; }
static std::string luhn(const std::string& s) { int t = 0; for (size_t i = 0; i < s.size(); ++i) { int q = (s[s.size() - 1 - i] - '0') * (i & 1 ? 1 : 2); t += q > 9 ? q - 9 : q; } return s + char('0' + (10 - t % 10) % 10); }
static std::string c11(const std::string& s, int checks) {
    std::string r = s;
    for (int c = 0; c < checks; ++c) { int t = 0, m = int(r.size()); for (int i = 0; i < m; ++i) t += (r[i] == '-' ? 10 : r[i] - '0') * ((m - 1 - i) % (c ? 9 : 10) + 1); r += "0123456789-"[t % 11]; }
    return r;
}
static const ZKind kZint[] = {
    {"Code 93", 25, Format::Code93, [] { return text(rnd(1, 20), rnd(0, 1) ? UP + "-. $/+%" : ANY + "!#(),;<>@[]_{}~"); }, same, 0},
    {"Codabar", 18, Format::Codabar, [] { return text(1, "ABCD") + text(rnd(3, 18), DIG + "-$:/.+") + text(1, "ABCD"); }, same, 0},
    {"MSI", 47, Format::MSI, [] { return text(rnd(3, 16), DIG); }, luhn, 1},
    {"Code 11", 1, Format::Code11, [] { return text(rnd(3, 16), DIG + "-"); }, [](const std::string& s) { return c11(s, 2); }, 0},
    {"Code 11, one check", 1, Format::Code11, [] { return text(rnd(3, 16), DIG + "-"); }, [](const std::string& s) { return c11(s, 1); }, 1},
    {"2 of 5 Industrial", 7, Format::Industrial25, [] { return text(rnd(6, 16), DIG); }, same, 0},
    {"2 of 5 IATA", 4, Format::Industrial25, [] { return text(rnd(6, 16), DIG); }, same, 0},
    {"2 of 5 Matrix", 2, Format::Matrix25, [] { return text(rnd(6, 16), DIG); }, same, 0},
    {"2 of 5 Data Logic", 6, Format::Matrix25, [] { return text(rnd(6, 16), DIG); }, same, 0},
    {"Pharmacode", 51, Format::Pharmacode, [] { for (;;) { const int v = rnd(64, 131069); if ((v + 1) & v && (v + 2) & (v + 1)) return std::to_string(v); } }, same, 0, true},
};
static void testZintLinear() {
    for (const ZKind& k : kZint) {
        int ok = 0, n = 3000;
        for (int it = 0; it < n; ++it) {
            const std::string t = k.text(); Zint z;
            if (!zint(k.sym, t, z, 0, -1, k.o2)) { CHECK(false, "%s writer '%s': %s", k.name, t.c_str(), z.err); continue; }
            auto e = edgesOf(z.m.data(), z.cols, (it % 5 - 2) * .1f, .03f);
            if ((it & 32) && !k.oneWay) { std::vector<float> r; for (size_t i = e.size(); i--;) r.push_back(5000 - e[i]); e = r; }
            LinearResult r[4]; const int c = decodeLinear(e.data(), int(e.size()), true, kDefaultFormats | formatBit(k.f), r, 4);
            const bool good = c == 1 && r[0].view() == k.want(t) && r[0].format == k.f && r[0].first == 0 && r[0].last == int(e.size()) - 1;
            ok += good;
            if (!good) printf("    %s '%s' -> n=%d '%.*s'\n", k.name, t.c_str(), c, c ? r[0].len : 0, r[0].text);
        }
        CHECK(ok >= n - 3, "%s: %d of %d", k.name, ok, n);  // the edge noise may cost a few
        printf("  %-20s %d of %d\n", k.name, ok, n);
    }
    int ok = 0, refused = 0;  // EAN/UPC with an add-on
    for (int it = 0; it < 3000; ++it) {
        const int kind = it % 3; const std::string a = text(it & 1 ? 5 : 2, DIG); Zint z;
        if (!zint(kind == 0 ? 15 : kind == 1 ? 34 : 37, text(kind == 0 ? 12 : kind == 1 ? 11 : 6, DIG) + "+" + a, z, 0, -1, 0)) { ++refused; continue; }  // UPC-E has inputs that are not allowed
        const auto e = edgesOf(z.m.data(), z.cols, (it % 5 - 2) * .08f, .03f); LinearResult r[4]; const int c = decodeLinear(e.data(), int(e.size()), true, kDefaultFormats, r, 4);
        const bool good = c == 1 && r[0].addOn == a; CHECK(good, "add-on %s -> n=%d '%s', last %s '%.*s'", a.c_str(), c, c ? r[0].addOn : "", c ? formatName(r[c - 1].format) : "", c ? r[c - 1].len : 0, c ? r[c - 1].text : ""); ok += good;
    }
    printf("  EAN/UPC add-on       %d of 3000 (writer refused %d)\n", ok, refused);
}
// DataBar: all rows of a symbol are scanned several times like the pipeline does, then assembled.
static void testDataBar() {
    struct K { const char* name; int sym; Format f; int o2; };
    static const K ks[] = {{"DataBar", 29, Format::DataBar, 0}, {"DataBar Stacked", 79, Format::DataBar, 0}, {"DataBar Stacked Omni", 80, Format::DataBar, 0},
        {"DataBar Limited", 30, Format::DataBarLimited, 0}, {"DataBar Expanded", 31, Format::DataBarExpanded, 0}, {"DataBar Exp. Stacked", 81, Format::DataBarExpanded, 0}};
    for (const K& k : ks) {
        int ok = 0, writer = 0;
        for (int it = 0; it < 3000; ++it) {
            std::string t, want; Zint z; const bool ex = k.f == Format::DataBarExpanded;
            auto gtin = [&](const std::string& s) { int q = 0; for (int i = 0; i < 13; ++i) q += (s[i] - '0') * (i & 1 ? 1 : 3); return s + char('0' + (10 - q % 10) % 10); };
            const std::string g = gtin((k.f == Format::DataBarLimited ? text(1, "01") : ex && it % 3 ? "9" : text(1, DIG)) + text(12, DIG)), date = "2" + text(1, DIG) + "0" + std::to_string(rnd(1, 9)) + "1" + text(1, DIG);
            if (!ex) { t = g.substr(0, 13); want = "01" + g; }
            else switch (it % 9) {
                case 0: t = "[01]" + g + "[10]" + text(rnd(1, 12), ANY); break;
                case 1: t = "[01]" + g + "[3103]0" + std::to_string(rnd(10000, 32767)); break;
                case 2: t = "[01]" + g + "[320" + std::string(it & 1 ? "2" : "3") + "]00" + std::to_string(rnd(1000, 9999)); break;
                case 3: t = "[10]" + text(rnd(1, 10), UP) + "[21]" + text(rnd(1, 10), DIG); break;
                case 4: t = "[01]" + g + "[392" + text(1, "0123") + "]" + text(rnd(1, 6), DIG); break;
                case 5: t = "[01]" + g + "[393" + text(1, "0123") + "]978" + text(rnd(1, 6), DIG); break;
                case 6: t = "[21]" + text(rnd(1, 20), ANY + "!%&()*+,-./:;<=>?_"); break;
                case 7: t = "[01]" + g + "[310" + text(1, "012345") + "]0" + text(5, DIG) + "[" + std::vector<std::string>{"11", "13", "15", "17"}[rnd(0, 3)] + "]" + date; break;
                default: t = "[01]" + g + "[17]" + date + "[10]" + text(rnd(1, 9), DIG) + "[21]" + text(rnd(1, 9), ANY);
            }
            if (!zint(k.sym, t, z, ex ? 2 : 0, -1, k.sym == 81 ? rnd(1, 4) : 0)) { ++writer; if (writer < 3) printf("    writer: %s '%s'\n", z.err, t.c_str()); continue; }
            std::vector<PairSeen> all; LinearResult r; bool good = false; std::string got; const bool flip = it & 32; float y = 0;
            for (int row = 0; row < z.rows; ++row) for (int rep = 0; rep < 3; ++rep) {
                y += (z.h[row] ? z.h[row] : 33) / 3; auto e = edgesOf(z.m.data() + row * z.cols, z.cols, (it % 5 - 2) * .08f, .03f);
                if (flip) { std::vector<float> q; for (size_t i = e.size(); i--;) q.push_back(3000 - e[i]); e = q; }
                if (k.f == Format::DataBarLimited) { LinearResult l[4]; if (decodeLinear(e.data(), int(e.size()), true, formatBit(k.f), l, 4)) got = std::string(l[0].view()); continue; }
                BarPair p[64]; const int n = findBarPairs(e.data(), int(e.size()), true, p, 64);
                for (int i = 0; i < n; ++i) { const float a = e[p[i].first], b = e[p[i].last]; addBarPair(all, {p[i], (a + b) / 2, flip ? -y * 3 : y * 3, b > a ? 1.f : -1.f, 0, std::fabs(b - a), p[i].module, 0, 0, 1}); }
            }
            DataBarResult d; if (!all.empty() && assembleDataBar(all, ~0u, d)) got = std::string(d.r.view());
            if (ex) {  // [ai]value -> element string with separators after values of variable length
                bool open = false; for (size_t i = 0; i < t.size();) if (t[i] == '[') { const size_t c = t.find(']', i); const std::string ai = t.substr(i + 1, c - i - 1); if (open) want += '\x1D'; want += ai; open = ai == "10" || ai == "21" || ai.compare(0, 2, "39") == 0; i = c + 1; } else want += t[i++];
            }
            good = got == want; CHECK(good, "%s '%s' -> '%s'", k.name, want.c_str(), got.c_str()); ok += good;
        }
        printf("  %-20s %d of %d\n", k.name, ok, 3000 - writer);
    }
}
// Micro QR, rMQR and Aztec: every size, fixed pattern, format information and content, with damage up to the limit.
static void testAnchor() {
    int sizes[kNumLayouts] = {}; struct K { const char* name; int sym; }; const K ks[] = {{"Micro QR", 97}, {"rMQR", 145}, {"Aztec", 92}};
    for (int kind = 0; kind < 3; ++kind) {
        int ok = 0, n = 0, refused = 0;
        for (int it = 0; it < 4000; ++it) {
            const bool full = it & 1; const int want = kind == 0 ? it % 4 : kind == 1 ? kRmqr0 + it % 32 : full ? kAztecFull0 + it / 2 % 32 : kAztec0 + it / 2 % 4; const Layout& L = anchorLayout(want);
            const int cap = std::max(1, L.w * L.h / 16 - 4); const std::string t = it % 3 == 0 ? text(rnd(1, cap * 2), DIG) : text(rnd(1, cap), it % 3 == 1 ? UP : ANY + " \n,.:;!");
            Zint z; const int o2 = kind == 0 ? want + 1 : kind == 1 ? want - kRmqr0 + 1 : full ? want - kAztecFull0 + 5 : want - kAztec0 + 1;
            if (!zint(ks[kind].sym, t, z, 0, kind == 1 ? (it & 32 ? 4 : 2) : -1, o2)) { ++refused; continue; }
            if (z.cols != L.w || z.rows != L.h) { ++refused; continue; }
            ++n; int bad = 0; for (size_t i = 0; i < z.m.size(); ++i) bad += std::abs(L.fn[i]) == 1 && (L.fn[i] > 0) != (z.m[i] != 0);
            CHECK(!bad, "%s layout %d: %d fixed modules differ", ks[kind].name, want, bad);
            uint64_t w = 0; auto m = [&](int c, int r) { w = w << 1 | z.m[r * z.cols + c]; }; const int k = kind < 2 ? kind : full ? 3 : 2;
            anchorInfoCells(k, [&](int c, int r) { m(kind == 2 ? c + z.cols / 2 : c, kind == 2 ? r + z.rows / 2 : r); });
            int info = -1; for (int i = 0; i < (k == 0 ? 32 : k == 1 ? 64 : k == 2 ? 256 : 65536); ++i) if (anchorInfoWord(k, i) == w) info = i;
            CHECK(info >= 0 && anchorLayoutOf(k, info) == want, "%s format information of layout %d", ks[kind].name, want); if (info < 0) continue;
            std::vector<uint8_t> s(z.m.size()); for (size_t i = 0; i < s.size(); ++i) s[i] = z.m[i] ? 255 : 0;
            const bool good = decodeAnchor(s.data(), want, info, 0, 1, R) && R.text() == t; CHECK(good, "%s layout %d '%s' -> '%.*s'", ks[kind].name, want, t.c_str(), std::min(R.payloadLen, 60), R.payload); ok += good; sizes[want] += good;
            if (R.minSpare >= 6 && good) { int p; do p = rnd(0, int(s.size()) - 1); while (L.fn[p]); s[p] ^= 255; CHECK(decodeAnchor(s.data(), want, info, 0, 1, R) && R.text() == t && R.correctedCw <= 1, "%s one error", ks[kind].name); }
        }
        printf("  %-20s %d of %d (writer refused %d)\n", ks[kind].name, ok, n, refused);
    }
    int none = 0; for (int i = 0; i < kNumLayouts; ++i) none += !sizes[i]; printf("  sizes never tested: %d\n", none); CHECK(!none, "sizes");
    int fp = 0; for (int it = 0; it < 200000; ++it) { const int idx = rnd(0, kAztecFull0 + 3); const Layout& L = anchorLayout(idx); std::vector<uint8_t> s(L.w * L.h); for (auto& v : s) v = rng() & 1 ? 255 : 0; fp += decodeAnchor(s.data(), idx, idx < kRmqr0 ? std::vector<int>{0, 4, 12, 20}[idx] | rnd(0, 3) : idx < kAztec0 ? idx - kRmqr0 | rnd(0, 1) << 5 : idx < kAztecFull0 ? (idx - kAztec0) << 6 | rnd(0, 63) : (idx - kAztecFull0) << 11 | rnd(0, 20), 0, 1, R); }
    printf("  random modules that decode: %d of 200000\n", fp);
}
// Scan lines 1 module apart and slightly oblique, so that most of them change the row once.
static bool readPdf(const Zint& z, float gain, float noise, float slope, bool flip, int skip0, int skip1) {
    std::vector<PdfLine> all; const int rowH = 3;
    for (int y = -20; y < z.rows * rowH + 20; ++y) {
        std::vector<uint8_t> line(z.cols);
        for (int x = 0; x < z.cols; ++x) { const float v = y + slope * (x - z.cols / 2.f); const int r = int(std::floor(v / rowH)); line[x] = r >= 0 && r < z.rows && !(x >= skip0 && x < skip1) ? z.m[r * z.cols + x] : 0; }
        auto e = edgesOf(line.data(), z.cols, gain, noise); std::sort(e.begin(), e.end()); if (e.size() < 20) continue;
        if (flip) { std::reverse(e.begin(), e.end()); for (float& v : e) v = 3000 - v; }
        addPdfLines(all, e.data(), int(e.size()), true, flip ? 3000.f : 0.f, y * 3.f, flip ? -1.f : 1.f, slope * (flip ? -1.f : 1.f), kAllFormats);
    }
    std::vector<PdfGroup> g; groupPdf(all, g); PdfResult out{&R}; for (PdfGroup& q : g) if (decodePdf(all, g, q, out)) return true;
    return false;
}
static void testPdf() {
    struct K { const char* name; int sym; }; const K ks[] = {{"PDF417", 55}, {"PDF417 compact", 56}, {"MicroPDF417", 84}};
    for (int kind = 0; kind < 3; ++kind) {
        int ok = 0, n = 0, dam = 0, damN = 0;
        for (int it = 0; it < 400; ++it) {
            std::string t; if (it % 5 == 4) for (int k = rnd(1, kind == 2 ? 60 : 400); k--;) t += char(rnd(1, 255)); else t = it % 5 == 0 ? text(rnd(1, kind == 2 ? 150 : 700), DIG) : text(rnd(1, kind == 2 ? 90 : 500), it % 5 == 1 ? UP : ANY + " \n,.:;!()<>[]_");
            Zint z; if (!zint(ks[kind].sym, t, z, 0, kind < 2 ? rnd(-1, 6) : -1, kind == 2 ? rnd(0, 4) : rnd(0, 12))) continue;
            const float sl = std::uniform_real_distribution<float>(-1.5f, 1.5f)(rng) / z.cols, gain = std::uniform_real_distribution<float>(-.2f, .2f)(rng); ++n;
            const bool good = readPdf(z, gain, .06f, sl, it & 1, 0, 0) && R.text() == t; ok += good;
            CHECK(good, "%s %dx%d '%s' (%d) -> '%.*s'", ks[kind].name, z.rows, z.cols, t.substr(0, 40).c_str(), int(t.size()), std::min(R.payloadLen, 40), R.payload);
            if (kind == 0 && z.cols >= 69 + 17 * 6) { ++damN; dam += readPdf(z, gain, .06f, sl, it & 1, 0, 34) && R.text() == t; }
        }
        printf("  %-20s %d of %d", ks[kind].name, ok, n); if (damN) printf(", without the left end %d of %d", dam, damN); printf("\n");
    }
    int fp = 0; for (int it = 0; it < 300; ++it) { std::vector<PdfLine> all; for (int y = 0; y < 300; ++y) { std::vector<uint8_t> l(300); for (auto& v : l) v = rnd(0, 2) == 0; auto e = edgesOf(l.data(), 300, 0, .05f); addPdfLines(all, e.data(), int(e.size()), true, 0, y * 3.f, 1, 0, kAllFormats); } std::vector<PdfGroup> g; groupPdf(all, g); PdfResult o{&R}; for (PdfGroup& q : g) fp += decodePdf(all, g, q, o); }
    printf("  reads in random lines: %d\n", fp); CHECK(!fp, "random lines");
}
static void testPostal() {
    struct K { const char* name; int sym; }; const K ks[] = {{"POSTNET", 40}, {"PLANET", 82}, {"Intelligent Mail", 85}, {"Royal Mail", 70}, {"KIX", 90}, {"Japan Post", 76}, {"Australia Post", 63}};
    for (int kind = 0; kind < 7; ++kind) {
        int ok = 0, n = 0;
        for (int it = 0; it < 2000; ++it) {
            std::string t, want; const int r = it % 3;
            if (kind == 0) want = t = text(r == 0 ? 5 : r == 1 ? 9 : 11, DIG); else if (kind == 1) want = t = text(r ? 11 : 13, DIG);
            else if (kind == 2) { t = text(20, DIG); t[1] = char('0' + rnd(0, 4)); const std::string z = text(std::vector<int>{0, 5, 9, 11}[it % 4], DIG); want = t + z; if (!z.empty()) t += "-" + z; }
            else if (kind == 3) want = t = text(rnd(5, 9), UP); else if (kind == 4) want = t = text(rnd(7, 11), UP); else if (kind == 5) want = t = text(rnd(7, 10), UP + "-");
            else { const std::string id = text(8, DIG); if (r == 0) { t = id; want = "11" + t; } else if (it & 8) { t = id + text(r == 1 ? 8 : 15, DIG); want = (r == 1 ? "59" : "62") + t; } else { t = id + text(r == 1 ? 5 : 10, UP + "abcxyz#"); want = (r == 1 ? "59" : "62") + t; } }
            Zint z; if (!zint(ks[kind].sym, t, z)) continue;
            ++n; uint8_t b[80] = {}; const int m = (z.cols + 1) / 2; for (int i = 0; i < m; ++i) b[i] = uint8_t(z.m[2 * i] | (z.rows == 3 ? z.m[2 * z.cols + 2 * i] << 1 : 0));
            if ((it & 1) && kind != 4) { std::reverse(b, b + m); for (int i = 0; i < m; ++i) b[i] = uint8_t(b[i] >> 1 | (b[i] & 1) << 1); }
            const bool good = decodePostalBars(b, m, z.rows == 2, kAllFormats, R) && R.text() == want; ok += good; if (kind == 6 && !good) continue;  // some texts are valid digits as well
            CHECK(good, "%s '%s' -> '%.*s' it %d", ks[kind].name, want.c_str(), R.payloadLen, R.payload, it);
        }
        printf("  %-20s %d of %d\n", ks[kind].name, ok, n);
    }
    int fp[2] = {}; for (int it = 0; it < 400000; ++it) { uint8_t b[80]; const int len[] = {65, 67, 37, 52, 34, 38, 32, 62}; for (auto& v : b) v = uint8_t(rnd(0, 3)); const bool two = it % 8 > 5; fp[two] += decodePostalBars(b, len[it % 8], two, kAllFormats, R); }
    printf("  random bars that decode: %d of 300000 with four heights, %d of 100000 with two\n", fp[0], fp[1]);
}
static void testMaxi() {
    int ok[7] = {}, n[7] = {}, wrong = 0;
    for (int it = 0; it < 2500; ++it) {
        const int mode = 2 + it % 5; std::string t, all, want; for (int c = 0; c < 256; ++c) if (c) all += char(c);
        switch (it / 5 % 5) { case 0: t = text(rnd(1, 100), DIG); break; case 1: t = text(rnd(1, 80), UP); break; case 2: t = text(rnd(1, 60), ANY); break; case 3: t = text(rnd(1, 30), all); break; default: t = std::string("[)>\x1E" "01\x1D") + "96" + text(rnd(1, 40), UP + "\x1D"); }
        std::string in = t; want = t;
        if (mode < 4) {
            const std::string post = mode == 2 ? text(rnd(6, 9), DIG) : text(6, UP), country = text(3, DIG), service = text(3, DIG); in = post + country + service + "\n" + t;
            want.insert(it / 5 % 5 == 4 ? 9 : 0, post + "\x1D" + country + "\x1D" + service + "\x1D");
        }
        Zint z; if (!zint(57, in, z, 0, mode)) continue;
        ++n[mode]; std::vector<uint8_t> m(z.m); for (int k = rnd(0, 8); k--;) m[30 * rnd(24, 32) + rnd(0, 29)] ^= 1;
        const bool good = z.rows == 33 && z.cols == 30 && decodeMaxiModules(m.data(), R) && R.text() == want; ok[mode] += good; CHECK(good, "MaxiCode mode %d kind %d", mode, it / 5 % 5);
    }
    printf("  MaxiCode modes 2-6: %d %d %d %d %d of %d %d %d %d %d\n", ok[2], ok[3], ok[4], ok[5], ok[6], n[2], n[3], n[4], n[5], n[6]);
    for (int it = 0; it < 20000; ++it) { uint8_t m[990]; for (auto& v : m) v = uint8_t(rnd(0, 1)); wrong += decodeMaxiModules(m, R); }
    CHECK(!wrong, "random hexagons decode");
}
static void testHanXin() {
    int ok = 0, n = 0; std::string any; for (int c = 1; c < 256; ++c) any += char(c);
    for (int v = 1; v <= 84; ++v) for (int ec = 1; ec <= 4; ++ec) for (int it = 0; it < 6; ++it) {
        const int top = std::min(1500, 8 + v * 12); std::string t; if (it < 4) t = text(rnd(1, top / (1 + (it == 3))), it == 0 ? DIG : it == 1 ? UP : it == 2 ? ANY + " ;" : any); else for (int k = rnd(1, 8 + v * 4); k--;) { t += char(rnd(it == 4 ? 0xB0 : 0xD8, it == 4 ? 0xD6 : 0xF7)); t += char(rnd(0xA1, 0xFE)); }
        Zint z; if (!zint(116, t, z, 0, ec, v)) continue;
        std::vector<uint8_t> m(z.m); for (int k = rnd(0, 2); k--;) m[rnd(0, z.rows * z.cols - 1)] ^= 1;
        ++n; const bool good = z.rows == 21 + 2 * v && decodeHanXinModules(m.data(), z.rows, R) && R.text() == t; ok += good; CHECK(good, "Han Xin version %d level %d kind %d", v, ec, it);
    }
    int wrong = 0; for (int it = 0; it < 20000; ++it) { uint8_t m[31 * 31]; for (auto& x : m) x = uint8_t(rnd(0, 1)); wrong += decodeHanXinModules(m, 23 + 2 * (it % 5), R); }
    printf("  Han Xin              %d of %d\n", ok, n); CHECK(!wrong, "random modules decode");
}
static void testDot() {
    int ok = 0, n = 0; std::string any; for (int c = 1; c < 256; ++c) any += char(c);
    for (int it = 0; it < 6000; ++it) {
        const int kind = it % 6; std::string t; const int len = it % 50 == 0 ? rnd(100, 700) : rnd(3, 60);
        if (kind == 0) t = text(len, DIG); else if (kind == 1) t = text(len, UP); else if (kind == 2) t = text(len, ANY + " \t\x1D"); else if (kind == 3) t = text(len, any);
        else if (kind == 4) { const char* head[] = {"05\x1D", "06\x1D", "12\x1D", "31"}; t = std::string("[)>\x1E") + head[it / 6 % 4] + text(len, UP + "\x1D") + (it / 6 % 4 < 3 ? "\x1E" : "") + "\x04"; }
        else for (int k = 0; k < 6; ++k) t += k & 1 ? text(rnd(1, 9), any) : text(rnd(1, 15), DIG);
        Zint z; if (!zint(115, t, z, 0, -1, it % 4 ? 0 : rnd(12, 60))) continue;
        std::vector<uint8_t> m(z.m); for (int k = z.rows * z.cols > 500 ? rnd(0, 3) : 0; k--;) { const int y = rnd(0, z.rows - 1), x = 2 * rnd(0, z.cols / 2 - 1) + (y & 1); if (x < z.cols) m[y * z.cols + x] ^= 1; }
        ++n; const bool good = decodeDotModules(m.data(), z.cols, z.rows, R) && R.text() == t; ok += good; CHECK(good, "DotCode kind %d length %d, %d x %d", kind, int(t.size()), z.cols, z.rows);
    }
    int wrong = 0; for (int it = 0; it < 100000; ++it) { uint8_t m[900]; const int w = rnd(5, 25), h = rnd(5, 24) / 2 * 2 + !(w & 1); for (auto& v : m) v = uint8_t(rnd(0, 1)); wrong += decodeDotModules(m, w, h, R); }
    printf("  DotCode              %d of %d; random dots that decode: %d of 100000\n", ok, n, wrong); CHECK(wrong < 2, "random dots decode");
}
int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    testRs();     printf("qr rs: %d checks, %d failures\n", g_checks, g_fail);
    testQr();     printf("+qr: %d checks, %d failures\n", g_checks, g_fail);
    testLinear(); printf("+linear: %d checks, %d failures\n", g_checks, g_fail);
    testPdf(); printf("+PDF417: %d checks, %d failures\n", g_checks, g_fail);
    testDot(); printf("+DotCode: %d checks, %d failures\n", g_checks, g_fail);
    testHanXin(); printf("+Han Xin: %d checks, %d failures\n", g_checks, g_fail);
    testMaxi(); printf("+MaxiCode: %d checks, %d failures\n", g_checks, g_fail);
    testPostal(); printf("+postal: %d checks, %d failures\n", g_checks, g_fail);
    testAnchor(); printf("+anchor codes: %d checks, %d failures\n", g_checks, g_fail);
    testDataBar(); printf("+databar: %d checks, %d failures\n", g_checks, g_fail);
    testZintLinear(); printf("+zint linear: %d checks, %d failures\n", g_checks, g_fail);
    return g_fail != 0;
}
