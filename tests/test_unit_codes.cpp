// QR and linear decoder tests on ideal symbols from zxing-cpp's zint-based writer.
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
        LinearResult r[4]; const int n = decodeLinear(e.data(), int(e.size()), fd, ~0u, r, 4);
        const bool ok = n == 1 && r[0].view() == s.bytes && r[0].format == k[c].g && r[0].first == 0 && r[0].last == int(e.size()) - 1 && r[0].gs1 == (c == 1);
        CHECK(ok, "kind %d '%s' -> n=%d '%.*s'", c, s.bytes.c_str(), n, n ? r[0].len : 0, r[0].text); per[c] += ok;
    }
    int fp = 0, total = 200000; std::gamma_distribution<float> G(2.f, 1.f);
    for (int it = 0; it < total; ++it) { float e[200], x = 0; for (float& v : e) v = x += 1 + G(rng) + (rnd(0, 40) == 0 ? 20 : 0); LinearResult r[4]; fp += decodeLinear(e, 200, true, ~0u, r, 4) > 0; }
    printf("  linear per kind:"); for (int p : per) printf(" %d", p); printf(" of 3000 (writer refused %d UPC-E); %d of %d random lines decode to something\n", skipped, fp, total);
}
int main() {
    testRs();     printf("qr rs: %d checks, %d failures\n", g_checks, g_fail);
    testQr();     printf("+qr: %d checks, %d failures\n", g_checks, g_fail);
    testLinear(); printf("+linear: %d checks, %d failures\n", g_checks, g_fail);
    return g_fail != 0;
}
