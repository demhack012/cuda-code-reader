#include "linear_decoder.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <emmintrin.h>

namespace dm {
namespace {

constexpr int kMaxEdges = 1024;
const char kC128[107][7] = {
    "212222","222122","222221","121223","121322","131222","122213","122312","132212","221213","221312","231212","112232","122132","122231","113222",
    "123122","123221","223211","221132","221231","213212","223112","312131","311222","321122","321221","312212","322112","322211","212123","212321",
    "232121","111323","131123","131321","112313","132113","132311","211313","231113","231311","112133","112331","132131","113123","113321","133121",
    "313121","211331","231131","213113","213311","213131","311123","311321","331121","312113","312311","332111","314111","221411","431111","111224",
    "111422","121124","121421","141122","141221","112214","112412","122114","122411","142112","142211","241211","221114","413111","241112","134111",
    "111242","121142","121241","114212","124112","124211","411212","421112","421211","212141","214121","412121","111143","111341","131141","114113",
    "114311","411113","411311","113141","114131","311141","411131","211412","211214","211232","233111"};
const char kEan[10][5] = {"3211", "2221", "2122", "1411", "1132", "1231", "1114", "1312", "1213", "3112"};
const uint8_t kFirstDigit[10] = {0x00, 0x0B, 0x0D, 0x0E, 0x13, 0x19, 0x1C, 0x15, 0x16, 0x1A};
const uint8_t kUpce[10] = {0x38, 0x34, 0x32, 0x31, 0x2C, 0x26, 0x23, 0x2A, 0x29, 0x25};
const char k39Chars[] = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ-. $/+%*";
const uint16_t k39[44] = {0x034, 0x121, 0x061, 0x160, 0x031, 0x130, 0x070, 0x025, 0x124, 0x064, 0x109, 0x049, 0x148, 0x019, 0x118, 0x058, 0x00D, 0x10C, 0x04C, 0x01C, 0x103, 0x043,
                          0x142, 0x013, 0x112, 0x052, 0x007, 0x106, 0x046, 0x016, 0x181, 0x0C1, 0x1C0, 0x091, 0x190, 0x0D0, 0x085, 0x184, 0x0C4, 0x0A8, 0x0A2, 0x08A, 0x02A, 0x094};
const uint8_t kItf[10] = {0x06, 0x11, 0x09, 0x18, 0x05, 0x14, 0x0C, 0x03, 0x12, 0x0A};

// Largest accepted squared deviation of a character from its pattern, in modules.
constexpr float kMaxErr = 1.1f;

struct Line {
    float w[kMaxEdges];  // element widths; element k lies between edge k and k+1
    float at[kMaxEdges]; // position of edge k in reading direction
    int n;               // number of elements
    float span(int k, int c) const { return at[k + c] - at[k]; }
    float before(int k) const { return k > 0 ? w[k - 1] : 1e9f; }
    float after(int k) const { return k < n ? w[k] : 1e9f; }  // k = first element after the code
};

// Pattern tables by element, so that one pass over all patterns vectorises.
template <int len, int count> struct Columns {
    alignas(32) float c[len][(count + 3) & ~3] = {};
    template <class T> explicit Columns(const T& p) { for (int i = 0; i < len; ++i) for (int k = 0; k < count; ++k) c[i][k] = float(p[k][i] - '0'); }
};
// Best pattern for `len` elements that add up to `mods` modules. gain: extra width of dark elements.
template <int len, int count> int nearest(const float* w, bool dark, float gain, int mods, const Columns<len, count>& t, int from, int to, float& err) {
    float s = 0, v[len]; alignas(32) float e[(count + 3) & ~3];
    for (int i = 0; i < len; ++i) { v[i] = w[i] + ((i & 1) != int(dark) ? -gain : gain); s += v[i]; }
    const float k = mods / s; constexpr int kBlocks = (count + 3) / 4;
    for (int b = 0; b < kBlocks; ++b) {
        __m128 a = _mm_setzero_ps();
        for (int i = 0; i < len; ++i) { const __m128 d = _mm_sub_ps(_mm_set1_ps(v[i] * k), _mm_load_ps(t.c[i] + 4 * b)); a = _mm_add_ps(a, _mm_mul_ps(d, d)); }
        _mm_store_ps(e + 4 * b, a);
    }
    int best = -1; err = kMaxErr;
    for (int p = from; p < to; ++p) if (e[p] < err) { err = e[p]; best = p; }
    return best;
}
float sum(const float* w, int n) { float s = 0; for (int i = 0; i < n; ++i) s += w[i]; return s; }
bool similar(float a, float b, float tol) { return std::fabs(a - b) < tol * std::max(a, b); }

bool code128(const Line& L, int k, LinearResult& r) {
    if (k + 6 * 3 + 7 > L.n) return false;
    const float* w = L.w + k; const float mod = sum(w, 6) / 11;
    // start characters 211412 / 211214 / 211232: cheap test on edge-to-similar-edge distances
    if (L.before(k) < 5 * mod || std::fabs(w[0] + w[1] - 3 * mod) > .8f * mod || std::fabs(w[1] + w[2] - 2 * mod) > .8f * mod) return false;
    static const Columns<6, 107> T(kC128);
    float e; const int st = nearest(w, true, 0, 11, T, 103, 106, e) - 103;
    if (st < 0) return false;
    int dark = 0; for (int i = 0; i < 6; i += 2) dark += kC128[103 + st][i] - '0';
    const float g = std::clamp((w[0] + w[2] + w[4] - dark * mod) / 6, -.35f * mod, .35f * mod);  // per element, split on both kinds
    int code[80], n = 0; float worst = e; int at = k + 6;
    for (;;) {
        if (at + 7 > L.n || n >= 78) return false;
        const float m2 = L.span(at, 6) / 11;
        if (!similar(m2, mod, .3f)) return false;
        const int c = nearest(L.w + at, true, g, 11, T, 0, 107, e);
        if (c < 0) return false;
        worst = std::max(worst, e);
        if (c == 106) { if (std::fabs(L.w[at + 6] - g - 2 * m2) > m2 || L.after(at + 7) < 5 * m2) return false; break; }
        if (c >= 103) return false;
        code[n++] = c; at += 6;
    }
    if (n < 2) return false;
    int chk = 103 + st; for (int i = 0; i < n - 1; ++i) chk += (i + 1) * code[i];
    if (chk % 103 != code[n - 1]) return false;
    r.len = 0; r.gs1 = false; int set = st, shift = -1; bool fnc4 = false;
    auto put = [&](int c) { if (r.len < LinearResult::kMaxText) r.text[r.len++] = char(fnc4 ? c + 128 : c); fnc4 = false; };
    for (int i = 0; i < n - 1; ++i) {
        const int c = code[i], s = shift >= 0 ? shift : set; shift = -1;
        if (c == 102) { if (i == 0) r.gs1 = true; else put(0x1D); continue; }
        if (s == 2) { if (c < 100) { put('0' + c / 10); put('0' + c % 10); } else set = c == 100 ? 1 : 0; continue; }
        if (c < 96) { put(s == 0 ? (c < 64 ? c + 32 : c - 64) : c + 32); continue; }
        if (c == 98) shift = 1 - s;
        else if (c == 99) set = 2;
        else if (c == 100) { if (s == 1) fnc4 = true; else set = 1; }
        else if (c == 101) { if (s == 0) fnc4 = true; else set = 0; }
    }
    r.format = Format::Code128; r.first = k; r.last = at + 7; r.error = worst;
    return r.len > 0;
}

bool checkMod10(const int* d, int n) { int s = 0; for (int i = 0; i < n; ++i) s += d[n - 1 - i] * (i & 1 ? 3 : 1); return s % 10 == 0; }

bool ean(const Line& L, int k, unsigned formats, LinearResult& r) {
    const float* w = L.w + k;
    auto guard = [&](const float* g, int n, float mod) { for (int i = 0; i + 1 < n; ++i) if (std::fabs(g[i] + g[i + 1] - 2 * mod) > .8f * mod) return false; return true; };
    auto digit = [&](const float* v, bool dark, float g, bool& G, float& worst) {
        static const auto LG = [] { char p[20][5]; for (int i = 0; i < 10; ++i) for (int j = 0; j < 4; ++j) { p[i][j] = kEan[i][j]; p[10 + i][j] = kEan[i][3 - j]; } return Columns<4, 20>(p); }();
        float e; const int d = nearest(v, dark, g, 7, LG, 0, dark ? 10 : 20, e);
        worst = std::max(worst, e); G = d >= 10; return d < 0 ? -1 : d % 10;
    };
    if (!similar(w[0] + w[1], w[1] + w[2], .35f)) return false;  // guard 1:1:1
    struct Kind { Format f; int digits, elements, mods; };
    static const Kind K[] = {{Format::EAN13, 12, 59, 95}, {Format::EAN8, 8, 43, 67}, {Format::UPCE, 6, 33, 51}};
    for (const Kind& q : K) {
        if (!(formats & formatBit(q.f)) || k + q.elements > L.n) continue;
        const float mod = L.span(k, q.elements) / q.mods;
        // UPC-E is short and has no parity in its data, so it must stand alone more clearly.
        const float quiet = (q.f == Format::UPCE ? 6 : 4) * mod;
        if (L.before(k) < quiet || L.after(k + q.elements) < quiet || !guard(w, 3, mod)) continue;
        const bool e = q.f == Format::UPCE; const int half = q.digits / 2;
        const float g = std::clamp((w[0] + w[2] - 2 * w[1]) / 4, -.35f * mod, .35f * mod);
        int d[14], n = 0, par = 0, at = 3; float worst = 0; bool G, ok = true;
        d[0] = 0;
        for (int i = 0; i < (e ? 6 : half) && ok; ++i, at += 4) { ok = similar(sum(w + at, 4), 7 * mod, .25f) && (d[1 + n++] = digit(w + at, false, g, G, worst)) >= 0; par = par << 1 | int(G); }
        if (!ok) continue;
        if (e) {
            if (!guard(w + at, 6, mod)) continue;
            int ns = 0, chk = -1;
            for (int i = 0; i < 10; ++i) { if (par == kUpce[i]) chk = i; if (par == (kUpce[i] ^ 63)) chk = i, ns = 1; }
            if (chk < 0 || worst > .5f) continue;
            const int* x = d + 1; int u[13] = {0, ns};  // expanded to UPC-A with a leading zero
            if (x[5] < 3) { int t[] = {x[0], x[1], x[5], 0, 0, 0, 0, x[2], x[3], x[4]}; std::copy(t, t + 10, u + 2); }
            else if (x[5] == 3) { int t[] = {x[0], x[1], x[2], 0, 0, 0, 0, 0, x[3], x[4]}; std::copy(t, t + 10, u + 2); }
            else if (x[5] == 4) { int t[] = {x[0], x[1], x[2], x[3], 0, 0, 0, 0, 0, x[4]}; std::copy(t, t + 10, u + 2); }
            else { int t[] = {x[0], x[1], x[2], x[3], x[4], 0, 0, 0, 0, x[5]}; std::copy(t, t + 10, u + 2); }
            u[12] = chk; if (!checkMod10(u, 13)) continue;
            for (int i = 0; i < 13; ++i) r.text[i] = char('0' + u[i]); r.len = 13;
        } else {
            if (!guard(w + at, 5, mod)) continue;
            at += 5;
            for (int i = 0; i < half && ok; ++i, at += 4) ok = similar(sum(w + at, 4), 7 * mod, .25f) && (d[1 + n++] = digit(w + at, true, g, G, worst)) >= 0;
            if (!ok || !guard(w + at, 3, mod)) continue;
            if (q.f == Format::EAN8) { if (par || !checkMod10(d + 1, 8)) continue; for (int i = 0; i < 8; ++i) r.text[i] = char('0' + d[1 + i]); r.len = 8; }
            else {
                int first = -1; for (int i = 0; i < 10; ++i) if (kFirstDigit[i] == par) first = i;
                if (first < 0) continue;
                d[0] = first; if (!checkMod10(d, 13)) continue;
                for (int i = 0; i < 13; ++i) r.text[i] = char('0' + d[i]); r.len = 13;
            }
        }
        r.format = q.f; r.gs1 = false; r.first = k; r.last = k + q.elements; r.error = worst;
        return true;
    }
    return false;
}

// Picks the `wide` widest of n elements (stride 1 or 2) and requires a clear gap to the narrow ones.
int wideMask(const float* w, int n, int stride, int wide, float& narrow, float& ratio) {
    float v[9]; for (int i = 0; i < n; ++i) v[i] = w[i * stride];
    std::sort(v, v + n);
    const float lo = v[n - wide - 1], hi = v[n - wide]; narrow = 0; for (int i = 0; i < n - wide; ++i) narrow += v[i] / (n - wide);
    ratio = hi / lo;
    if (hi < 1.35f * lo || v[n - 1] > 5 * narrow || lo > 2.2f * v[0]) return -1;
    int m = 0; const float t = .5f * (lo + hi); for (int i = 0; i < n; ++i) m = m << 1 | (w[i * stride] > t);
    return m;
}

bool code39(const Line& L, int k, LinearResult& r) {
    if (k + 29 > L.n) return false;
    // The start character "*" is known, so its narrow bars and spaces give the print gain.
    const float* w0 = L.w + k; const float nb = (w0[0] + w0[2] + w0[8]) / 3, ns = (w0[3] + w0[5] + w0[7]) / 3, n0 = .5f * (nb + ns);
    const float g = std::clamp(.5f * (nb - ns), -.35f * n0, .35f * n0);
    if (L.before(k) < 5 * n0) return false;
    auto symbol = [&](int at, float& nar) {
        float v[9], ra; for (int i = 0; i < 9; ++i) v[i] = std::max(L.w[at + i] + (i & 1 ? g : -g), .1f * n0);
        const int m = wideMask(v, 9, 1, 3, nar, ra);
        if (m < 0) return -1;
        for (int i = 0; i < 44; ++i) if (k39[i] == m) return i;
        return -1;
    };
    float nar; if (symbol(k, nar) != 43) return false;
    r.len = 0; int at = k + 10; const float total = sum(L.w + k, 9);
    for (;; at += 10) {
        if (at + 9 > L.n || L.w[at - 1] > 4.5f * n0 || !similar(L.span(at, 9), total, .35f)) return false;
        const int c = symbol(at, nar);
        if (c < 0) return false;
        if (c == 43) break;
        if (r.len >= LinearResult::kMaxText) return false;
        r.text[r.len++] = k39Chars[c];
    }
    if (r.len < 2 || L.after(at + 9) < 5 * n0) return false;
    r.format = Format::Code39; r.gs1 = false; r.first = k; r.last = at + 9; r.error = 0;
    return true;
}

const char kC93[48][7] = {
    "131112","111213","111312","111411","121113","121212","121311","111114","131211","141111","211113","211212","211311","221112","221211","231111",
    "112113","112212","112311","122112","132111","111123","111222","111321","121122","131121","212112","212211","211122","211221","221121","222111",
    "112122","112221","122121","123111","121131","311112","311211","321111","112131","113121","211131","121221","312111","311121","122211","111141"};

bool code93(const Line& L, int k, LinearResult& r) {
    static const Columns<6, 48> T(kC93);
    if (k + 6 * 5 + 1 > L.n) return false;
    const float* w = L.w + k; const float mod = L.span(k, 6) / 9; float e;
    if (L.before(k) < 5 * mod || nearest(w, true, 0, 9, T, 47, 48, e) != 47) return false;
    const float g = std::clamp((w[0] + w[2] + w[4] - 6 * mod) / 6 + (w[0] + w[2] - 2 * mod) / 6, -.35f * mod, .35f * mod) * .5f;
    int c[120], n = 0; float worst = e; int at = k + 6;
    for (;; at += 6) {
        if (at + 7 > L.n || n >= 110) return false;
        const float m2 = L.span(at, 6) / 9;
        if (!similar(m2, mod, .3f)) return false;
        const int v = nearest(L.w + at, true, g, 9, T, 0, 48, e);
        if (v < 0) return false;
        worst = std::max(worst, e);
        if (v == 47) { if (L.w[at + 6] > 2.2f * m2 || L.after(at + 7) < 5 * m2) return false; break; }
        c[n++] = v;
    }
    if (n < 3) return false;
    for (int pass = 0; pass < 2; ++pass) {  // C with weights up to 20, then K over C as well with weights up to 15
        const int m = n - 2 + pass; int s = 0;
        for (int i = 0; i < m; ++i) s += c[i] * ((m - 1 - i) % (pass ? 15 : 20) + 1);
        if (s % 47 != c[m]) return false;
    }
    static const char kSet[] = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ-. $/+%";
    r.len = 0;
    for (int i = 0; i < n - 2; ++i) {
        int v;
        if (c[i] < 43) v = kSet[c[i]];
        else {  // shift characters ($) (%) (/) (+) followed by a letter: full ASCII
            if (i + 1 >= n - 2 || c[i + 1] < 10 || c[i + 1] > 35) return false;
            const int q = c[i + 1] - 10;  // A = 0
            switch (c[i++]) {
                case 43: v = q + 1; break;
                case 44: v = q < 5 ? 27 + q : q < 10 ? 59 + q - 5 : q < 15 ? 91 + q - 10 : q < 20 ? 123 + q - 15 : q == 20 ? 0 : q == 21 ? 64 : q == 22 ? 96 : 127; break;
                case 45: v = q == 25 ? 58 : 33 + q; break;
                default: v = 97 + q;
            }
        }
        if (r.len < LinearResult::kMaxText) r.text[r.len++] = char(v);
    }
    r.format = Format::Code93; r.gs1 = false; r.first = k; r.last = at + 7; r.error = worst;
    return true;
}

bool codabar(const Line& L, int k, LinearResult& r) {
    static const char kSet[] = "0123456789-$:/.+ABCD";
    static const uint8_t kPat[20] = {0x03, 0x06, 0x09, 0x60, 0x12, 0x42, 0x21, 0x24, 0x30, 0x48, 0x0C, 0x18, 0x45, 0x51, 0x54, 0x15, 0x1A, 0x29, 0x0B, 0x0E};
    if (k + 8 * 3 + 7 > L.n) return false;
    const float* w = L.w + k;
    // All start characters have one wide of four bars and two wide of three spaces.
    float b[4] = {w[0], w[2], w[4], w[6]}, s[3] = {w[1], w[3], w[5]}; std::sort(b, b + 4); std::sort(s, s + 3);
    const float nb = (b[0] + b[1] + b[2]) / 3, n0 = .5f * (nb + s[0]), g = std::clamp(.5f * (nb - s[0]), -.35f * n0, .35f * n0);
    if (L.before(k) < 5 * n0) return false;
    auto symbol = [&](int at) {
        float v[7], q[7]; for (int i = 0; i < 7; ++i) q[i] = v[i] = std::max(L.w[at + i] + (i & 1 ? g : -g), .1f * n0);
        std::sort(q, q + 7);
        const int wide = q[5] / q[4] > q[4] / q[3] ? 2 : 3; const float lo = q[6 - wide], hi = q[7 - wide];
        if (hi < 1.4f * lo || q[6] > 4.2f * n0 || lo > 1.8f * n0) return -1;
        int m = 0; for (int i = 0; i < 7; ++i) m = m << 1 | (v[i] > .5f * (lo + hi));
        for (int i = 0; i < 20; ++i) if (kPat[i] == m) return i;
        return -1;
    };
    int c = symbol(k); if (c < 16) return false;
    r.len = 0; r.text[r.len++] = kSet[c]; int at = k + 8;
    for (;; at += 8) {
        if (at + 7 > L.n || L.w[at - 1] > 4.5f * n0 || r.len >= LinearResult::kMaxText) return false;
        c = symbol(at); if (c < 0) return false;
        r.text[r.len++] = kSet[c];
        if (c >= 16) break;
    }
    if (r.len < 4 || L.after(at + 7) < 5 * n0) return false;
    r.format = Format::Codabar; r.gs1 = false; r.first = k; r.last = at + 7; r.error = 0;
    return true;
}

bool itf(const Line& L, int k, LinearResult& r) {
    const float* w = L.w + k;
    if (k + 4 + 30 + 3 > L.n) return false;
    const float nar = sum(w, 4) / 4;
    if (L.before(k) < 5 * nar || !similar(w[0] + w[1], w[1] + w[2], .25f) || !similar(w[1] + w[2], w[2] + w[3], .25f)) return false;
    r.len = 0; int at = k + 4;
    for (;;) {
        if (at + 3 > L.n) return false;
        const float* e = L.w + at;
        if (r.len >= 6 && L.after(at + 3) > 5 * nar && e[0] > 1.35f * e[2] && e[0] < 5 * nar && similar(e[1] + e[2], 2 * nar, .4f)) break;
        if (at + 13 > L.n || r.len + 2 > LinearResult::kMaxText) return false;
        float n1, n2, r1, r2; const int a = wideMask(e, 5, 2, 2, n1, r1), b = wideMask(e + 1, 5, 2, 2, n2, r2);
        if (a < 0 || b < 0 || !similar(n1 + n2, 2 * nar, .4f)) return false;
        for (int m : {a, b}) { int d = -1; for (int i = 0; i < 10; ++i) if (kItf[i] == m) d = i; if (d < 0) return false; r.text[r.len++] = char('0' + d); }
        at += 10;
    }
    r.format = Format::ITF; r.gs1 = false; r.first = k; r.last = at + 3; r.error = 0;
    return true;
}

}  // namespace

int decodeLinear(const float* edges, int n, bool firstDark, unsigned formats, LinearResult* out, int maxOut) {
    int found = 0; n = std::min(n, kMaxEdges);
    if (n < 26) return 0;
    const unsigned retail = formatBit(Format::EAN13) | formatBit(Format::EAN8) | formatBit(Format::UPCE);
    // Every code starts after a quiet zone wider than any of its own elements, and has at least 25 of them. Most lines
    // over text or other clutter have no such place, so this is checked before anything else, for all places at once.
    static thread_local Line L; const int m = n - 1; L.n = m;
    if (m < 25) return 0;
    alignas(16) float w[kMaxEdges + 40], m2[kMaxEdges + 40], mx[kMaxEdges + 40];
    for (int i = 0; i < m; ++i) w[i] = edges[i + 1] - edges[i];
    for (int i = m; i < m + 36; ++i) w[i] = 0;
    auto widen = [&](float* d, const float* a, const float* b, int by) { for (int i = 0; i < m + 4; i += 4) _mm_storeu_ps(d + i, _mm_max_ps(_mm_loadu_ps(a + i), _mm_loadu_ps(b + i + by))); for (int i = m + 4; i < m + 36; ++i) d[i] = 0; };
    // mx[i] = widest of elements i..i+23, m2[i] = wider of i and i+1
    widen(m2, w, w, 1); float m8[kMaxEdges + 40]; widen(mx, m2, m2, 2); widen(m8, mx, mx, 4); widen(mx, m8, m8, 8); widen(mx, mx, m8, 16);
    uint16_t start[2][kMaxEdges / 8]; int ns[2] = {1, 1}; start[0][0] = start[1][0] = 0;  // the line may begin right at a code
    const __m128 lim = _mm_set1_ps(.92f), two = _mm_set1_ps(2.f);
    for (int i = 0; i + 25 < m; i += 4) {
        // forwards: element i is the quiet zone, i+1.. the code; backwards: element i+24 is the quiet zone, i+23.. the code
        const __m128 a = _mm_loadu_ps(w + i), b = _mm_loadu_ps(w + i + 24);
        const int f = _mm_movemask_ps(_mm_and_ps(_mm_cmpgt_ps(_mm_mul_ps(a, lim), _mm_loadu_ps(mx + i + 1)), _mm_cmpge_ps(a, _mm_mul_ps(two, _mm_loadu_ps(m2 + i + 1)))));
        const int r = _mm_movemask_ps(_mm_and_ps(_mm_cmpgt_ps(_mm_mul_ps(b, lim), _mm_loadu_ps(mx + i)), _mm_cmpge_ps(b, _mm_mul_ps(two, _mm_loadu_ps(m2 + i + 22)))));
        if (f | r) for (int k = 0; k < 4; ++k) {
            if (f >> k & 1 && i + k + 1 + 25 <= m) start[0][ns[0]++] = uint16_t(i + k + 1);
            if (r >> k & 1 && i + k + 24 < m && i + k + 24 >= 25) start[1][ns[1]++] = uint16_t(m - (i + k + 24));  // index in reading direction
        }
    }
    for (int dir = 0; dir < 2; ++dir) {
        const bool d0 = dir ? (n % 2 == 0) == firstDark : firstDark;  // element 0 is dark
        for (int i = 0; i < m; ++i) L.w[i] = dir ? w[m - 1 - i] : w[i];
        for (int i = 0; i < n; ++i) L.at[i] = dir ? -edges[n - 1 - i] : edges[i];
        int next = 0;  // first element after the last code found
        for (int q = 0; q < ns[dir] && found < maxOut; ++q) {
            const int k = start[dir][dir && q ? ns[1] - q : q];  // ascending in reading direction
            if (k < next || k + 25 > m) continue;
            LinearResult& r = out[found];
            if (((formats & formatBit(Format::Code128)) && code128(L, k, r)) || ((formats & retail) && ean(L, k, formats, r)) ||
                ((formats & formatBit(Format::Code39)) && code39(L, k, r)) || ((formats & formatBit(Format::ITF)) && itf(L, k, r)) ||
                ((formats & formatBit(Format::Code93)) && code93(L, k, r)) || ((formats & formatBit(Format::Codabar)) && codabar(L, k, r))) {
                r.inverse = ((k & 1) == 0) != d0;
                next = r.last;
                if (dir) { const int a = r.first; r.first = n - 1 - r.last; r.last = n - 1 - a; }
                ++found;
            }
        }
    }
    return found;
}

}  // namespace dm
