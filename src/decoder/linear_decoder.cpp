#include "linear_decoder.h"
#include "databar.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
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
template <int len, int count> int nearest(const float* w, bool dark, float gain, int mods, const Columns<len, count>& t, int from, int to, float& err, float* margin = nullptr) {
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
    if (margin) { *margin = 9; for (int p = from; p < to; ++p) if (p != best) *margin = std::min(*margin, e[p] - err); }  // to the second best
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

// Two or five digits after an EAN/UPC symbol that ends before element k, whose modules are `mod` wide.
void addOn(const Line& L, int k, float mod, float g, char* out) {
    static const auto LG = [] { char p[20][5]; for (int i = 0; i < 10; ++i) for (int j = 0; j < 4; ++j) { p[i][j] = kEan[i][j]; p[10 + i][j] = kEan[i][3 - j]; } return Columns<4, 20>(p); }();
    out[0] = 0;
    if (k + 14 > L.n || L.w[k] < 5 * mod || L.w[k] > 14 * mod) return;
    ++k;
    for (int digits : {5, 2}) {
        const int el = 3 + 6 * digits - 2; if (k + el > L.n) continue;
        const float m = L.span(k, el) / (4 + 9 * digits - 2);
        if (!similar(m, mod, .15f) || L.after(k + el) < 4 * mod) continue;
        const float* w = L.w + k;
        if (std::fabs(w[0] + w[1] - 2 * m) > .8f * m || std::fabs(w[1] + w[2] - 3 * m) > .8f * m) continue;
        int d[5], par = 0, at = 3; float e; bool ok = true;
        for (int i = 0; i < digits && ok; ++i, at += 6) {
            ok = similar(sum(w + at, 4), 7 * m, .25f) && (i + 1 == digits || std::fabs(w[at + 4] + w[at + 5] - 2 * m) < .8f * m);
            const int v = ok ? nearest(w + at, false, g, 7, LG, 0, 20, e) : -1;
            ok = v >= 0; if (ok) { d[i] = v % 10; par = par << 1 | (v >= 10); }
        }
        if (!ok) continue;
        static const uint8_t k5[10] = {0x18, 0x14, 0x12, 0x11, 0x0C, 0x06, 0x03, 0x0A, 0x09, 0x05};
        if (digits == 2 ? par != (10 * d[0] + d[1]) % 4 : par != k5[(3 * (d[0] + d[2] + d[4]) + 9 * (d[1] + d[3])) % 10]) continue;
        for (int i = 0; i < digits; ++i) out[i] = char('0' + d[i]);
        out[digits] = 0; return;
    }
}

bool ean(const Line& L, int k, unsigned formats, LinearResult& r) {
    const float* w = L.w + k;
    auto guard = [&](const float* g, int n, float mod) { for (int i = 0; i + 1 < n; ++i) if (std::fabs(g[i] + g[i + 1] - 2 * mod) > .8f * mod) return false; return true; };
    auto digit = [&](const float* v, bool dark, float g, bool& G, float& worst) {
        static const auto LG = [] { char p[20][5]; for (int i = 0; i < 10; ++i) for (int j = 0; j < 4; ++j) { p[i][j] = kEan[i][j]; p[10 + i][j] = kEan[i][3 - j]; } return Columns<4, 20>(p); }();
        float e, clear; const int d = nearest(v, dark, g, 7, LG, 0, dark ? 10 : 20, e, &clear);
        if (clear < .5f) return -1;  // 1 and 7, or 2 and 8, differ little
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
        addOn(L, k + q.elements, mod, g, r.addOn);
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
    const float quiet = r.len < 7 ? 9 * n0 : 5 * n0;             // a few characters also turn up between other bars
    if (r.len < 5 || L.before(k) < quiet || L.after(at + 7) < quiet) return false;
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

// Threshold decoding for the types below: widths are only narrow or wide, compared with known elements of the start.
struct TwoWidth { float bar, space, module; };  // limits between narrow and wide

int digit25(int m) { for (int i = 0; i < 10; ++i) if (kItf[i] == m) return i; return -1; }

bool code11(const Line& L, int k, LinearResult& r) {
    const float* w = L.w + k;  // start 112211
    if (k + 6 + 6 * 2 + 5 > L.n) return false;
    const float nb = .5f * (w[0] + w[4]), ns = .5f * (w[1] + w[5]), n0 = .5f * (nb + ns);
    if (L.before(k) < 5 * n0 || w[2] < 1.4f * nb || w[3] < 1.4f * ns || w[2] > 5 * n0 || w[3] > 5 * n0 || !similar(w[0], w[4], .35f) || !similar(nb, ns, .5f)) return false;
    const float tb = .5f * (nb + w[2]), ts = .5f * (ns + w[3]);
    static const uint8_t kPat[12] = {0x01, 0x11, 0x09, 0x18, 0x05, 0x14, 0x0C, 0x03, 0x12, 0x10, 0x04, 0x06};
    int d[LinearResult::kMaxText], n = 0, at = k + 6;
    for (;; at += 6) {
        if (at + 5 > L.n || n >= LinearResult::kMaxText) return false;
        int m = 0; for (int i = 0; i < 5; ++i) { const float v = L.w[at + i]; if (v > 1.8f * (i & 1 ? w[3] : w[2])) return false; m = m << 1 | (v > (i & 1 ? ts : tb)); }
        if (m == 0x06 && L.after(at + 5) > 5 * n0) break;  // stop 11221
        if (at + 5 >= L.n || L.w[at + 5] > ts) return false;
        int c = -1; for (int i = 0; i < 11; ++i) if (kPat[i] == m) c = i;
        if (c < 0) return false;
        d[n++] = c;
    }
    auto check = [&](int m, int wrap) { int s = 0; for (int i = 0; i < m; ++i) s += d[i] * ((m - 1 - i) % wrap + 1); return s % 11 == d[m]; };
    if (n < 4 || !((check(n - 2, 10) && check(n - 1, 9)) || check(n - 1, 10))) return false;
    r.len = n; for (int i = 0; i < n; ++i) r.text[i] = d[i] == 10 ? '-' : char('0' + d[i]);
    r.format = Format::Code11; r.first = k; r.last = at + 5; r.error = 0; r.gs1 = false;
    return true;
}

bool msi(const Line& L, int k, LinearResult& r) {
    const float* w = L.w + k;  // start 21, every bit 12 or 21, stop 121
    if (k + 2 + 8 * 4 + 3 > L.n) return false;
    const float pitch = w[0] + w[1], mod = pitch / 3;
    if (L.before(k) < 5 * mod || w[0] < 1.2f * w[1]) return false;
    int n = 0, at = k + 2, v = 0, bits = 0, d[LinearResult::kMaxText];
    for (;; at += 2) {
        if (at + 3 > L.n) return false;
        const float b = L.w[at], s = L.w[at + 1];
        if (L.after(at + 3) > 5 * mod && bits % 4 == 0 && bits >= 16 && s > 1.2f * b && similar(b + s, pitch, .2f) && L.w[at + 2] < .6f * pitch) break;
        if (!similar(b + s, pitch, .2f) || std::fabs(b - s) < .1f * pitch || n >= LinearResult::kMaxText) return false;
        v = v << 1 | (b > s);
        if (++bits % 4 == 0) { if (v > 9) return false; d[n++] = v; v = 0; }
    }
    int s = 0; for (int i = 0; i < n; ++i) { const int q = d[n - 1 - i] * (i & 1 ? 2 : 1); s += q > 9 ? q - 9 : q; }
    if (s % 10) return false;
    r.len = n; for (int i = 0; i < n; ++i) r.text[i] = char('0' + d[i]);
    r.format = Format::MSI; r.first = k; r.last = at + 3; r.error = 0; r.gs1 = false;
    return true;
}

// Non-interleaved 2 of 5. Industrial and IATA carry the digits in the bars only, Matrix and Data Logic in bars and spaces.
bool code25(const Line& L, int k, bool matrix, LinearResult& r) {
    const float* w = L.w + k; const float s1 = w[1];
    if (k + 25 > L.n) return false;
    for (int longStart = 1; longStart >= 0; --longStart) {
        const int st = longStart ? 6 : 4, el = matrix ? 6 : 10;  // starts: 311111 / 313111 (long), 1111 (short)
        const int from = longStart ? (matrix ? 2 : 4) : 0;       // from here on the start is narrow only
        float nb = 0, ns = 0; int cb = 0, cs = 0;
        for (int i = from; i < st; ++i) (i & 1 ? (ns += w[i], ++cs) : (nb += w[i], ++cb));
        nb /= cb; ns /= cs; const float n0 = .5f * (nb + ns);
        if (L.before(k) < 5 * n0 || !similar(nb, ns, .6f) || !similar(s1, ns, .4f)) continue;
        if (longStart && (w[0] < 1.7f * nb || w[0] > 6 * n0 || (!matrix && !similar(w[0], w[2], .3f)))) continue;
        if (!longStart && !similar(w[0], w[2], .35f)) continue;
        r.len = 0; int at = k + st; bool end = false;
        for (;; at += el) {
            const float* e = L.w + at;
            const int stop = longStart ? 5 : 3;                  // 41111 / 31113 / 311
            if (at + stop <= L.n && r.len >= 6 && L.after(at + stop) > 5 * n0 && e[0] > 1.7f * nb && e[1] < 1.7f * ns && e[2] < 1.7f * nb &&
                (stop == 3 || (e[3] < 1.7f * ns && (matrix ? e[4] < 1.7f * nb : e[4] > 1.7f * nb)))) { end = true; r.last = at + stop; break; }
            if (at + el > L.n || r.len >= LinearResult::kMaxText) break;
            int m = 0; bool ok = true;
            for (int i = 0; i < 5; ++i) {
                const float v = e[matrix ? i : 2 * i], q = matrix && (i & 1) ? ns : nb, hi = q + 2 * n0;  // wide = three narrow
                ok &= v < q + 3.2f * n0 && v > .4f * q; m = m << 1 | (v > .5f * (q + hi));
            }
            for (int i = 1; i < el; i += 2) if (!matrix || i == 5) ok &= e[i] < 1.7f * ns;
            const int d = ok ? digit25(m) : -1;
            if (d < 0) break;
            r.text[r.len++] = char('0' + d);
        }
        if (!end) continue;
        r.format = matrix ? Format::Matrix25 : Format::Industrial25; r.first = k; r.error = 0; r.gs1 = false;
        return true;
    }
    return false;
}

// Bars of 1 or 3 modules with spaces of 2, between two quiet zones. There is no start, stop or check, so any even
// stripes would pass: at least 6 bars (values from 64) and both widths are required.
bool pharmacode(const Line& L, int k, LinearResult& r) {
    if (k + 11 > L.n) return false;
    const float S = L.w[k + 1]; if (L.before(k) < 2.4f * S) return false;
    int bars = 0, value = 0; float lo[2] = {1e9f, 1e9f}, hi[2] = {}, smin = S, smax = S;
    for (int at = k;; at += 2) {
        const float b = L.w[at]; const int wide = b > .97f * S;
        if (b > 2.2f * S || b < .2f * S || ++bars > 16) return false;
        lo[wide] = std::min(lo[wide], b); hi[wide] = std::max(hi[wide], b); value = 2 * value + 1 + wide;
        r.last = at + 1;
        if (at + 1 >= L.n || L.w[at + 1] > 2.4f * S) break;
        smin = std::min(smin, L.w[at + 1]); smax = std::max(smax, L.w[at + 1]);
        if (at + 2 >= L.n) return false;
    }
    // The three widths must fit together: narrow + wide = 2 spaces, apart from print gain that shifts both the same way.
    if (bars < 6 || hi[0] == 0 || hi[1] == 0 || value > 131070 || smax > 1.25f * smin || hi[0] > 1.5f * lo[0] || hi[1] > 1.25f * lo[1]) return false;
    const float n = .5f * (lo[0] + hi[0]), w = .5f * (lo[1] + hi[1]);
    if (!similar(w - n, S + (n + w - 2 * S) / 4, .25f)) return false;
    r.len = snprintf(r.text, sizeof r.text, "%d", value);
    r.format = Format::Pharmacode; r.first = k; r.error = 0; r.gs1 = false;
    return true;
}

}  // namespace

int decodeLinear(const float* edges, int n, bool firstDark, unsigned formats, LinearResult* out, int maxOut, bool upright) {
    int found = 0; n = std::min(n, kMaxEdges);
    if ((formats & formatBit(Format::Pharmacode)) && n >= 12) {  // short, so it has its own search
        static thread_local Line P; P.n = n - 1;
        for (int i = 0; i < n - 1; ++i) P.w[i] = upright ? edges[i + 1] - edges[i] : edges[n - 1 - i] - edges[n - 2 - i];
        for (int k = 0; k + 11 < n && found < maxOut; ++k) if (pharmacode(P, k, out[found])) {
            LinearResult& r = out[found++]; const int next = r.last;
            r.inverse = ((upright ? k : n - 2 - k) & 1) == int(firstDark);
            if (!upright) { const int a = r.first; r.first = n - 1 - r.last; r.last = n - 1 - a; }
            k = next;
        }
    }
    if (n < 26) return found;
    if ((formats & formatBit(Format::DataBarLimited)) && n >= 46) {  // no quiet zone on the left, so every place is tried
        static thread_local float v[kMaxEdges]; const int e = n - 1;
        for (int dir = 0; dir < 2 && found < maxOut; ++dir) {
            auto at = [&](int i) { return dir ? -edges[e - i] : edges[i]; };
            for (int i = 0; i < e; ++i) v[i] = at(i + 1) - at(i);
            for (int k = 0; k + 45 <= e; ++k) {
                const float l = at(k + 15) - at(k + 1), r = at(k + 43) - at(k + 29);
                if (std::fabs(l - r) > .1f * l || std::fabs((at(k + 29) - at(k + 15)) * 26 - l * 18) > 2.f * l) continue;
                LimitedScan q; if (!decodeDataBarLimited(v, e, k, q)) continue;
                LinearResult& t = out[found++]; t.addOn[0] = 0; t.format = Format::DataBarLimited; t.gs1 = true; t.len = 16; std::memcpy(t.text, q.text, 16); t.error = 0;
                t.inverse = (((dir ? e - 1 - k : k) & 1) == 0) != firstDark; t.first = dir ? e - q.last : q.first; t.last = dir ? e - q.first : q.last;
                break;
            }
        }
        if (found) return found;
    }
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
            LinearResult& r = out[found]; r.addOn[0] = 0;
            if (((formats & formatBit(Format::Code128)) && code128(L, k, r)) || ((formats & retail) && ean(L, k, formats, r)) ||
                ((formats & formatBit(Format::Code39)) && code39(L, k, r)) || ((formats & formatBit(Format::ITF)) && itf(L, k, r)) ||
                ((formats & formatBit(Format::Code93)) && code93(L, k, r)) || ((formats & formatBit(Format::Codabar)) && codabar(L, k, r)) ||
                ((formats & kWeakFormats) && (((formats & formatBit(Format::MSI)) && msi(L, k, r)) || ((formats & formatBit(Format::Code11)) && code11(L, k, r)) ||
                 ((formats & formatBit(Format::Industrial25)) && code25(L, k, false, r)) || ((formats & formatBit(Format::Matrix25)) && code25(L, k, true, r))))) {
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
