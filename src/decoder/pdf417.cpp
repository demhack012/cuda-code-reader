#include "pdf417.h"
#include "pdf417_tables.h"
#include "rs_prime.h"
#include <immintrin.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>

namespace dm {
namespace {

constexpr int kStart = 3 * 929, kStop = kStart + 1, kP = 929;

// Eight elements, 17 modules. The distances between like edges do not change with print gain; six of them name the pattern.
struct Tables {
    std::vector<int16_t> word = std::vector<int16_t>(1 << 18, -1);
    std::array<int8_t, 4096> side, centre;                    // row address patterns by four such distances, 1..52
    static int key(const int* w) { int k = 0; for (int j = 0; j < 6; ++j) k = k << 3 | (w[j] + w[j + 1] - 2); return k; }
    static int runs(unsigned bits, int len, int* w) { int n = 0; for (int i = len - 1, last = -1; i >= 0; --i) { const int b = bits >> i & 1; if (b != last) w[n++] = 0; ++w[n - 1]; last = b; } return n; }
    Tables() {
        int w[20];
        for (int c = 0; c < 3; ++c) for (int v = 0; v < kP; ++v) { runs(1u << 16 | kPdfSymbol[c][v], 17, w); word[key(w)] = int16_t(c * kP + v); }
        const int start[8] = {8, 1, 1, 1, 1, 1, 1, 3}, stop[8] = {7, 1, 1, 3, 1, 1, 1, 2}; word[key(start)] = kStart; word[key(stop)] = kStop;
        for (int i = 0; i < 52; ++i) {
            if (!i) { side.fill(-1); centre.fill(-1); }
            auto put = [&](std::array<int8_t, 4096>& t) { int k = 0; for (int j = 0; j < 4; ++j) k = k << 3 | (w[j] + w[j + 1] - 2); t[k] = int8_t(i + 1); };
            runs(kRapSide[i], 10, w); put(side); runs(kRapCentre[i], 10, w); put(centre);
        }
    }
};
const Tables T;
const RsPrime F(kP);

// x[0..8]: edges of eight elements, the first one dark. Returns cluster * 929 + codeword, kStart, kStop or -1.
int codeword(const float* x) {
    const float im = 17.f / (x[8] - x[0]); int k = 0;
    for (int j = 0; j < 6; ++j) {
        const float e = (x[j + 2] - x[j]) * im; const int r = int(e + .5f);
        if (r < 2 || r > 9 || std::fabs(e - r) > .42f) return -1;
        k = k << 3 | (r - 2);
    }
    return T.word[k];
}

int rowPattern(const float* x, const std::array<int8_t, 4096>& t) {
    const float im = 10.f / (x[6] - x[0]); int k = 0;
    for (int j = 0; j < 4; ++j) { const float e = (x[j + 2] - x[j]) * im; const int r = int(e + .5f); if (r < 2 || r > 9 || std::fabs(e - r) > .45f) return -1; k = k << 3 | (r - 2); }
    return t[k];
}

struct Text {
    DecodeResult& o; const int* w; int n, i = 0; bool ok = true, gs1 = false;
    void put(int c) { if (o.payloadLen < DecodeResult::kMaxPayload) o.payload[o.payloadLen++] = char(c); else ok = false; }
    bool eci() {  // consumes one ECI sequence, if there is one here
        if (i >= n || w[i] < 925 || w[i] > 927) return false;
        const int c = w[i++], k = c == 926 ? 2 : 1; if (i + k > n) { ok = false; return true; }
        o.eci = c == 927 ? w[i] : c == 926 ? (w[i] + 1) * 900 + w[i + 1] : 810900 + w[i]; i += k; return true;
    }
    void text(int mode) {  // 0 upper, 1 lower, 2 mixed, 3 punctuation
        static const char mixed[] = "0123456789&\r\t,:#-.$/+%*=^", punct[] = ";<>@[\\]_`~!\r\t,:\n-.$/\"|*()?{}'";
        int shift = -1;
        while (ok && i < n) {
            if (eci()) continue;
            if (w[i] == 913) { ++i; while (eci()) {} if (i < n && w[i] < 256) put(w[i++]); else ok = false; shift = -1; continue; }
            if (gs1 && w[i] >= 903 && w[i] <= 905) { ++i; put(29); continue; }
            if (w[i] >= 900) return;
            const int c = w[i++];
            for (int h = 0; h < 2; ++h) {
                const int v = h ? c % 30 : c / 30, m = shift >= 0 ? shift : mode; shift = -1;
                if (m == 4) { if (v < 26) put('A' + v); else if (v == 26) put(' '); }        // one upper case letter
                else if (m == 5 || m == 3) { if (v < 29) put(punct[v]); else mode = 0; }
                else if (m < 2) { if (v < 26) put((m ? 'a' : 'A') + v); else if (v == 26) put(' '); else if (v == 27) { if (m) shift = 4; else mode = 1; } else if (v == 28) mode = 2; else shift = 5; }
                else { if (v < 25) put(mixed[v]); else if (v == 25) mode = 3; else if (v == 26) put(' '); else if (v == 27) mode = 1; else if (v == 28) mode = 0; else shift = 5; }
            }
        }
    }
    void bytes(bool six) {
        int left = 0; for (int k = i; k < n && (w[k] < 900 || (w[k] >= 925 && w[k] <= 927)); ++k) { if (w[k] >= 900) k += w[k] == 926 ? 2 : 1; else ++left; }
        int five = six ? left / 5 : (left - 1) / 5; if (six && left % 5) { ok = false; return; }
        if (left == 0) five = 0;
        while (ok && left > 0) {
            if (eci()) continue;
            if (five > 0) {
                uint64_t v = 0; for (int k = 0; k < 5; ++k) { if (i >= n || w[i] >= 900) { ok = false; return; } v = v * 900 + w[i++]; }
                for (int k = 5; k >= 0; --k) put(int(v >> (8 * k) & 255)); --five; left -= 5;
            } else { if (w[i] > 255) { ok = false; return; } put(w[i++]); --left; }
        }
        while (eci()) {}
    }
    void digits() {
        while (ok && i < n) {
            if (eci()) continue;
            int k = 0; while (k < 15 && i + k < n && w[i + k] < 900) ++k;
            if (!k) return;
            uint8_t d[48] = {}; for (int j = 0; j < k; ++j) { int c = w[i + j]; for (int q = 47; q >= 0; --q) { c += d[q] * 900; d[q] = uint8_t(c % 10); c /= 10; } }
            int q = 0; while (q < 48 && !d[q]) ++q; if (q == 48 || d[q] != 1) { ok = false; return; }
            while (++q < 48) put('0' + d[q]); i += k;
        }
    }
};

bool message(const int* w, int n, bool micro, DecodeResult& o) {
    o = DecodeResult{}; o.format = micro ? Format::MicroPDF417 : Format::PDF417;
    Text t{o, w, n}; bool wrap = false;
    if (micro && n) {
        if (w[0] == 916 || w[0] == 917) { for (char c : std::string_view(w[0] == 916 ? "[)>\x1e" "05\x1d" : "[)>\x1e" "06\x1d")) t.put(c); wrap = true; t.gs1 = true; t.i = 1; if (w[0] == 916) t.digits(); else t.text(2); }
        else if (w[0] == 903 || w[0] == 904 || w[0] == 908 || w[0] == 909) { t.gs1 = o.isGs1 = w[0] < 905; t.i = 1; if (w[0] & 1) t.text(0); else t.digits(); if (w[0] >= 908) return false; }
    }
    if (n && w[0] == 921) t.i = 1;
    while (t.ok && t.i < n) {
        const int c = w[t.i];
        if (c < 900 || c == 913 || (c >= 925 && c <= 927)) t.text(0);
        else if (c == 900) { ++t.i; t.text(0); } else if (c == 901 || c == 924) { ++t.i; t.bytes(c == 924); } else if (c == 902) { ++t.i; t.digits(); }
        else if (c == 928) break;                                 // the rest numbers the symbols of a split message
        else return false;
    }
    if (wrap) { t.put(30); t.put(4); }
    return t.ok && o.payloadLen > 0;
}

struct Votes { struct C { int v = -1, n = 0; } c[4]; void add(int v, int k) { for (C& q : c) if (q.v == v || q.v < 0) { q.v = v; q.n += k; return; } } };
int top(const int* h, int n, int* votes = nullptr) { const int k = int(std::max_element(h, h + n) - h); if (votes) *votes = h[k]; return h[k] ? k : -1; }

// One value per word, unknown where nothing or contradicting things were seen; then error correction.
bool finish(const std::vector<Votes>& cell, int ecc, bool micro, PdfResult& out) {
    const int N = int(cell.size()); std::vector<int> w(N), bad; int seen = 0;
    for (int i = 0; i < N; ++i) {
        const Votes::C* a = nullptr; int second = 0; for (const auto& c : cell[i].c) if (c.v >= 0) { if (!a || c.n > a->n) { second = a ? a->n : 0; a = &c; } else second = std::max(second, c.n); }
        if (a && a->n > second) { w[i] = a->v; ++seen; } else bad.push_back(i);
    }
    const int spare = std::min(ecc, micro ? 3 : 2);
    if (seen < N - ecc + spare) return false;
    const int fixed = F.decode(w, ecc, bad, spare); if (fixed < 0) return false;
    if (!micro && w[0] != N - ecc) return false;                  // the first word counts the data words
    if (!message(w.data() + !micro, N - ecc - !micro, micro, *out.message)) return false;
    out.message->correctedCw = fixed; out.message->erasuresUsed = int(bad.size()); return true;
}

}  // namespace

void addPdfLines(std::vector<PdfLine>& all, const float* edges, int n, bool firstDark, float ox, float oy, float dx, float dy, unsigned formats, int starts, bool along) {
    if (n < 20 || n > 512) return;
    float x[600]; uint32_t mark[18][2]; const float L = std::sqrt(dx * dx + dy * dy);
    for (int rev = 0; rev < 2; ++rev) {
        for (int i = 0; i < n; ++i) x[i] = rev ? -edges[n - 1 - i] : edges[i];
        for (int i = n; i < n + 64; ++i) x[i] = 1e9f;
        // Where a start or stop pattern or a row pattern could begin, eight places at a time: nearly all places drop out here.
        for (int i = 0; i < n; i += 32) {
            uint32_t a = 0, b = 0;
            for (int k = 0; k < 32 && i + k < n; k += 8) {
                const float* q = x + i + k; const __m256 x0 = _mm256_loadu_ps(q), w0 = _mm256_sub_ps(_mm256_loadu_ps(q + 1), x0), w1 = _mm256_sub_ps(_mm256_loadu_ps(q + 2), _mm256_loadu_ps(q + 1)), m0 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(q + 8), x0), _mm256_set1_ps(1.f / 17.f));
                const __m256 pdf = _mm256_and_ps(_mm256_cmp_ps(w0, _mm256_mul_ps(w1, _mm256_set1_ps(3.5f)), _CMP_GE_OQ), _mm256_and_ps(_mm256_cmp_ps(w0, _mm256_mul_ps(m0, _mm256_set1_ps(6.2f)), _CMP_GE_OQ), _mm256_cmp_ps(w0, _mm256_mul_ps(m0, _mm256_set1_ps(8.8f)), _CMP_LE_OQ)));
                const __m256 x6 = _mm256_loadu_ps(q + 6), m = _mm256_mul_ps(_mm256_sub_ps(x6, x0), _mm256_set1_ps(.1f)), word = _mm256_sub_ps(_mm256_loadu_ps(q + 14), x6);
                const __m256 row = _mm256_and_ps(_mm256_cmp_ps(word, _mm256_mul_ps(m, _mm256_set1_ps(15.5f)), _CMP_GE_OQ), _mm256_cmp_ps(word, _mm256_mul_ps(m, _mm256_set1_ps(18.5f)), _CMP_LE_OQ));
                __m256 whole = _mm256_setzero_ps();                // for one of the four widths the pattern at the other end is in place as well
                if (_mm256_movemask_ps(row)) for (int c = 0; c < 4; ++c) {
                    static const int at[4] = {14, 22, 36, 44}; static const float far[4] = {17, 34, 61, 78}, slack[4] = {1.5f, 3, 5.7f, 7.2f};
                    const __m256 e0 = _mm256_loadu_ps(q + at[c]), e6 = _mm256_loadu_ps(q + at[c] + 6), e7 = _mm256_loadu_ps(q + at[c] + 7), sign = _mm256_set1_ps(-0.f);
                    const __m256 d = _mm256_andnot_ps(sign, _mm256_sub_ps(_mm256_sub_ps(e0, x6), _mm256_mul_ps(m, _mm256_set1_ps(far[c])))), g = _mm256_andnot_ps(sign, _mm256_sub_ps(_mm256_sub_ps(e6, e0), _mm256_mul_ps(m, _mm256_set1_ps(10))));
                    whole = _mm256_or_ps(whole, _mm256_and_ps(_mm256_and_ps(_mm256_cmp_ps(d, _mm256_mul_ps(m, _mm256_set1_ps(slack[c])), _CMP_LE_OQ), _mm256_cmp_ps(g, _mm256_mul_ps(m, _mm256_set1_ps(1.2f)), _CMP_LE_OQ)), _mm256_cmp_ps(_mm256_sub_ps(e7, e6), _mm256_mul_ps(m, _mm256_set1_ps(2.2f)), _CMP_LE_OQ)));
                }
                a |= uint32_t(_mm256_movemask_ps(pdf)) << k; b |= uint32_t(_mm256_movemask_ps(_mm256_and_ps(row, whole))) << k;
            }
            mark[i / 32][0] = a; mark[i / 32][1] = b;
        }
        auto next = [&](int kind, int k, int k0) {  // next marked place of the same colour from k on, or n
            const uint32_t same = 0x55555555u << k0; int w = k / 32; uint32_t v = k < n ? mark[w][kind] & same & (~0u << (k & 31)) : 0;
            while (!v) { if (++w * 32 >= n) return n; v = mark[w][kind] & same; } return w * 32 + int(_tzcnt_u32(v));
        };
        const float s = rev ? -1.f : 1.f; const bool dark0 = rev ? firstDark == bool(n & 1) : firstDark;  // colour after x[0]
        auto place = [&](PdfLine& q, float a, float b, float m) { q.x0 = ox + dx * s * a; q.y0 = oy + dy * s * a; q.x1 = ox + dx * s * b; q.y1 = oy + dy * s * b; q.dx = s * dx / L; q.dy = s * dy / L; q.module = m * L; q.along = along; };
        for (int inv = 0; inv < 2; ++inv) {
            const int k0 = dark0 == (inv != 0);                   // first edge that starts a bar
            if (!(starts >> (rev ? (n - 1 - k0) & 1 : k0) & 1)) continue;
            if (formats & formatBit(Format::PDF417)) {
                float done = -1e9f;                               // stop pattern reached from a start pattern
                for (int k = next(0, k0, k0); k + 8 < n; k = next(0, k + 2, k0)) {
                    const float m0 = (x[k + 8] - x[k]) * (1.f / 17.f);
                    const int c = codeword(x + k); if (c != kStart && c != kStop) continue;
                    const bool back = c == kStop; if (back && x[k] <= done) continue;
                    if (!back && k && x[k] - x[k - 1] < .8f * m0) continue;
                    PdfLine q; q.micro = false; q.nVar = 0; q.n = 0; q.hasStop = false; q.inverse = inv != 0; q.fromStop = back; float p = back ? x[k] : x[k + 8], m = m0; int i = back ? k : k + 8, lost = 0; const float d = back ? -1.f : 1.f;
                    while (q.n < PdfLine::kMaxItems) {            // each codeword begins where the last one ends
                        const int j = i + (back ? -8 : 8); int v = -1; float e = p + d * 17 * m;
                        if (i >= 0 && i < n && j >= 0 && j < n && std::fabs(x[j] - e) < 1.6f * m) { v = codeword(x + std::min(i, j)); e = x[j]; }
                        if (v == kStop && !back) { q.hasStop = q.n > 0; done = x[i]; p = x[std::min(i + 9, n - 1)]; break; }
                        if (v == kStart && back) { p = e; break; }
                        if (v < 0 || v >= kStart) {
                            if (++lost > 3 || e < x[0] - m || e > x[n - 1] + m) break;
                            int b = int(std::lower_bound(x, x + n, e) - x); b = std::min(b, n - 1); if ((b - k0) & 1) b += b && (b + 1 >= n || e - x[b - 1] < x[b + 1] - e) ? -1 : 1; else if (b >= 2 && e - x[b - 2] < x[b] - e) b -= 2;
                            i = std::fabs(x[b] - e) < .8f * m ? b : -99; if (i >= 0) e = x[b];
                            v = -1;
                        } else { lost = 0; i = j; m += .8f * (std::fabs(e - p) / 17.f - m); }
                        q.value[q.n] = int16_t(v < 0 ? -1 : v % kP); q.cluster[q.n++] = int8_t(v < 0 ? -1 : v / kP); p = e;
                    }
                    while (!q.hasStop && q.n && q.value[q.n - 1] < 0) --q.n;
                    if (!q.n) continue;
                    if (back) place(q, p, x[std::min(k + 9, n - 1)], m); else place(q, x[k], p, m);
                    all.push_back(q);
                }
            }
            if (formats & formatBit(Format::MicroPDF417)) for (int k = next(1, k0, k0); k + 21 < n; k = next(1, k + 2, k0)) {
                const float m = (x[k + 6] - x[k]) * .1f;
                if (k && x[k] - x[k - 1] < .7f * m) continue;
                const int left = rowPattern(x + k, T.side); if (left < 0) continue;  // hardly anything else passes
                for (int cols = 1; cols <= 4; ++cols) {
                    const int groups = cols + (cols > 2); int at[6], end = k + 6, mid = 0; bool ok = true; PdfLine q; q.micro = true; q.fromStop = false; q.hasStop = true; q.n = 0; q.nVar = 0; q.inverse = inv != 0;
                    for (int g = 0; g < groups && ok; ++g) {      // the row pattern in the centre follows the first or the second word
                        const bool cen = cols > 2 && g == cols - 2; const int l = cen ? 6 : 8; const float want = cen ? 10.f : 17.f;
                        if (end + l >= n || std::fabs(x[end + l] - x[end] - want * m) > (cen ? 1.2f : 1.5f) * m) { ok = false; break; }
                        if (cen) mid = end; else at[q.n++] = end; end += l;
                    }
                    if (!ok || end + 7 >= n || std::fabs(x[end + 6] - x[end] - 10 * m) > 1.2f * m || x[end + 7] - x[end + 6] > 2.2f * m) continue;
                    if (end + 8 < n && x[end + 8] - x[end + 7] < .7f * m) continue;
                    const int right = rowPattern(x + end, T.side), centre = mid ? rowPattern(x + mid, T.centre) : -1;
                    if (right < 0) continue;
                    for (int j = 0; j < q.n; ++j) { const int v = codeword(x + at[j]); q.value[j] = int16_t(v < 0 || v >= kStart ? -1 : v % kP); q.cluster[j] = int8_t(v < 0 || v >= kStart ? -1 : v / kP); }
                    for (int v = 0; v < 34 && q.nVar < 6; ++v) {
                        const uint8_t* V = kMicroPdf[v]; if (V[0] != cols) continue;
                        const int a = (left - V[3] + 52) % 52, b = (right - V[5] + 52) % 52, c = centre > 0 ? (centre - V[4] + 52) % 52 : a;
                        if (a >= V[1] || b >= V[1] || std::abs(a - b) > 2 || (centre > 0 && (c < std::min(a, b) - 1 || c > std::max(a, b) + 1))) continue;
                        int good = 0, all1 = 0; for (int j = 0; j < q.n; ++j) if (q.cluster[j] >= 0) { ++all1; for (int r = std::min(a, b); r <= std::max(a, b); ++r) if ((V[6] + r) % 3 == q.cluster[j]) { ++good; break; } }
                        if (!good || good < all1) continue;
                        q.variants[q.nVar] = v; q.rowOf[q.nVar][0] = a; q.rowOf[q.nVar++][1] = b;
                    }
                    if (!q.nVar) continue;
                    place(q, x[k], x[end + 7], m); all.push_back(q);
                }
            }
        }
    }
}

namespace {
float cx(const PdfLine& q) { return q.fromStop ? q.x1 : q.x0; }
float cy(const PdfLine& q) { return q.fromStop ? q.y1 : q.y0; }
bool alike(const PdfLine& a, const PdfLine& b) {
    if (a.micro != b.micro || a.inverse != b.inverse || a.fromStop != b.fromStop || std::max(a.module, b.module) > 1.35f * std::min(a.module, b.module) || a.dx * b.dx + a.dy * b.dy < .97f) return false;
    if (!a.micro) return true;
    for (int p = 0; p < a.nVar; ++p) for (int q = 0; q < b.nVar; ++q) if (a.variants[p] == b.variants[q]) return true;
    return false;
}
}  // namespace

void groupPdf(const std::vector<PdfLine>& all, std::vector<PdfGroup>& groups) {
    groups.clear();
    // Offsets are measured in the frame of the group's first line; the side of a tilted symbol may lean by 0.4.
    auto fits = [](const PdfGroup& g, float u, float v, float m) {
        const float out = v < g.vlo ? g.vlo - v : v > g.vhi ? v - g.vhi : 0; if (out > 45 * m) return false;
        const float t = g.vhi - g.vlo > 1 ? std::clamp((v - g.vlo) / (g.vhi - g.vlo), 0.f, 1.f) : 0; return std::fabs(u - g.ulo - (g.uhi - g.ulo) * t) < 3 * m + .4f * out;
    };
    auto extend = [](PdfGroup& g, float u, float v) { if (v < g.vlo) { g.vlo = v; g.ulo = u; } if (v > g.vhi) { g.vhi = v; g.uhi = u; } };
    for (int i = 0; i < int(all.size()); ++i) {
        const PdfLine& q = all[i]; bool in = false;
        for (PdfGroup& g : groups) {
            const PdfLine& a = all[g.lines[0]]; if (!alike(a, q)) continue;
            const float ex = cx(q) - cx(a), ey = cy(q) - cy(a), u = ex * a.dx + ey * a.dy, v = ey * a.dx - ex * a.dy;
            if (fits(g, u, v, q.module)) { extend(g, u, v); g.lines.push_back(i); in = true; break; }
        }
        if (!in) { groups.push_back({{i}, 0, 0, 0, 0, false}); if (groups.size() > 200) break; }
    }
    // Lines arrive in any order, so one symbol may have started several groups.
    for (size_t i = 0; i < groups.size(); ++i) for (size_t j = i + 1; j < groups.size();) {
        PdfGroup& g = groups[i]; const PdfGroup& h = groups[j]; const PdfLine& a = all[g.lines[0]]; const PdfLine& b = all[h.lines[0]]; bool same = false;
        if (alike(a, b)) {
            const float ex = cx(b) - cx(a), ey = cy(b) - cy(a), u = ex * a.dx + ey * a.dy, v = ey * a.dx - ex * a.dy;
            same = fits(g, u + h.ulo, v + h.vlo, a.module) || fits(g, u + h.uhi, v + h.vhi, a.module);
            if (same) { extend(g, u + h.ulo, v + h.vlo); extend(g, u + h.uhi, v + h.vhi); g.lines.insert(g.lines.end(), h.lines.begin(), h.lines.end()); }
        }
        if (same) { groups.erase(groups.begin() + j); j = i + 1; } else ++j;
    }
    std::stable_sort(groups.begin(), groups.end(), [&](const PdfGroup& a, const PdfGroup& b) { return all[a.lines[0]].fromStop < all[b.lines[0]].fromStop; });
}

bool decodePdf(const std::vector<PdfLine>& all, std::vector<PdfGroup>& groups, PdfGroup& group, PdfResult& out) {
    if (group.used || group.lines.size() < 3) return false;
    std::vector<const PdfLine*> g; g.reserve(group.lines.size() * 2); for (int i : group.lines) g.push_back(&all[i]);
    const PdfLine first = *g[0];
    out.inverse = first.inverse; std::vector<Votes> cell; int ecc = 0, R = 0, C = 0;
    if (first.micro) {
        int h[34] = {}; for (const PdfLine* q : g) for (int i = 0; i < q->nVar; ++i) ++h[q->variants[i]];
        int votes; const int v = top(h, 34, &votes); if (votes < 3) return false;
        const uint8_t* V = kMicroPdf[v]; C = V[0]; R = V[1]; ecc = V[2]; cell.resize(size_t(R) * C);
        std::vector<const PdfLine*> keep;
        for (const PdfLine* p : g) for (int i = 0; i < p->nVar; ++i) if (p->variants[i] == v) {
            const PdfLine& q = *p;
            const int a = q.rowOf[i][0], b = q.rowOf[i][1]; keep.push_back(p);
            for (int j = 0; j < q.n; ++j) if (q.value[j] >= 0) {
                const float est = a + (b - a) * (j + 1.f) / (C + 1.f); int r = -1;
                for (int t = std::max(0, std::min(a, b)); t <= std::max(a, b); ++t) if ((V[6] + t) % 3 == q.cluster[j] && (r < 0 || std::fabs(t - est) < std::fabs(r - est))) r = t;
                if (r >= 0) cell[size_t(r) * C + j].add(q.value[j], a == b ? 2 : 1);
            }
        }
        g.swap(keep);
    } else {
        int hC[90] = {}, hA[30] = {}, hB[30] = {}, votes; 
        auto side = [&](int kind, int v, int k) { v %= 30; if (kind == 2) hC[v] += k; else if (kind == 0) hA[v] += k; else hB[v] += k; };
        for (const PdfLine* p : g) { const PdfLine& q = *p;
            const int l = q.fromStop ? -1 : 0, r = q.fromStop ? 0 : q.hasStop ? q.n - 1 : -1;
            if (l >= 0 && q.value[l] >= 0) side(q.cluster[l], q.value[l], 1);
            if (r > 0 || (r == 0 && q.fromStop)) { if (q.value[r] >= 0) side((q.cluster[r] + 2) % 3, q.value[r], 1); if (!q.fromStop && q.n > 2) hC[q.n - 3] += 2; }
        }
        const int c1 = top(hC, 90, &votes), a = top(hA, 30), b = top(hB, 30); if (c1 < 0 || c1 > 29 || a < 0 || b < 0) return false;
        C = c1 + 1; R = 3 * a + b % 3 + 1; ecc = 2 << (b / 3); if (b / 3 > 8 || R < 3 || R > 90 || R * C > 928 || ecc >= R * C) return false;
        // groups that only reach the stop pattern belong here if they end where the symbol ends
        if (!first.fromStop) for (PdfGroup& h : groups) {
            const PdfLine& q = all[h.lines[0]]; if (h.used || q.micro || !q.fromStop || q.inverse != first.inverse) continue;
            for (int i : group.lines) {
                const PdfLine& t = all[i]; const float len = (17 * (C + 3) + 18) * t.module, ex = q.x1 - t.x0 - t.dx * len, ey = q.y1 - t.y0 - t.dy * len;
                if (t.dx * q.dx + t.dy * q.dy > .97f && std::max(t.module, q.module) < 1.35f * std::min(t.module, q.module) && std::fabs(ex * t.dx + ey * t.dy) < 9 * t.module + .1f * len && std::fabs(ey * t.dx - ex * t.dy) < 20 * t.module) { h.used = true; break; }
            }
            if (h.used) for (int i : h.lines) g.push_back(&all[i]);
        }
        cell.resize(size_t(R) * C);
        const int expect[3] = {a, b, C - 1};
        auto row = [&](int v, int cl, bool right) { if (v < 0 || v % 30 != expect[right ? (cl + 2) % 3 : cl]) return -1; const int r = 3 * (v / 30) + cl; return r < R ? r : -1; };
        // Row against place along each side, for lines whose indicator is unreadable.
        struct Fit { double n = 0, x = 0, y = 0, xx = 0, xy = 0; void add(double p, double r) { n++; x += p; y += r; xx += p * p; xy += p * r; }
            bool at(double p, float& r) const { const double d = n * xx - x * x; if (n < 4 || d < 1e-3 * n) return false; const double k = (n * xy - x * y) / d; r = float((y - k * x) / n + k * p); return true; } } fit[2];
        float ux = 0, uy = 0; for (const PdfLine* q : g) if (q->along) { ux += q->dx; uy += q->dy; }
        if (ux == 0 && uy == 0) { ux = first.dx; uy = first.dy; } else { const float n = std::hypot(ux, uy); ux /= n; uy /= n; }
        const float bx = first.x0, by = first.y0; auto along = [&](float px, float py) { return double((py - by) * ux - (px - bx) * uy); };
        struct Ends { int l, r; }; std::vector<Ends> E(g.size());
        for (size_t i = 0; i < g.size(); ++i) {
            const PdfLine& q = *g[i]; const int r = q.fromStop ? 0 : !q.fromStop && q.n == C + 2 ? C + 1 : -1;
            E[i].l = q.fromStop ? -1 : row(q.value[0], q.cluster[0], false); E[i].r = r >= 0 ? row(q.value[r], q.cluster[r], true) : -1;
            if (E[i].l >= 0) fit[0].add(along(q.x0, q.y0), E[i].l); if (E[i].r >= 0) fit[1].add(along(q.x1, q.y1), E[i].r);
        }
        // Row at both ends of every line, with fractions where the neighbours agree. Without any row numbers at the right side
        // (compact symbols) the drift along the line follows from the clusters.
        struct Rows { float l, r; bool ok; }; std::vector<Rows> F(g.size()); const bool right = fit[1].n >= 3; int none = 0;
        for (size_t i = 0; i < g.size(); ++i) {
            const PdfLine& q = *g[i]; float l = float(E[i].l), r = float(E[i].r), a = 0, b = 0; bool hl = l >= 0, hr = right && r >= 0;
            const float len = (17 * (C + 4) + 1) * q.module;
            if (fit[0].at(q.fromStop ? along(q.x1 - q.dx * len, q.y1 - q.dy * len) : along(q.x0, q.y0), a) && (!hl || std::fabs(a - l) < 1.2f)) { l = a; hl = true; }
            if (right && fit[1].at(q.fromStop || q.hasStop ? along(q.x1, q.y1) : along(q.x0 + q.dx * len, q.y0 + q.dy * len), b) && (!hr || std::fabs(b - r) < 1.2f)) { r = b; hr = true; }
            if (!hr && hl) { float e, f; r = l; if (fit[0].at(along(q.x0, q.y0), e) && fit[0].at(along(q.x0 + q.dx * len, q.y0 + q.dy * len), f)) r += f - e; }
            if (!hl) l = r; F[i] = {l, r, hl || hr}; none += hl && !hr;
        }
        float drift = 0;
        if (none > int(g.size()) / 2) {
            float best = -1; for (float d = -4; d <= 4.01f; d += .25f) {
                float sum = -.01f * std::fabs(d) * g.size();
                for (size_t i = 0; i < g.size(); ++i) if (F[i].ok) for (int j = 1; j < g[i]->n && j <= C; ++j) if (g[i]->cluster[j] >= 0) {
                    const float est = F[i].l + (F[i].r - F[i].l + d) * j / (C + 1.f), t = std::floor(est + .5f); if (((int(t) + 30) % 3) == g[i]->cluster[j]) sum += 1 - std::fabs(est - t);
                }
                if (sum > best) { best = sum; drift = d; }
            }
        }
        for (size_t i = 0; i < g.size(); ++i) {
            const PdfLine& q = *g[i]; if (!F[i].ok) continue;
            for (int j = 0; j < q.n; ++j) {
                const int c = q.fromStop ? C + 1 - j : j; if (c < 1 || c > C || q.value[j] < 0) continue;
                const float est = F[i].l + (F[i].r - F[i].l + drift) * c / (C + 1.f); int t = int(std::floor(est + .5f)); const int d = ((q.cluster[j] - t) % 3 + 3) % 3;
                t += d == 2 ? -1 : d; if (t < 0 || t >= R) continue;
                const float off = std::fabs(t - est); cell[size_t(t) * C + c - 1].add(q.value[j], off < .8f ? 4 : off < 1.2f ? 1 : 0);
            }
        }
    }
    out.rows = R; out.cols = C;
    if (!finish(cell, ecc, first.micro, out)) return false;
    // --- outline: furthest lines on both sides ---
    const PdfLine* lo = nullptr; const PdfLine* hi = nullptr; float vlo = 1e9f, vhi = -1e9f;
    for (const PdfLine* p : g) { const PdfLine& q = *p; const float v = (q.y0 - first.y0) * first.dx - (q.x0 - first.x0) * first.dy; if (q.fromStop && !first.fromStop) continue; if (v < vlo) { vlo = v; lo = &q; } if (v > vhi) { vhi = v; hi = &q; } }
    auto ends = [&](const PdfLine& q, float* p) { const float len = first.micro ? 0 : (17 * (C + 4) + 1) * q.module; const bool full = first.micro || q.hasStop; p[0] = q.fromStop ? q.x1 - q.dx * len : q.x0; p[1] = q.fromStop ? q.y1 - q.dy * len : q.y0; p[2] = full || q.fromStop ? q.x1 : q.x0 + q.dx * len; p[3] = full || q.fromStop ? q.y1 : q.y0 + q.dy * len; };
    float p[4]; ends(*lo, p); std::memcpy(out.quad, p, sizeof p); ends(*hi, p); out.quad[4] = p[2]; out.quad[5] = p[3]; out.quad[6] = p[0]; out.quad[7] = p[1];
    group.used = true; return true;
}

}  // namespace dm
