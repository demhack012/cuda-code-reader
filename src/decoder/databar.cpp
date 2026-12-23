#include "databar.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <emmintrin.h>
#include <string>

namespace dm {
namespace {

int comb(int n, int r) { if (r < 0 || n < r) return 0; int v = 1; for (int i = 1; i <= r; ++i) v = v * (n - r + i) / i; return v; }

// Rank of a width combination among all with the same sum, widest element <= maxW (ISO/IEC 24724 annex B).
// needNarrow: only combinations with at least one element of one module count.
int rank(const int* w, int len, int maxW, bool needNarrow) {
    int n = 0, val = 0; bool narrow = false; for (int i = 0; i < len; ++i) n += w[i];
    for (int b = 0; b < len - 1; ++b) {
        const int rest = len - 1 - b;  // elements after this one
        for (int e = 1; e < w[b]; ++e) {
            int s = comb(n - e - 1, rest - 1);
            if (needNarrow && !(narrow || e == 1) && n - e - rest >= rest) s -= comb(n - e - rest - 1, rest - 1);
            if (rest > 1) { int less = 0; for (int m = n - e - (rest - 1); m > maxW; --m) less += comb(n - e - m - 1, rest - 2); s -= less * rest; }
            else if (n - e > maxW) --s;
            val += s;
        }
        narrow |= w[b] == 1; n -= w[b];
    }
    return val;
}

// Element widths in modules from edge-to-similar-edge distances, which print gain does not change.
template <int len> bool widths(const float* v, int mods, bool minOddIsOne, int* w) {
    float s = 0; for (int i = 0; i < len; ++i) s += v[i];
    if (!(s > 0 && s < 1e6f)) return false;  // also catches NaN
    const float k = mods / s; int sum = w[0] = minOddIsOne ? 8 : 1;
    for (int i = 0; i < len - 2; ++i) { w[i + 1] = int((v[i] + v[i + 1]) * k + .5f) - w[i]; sum += w[i + 1]; }
    w[len - 1] = mods - sum;
    int lo[2] = {99, 99}; for (int i = 0; i < len; ++i) lo[i & 1] = std::min(lo[i & 1], w[i]);
    const int by = minOddIsOne ? 1 - lo[0] : lo[1] - 1;
    if (minOddIsOne ? by < 0 : by > 0) for (int i = 0; i < len; ++i) w[i] += i & 1 ? -by : by;
    for (int i = 0; i < len; ++i) if (w[i] < 1) return false;
    return true;
}

// Eight elements, read from the outside towards the finder pattern. 16 modules: outer, 15: inner, 17: expanded.
bool character(const float* v, int mods, int* w, int& value) {
    if (!widths<8>(v, mods, mods != 16, w)) return false;
    int odd[4], even[4], so = 0, se = 0; for (int i = 0; i < 4; ++i) { so += odd[i] = w[2 * i]; se += even[i] = w[2 * i + 1]; }
    if (mods == 16) {
        if (so & 1 || so < 4 || so > 12) return false;
        static const int T[] = {1, 10, 34, 70, 126}, G[] = {0, 161, 961, 2015, 2715}, W[] = {8, 6, 4, 3, 1};
        const int g = (12 - so) / 2; value = rank(odd, 4, W[g], false) * T[g] + rank(even, 4, 9 - W[g], true) + G[g];
    } else if (mods == 15) {
        if (se & 1 || se < 4 || se > 10) return false;
        static const int T[] = {4, 20, 48, 81}, G[] = {0, 336, 1036, 1516}, W[] = {2, 4, 6, 8};
        const int g = (10 - se) / 2; value = rank(even, 4, 9 - W[g], false) * T[g] + rank(odd, 4, W[g], true) + G[g];
    } else {
        if (so & 1 || so < 4 || so > 12) return false;
        static const int T[] = {4, 20, 52, 104, 204}, G[] = {0, 348, 1388, 2948, 3988}, W[] = {7, 5, 4, 3, 1};
        const int g = (13 - so) / 2; value = rank(odd, 4, W[g], true) * T[g] + rank(even, 4, 9 - W[g], false) + G[g];
    }
    return true;
}

// Edge-to-similar-edge distances of the finder patterns.
const float kFinder[2][9][3] = {
    {{11, 10, 3}, {8, 10, 6}, {6, 10, 8}, {4, 10, 10}, {9, 11, 5}, {7, 11, 7}, {5, 11, 9}, {6, 12, 8}, {4, 12, 10}},
    {{9, 12, 5}, {9, 10, 5}, {7, 10, 7}, {5, 10, 9}, {8, 11, 6}, {4, 11, 10}}};

int power3(int k, int mod) { int v = 1; while (k--) v = v * 3 % mod; return v; }

std::string digits(long long v, int n) { char b[24]; snprintf(b, sizeof b, "%0*lld", n, v); return b; }
char gtinCheck(const std::string& t) { int s = 0; for (size_t i = 0; i < t.size(); ++i) s += (t[t.size() - 1 - i] - '0') * (i & 1 ? 1 : 3); return char('0' + (10 - s % 10) % 10); }

// Bit stream of the expanded symbols (ISO/IEC 24724, 7.2.5).
struct Bits {
    const uint8_t* b; int n, at = 0;
    int left() const { return n - at; }
    int peek(int k) const { int v = 0; for (int i = 0; i < k; ++i) v = v << 1 | (at + i < n ? b[at + i] : 0); return v; }
    int get(int k) { if (left() < k) { bad = true; at = n; return 0; } const int v = peek(k); at += k; return v; }
    bool bad = false;
};

bool generalPurpose(Bits& s, std::string& out) {
    enum { Numeric, Alpha, Iso } mode = Numeric;
    while (s.left() >= 3 && !s.bad) {
        if (mode == Numeric) {
            if (s.left() < 4) break;
            if (s.left() < 7) { const int v = s.get(4); if (v > 10) return false; if (v) out += char('0' + v - 1); continue; }
            if (s.peek(4) == 0) { s.get(4); mode = Alpha; continue; }
            const int v = s.get(7) - 8; if (v < 0) return false;
            for (int d : {v / 11, v % 11}) out += d == 10 ? '\x1D' : char('0' + d);
            continue;
        }
        if (s.left() < 5 && s.peek(s.left()) == 4 >> (5 - s.left())) break;  // padding
        if (s.peek(3) == 0) { s.get(3); mode = Numeric; continue; }
        if (mode == Alpha && s.peek(1)) {
            const int v = s.get(6); if (v == 63) return false;
            out += v < 58 ? char(v + 33) : "*,-./"[v - 58]; continue;
        }
        if (mode == Iso && s.peek(5) >= 16) {
            if (s.peek(5) < 29) { const int v = s.get(7); out += char(v < 90 ? v + 1 : v + 7); }
            else { const int v = s.get(8); if (v < 232 || v > 252) return false; out += "!\"%&'()*+,-./:;<=>?_ "[v - 232]; }
            continue;
        }
        const int v = s.get(5);
        if (v == 4) mode = mode == Alpha ? Iso : Alpha;
        else if (v == 15) { out += '\x1D'; mode = Numeric; if (s.left() >= 7 && s.peek(7) < 8) s.get(3); }  // some writers add a latch
        else if (v >= 5 && v < 15) out += char('0' + v - 5);
        else return false;
    }
    if (!out.empty() && out.back() == '\x1D') out.pop_back();
    return !s.bad;
}

bool expandedText(const uint8_t* bits, int n, std::string& t) {
    Bits s{bits, n}; s.get(1);  // linkage flag
    auto gtin = [&](int first) { std::string g(1, char('0' + first)); for (int i = 0; i < 4; ++i) { const int v = s.get(10); if (v > 999) s.bad = true; g += digits(v, 3); } t = "01" + g + gtinCheck(g); };
    if (s.peek(1)) { s.get(3); const int d = s.get(4); if (d > 9) return false; gtin(d); return generalPurpose(s, t); }
    if (s.peek(2) == 0) { s.get(4); return generalPurpose(s, t) && !t.empty(); }
    if (s.peek(4) == 4) { s.get(4); gtin(9); t += "3103" + digits(s.get(15), 6); return !s.bad; }
    if (s.peek(4) == 5) { s.get(4); gtin(9); const int w = s.get(15); t += w < 10000 ? "3202" : "3203"; t += digits(w < 10000 ? w : w - 10000, 6); return !s.bad; }
    if (s.peek(5) == 12 || s.peek(5) == 13) {
        const bool currency = s.get(5) == 13; s.get(2); gtin(9); t += currency ? "393" : "392"; t += char('0' + s.get(2));
        if (currency) t += digits(s.get(10), 3);
        return generalPurpose(s, t);
    }
    const int c = s.get(7) - 56; if (c < 0 || c > 7) return false;
    gtin(9); const int w = s.get(20), d = s.get(16); if (w / 100000 > 9) return false;
    t += c & 1 ? "320" : "310"; t += char('0' + w / 100000); t += digits(w % 100000, 6);
    if (d != 38400) { if (d > 38400) return false; static const char* ai[] = {"11", "13", "15", "17"}; t += ai[c >> 1]; t += digits(d / 384, 2) + digits(d / 32 % 12 + 1, 2) + digits(d % 32, 2); }
    return !s.bad;
}

const int8_t kSequence[10][11] = {{1, -1}, {1, -2, 2}, {1, -3, 2, -4}, {1, -5, 2, -4, 3}, {1, -5, 2, -4, 4, -6}, {1, -5, 2, -4, 5, -6, 6},
    {1, -1, 2, -2, 3, -3, 4, -4}, {1, -1, 2, -2, 3, -3, 4, -5, 5}, {1, -1, 2, -2, 3, -3, 4, -5, 6, -6}, {1, -1, 2, -2, 3, -4, 4, -5, 5, -6, 6}};

// Check character of DataBar Limited: 18 modules as bits, starting with a 1.
const uint32_t kLimited[89] = {
    0x2AAE2, 0x2AA72, 0x2AA3A, 0x2A972, 0x2A93A, 0x2A8BA, 0x2A572, 0x2A53A, 0x2A4BA, 0x2A2BA, 0x29572, 0x2953A, 0x294BA, 0x292BA, 0x28ABA,
    0x25572, 0x2553A, 0x254BA, 0x252BA, 0x24ABA, 0x22ABA, 0x2AB62, 0x2AB32, 0x2AB1A, 0x2A9B2, 0x2A99A, 0x2A8DA, 0x2A5B2, 0x2A59A, 0x2A4DA,
    0x2A2DA, 0x295B2, 0x2959A, 0x294DA, 0x292DA, 0x28ADA, 0x255B2, 0x2559A, 0x254DA, 0x252DA, 0x24ADA, 0x22ADA, 0x2ABA2, 0x2AB92, 0x2A9D2,
    0x295D2, 0x255D2, 0x2AD62, 0x2AD32, 0x2AD1A, 0x2ACB2, 0x296B2, 0x2969A, 0x2965A, 0x2935A, 0x28B5A, 0x256B2, 0x2569A, 0x24B5A, 0x2B562,
    0x2B532, 0x2B51A, 0x2B4B2, 0x2B49A, 0x2B2B2, 0x25AB2, 0x25A9A, 0x25A5A, 0x2595A, 0x24D5A, 0x22D5A, 0x2D562, 0x2D532, 0x2D51A, 0x2D4B2,
    0x2D49A, 0x2D45A, 0x2D2B2, 0x2D29A, 0x2CAB2, 0x35532, 0x3551A, 0x354B2, 0x3549A, 0x3545A, 0x3529A, 0x3525A, 0x34A9A, 0x35592};

}  // namespace

int findBarPairs(const float* edges, int n, bool firstDark, BarPair* out, int maxOut) {
    constexpr int kMax = 1024; const int m = std::min(n, kMax) - 1; int found = 0;
    if (m < 15) return 0;
    alignas(16) float w[kMax + 24], w2[kMax + 24];
    for (int dir = 0; dir < 2; ++dir) {
        for (int i = 0; i < m; ++i) w[i] = dir ? edges[m - i] - edges[m - 1 - i] : edges[i + 1] - edges[i];
        for (int i = m; i < m + 24; ++i) w[i] = 1e9f;
        for (int i = 0; i < m + 8; i += 4) _mm_store_ps(w2 + i, _mm_add_ps(_mm_load_ps(w + i), _mm_loadu_ps(w + i + 1)));
        const __m128 lo = _mm_set1_ps(4.3f), hi = _mm_set1_ps(6.9f), top = _mm_set1_ps(2.3f);
        for (int g = 0; g + 5 <= m; g += 4) {
            // finder pattern at f: elements 2+3 have 10 to 12 modules, elements 4+5 have two, the first at most three
            const __m128 n2 = _mm_loadu_ps(w2 + g + 3), wide = _mm_loadu_ps(w2 + g + 1);
            int hit = _mm_movemask_ps(_mm_and_ps(_mm_and_ps(_mm_cmpgt_ps(wide, _mm_mul_ps(n2, lo)), _mm_cmplt_ps(wide, _mm_mul_ps(n2, hi))), _mm_cmplt_ps(_mm_load_ps(w + g), _mm_mul_ps(n2, top))));
            for (int f = g; hit; ++f, hit >>= 1) if ((hit & 1) && f + 5 <= m && found + 4 <= maxOut) {
                const float* v = w + f; const float mod = (w2[f] + w2[f + 2] + v[4]) / 15;
                float c0[8], c1[8], s0 = 0, s1 = 0;  // characters before and after, both from the outside inwards
                const bool has0 = f >= 8, has1 = f + 13 <= m;
                if (has0) for (int i = 0; i < 8; ++i) s0 += c0[i] = v[i - 8];
                if (has1) for (int i = 0; i < 8; ++i) s1 += c1[i] = v[12 - i];
                const bool space = ((dir ? m - 1 - f : f) & 1) == int(firstDark);  // the finder starts with a light element
                for (int ex = 0; ex < 2; ++ex) {
                    const int n0 = ex ? 17 : 16, n1 = ex ? 17 : 15;
                    const bool ok0 = has0 && std::fabs(s0 - n0 * mod) < .1f * n0 * mod, ok1 = has1 && std::fabs(s1 - n1 * mod) < .1f * n1 * mod;
                    if (!(ex ? ok0 || ok1 : ok0 && ok1)) continue;
                    int fi = 0; float best = 1.2f;
                    for (int i = 0; i < (ex ? 6 : 9); ++i) { float e = 0; for (int j = 0; j < 3; ++j) { const float d = w2[f + j] / mod - kFinder[ex][i][j]; e += d * d; } if (e < best) { best = e; fi = i + 1; } }
                    if (!fi) continue;
                    int e0[8], e1[8], a = -1, b = -1;
                    const bool r0 = ok0 && character(c0, n0, e0, a), r1 = ok1 && character(c1, n1, e1, b);
                    if (!(ex ? r0 || r1 : r0 && r1)) continue;
                    if (!r0) a = -1; if (!r1) b = -1;
                    for (int inv = 0; inv < 2; ++inv) {
                        const bool forward = space != (inv != 0);  // left to right pairs start with a space
                        if (ex && (forward ? a : b) < 0) continue; // only the right character may be missing
                        BarPair& p = out[found++]; p = {ex != 0, inv != 0, forward ? fi : -fi, {a, b}, {0, 0}, 0, 0, mod};
                        if (ex) {
                            static const auto W = [] { struct { int v[24][8]; } t{}; for (int r = 1; r < 24; ++r) for (int i = 0; i < 8; ++i) t.v[r][i] = power3(8 * (r - 1) + i, 211); return t; }();
                            if (!forward) std::swap(p.value[0], p.value[1]);
                            const int row = 4 * (fi - 1) + (forward ? 0 : 2);
                            for (int i = 0; i < 8; ++i) { if (r0) p.check[!forward] += e0[i] * W.v[row + !forward][i]; if (r1) p.check[forward] += e1[i] * W.v[row + forward][i]; }
                        } else for (int i = 0, q = 1; i < 8; ++i, q = q * 3) { p.check[0] += e0[i] * q; p.check[1] += e1[i] * q; }
                        const int x0 = r0 ? f - 8 : f, x1 = r1 ? f + 13 : f + 5;
                        if (forward) { p.first = dir ? m - x0 : x0; p.last = dir ? m - x1 : x1; } else { p.first = dir ? m - x1 : x1; p.last = dir ? m - x0 : x0; }
                    }
                }
            }
        }
    }
    return found;
}

void addBarPair(std::vector<PairSeen>& all, const PairSeen& q) {
    for (PairSeen& t : all) {
        if (t.p.expanded != q.p.expanded || t.p.inverse != q.p.inverse || t.p.finder != q.p.finder || std::memcmp(t.p.value, q.p.value, sizeof q.p.value) || std::memcmp(t.p.check, q.p.check, sizeof q.p.check)) continue;
        const float mx = q.x - t.x, my = q.y - t.y, u = mx * t.dx + my * t.dy, v = -mx * t.dy + my * t.dx, gap = v < t.lo ? t.lo - v : v > t.hi ? v - t.hi : 0;
        if (std::fabs(u) > .3f * t.len || gap > std::max(60.f, .5f * t.len) || t.dx * q.dx + t.dy * q.dy < .97f) continue;
        if (v < t.lo - 3 || v > t.hi + 3) ++t.votes;
        t.lo = std::min(t.lo, v); t.hi = std::max(t.hi, v); return;
    }
    all.push_back(q);
}

namespace {
bool finish(std::vector<PairSeen>& all, const int* use, int n, Format f, const std::string& text, DataBarResult& out) {
    if (text.empty() || text.size() > size_t(LinearResult::kMaxText)) return false;
    const PairSeen a = all[use[0]]; float u0 = 1e9f, u1 = -1e9f, v0 = 1e9f, v1 = -1e9f;
    for (int i = 0; i < n; ++i) {
        const PairSeen& t = all[use[i]]; const float mx = t.x - a.x, my = t.y - a.y, u = mx * a.dx + my * a.dy, v = -mx * a.dy + my * a.dx, s = t.dx * a.dx + t.dy * a.dy > 0 ? 1.f : -1.f;
        u0 = std::min(u0, u - .5f * t.len); u1 = std::max(u1, u + .5f * t.len); v0 = std::min(v0, v + std::min(s * t.lo, s * t.hi)); v1 = std::max(v1, v + std::max(s * t.lo, s * t.hi));
    }
    const float g = 2 * a.module, c[4][2] = {{u0 - g, v0 - 2 * g}, {u1 + g, v0 - 2 * g}, {u1 + g, v1 + 2 * g}, {u0 - g, v1 + 2 * g}};
    for (int i = 0; i < 4; ++i) { out.quad[2 * i] = a.x + a.dx * c[i][0] - a.dy * c[i][1]; out.quad[2 * i + 1] = a.y + a.dy * c[i][0] + a.dx * c[i][1]; }
    out.r.format = f; out.r.gs1 = true; out.r.inverse = a.p.inverse; out.r.addOn[0] = 0; out.r.error = 0; out.r.len = int(text.size()); std::memcpy(out.r.text, text.data(), text.size());
    for (int i = 0; i < n; ++i) all[use[i]].votes = 0;
    all.erase(std::remove_if(all.begin(), all.end(), [](const PairSeen& t) { return t.votes == 0; }), all.end());
    return true;
}
bool alike(const PairSeen& a, const PairSeen& b) { return a.p.expanded == b.p.expanded && a.p.inverse == b.p.inverse && std::fabs(a.dx * b.dx + a.dy * b.dy) > .97f && std::fabs(a.module - b.module) < .15f * a.module; }

// Vector from the middle of the lines of a to the middle of the lines of b.
void between(const PairSeen& a, const PairSeen& b, float& x, float& y) {
    const float p = .5f * (a.lo + a.hi), q = .5f * (b.lo + b.hi);
    x = b.x - b.dy * q - a.x + a.dy * p; y = b.y + b.dx * q - a.y - a.dx * p;
}

bool extend(const std::vector<PairSeen>& all, const int8_t* seq, int len, int at, int* use, int votes) {
    const PairSeen& first = all[use[0]];
    if (at == len) {
        int s = 0, chars = 0; for (int i = 0; i < len; ++i) { const BarPair& p = all[use[i]].p; s += p.check[0] + (p.value[1] < 0 ? 0 : p.check[1]); chars += 1 + (p.value[1] >= 0); }
        return votes > len && first.p.value[0] == s % 211 + 211 * (chars - 4);
    }
    const PairSeen& last = all[use[at - 1]]; const float W = 49 * first.module;
    for (int i = 0, tries = 0; i < int(all.size()) && tries < 3; ++i) {
        const PairSeen& t = all[i];
        if (t.p.finder != seq[at] || !alike(first, t) || (t.p.value[1] < 0 && at + 1 < len)) continue;
        float mx, my; between(last, t, mx, my); const float u = mx * first.dx + my * first.dy, v = -mx * first.dy + my * first.dx;
        if (std::fabs(u) > (len + .5f) * W || std::fabs(v) > 1.4f * W) continue;
        ++tries; use[at] = i;
        if (extend(all, seq, len, at + 1, use, votes + t.votes)) return true;
    }
    return false;
}
}  // namespace

bool assembleDataBar(std::vector<PairSeen>& all, unsigned formats, DataBarResult& out) {
    std::stable_sort(all.begin(), all.end(), [](const PairSeen& a, const PairSeen& b) { return a.p.inverse != b.p.inverse ? b.p.inverse : a.votes > b.votes; });
    const int N = int(all.size());
    for (int i = 0; i < N; ++i) {
        const PairSeen& a = all[i]; const BarPair& p = a.p;
        if (p.expanded) {
            if (!(formats & formatBit(Format::DataBarExpanded)) || p.finder != 1 || p.value[1] < 0) continue;
            const int chars = p.value[0] / 211 + 4, idx = (chars + 1) / 2 - 2; if (idx > 9) continue;
            int use[11] = {i}, len = idx + 2;
            if (!extend(all, kSequence[idx], len, 1, use, a.votes)) continue;
            uint8_t bits[22 * 12]; int n = 0;
            for (int k = 0; k < len; ++k) for (int c = k ? 0 : 1; c < 2; ++c) { const int v = all[use[k]].p.value[c]; if (v >= 0) for (int b = 11; b >= 0; --b) bits[n++] = uint8_t(v >> b & 1); }
            std::string t; if (expandedText(bits, n, t) && finish(all, use, len, Format::DataBarExpanded, t, out)) return true;
        } else if ((formats & formatBit(Format::DataBar)) && p.finder > 0) for (int j = 0; j < N; ++j) {
            const PairSeen& b = all[j]; const BarPair& q = b.p;
            if (q.finder > 0 || !alike(a, b) || a.votes + b.votes < 2) continue;
            float mx, my; between(a, b, mx, my); const float u = mx * a.dx + my * a.dy, v = std::fabs(-mx * a.dy + my * a.dx);
            if (!(std::fabs(u - a.len) < .25f * a.len && v < .6f * a.len && a.votes + b.votes >= 3) && !(std::fabs(u) < .35f * a.len && v < 1.2f * a.len)) continue;
            int f = 9 * (p.finder - 1) + (-q.finder - 1); if (f > 72) --f; if (f > 8) --f;
            if ((p.check[0] + 4 * p.check[1] + 16 * (q.check[0] + 4 * q.check[1])) % 79 != f) continue;
            long long x = 4537077LL * (1597 * p.value[0] + p.value[1]) + 1597 * q.value[0] + q.value[1];
            if (x >= 10000000000000LL) x -= 10000000000000LL;  // linkage flag of a composite symbol
            if (x > 9999999999999LL) continue;
            const std::string t = digits(x, 13); const int use[2] = {i, j};
            if (finish(all, use, 2, Format::DataBar, "01" + t + gtinCheck(t), out)) return true;
        }
    }
    return false;
}

bool decodeDataBarLimited(const float* w, int n, int k, LimitedScan& out) {
    if (k + 45 > n) return false;
    auto sum = [&](int a, int c) { float s = 0; for (int i = 0; i < c; ++i) s += w[a + i]; return s; };
    const float l = sum(k + 1, 14), c = sum(k + 15, 14), r = sum(k + 29, 14), mod = (l + c + r) / 70;
    if (std::fabs(l - 26 * mod) > 1.3f * mod || std::fabs(c - 18 * mod) > 1.2f * mod || std::fabs(r - 26 * mod) > 1.3f * mod) return false;
    if (w[k] > 1.8f * mod || w[k + 43] > 1.8f * mod || w[k + 44] > 1.8f * mod || (k + 45 < n && w[k + 45] < 3.5f * mod)) return false;
    int e[14]; if (!widths<14>(w + k + 15, 18, false, e)) return false;
    uint32_t bits = 0; int at = 0; for (int i = 0; i < 14; ++i) for (int j = 0; j < e[i]; ++j, ++at) bits = bits << 1 | !(i & 1);
    const int check = int(std::find(kLimited, kLimited + 89, bits) - kLimited); if (check == 89) return false;
    long long v[2]; int s[2];
    for (int side = 0; side < 2; ++side) {
        if (!widths<14>(w + k + 1 + 28 * side, 26, false, e)) return false;
        int odd[7], even[7], so = 0; for (int i = 0; i < 7; ++i) { so += odd[i] = e[2 * i]; even[i] = e[2 * i + 1]; }
        static const int O[] = {17, 13, 9, 15, 11, 19, 7}, G[] = {0, 183064, 820064, 1000776, 1491021, 1979845, 1996939}, T[] = {28, 728, 6454, 203, 2408, 1, 16632}, W[] = {6, 5, 3, 5, 4, 8, 1};
        const int g = int(std::find(O, O + 7, so) - O); if (g == 7) return false;
        v[side] = (long long)rank(odd, 7, W[g], false) * T[g] + rank(even, 7, 9 - W[g], true) + G[g];
        s[side] = 0; for (int i = 13; i >= 0; --i) s[side] = (3 * s[side] + e[i]) % 89;
    }
    if ((s[0] + 20 * s[1]) % 89 != check) return false;
    long long x = 2013571LL * v[0] + v[1]; if (x >= 2015133531096LL) x -= 2015133531096LL;
    if (x > 1999999999999LL) return false;
    const std::string t = digits(x, 13); snprintf(out.text, sizeof out.text, "01%s%c", t.c_str(), gtinCheck(t));
    out.first = k; out.last = k + 45; return true;
}

}  // namespace dm
