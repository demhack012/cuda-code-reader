#include "postal.h"
#include "reed_solomon.h"

#include <array>
#include <cmath>
#include <cstring>
#include <vector>

namespace dm {
namespace {

void put(DecodeResult& o, char c) { o.payload[o.payloadLen++] = c; }
void begin(DecodeResult& o, Format f) { o = DecodeResult{}; o.format = f; }

// --- POSTNET (two tall bars of five) and PLANET (three), with a check digit ---
bool usTwoState(const uint8_t* b, int n, DecodeResult& o) {
    if (n != 32 && n != 47 && n != 52 && n != 62 && n != 72) return false;
    if (!(b[0] & 1) || !(b[n - 1] & 1)) return false;
    static const uint8_t post[10] = {0x18, 0x03, 0x05, 0x06, 0x09, 0x0A, 0x0C, 0x11, 0x12, 0x14};
    for (int planet = 0; planet < 2; ++planet) {
        if (planet ? n != 62 && n != 72 : n == 72) continue;
        begin(o, Format::USPostal); int sum = 0; bool ok = true;
        for (int i = 1; i + 5 < n && ok; i += 5) {
            int v = 0, d = -1; for (int k = 0; k < 5; ++k) v = v << 1 | (b[i + k] & 1);
            for (int k = 0; k < 10; ++k) if ((planet ? post[k] ^ 31 : post[k]) == v) d = k;
            ok = d >= 0; if (ok) { sum += d; put(o, char('0' + d)); }
        }
        if (ok && sum % 10 == 0) { --o.payloadLen; return true; }
    }
    return false;
}

// --- Intelligent Mail (USPS-B-3200) ---
struct ImTables {
    std::array<int16_t, 8192> word;  // 13-bit character -> codeword
    ImTables() {
        word.fill(-1);
        for (int kind = 0; kind < 2; ++kind) {
            int lo = 0, hi = kind ? 78 : 1287; const int base = kind ? 1287 : 0;
            for (int i = 0; i < 8192; ++i) {
                int r = 0, ones = 0; for (int k = 0; k < 13; ++k) { r = r << 1 | (i >> k & 1); ones += i >> k & 1; }
                if (ones != (kind ? 2 : 5) || r < i) continue;
                if (r == i) word[i] = int16_t(base + --hi); else { word[i] = int16_t(base + lo++); word[r] = int16_t(base + lo++); }
            }
        }
    }
};
const uint8_t kImBar[130] = {  // where bit j of character i is: bar number, from 66 on the lower ends
     67,   6, 78,  16,  86,  95,  34, 40,  45, 113, 117, 121, 62,  87, 18, 104,  41,  76, 57, 119,
    115,  72, 97,   2, 127,  26, 105, 35, 122,  52, 114,   7, 24,  82, 68,  63,  94,  44, 77, 112,
     70, 100, 39,  30, 107,  15, 125, 85,  10,  65,  54,  88, 20, 106, 46,  66,   8, 116, 29,  61,
     99,  80, 90,  37, 123,  51,  25, 84, 129,  56,   4, 109, 96,  28, 36,  47,  11,  71, 33, 102,
     21,   9, 17,  49, 124,  79,  64, 91,  42,  69,  53,  60, 14,   1, 27, 103, 126,  75, 89,  50,
    120,  19, 32, 110,  92, 111, 130, 59,  31,  12,  81,  43, 55,   5, 74,  22, 101, 128, 58, 118,
     48, 108, 38,  98,  93,  23,  83, 13,  73,   3};
bool intelligentMail(const uint8_t* b, int n, DecodeResult& o) {
    static const ImTables T; if (n != 65) return false;
    int cw[10], crc = 0;
    for (int i = 0; i < 10; ++i) {
        int c = 0; for (int j = 0; j < 13; ++j) { const int at = kImBar[13 * i + j] - 1; c |= (at < 65 ? b[at] >> 1 & 1 : b[at - 65] & 1) << j; }
        // In the writer's terms bits 0-64 are the lower ends and 65-129 the upper ones.
        cw[i] = T.word[c]; if (cw[i] < 0) { cw[i] = T.word[8191 ^ c]; crc |= 1 << i; } if (cw[i] < 0) return false;
    }
    if (cw[9] & 1) return false; cw[9] /= 2; if (cw[9] >= 636) return false;
    if (cw[0] >= 659) { cw[0] -= 659; crc |= 1 << 10; }
    uint8_t v[13] = {}; auto mulAdd = [&](int m, int a) { int c = a; for (int k = 12; k >= 0; --k) { c += v[k] * m; v[k] = uint8_t(c); c >>= 8; } return c == 0; };
    if (!mulAdd(1, cw[0])) return false; for (int i = 1; i < 9; ++i) if (cw[i] >= 1365 || !mulAdd(1365, cw[i])) return false;
    if (!mulAdd(636, cw[9]) || v[0] > 63) return false;
    int f = 0x7FF; for (int k = 2; k < 104; ++k) { const int bit = v[k >> 3] >> (7 - (k & 7)) & 1; f = ((f >> 10 & 1) ^ bit) ? (f << 1 ^ 0xF35) & 0x7FF : f << 1 & 0x7FF; }
    if (f != crc) return false;
    auto divide = [&](int m) { int r = 0; for (int k = 0; k < 13; ++k) { r = r << 8 | v[k]; v[k] = uint8_t(r / m); r %= m; } return r; };
    begin(o, Format::USPostal); char t[20]; for (int k = 19; k >= 2; --k) t[k] = char('0' + divide(10)); t[1] = char('0' + divide(5)); t[0] = char('0' + divide(10));
    for (char c : t) put(o, c);
    uint64_t z = 0; for (int k = 0; k < 13; ++k) { if (z >> 40) return false; z = z << 8 | v[k]; }
    int len = 0; if (z > 1000100000ull) { z -= 1000100001ull; len = 11; } else if (z > 100000) { z -= 100001; len = 9; } else if (z > 0) { z -= 1; len = 5; }
    char q[12]; for (int k = len - 1; k >= 0; --k) { q[k] = char('0' + z % 10); z /= 10; } if (z) return false;
    for (int k = 0; k < len; ++k) put(o, q[k]);
    return true;
}

// --- Royal Mail customer code and Dutch KIX: two of four bars reach up, two reach down ---
bool royal(const uint8_t* b, int n, DecodeResult& o) {
    static const int8_t pair[16] = {-1, -1, -1, 0, -1, 1, 2, -1, -1, 3, 4, -1, 5, -1, -1, -1};  // two of four, first bar highest
    const bool kix = n % 4 == 0; const int chars = kix ? n / 4 : (n - 2) / 4;
    if (kix ? chars < 7 || chars > 18 : n % 4 != 2 || chars < 3 || chars > 40 || b[0] != 1 || b[n - 1] != 3) return false;
    begin(o, Format::RoyalMail); int top = 0, bottom = 0, last = 0, lt = 0, lb = 0;
    for (int i = 0; i < chars; ++i) {
        int u = 0, d = 0; for (int k = 0; k < 4; ++k) { const int q = b[(kix ? 0 : 1) + 4 * i + k]; u = u << 1 | (q & 1); d = d << 1 | q >> 1; }
        const int r = pair[u], c = pair[d]; if (r < 0 || c < 0) return false;
        last = 6 * r + c; put(o, char(last < 10 ? '0' + last : 'A' + last - 10)); lt = r + 1; lb = c + 1; top += lt; bottom += lb;
    }
    if (kix) return true;
    top -= lt; bottom -= lb; --o.payloadLen;
    return top % 6 == lt % 6 && bottom % 6 == lb % 6;
}

// --- Japan Post: start, 20 characters of three bars, check, stop ---
bool japan(const uint8_t* b, int n, DecodeResult& o) {
    if (n != 67 || b[0] != 3 || b[1] != 2 || b[65] != 2 || b[66] != 3) return false;
    static const char* pat[19] = {"144", "114", "132", "312", "123", "141", "321", "213", "231", "411", "414", "324", "342", "234", "432", "243", "423", "441", "111"};  // 0-9 - and control 1-8
    int v[21], sum = 0;
    for (int i = 0; i < 21; ++i) {
        v[i] = -1; char t[3]; for (int k = 0; k < 3; ++k) t[k] = "4231"[b[2 + 3 * i + k]];
        for (int k = 0; k < 19; ++k) if (!std::memcmp(pat[k], t, 3)) v[i] = k;
        if (v[i] < 0) return false; sum += v[i];
    }
    if (sum % 19) return false;
    begin(o, Format::JapanPost);
    for (int i = 0; i < 20; ++i) {
        if (v[i] < 10) put(o, char('0' + v[i])); else if (v[i] == 10) put(o, '-');
        else if (v[i] < 14) { if (i == 19) return false; const int c = (v[i] - 11) * 10 + v[i + 1]; ++i; if (v[i] > 9 || c > 25) return false; put(o, char('A' + c)); }
        else { if (v[i] != 14) return false; for (; i < 20; ++i) if (v[i] != 14) return false; }
    }
    return o.payloadLen > 0;
}

// --- Australia Post: format code, delivery point, customer information; four check words ---
bool australia(const uint8_t* b, int n, DecodeResult& o) {
    if ((n != 37 && n != 52 && n != 67) || b[0] != 1 || b[1] != 0 || b[n - 2] != 1 || b[n - 1] != 0) return false;
    static const RsField F(0x43, 64, 1); int q[67]; for (int i = 0; i < n; ++i) q[i] = "\3\1\2\0"[b[i]];  // 0 full, 1 up, 2 down, 3 short
    const int words = (n - 4) / 3; uint16_t w[21]; for (int i = 0; i < words; ++i) w[i] = uint16_t(q[2 + 3 * i] << 4 | q[3 + 3 * i] << 2 | q[4 + 3 * i]);
    begin(o, Format::AustraliaPost); const int fixed = F.decode(w, words, 4); if (fixed < 0 || fixed > 1) return false;
    for (int i = 0; i < words; ++i) for (int k = 0; k < 3; ++k) q[2 + 3 * i + k] = w[i] >> (4 - 2 * k) & 3;
    auto digit = [&](int at) { const int a = q[at], c = q[at + 1]; return a < 3 && c < 3 ? 3 * a + c : a == 3 && c == 0 ? 9 : -1; };
    for (int i = 0; i < 10; ++i) { const int d = digit(2 + 2 * i); if (d < 0) return false; put(o, char('0' + d)); }
    const std::string_view fcc(o.payload, 2); const bool known = n == 37 ? fcc == "11" || fcc == "45" || fcc == "87" || fcc == "92" || fcc == "00" : fcc == (n == 52 ? "59" : "62"); if (!known) return false;
    o.correctedCw = fixed; if (n == 37) return true;
    const int room = n - 4 - 12 - 20; int digits = room / 2; bool all = true; for (int i = 0; i < digits; ++i) all &= digit(22 + 2 * i) >= 0;
    if (all) { for (int i = 0; i < digits; ++i) put(o, char('0' + digit(22 + 2 * i))); return true; }
    static const uint8_t code[64] = {42, 48, 49, 50, 52, 53, 54, 56, 57, 58, 0, 1, 2, 4, 5, 6, 8, 9, 10, 16, 17, 18, 20, 21, 22, 24, 25, 26, 32, 33, 34, 36, 37, 38, 40, 41,
        11, 12, 13, 14, 15, 19, 23, 27, 28, 29, 30, 31, 35, 39, 43, 44, 45, 46, 47, 51, 55, 59, 60, 61, 62, 63, 3, 7};
    static const char set[] = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz #";
    for (int i = 0; i < room / 3; ++i) { const int c = q[22 + 3 * i] << 4 | q[23 + 3 * i] << 2 | q[24 + 3 * i]; for (int k = 0; k < 64; ++k) if (code[k] == c) put(o, set[k]); }
    while (o.payloadLen > 10 && o.payload[o.payloadLen - 1] == ' ') --o.payloadLen;
    return true;
}

// Long or short ends? They may drift along the code, since the scan line is never quite parallel. False: all alike.
bool split(const std::vector<float>& a, float pitch, std::vector<uint8_t>& longer) {
    const int n = int(a.size()); std::vector<float> s(a); std::sort(s.begin(), s.end()); float t = .5f * (s[n / 20] + s[n - 1 - n / 20]), slope = 0;
    longer.assign(n, 0); const float mid = .5f * (n - 1); float gap = 0;
    for (int it = 0; it < 6; ++it) {
        double m[2] = {}, x[2] = {}, c[2] = {}, xx = 0, xy = 0;
        for (int i = 0; i < n; ++i) { const int k = a[i] > t + slope * (i - mid); longer[i] = uint8_t(k); m[k] += a[i]; x[k] += i - mid; ++c[k]; }
        if (!c[0] || !c[1]) return false;
        for (int i = 0; i < n; ++i) { const int k = longer[i]; const double dx = i - mid - x[k] / c[k]; xx += dx * dx; xy += dx * (a[i] - m[k] / c[k]); }
        slope = float(xy / xx); const float lo = float((m[0] - slope * x[0]) / c[0]), hi = float((m[1] - slope * x[1]) / c[1]); t = .5f * (lo + hi); gap = hi - lo;
    }
    float worst = 0; int bad = 0; for (int i = 0; i < n; ++i) { const float off = std::fabs(a[i] - t - slope * (i - mid)); bad += off < .2f * gap; worst = std::max(worst, off); }
    return gap > .5f * pitch && bad <= 1 + n / 25;
}

}  // namespace

bool decodePostalBars(const uint8_t* bars, int n, bool twoState, unsigned formats, DecodeResult& out) {
    uint8_t r[80]; if (n > 80) return false;
    for (int turn = 0; turn < 2; ++turn) {
        for (int i = 0; i < n; ++i) { const int q = bars[turn ? n - 1 - i : i]; r[i] = uint8_t(turn ? q >> 1 | (q & 1) << 1 : q); }
        if (twoState) { if ((formats & formatBit(Format::USPostal)) && usTwoState(r, n, out)) return true; continue; }
        if ((formats & formatBit(Format::USPostal)) && intelligentMail(r, n, out)) return true;
        if ((formats & formatBit(Format::JapanPost)) && japan(r, n, out)) return true;
        if ((formats & formatBit(Format::AustraliaPost)) && australia(r, n, out)) return true;
        if ((formats & formatBit(Format::RoyalMail)) && !(turn && n % 4 == 0) && royal(r, n, out)) return true;  // see postal.h
    }
    return false;
}

bool decodePostal(const std::function<const GrayImage&()>& image, const float* e, int n, bool firstDark, float ox, float oy, float dx, float dy, unsigned formats, DecodeResult& out, float* quad, bool& inverse) {
    if (n < 24) return false;
    const float L = std::sqrt(dx * dx + dy * dy), ux = -dy / L, uy = dx / L;  // u: along the bars
    for (int inv = 0; inv < 2; ++inv) for (int i = (firstDark ? 0 : 1) ^ inv; i + 17 < n;) {
        // --- bars whose distances are multiples of one pitch: away from the middle some bars are missing ---
        auto centre = [&](int k) { return .5f * (e[k] + e[k + 1]); };
        float P = 1e9f; for (int k = i; k < i + 16; k += 2) P = std::min(P, centre(k + 2) - centre(k));
        std::vector<float> c{centre(i)}; int seen = 1, j = i + 2; const int from = i;
        for (; j + 1 < n; j += 2) {
            const float d = centre(j) - c.back(), r = std::floor(d / P + .5f);
            if (r < 1 || r > 7 || std::fabs(d - r * P) > (.18f + .04f * r) * P || e[j + 1] - e[j] > .8f * P) break;
            const float b = c.back(), p = d / r; for (int k = 1; k <= int(r); ++k) c.push_back(b + p * k); P += .2f * (p - P); ++seen;
        }
        i = std::max(from + 2, j - 2);
        if (seen < 12 || c.size() < 20 || c.size() > 80 || P * L < 3) continue;
        // --- upper and lower end of every bar ---
        const GrayImage& img = image(); const float p = P * L;
        auto v = [&](float s, float t) { return img.at(ox + dx * s + ux * t, oy + dy * s + uy * t) * (inv ? -1.f : 1.f); };
        std::vector<float> dark, light; for (int k = from; k + 3 < j; k += 2) { dark.push_back(v(centre(k), 0)); light.push_back(v(.5f * (e[k + 1] + std::min(e[k + 2], e[k + 1] + .6f * P)), 0)); }
        auto median = [](std::vector<float> a) { std::nth_element(a.begin(), a.begin() + a.size() / 2, a.end()); return a[a.size() / 2]; };
        const float W = median(light), C = W - median(dark); if (C < 14) continue;
        // The gaps beside a bar are empty at every height, so they tell how bright the paper is there, in a shadow as well.
        auto isBar = [&](float s, float t) {
            const float a = v(s - .5f * P, t), b = v(s + .5f * P, t), paper = std::max(std::min(a, b), .5f * (a + b) - .15f * C), w = .12f * P;
            return (v(s, t - .5f) + v(s, t + .5f) + v(s - w, t) + v(s + w, t)) * .25f < paper - .45f * C * (inv ? 1.f : std::clamp(paper / W, .3f, 1.3f));
        };
        struct End { float s, up, down; };
        auto measure = [&](float s, float lo, float hi, End& o) {  // nearest dark run to the scan line, or to the band lo..hi of the neighbour
            const float st = .1f * p; auto g = [&](float t) { return isBar(s, t); };
            const float mid = .5f * (lo + hi); int at = 999; for (int q = 0; q <= 50 && at == 999; ++q) { if (g(mid + q * st) && g(mid + (q + 2) * st)) at = q; else if (g(mid - q * st) && g(mid - (q + 2) * st)) at = -q; }
            if (at == 999) return false;
            o.s = s; o.up = o.down = mid + at * st;
            for (int side = -1; side <= 1; side += 2) { int miss = 0; for (int q = 1; q <= 110; ++q) { const float t = mid + at * st + side * q * st; if (g(t)) { (side < 0 ? o.up : o.down) = t; miss = 0; } else if (++miss >= 4) break; } }
            return o.down - o.up > .6f * p && o.down - o.up < 11 * p;
        };
        std::vector<End> b; bool ok = true;
        for (size_t k = 0; k < c.size() && ok; ++k) { End o; ok = b.empty() ? measure(c[k], 0, 0, o) : measure(c[k], b.back().up, b.back().down, o); if (ok) b.push_back(o); }
        if (!ok) continue;
        for (int side = 0; side < 2; ++side) while (b.size() < 80) {  // bars that the scan line did not touch
            const size_t m = b.size(); const End& last = side ? b[0] : b[m - 1]; const float step = (side ? b[8].s - b[0].s : b[m - 1].s - b[m - 9].s) / 8, s1 = last.s + (side ? -step : step);
            End o; if (!measure(s1, last.up, last.down, o)) break;
            if (std::min(o.down, last.down) - std::max(o.up, last.up) < .4f * p) break;
            if (side) b.insert(b.begin(), o); else b.push_back(o);
        }
        const int m = int(b.size()); std::vector<float> up(m), down(m); for (int k = 0; k < m; ++k) { up[k] = -b[k].up; down[k] = b[k].down; }
        std::vector<uint8_t> hi, lo; const bool sa = split(up, p, hi), sb = split(down, p, lo); if (!sa && !sb) continue;
        uint8_t bars[80]; for (int k = 0; k < m; ++k) bars[k] = uint8_t((sa && hi[k] ? 1 : 0) | (sb && lo[k] ? 2 : 0));
        if (!decodePostalBars(bars, m, !(sa && sb), formats, out)) continue;
        for (int k = 0; k < 4; ++k) {                             // corners from the longest bars at both ends
            const bool right = k == 1 || k == 2, low = k > 1; float t = low ? -1e9f : 1e9f; for (int q = 0; q < 12; ++q) { const End& o = b[right ? m - 1 - q : q]; t = low ? std::max(t, o.down) : std::min(t, o.up); }
            const float s = right ? b[m - 1].s + .3f * P : b[0].s - .3f * P; quad[2 * k] = ox + dx * s + ux * t; quad[2 * k + 1] = oy + dy * s + uy * t;
        }
        inverse = inv != 0; return true;
    }
    return false;
}

}  // namespace dm
