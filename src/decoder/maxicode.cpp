#include "maxicode.h"
#include "maxicode_tables.h"
#include "reed_solomon.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <string>
#include <vector>

namespace dm {
namespace {

// Control codes in the character sets below.
enum : int16_t { SH_A = 256, SH_B, SH_C, SH_D, SH_E, SH_2A, SH_3A, LA_A, LA_B, LOCK, ECI, NUM, PAD };

struct Sets {
    int16_t c[5][64];
    static void fill(int16_t* to, const char* s) { while (*s) *to++ = uint8_t(*s++); }
    static void range(int16_t* to, int from, int n) { for (int i = 0; i < n; ++i) to[i] = int16_t(from + i); }
    static void list(int16_t* to, std::initializer_list<int> v) { for (int x : v) *to++ = int16_t(x); }
    Sets() {
        for (int s = 0; s < 4; ++s) list(c[s] + 27, {ECI, 28, 29, 30, NUM});
        c[0][0] = 13; range(c[0] + 1, 'A', 26); fill(c[0] + 32, " ?\"#$%&'()*+,-./0123456789:"); c[0][33] = PAD; list(c[0] + 59, {SH_B, SH_C, SH_D, SH_E, LA_B});
        c[1][0] = '`'; range(c[1] + 1, 'a', 26); fill(c[1] + 32, "{?}~\x7F;<=>?[\\]^_ ,./:@!|"); c[1][33] = PAD; list(c[1] + 55, {PAD, SH_2A, SH_3A, PAD, SH_A, SH_C, SH_D, SH_E, LA_A});
        range(c[2], 0xC0, 27); list(c[2] + 32, {0xDB, 0xDC, 0xDD, 0xDE, 0xDF, 0xAA, 0xAC, 0xB1, 0xB2, 0xB3, 0xB5, 0xB9, 0xBA, 0xBC, 0xBD, 0xBE}); range(c[2] + 48, 0x80, 10); list(c[2] + 58, {LA_A, ' ', LOCK, SH_D, SH_E, LA_B});
        range(c[3], 0xE0, 27); list(c[3] + 32, {0xFB, 0xFC, 0xFD, 0xFE, 0xFF, 0xA1, 0xA8, 0xAB, 0xAF, 0xB0, 0xB4, 0xB7, 0xB8, 0xBB, 0xBF}); range(c[3] + 47, 0x8A, 11); list(c[3] + 58, {LA_A, ' ', SH_C, LOCK, SH_E, LA_B});
        range(c[4], 0, 27); list(c[4] + 27, {ECI, PAD, PAD, 27, NUM, 28, 29, 30, 31, 0x9F, 0xA0, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xA7, 0xA9, 0xAD, 0xAE, 0xB6}); range(c[4] + 48, 0x95, 10); list(c[4] + 58, {LA_A, ' ', SH_C, SH_D, LOCK, LA_B});
    }
};

bool message(const uint16_t* w, int n, std::string& t) {
    static const Sets S; int set = 0, back = 0, shift = -1;
    for (int i = 0; i < n; ++i) {
        const int c = S.c[set][w[i] & 63]; bool latch = false;
        switch (c) {
        case SH_A: case SH_B: case SH_C: case SH_D: case SH_E: back = set; set = c - SH_A; shift = 1; break;
        case SH_2A: back = set; set = 0; shift = 2; break;
        case SH_3A: back = set; set = 0; shift = 3; break;
        case LA_A: set = 0; latch = true; break;
        case LA_B: set = 1; latch = true; break;
        case LOCK: latch = true; break;
        case NUM: {
            if (i + 5 >= n) return false;
            uint32_t v = 0; for (int k = 1; k <= 5; ++k) v = v << 6 | w[i + k];
            if (v > 999999999) return false;
            char b[12]; std::snprintf(b, sizeof b, "%09u", v); t += b; i += 5; break;
        }
        case ECI: { if (i + 1 >= n) return false; const int a = w[i + 1]; i += a & 32 ? a & 16 ? a & 8 ? 4 : 3 : 2 : 1; if (i >= n) return false; break; }  // bytes are returned as they are
        case PAD: if (i == 0) ++i; latch = true; break;                                     // at the start: part of several symbols
        default: t += char(c);
        }
        if (latch) shift = -1; else if (shift-- == 0) set = back;
    }
    return true;
}

}  // namespace

bool decodeMaxiModules(const uint8_t* m, DecodeResult& out) {
    static const RsField F(0x43, 64, 1);
    uint16_t cw[144] = {}; for (int r = 0; r < 33; ++r) for (int c = 0; c < 30; ++c) { const int b = kMaxiGrid[r][c]; if (b >= 0 && m[30 * r + c]) cw[b / 6] |= uint16_t(32 >> (b % 6)); }
    int fixed = F.decode(cw, 20, 10); if (fixed < 0) return false;
    const int mode = cw[0] & 15; if (mode < 2 || mode > 6) return false;
    const int ecc = mode == 5 ? 28 : 20, data = mode == 5 ? 68 : 84;
    for (int odd = 0; odd < 2; ++odd) {
        uint16_t h[62]; for (int i = 0; i < 62; ++i) h[i] = cw[20 + 2 * i + odd];
        const int f = F.decode(h, 62, ecc); if (f < 0) return false;
        fixed += f; for (int i = 0; i < 62; ++i) cw[20 + 2 * i + odd] = h[i];
    }
    for (int i = 0; i < 124; ++i) cw[10 + i] = cw[20 + i];
    std::string t; if (!message(cw + (mode < 4 ? 10 : 1), mode < 4 ? 84 : data + 9, t)) return false;
    if (mode < 4) {  // postcode, country and service of a carrier message, in the order that the standard prescribes
        auto bits = [&](std::initializer_list<int> v) { uint32_t x = 0; for (int b : v) x = x << 1 | (cw[(b - 1) / 6] >> (5 - (b - 1) % 6) & 1); return x; };
        static const Sets S; char b[24]; std::string head;
        if (mode == 2) {
            const uint32_t len = bits({39, 40, 41, 42, 31, 32}), v = bits({33, 34, 35, 36, 25, 26, 27, 28, 29, 30, 19, 20, 21, 22, 23, 24, 13, 14, 15, 16, 17, 18, 7, 8, 9, 10, 11, 12, 1, 2});
            if (len > 9) return false; std::snprintf(b, sizeof b, "%0*u", int(len), v); if (std::strlen(b) != len && len) return false; if (len) head = b;
        } else for (uint32_t v : {bits({39, 40, 41, 42, 31, 32}), bits({33, 34, 35, 36, 25, 26}), bits({27, 28, 29, 30, 19, 20}), bits({21, 22, 23, 24, 13, 14}), bits({15, 16, 17, 18, 7, 8}), bits({9, 10, 11, 12, 1, 2})}) { if (S.c[0][v] > 255) return false; head += char(S.c[0][v]); }
        const uint32_t country = bits({53, 54, 43, 44, 45, 46, 47, 48, 37, 38}), service = bits({55, 56, 57, 58, 59, 60, 49, 50, 51, 52}); if (country > 999 || service > 999) return false;
        std::snprintf(b, sizeof b, "\x1D%03u\x1D%03u\x1D", country, service); head += b;
        t.insert(t.rfind("[)>\x1E" "01\x1D", 0) == 0 && t.size() >= 9 ? 9 : 0, head);
    }
    if (t.empty() || t.size() > sizeof out.payload) return false;
    out = DecodeResult{}; out.format = Format::MaxiCode; out.correctedCw = fixed; out.payloadLen = int(t.size()); std::memcpy(out.payload, t.data(), t.size());
    return true;
}

bool decodeMaxiCode(const GrayImage& img, float cx, float cy, float X, bool inverse, DecodeResult& out, float* quad) {
    const float sg = inverse ? -1.f : 1.f; auto v = [&](float x, float y) { return sg * img.at(x, y); };
    // --- outlines of the rings in all directions: an ellipse, that is an affine map without its rotation ---
    constexpr int N = 32; const float edge[5] = {.577f, 1.362f, 2.146f, 2.931f, 3.715f}; float A[2][2] = {}, thr = 0;
    for (int it = 0; it < 3; ++it) {
        float lo = 0, hi = 0; std::vector<float> ring; for (int k = 0; k < N; ++k) { const float a = 6.2831853f * k / N; for (int q = 4; q < 20; ++q) ring.push_back(v(cx + std::cos(a) * X * q * .2f, cy + std::sin(a) * X * q * .2f)); }
        std::sort(ring.begin(), ring.end()); lo = ring[ring.size() / 8]; hi = ring[ring.size() * 7 / 8]; thr = .5f * (lo + hi); if (hi - lo < 14) return false;
        double M[3][4] = {}; float ox = 0, oy = 0; int good = 0;
        for (int i = 0; i < N; ++i) {
            if (i - good > N * 3 / 8) return false;                 // most false targets end here, after a few rays all around
            const int k = i * 13 % N; const float a = 6.2831853f * k / N, dx = std::cos(a), dy = std::sin(a), st = .06f * X; float prev = v(cx, cy) - thr, num = 0, den = 0, at[5]; int n = 0; bool ok = prev > 0;
            for (int q = 1; ok && n < 5 && q < 110; ++q) {
                const float x = cx + dx * q * st, y = cy + dy * q * st, wx = -dy * .18f * X, wy = dx * .18f * X, g = .25f * (2 * v(x, y) + v(x + wx, y + wy) + v(x - wx, y - wy)) - thr;
                if ((g > 0) != (n % 2 == 0)) { const float s = st * (q - g / (g - prev)); at[n] = s; num += s * edge[n]; den += edge[n] * edge[n]; ++n; }
                prev = g;
            }
            if (n < 5) continue;
            const float s = num / den; bool even = true; for (int q = 0; q < 5; ++q) even &= std::fabs(at[q] - s * edge[q]) < .2f * s + .4f; if (!even) continue;
            ox += s * dx; oy += s * dy; ++good; const double f[3] = {dx * dx, 2 * dx * dy, dy * dy}, y = 1 / (s * s);
            for (int i = 0; i < 3; ++i) { for (int j = 0; j < 3; ++j) M[i][j] += f[i] * f[j]; M[i][3] += f[i] * y; }
        }
        if (good < N * 5 / 8) return false;
        for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) if (i != j) { const double f = M[j][i] / M[i][i]; for (int k = 0; k < 4; ++k) M[j][k] -= f * M[i][k]; }
        const double a = M[0][3] / M[0][0], b = M[1][3] / M[1][1], c = M[2][3] / M[2][2], det = a * c - b * b; if (det <= 0 || a <= 0) return false;
        // Inverse square root of the matrix (a b; b c).
        const double s = std::sqrt(det), t = std::sqrt(a + c + 2 * s), f = 1 / (s * t); A[0][0] = float((c + s) * f); A[0][1] = A[1][0] = float(-b * f); A[1][1] = float((a + s) * f);
        X = float(std::sqrt(1 / s)); if (good == N) { cx += 2 * ox / N; cy += 2 * oy / N; }
    }
    if (X < 1.8f) return false;
    // --- rotation: the six groups of fixed hexagons around the target ---
    struct Hex { float x, y, rr; int16_t kind; }; static const std::vector<Hex> hex = [] {
        std::vector<Hex> h; for (int r = 0; r < 33; ++r) for (int c = 0; c < 30; ++c) { const float x = c + (r & 1 ? .5f : 0) - 14, y = .8660254f * (r - 16); h.push_back({x, y, x * x + y * y, kMaxiGrid[r][c]}); } return h; }();
    // The rings hold position and scale while there are only a few hexagons to go by.
    static const std::vector<Hex> rings = [] { std::vector<Hex> h; for (int k = 0; k < 5; ++k) for (int q = 0; q < 8; ++q) { const float r = .97f + .785f * k, a = .7853982f * (q + .5f * (k & 1)); h.push_back({r * std::cos(a), r * std::sin(a), 0, int16_t(k & 1 ? -1 : -2)}); } return h; }();
    constexpr int T = 240; float turn[T];
    for (int k = 0; k < T; ++k) {
        const float c = std::cos(6.2831853f * k / T), s = std::sin(6.2831853f * k / T); float e = 0;
        for (const Hex& h : hex) if (h.kind < 0 && h.kind > -3 && h.rr < 70) { const float x = c * h.x - s * h.y, y = s * h.x + c * h.y; e += std::clamp(v(cx + A[0][0] * x + A[0][1] * y, cy + A[1][0] * x + A[1][1] * y) - thr, -40.f, 40.f) * (h.kind == -1 ? 1.f : -1.f); }
        turn[k] = e;
    }
    for (int attempt = 0; attempt < 3; ++attempt) {
        const int best = int(std::max_element(turn, turn + T) - turn); if (turn[best] < 0) return false;
        for (int k = -8; k <= 8; ++k) turn[(best + k + T) % T] = -1e9f;
        auto wrong = [&](const float* g) { int n = 0; for (int i = 0; i < 990; ++i) n += hex[i].kind == -1 ? g[i] < thr : hex[i].kind == -2 && hex[i].rr < 70 && g[i] > thr; return n; };  // of 18
        const float c = std::cos(6.2831853f * best / T), s = std::sin(6.2831853f * best / T);
        // --- position (x, y), linear part, perspective: refined from the centre outwards until dark and light are clearest ---
        float p[8] = {cx, cy, A[0][0] * c + A[0][1] * s, -A[0][0] * s + A[0][1] * c, A[1][0] * c + A[1][1] * s, -A[1][0] * s + A[1][1] * c, 0, 0};
        auto at = [&](const float* q, float x, float y, float& u, float& w) { const float z = 1 / (1 + q[6] * x + q[7] * y); u = q[0] + (q[2] * x + q[3] * y) * z; w = q[1] + (q[4] * x + q[5] * y) * z; };
        bool lost = false;
        for (float reach : {8.f, 11.f, 15.f, 21.f}) {
            const float rr = reach * reach; Hex part[990]; int parts = 0, seen = 0;  // a spread-out third is enough once the area is large
            for (const Hex& h : hex) if (h.rr <= rr && h.kind != -3 && (h.kind < 0 || reach < 10 || seen++ % (reach < 13 ? 2 : 3) == 0)) part[parts++] = h;
            auto clear = [&](const float* q) {
                float e = 0; for (const Hex& h : rings) { float x, y; at(q, h.x, h.y, x, y); const float g = v(x, y) - thr; e += h.kind == -1 ? g : -g; }
                for (const Hex* h0 = part; h0 < part + parts; ++h0) { const Hex& h = *h0; float x, y; at(q, h.x, h.y, x, y); const float g = v(x, y) - thr; e += h.kind == -1 ? g : h.kind == -2 ? -g : std::fabs(g); }
                return e;
            };
            if (reach < 13) { float g[990]; for (int i = 0; i < 990; ++i) { float x, y; if (hex[i].kind == -1 || hex[i].kind == -2) { at(p, hex[i].x, hex[i].y, x, y); g[i] = v(x, y); } } if (wrong(g) > (reach < 9 ? 5 : 3)) { lost = true; break; } }
            float now = clear(p);
            for (float d = (reach < 9 ? .12f : .24f) * X; d > .02f * X; d *= .5f) for (int round = 0; round < 3; ++round) {
                bool moved = false;
                for (int k = 0; k < 8; ++k) {
                    const float st = k < 2 ? d : k < 6 ? d / reach : d / (reach * reach * X);
                    for (float f : {st, -st}) { p[k] += f; const float e = clear(p); if (e > now) { now = e; moved = true; break; } p[k] -= f; }
                }
                if (!moved) break;
            }
        }
        if (lost) continue;
        // --- read the hexagons: one threshold, then local ones for shadows ---
        float g[990]; uint8_t m[990]; for (int i = 0; i < 990; ++i) { float x, y; at(p, hex[i].x, hex[i].y, x, y); g[i] = v(x, y); }
        for (int local = 0; local < 2; ++local) {
            for (int i = 0; i < 990; ++i) {
                float t = thr;
                if (local) {
                    const int r = i / 30, k = i % 30; float lo = 1e9f, hi = -1e9f;
                    for (int y = std::max(0, r - 3); y <= std::min(32, r + 3); ++y) for (int x = std::max(0, k - 3); x <= std::min(29, k + 3); ++x) if (kMaxiGrid[y][x] != -3) { lo = std::min(lo, g[30 * y + x]); hi = std::max(hi, g[30 * y + x]); }
                    t = .5f * (lo + hi);
                }
                m[i] = g[i] < t;
            }
            if (!decodeMaxiModules(m, out)) continue;
            const float corner[4][2] = {{-14.5f, -14.4f}, {15.5f, -14.4f}, {15.5f, 14.4f}, {-14.5f, 14.4f}}; for (int k = 0; k < 4; ++k) at(p, corner[k][0], corner[k][1], quad[2 * k], quad[2 * k + 1]);
            return true;
        }
    }
    return false;
}

}  // namespace dm
