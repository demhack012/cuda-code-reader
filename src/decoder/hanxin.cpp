#include "hanxin.h"
#include "hanxin_tables.h"
#include "reed_solomon.h"

#include <cmath>
#include <cstring>
#include <memory>

namespace dm {
namespace {

// --- symbol layout: 0 data, +-1 fixed dark / light, 2 function information ---
struct HxLayout { int size; std::vector<int8_t> fn; struct P { float x, y; int8_t dark; }; std::vector<P> fixed; };
const HxLayout& layoutOf(int version) {
    static std::unique_ptr<HxLayout> all[85]; auto& slot = all[version]; if (slot) return *slot;
    slot = std::make_unique<HxLayout>(); HxLayout& L = *slot; const int S = L.size = 21 + 2 * version; L.fn.assign(S * S, 0);
    auto set = [&](int x, int y, int v) { if (x >= 0 && y >= 0 && x < S && y < S && !L.fn[y * S + x]) L.fn[y * S + x] = int8_t(v); };
    static const uint8_t corner[3][7] = {{0x7F, 0x40, 0x5F, 0x50, 0x57, 0x57, 0x57}, {0x7F, 0x01, 0x7D, 0x05, 0x75, 0x75, 0x75}, {0x75, 0x75, 0x75, 0x05, 0x7D, 0x01, 0x7F}};
    for (int y = 0; y < 7; ++y) for (int x = 0; x < 7; ++x) {
        auto bit = [&](int k) { return corner[k][y] >> (6 - x) & 1 ? 1 : -1; };
        set(x, y, bit(0)); set(S - 7 + x, y, bit(1)); set(x, S - 7 + y, bit(1)); set(S - 7 + x, S - 7 + y, bit(2));
    }
    for (int i = 0; i < 9; ++i) for (int d = 7; d < 9; ++d) { const int v = d == 8 ? 2 : -1, j = d == 7 && i == 8 ? 7 : i, w = d == 7 && i == 8 ? -1 : v; for (int k = 0; k < 4; ++k) { const int a = k & 1 ? S - 1 - j : j, b = k & 2 ? S - 1 - d : d; set(a, b, w); const int c = k & 1 ? S - 1 - d : d, e = k & 2 ? S - 1 - j : j; set(c, e, w); } }
    if (version > 3) {
        const int k = kHanXinK[version - 1], r = kHanXinR[version - 1], m = kHanXinM[version - 1];
        auto dot = [&](int x, int y) { for (int b = -1; b <= 1; ++b) for (int a = -1; a <= 1; ++a) set(x + a, y + b, a || b ? -1 : 1); };
        for (int y = 0, i = 0; y < S; y += i < m ? k : r - 1, ++i) { if ((i & 1) != (m & 1)) dot(0, y); if (i & 1) dot(S - 1, y); }
        for (int x = S - 1, i = 0; x >= 0; x -= i < m ? k : r - 1, ++i) { if ((i & 1) != (m & 1)) dot(x, S - 1); if (i & 1) dot(x, 0); }
        for (int y = 0, i = 0; y < S; y += i < m ? k : r - 1, ++i) for (int x = S - 1, j = 0; x >= 0; x -= j < m ? k : r - 1, ++j) {
            if ((i + j) & 1 || (y == 0 && x == S - 1)) continue;
            const int w = j < m ? k : r - 1, h = i < m ? k : r - 1; set(x, y, 1); set(x - 1, y + 1, -1);
            for (int a = 1; a <= w; ++a) { set(x - a, y, 1); set(x - a - 1, y + 1, -1); }
            for (int a = 1; a < h; ++a) { set(x, y + a, 1); set(x - 1, y + a + 1, -1); }
        }
    }
    for (int y = 0; y < S; ++y) for (int x = 0; x < S; ++x) if (const int v = L.fn[y * S + x]; v == 1 || v == -1) L.fixed.push_back({x + .5f, y + .5f, int8_t(v)});
    return L;
}

// Function information: version, error correction level and mask; printed twice. dark(x, y) reads a module.
template <class F> bool functionInfo(int S, F dark, int& version, int& level, int& mask, int& fixed) {
    static const RsField G(0x13, 16, 1);
    for (int copy = 0; copy < 2; ++copy) {
        uint16_t w[7] = {}; auto at = [&](int x, int y) { return copy ? dark(S - 1 - x, S - 1 - y) : dark(x, y); };
        for (int i = 0; i < 28; ++i) { const int b = i < 9 ? at(i, 8) : i < 17 ? at(8, 16 - i) : i < 26 ? at(S - 9, i - 17) : at(S - 9 + i - 25, 8); w[i / 4] = uint16_t(w[i / 4] | b << (3 - i % 4)); }
        const int f = G.decode(w, 7, 4); if (f < 0) continue;
        version = (w[0] << 4 | w[1]) - 20; level = w[2] >> 2; mask = w[2] & 3; if (version < 1 || version > 84 || 21 + 2 * version != S) continue;
        fixed = f; return true;
    }
    return false;
}

struct Bits { const std::vector<uint8_t>& d; int pos = 0; int left() const { return int(d.size()) * 8 - pos; } int get(int n) { int v = 0; while (n--) { v = v << 1 | (d[pos >> 3] >> (7 - (pos & 7)) & 1); ++pos; } return v; } };

// Text in the encoding of the symbol (GB 18030 for Chinese characters).
bool message(const std::vector<uint8_t>& data, DecodeResult& o) {
    Bits b{data}; bool full = false; auto put = [&](int c) { if (o.payloadLen < int(sizeof o.payload)) o.payload[o.payloadLen++] = char(c); else full = true; }; auto two = [&](int a, int c) { put(a); put(c); };
    int mode = 0;
    while (b.left() >= 4 && !full) {
        mode = b.get(4);
        if (mode == 0) break;
        if (mode == 1) {                                                         // digits, three at a time; the end mark tells the length of the last group
            int last = -1; for (;;) { if (b.left() < 10) return false; const int v = b.get(10); if (v < 1000) { if (last >= 0) { put('0' + last / 100); put('0' + last / 10 % 10); put('0' + last % 10); } last = v; continue; }
                if (v < 1021 || last < 0) return false; const int n = v - 1020; if ((n == 1 && last > 9) || (n == 2 && last > 99)) return false;
                if (n > 2) put('0' + last / 100); if (n > 1) put('0' + last / 10 % 10); put('0' + last % 10); break; }
        } else if (mode == 2) {
            for (bool second = false;;) {
                if (b.left() < 6) return false; const int v = b.get(6); if (v == 63) break; if (v == 62) { second = !second; continue; }
                put(second ? v < 28 ? v : v < 44 ? ' ' + v - 28 : v < 51 ? ':' + v - 44 : v < 57 ? '[' + v - 51 : '{' + v - 57 : v < 10 ? '0' + v : v < 36 ? 'A' + v - 10 : 'a' + v - 36);
            }
        } else if (mode == 3) { if (b.left() < 13) return false; int n = b.get(13); if (b.left() < 8 * n) return false; while (n--) put(b.get(8)); }
        else if (mode == 4 || mode == 5) {
            for (bool one = mode == 4;;) {
                if (b.left() < 12) return false; const int v = b.get(12); if (v == 4095) break; if (v == 4094) { one = !one; continue; }
                if (!one) two(0xD8 + v / 94, 0xA1 + v % 94); else if (v < 0xEB0) two(0xB0 + v / 94, 0xA1 + v % 94); else if (v < 0xFCA) two(0xA1 + (v - 0xEB0) / 94, 0xA1 + (v - 0xEB0) % 94); else if (v < 0xFEA) two(0xA8, 0xA1 + v - 0xFCA); else return false;
            }
        } else if (mode == 6) { for (;;) { if (b.left() < 15) return false; const int v = b.get(15); if (v == 32767) break; const int c = v % 190; two(0x81 + v / 190, c < 63 ? 0x40 + c : 0x41 + c); } }
        else if (mode == 7) { if (b.left() < 21) return false; const int v = b.get(21); two(0x81 + v / 12600, 0x30 + v / 1260 % 10); two(0x81 + v / 10 % 126, 0x30 + v % 10); }
        else if (mode == 8) { if (b.left() < 8) return false; const int a = b.get(8), more = a < 128 ? 0 : a < 192 ? 8 : 16; if (b.left() < more) return false; o.eci = a < 128 ? a : (a < 192 ? a & 63 : a & 31) << more | b.get(more); }  // bytes are returned as they are
        else return false;
    }
    return !full && o.payloadLen > 0;
}

struct Hom { float a, b, c, d, e, f, g, h; void at(float u, float v, float& x, float& y) const { const float w = 1 / (g * u + h * v + 1); x = (a * u + b * v + c) * w; y = (d * u + e * v + f) * w; } };
// The unit square goes to q (four corners, x and y).
Hom square(const float* q) {
    const float sx = q[0] - q[2] + q[4] - q[6], sy = q[1] - q[3] + q[5] - q[7], ax = q[2] - q[4], ay = q[3] - q[5], bx = q[6] - q[4], by = q[7] - q[5], i = 1 / (ax * by - ay * bx), g = (sx * by - sy * bx) * i, h = (ax * sy - ay * sx) * i;
    return {q[2] - q[0] + g * q[2], q[6] - q[0] + h * q[6], q[0], q[3] - q[1] + g * q[3], q[7] - q[1] + h * q[7], q[1], g, h};
}

}  // namespace

bool decodeHanXinModules(const uint8_t* m, int S, DecodeResult& out) {
    if (S < 23 || S > 189 || !(S & 1)) return false;
    int version, level, mask, fixed; if (!functionInfo(S, [&](int x, int y) { return int(m[y * S + x]); }, version, level, mask, fixed)) return false;
    const HxLayout& L = layoutOf(version); const uint8_t* B = kHanXinBlocks + (version - 1) * 36 + level * 9;
    int total = 0; for (int i = 0; i < 3; ++i) total += B[3 * i] * (B[3 * i + 1] + B[3 * i + 2]);
    std::vector<uint8_t> fence(total), all(total), data; int n = 0;
    for (int y = 0; y < S; ++y) for (int x = 0; x < S && n < 8 * total; ++x) {
        if (L.fn[y * S + x]) continue;
        const int i = y + 1, j = x + 1; const bool flip = mask == 1 ? !((i + j) & 1) : mask == 2 ? !(((i + j) % 3 + j % 3) & 1) : mask == 3 && !((i % j + j % i + i % 3 + j % 3) & 1);
        if ((m[y * S + x] != 0) != flip) fence[n >> 3] |= uint8_t(128 >> (n & 7)); ++n;
    }
    if (n < 8 * total) return false;
    for (int s = 0, k = 0; s < 13; ++s) for (int i = s; i < total; i += 13) all[i] = fence[k++];
    static const RsField F(0x163, 256, 1); uint16_t w[256]; int pos = 0;
    for (int i = 0; i < 3; ++i) for (int b = 0; b < B[3 * i]; ++b) {
        const int d = B[3 * i + 1], e = B[3 * i + 2]; for (int k = 0; k < d + e; ++k) w[k] = all[pos + k];
        const int f = F.decode(w, d + e, e); if (f < 0) return false;
        fixed += f; pos += d + e; for (int k = 0; k < d; ++k) data.push_back(uint8_t(w[k]));
    }
    out = DecodeResult{}; out.format = Format::HanXin; out.correctedCw = fixed; return message(data, out);
}

// The profile looks alike along slanted lines: the axes are where it is narrowest. Finds out anew which way the lines are.
bool alignHanXin(const GrayImage& img, HanXinCorner& c) {
    const float sg = c.inverse ? -1.f : 1.f, st = .25f * c.module; HanXinCorner best = c; float narrow = 1e9f;
    const float w0 = .22f * c.module; auto v = [&](float x, float y) { return sg * .25f * (img.at(x - w0, y) + img.at(x + w0, y) + img.at(x, y - w0) + img.at(x, y + w0)); };
    for (int k = -3; k <= 3; ++k) {
        const float a = .035f * k, ux = c.ux * std::cos(a) - c.uy * std::sin(a), uy = c.ux * std::sin(a) + c.uy * std::cos(a);
        float e[4][5], sum = 0; int n[4] = {};
        for (int d = 0; d < 4; ++d) {
            const float dx = d == 0 ? ux : d == 1 ? -uy : d == 2 ? -ux : uy, dy = d == 0 ? uy : d == 1 ? ux : d == 2 ? -uy : -ux; float g[30], lo = 1e9f, hi = -1e9f;
            for (int q = 0; q < 30; ++q) { g[q] = v(c.x + dx * q * st, c.y + dy * q * st); lo = std::min(lo, g[q]); hi = std::max(hi, g[q]); }
            const float t = .5f * (lo + hi); if (g[0] > t || hi - lo < 12) break;
            for (int q = 1; q < 30 && n[d] < 5; ++q) if ((g[q] > t) != (n[d] & 1)) { e[d][n[d]] = st * (q - (g[q] - t) / (g[q] - g[q - 1])); ++n[d]; }
            if (!n[d]) break; sum += e[d][0];
        }
        if (!n[0] || !n[1] || !n[2] || !n[3]) continue;
        auto lines = [&](int d) { if (n[d] < 5) return false; for (int j = 0; j < 5; ++j) if (std::fabs(e[d][j] - (1.5f + j) * e[d][4] / 5.5f) > .3f * c.module + .3f) return false; return true; };
        for (int d = 0; d < 4; ++d) {
            const int f = (d + 1) & 3; if (!lines(d) || !lines(f)) continue;
            const float w = sum + e[d][4] + e[f][4]; if (w >= narrow) continue;
            const float md = e[d][4] / 5.5f, mf = e[f][4] / 5.5f; if (md > 1.9f * mf || mf > 1.9f * md) continue;
            // Message modules on the other sides can look like lines as well, but not over the length of the angles.
            const float px = d == 0 ? ux : d == 1 ? -uy : d == 2 ? -ux : uy, py = d == 0 ? uy : d == 1 ? ux : d == 2 ? -uy : -ux; float g[49], lo = 1e9f, hi = -1e9f;
            for (int i = 0; i < 49; ++i) { const float a = (i % 7 - 1) * md, b = (i / 7 - 1) * mf; g[i] = v(c.x + px * a - py * b, c.y + py * a + px * b); lo = std::min(lo, g[i]); hi = std::max(hi, g[i]); }
            int bad = 0; for (int i = 0; i < 49; ++i) { const int a = std::max(i % 7, i / 7) - 1; bad += (g[i] < .5f * (lo + hi)) != (a < 2 || a == 3 || a == 5); }
            if (bad > 9) continue;
            narrow = w; best = c; best.module = std::sqrt(md * mf); best.ux = px; best.uy = py;
        }
    }
    c = best; return narrow < 1e9f;
}

bool findHanXin(const GrayImage& img, std::vector<HanXinCorner>& C, HanXinResult& out) {
    const int n = int(C.size());
    for (int hand = 0; hand < 2; ++hand) for (int i = 0; i < n; ++i) {
        // Direction of the rows as this corner would have it if it were at top left, top right / bottom left or bottom right.
        auto row = [&](const HanXinCorner& c, int type, float& x, float& y) {
            const bool q = type == 0 ? hand : type == 1 ? !hand : hand; const float s = type == 0 ? -1.f : 1.f; x = s * (q ? -c.uy : c.ux); y = s * (q ? c.ux : c.uy);
        };
        const HanXinCorner& A = C[i]; float ex, ey; row(A, 0, ex, ey); const float fx = hand ? ey : -ey, fy = hand ? -ex : ex;
        std::vector<int> near(n); for (int j = 0; j < n; ++j) near[j] = j;
        std::sort(near.begin(), near.end(), [&](int a, int b) { return std::hypot(C[a].x - A.x, C[a].y - A.y) < std::hypot(C[b].x - A.x, C[b].y - A.y); });
        for (int j : near) {
            const HanXinCorner& B = C[j]; if (j == i || B.inverse != A.inverse || B.module > 1.5f * A.module || A.module > 1.5f * B.module) continue;
            float gx, gy; row(B, 1, gx, gy); const float dx = B.x - A.x, dy = B.y - A.y, D = std::hypot(dx, dy); if (gx * ex + gy * ey < .9f || dx * ex + dy * ey < .93f * D) continue;
            const float mod = .5f * (A.module + B.module), est = D / mod + 11; if (est < 19 || est > 210) continue;
            // the other two, where a parallelogram would have them
            int k[2] = {-1, -1}; float off[2] = {.3f * D + 4 * mod, .3f * D + 4 * mod};
            for (int t = 0; t < n; ++t) {
                if (t == i || t == j || C[t].inverse != A.inverse || C[t].module > 1.7f * mod || mod > 1.7f * C[t].module) continue;
                for (int s = 0; s < 2; ++s) {
                    float hx, hy; row(C[t], s ? 1 : 2, hx, hy); if (hx * ex + hy * ey < .85f) continue;
                    const float px = s ? A.x - 4 * mod * ex + (D + 4 * mod) * fx : B.x + D * fx, py = s ? A.y - 4 * mod * ey + (D + 4 * mod) * fy : B.y + D * fy, o = std::hypot(C[t].x - px, C[t].y - py);
                    if (o < off[s]) { off[s] = o; k[s] = t; }
                }
            }
            if (k[0] < 0 && k[1] < 0) continue;
            const float sg = A.inverse ? -1.f : 1.f; auto v = [&](float x, float y) { return sg * img.at(x, y); };
            for (int step = 0; step < 40; ++step) {
                const int S = (int(est) | 1) + (step & 1 ? 1 : -1) * ((step + 1) / 2) * 2; if (S < 23 || S > 189 || std::fabs(S - est) > 2.5f + .13f * est) continue;
                float r[4][2] = {{A.x, A.y}, {B.x, B.y}}; const float w = float(S - 11), rx = dx / w, ry = dy / w;
                if (k[0] >= 0) { r[2][0] = C[k[0]].x; r[2][1] = C[k[0]].y; }
                if (k[1] >= 0) { r[3][0] = C[k[1]].x; r[3][1] = C[k[1]].y; } else { const float cx = (r[2][0] - B.x) / w, cy = (r[2][1] - B.y) / w; r[3][0] = A.x - 4 * rx + (S - 7) * cx; r[3][1] = A.y - 4 * ry + (S - 7) * cy; }
                if (k[0] < 0) { const float cx = (r[3][0] - A.x + 4 * rx) / (S - 7), cy = (r[3][1] - A.y + 4 * ry) / (S - 7); r[2][0] = B.x + w * cx; r[2][1] = B.y + w * cy; }
                // The four block centres are no rectangle: map the unit square to them in both planes.
                const float mq[8] = {5.5f, 5.5f, S - 5.5f, 5.5f, S - 5.5f, S - 5.5f, 1.5f, S - 1.5f}; const Hom M = square(mq), I = square(&r[0][0]);
                const float Mm[9] = {M.a, M.b, M.c, M.d, M.e, M.f, M.g, M.h, 1}; float N[9] = {Mm[4] * Mm[8] - Mm[5] * Mm[7], Mm[2] * Mm[7] - Mm[1] * Mm[8], Mm[1] * Mm[5] - Mm[2] * Mm[4], Mm[5] * Mm[6] - Mm[3] * Mm[8], Mm[0] * Mm[8] - Mm[2] * Mm[6], Mm[2] * Mm[3] - Mm[0] * Mm[5], Mm[3] * Mm[7] - Mm[4] * Mm[6], Mm[1] * Mm[6] - Mm[0] * Mm[7], Mm[0] * Mm[4] - Mm[1] * Mm[3]};
                float q[8]; for (int c = 0; c < 4; ++c) { const float u = c == 1 || c == 2 ? float(S) : 0.f, t = c > 1 ? float(S) : 0.f, z = N[6] * u + N[7] * t + N[8]; I.at((N[0] * u + N[1] * t + N[2]) / z, (N[3] * u + N[4] * t + N[5]) / z, q[2 * c], q[2 * c + 1]); }
                // --- corner patterns must fit, and the function information must name this size ---
                const int version = (S - 21) / 2; const HxLayout& L = layoutOf(version); Hom H = square(q); const float is = 1.f / S; float dark = 0, light = 0; int nd = 0, nl = 0;
                auto corner = [&](const HxLayout::P& p) { return (p.x < 7 || p.x > S - 7) && (p.y < 7 || p.y > S - 7); };
                for (const auto& p : L.fixed) if (corner(p)) { float x, y; H.at(p.x * is, p.y * is, x, y); const float g = v(x, y); if (p.dark > 0) { dark += g; ++nd; } else { light += g; ++nl; } }
                dark /= nd; light /= nl; if (light - dark < 12) continue; const float thr = .5f * (dark + light);
                int bad = 0; for (const auto& p : L.fixed) if (corner(p)) { float x, y; H.at(p.x * is, p.y * is, x, y); bad += (v(x, y) < thr) != (p.dark > 0); }
                if (bad > 70 && step == 0 && est < 60) break;                      // not even close
                if (bad > 40) continue;                                            // of 196
                int ver, level, mask, fixed; auto dk = [&](int x, int y) { float a, b; H.at((x + .5f) * is, (y + .5f) * is, a, b); return int(v(a, b) < thr); };
                if (!functionInfo(S, dk, ver, level, mask, fixed)) continue;
                // --- refine the corners against the fixed modules, evenly thinned out ---
                const size_t every = std::max<size_t>(1, L.fixed.size() / 700); auto clear = [&]() { const Hom T = square(q); float e = 0; for (size_t p = 0; p < L.fixed.size(); p += every) { float x, y; T.at(L.fixed[p].x * is, L.fixed[p].y * is, x, y); e -= std::clamp(v(x, y) - thr, -60.f, 60.f) * L.fixed[p].dark; } return e; };
                float now = clear(); for (float d = .5f * mod; d > .05f * mod; d *= .5f) for (int round = 0; round < 3; ++round) { bool moved = false; for (float& c : q) for (float f : {d, -d}) { c += f; const float e = clear(); if (e > now) { now = e; moved = true; break; } c -= f; } if (!moved) break; }
                H = square(q); std::vector<float> g(S * S); std::vector<uint8_t> m(S * S); for (int y = 0; y < S; ++y) for (int x = 0; x < S; ++x) { float a, b; H.at((x + .5f) * is, (y + .5f) * is, a, b); g[y * S + x] = v(a, b); }
                bool ok = false;
                for (int local = 0; local < 2 && !ok; ++local) {
                    for (int y = 0; y < S; ++y) for (int x = 0; x < S; ++x) {
                        float t = thr; if (local) { float lo = 1e9f, hi = -1e9f; for (int b = std::max(0, y - 3); b <= std::min(S - 1, y + 3); ++b) for (int a = std::max(0, x - 3); a <= std::min(S - 1, x + 3); ++a) { lo = std::min(lo, g[b * S + a]); hi = std::max(hi, g[b * S + a]); } t = .5f * (lo + hi); }
                        m[y * S + x] = g[y * S + x] < t;
                    }
                    ok = decodeHanXinModules(m.data(), S, out.message);
                }
                if (!ok) continue;
                std::memcpy(out.quad, q, sizeof q); out.size = S; out.inverse = A.inverse; out.mirrored = hand != 0; out.message.mirrored = out.mirrored;
                std::vector<HanXinCorner> rest; for (int t = 0; t < n; ++t) if (t != i && t != j && t != k[0] && t != k[1]) rest.push_back(C[t]); C.swap(rest); return true;
            }
        }
    }
    return false;
}

}  // namespace dm
