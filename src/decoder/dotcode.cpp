#include "dotcode.h"
#include "dotcode_tables.h"
#include "rs_prime.h"

#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <unordered_map>

namespace dm {
namespace {

const RsPrime F(113);
struct WordTable { std::array<int8_t, 512> v; WordTable() { v.fill(-1); for (int i = 0; i < 113; ++i) v[kDotWords[i]] = int8_t(i); } };
const WordTable W;

// The order in which the places of a w x h symbol are filled.
const std::vector<int>& orderOf(int w, int h) {
    static std::unordered_map<int, std::vector<int>> all; auto& o = all[w * 256 + h]; if (!o.empty()) return o;
    std::vector<int> last = h & 1 ? std::vector<int>{w - 2, h * w - 2, 2 * w - 1, (h - 1) * w - 1, 0, (h - 1) * w} : std::vector<int>{(h - 1) * w - 1, (h - 2) * w, h * w - 2, (h - 1) * w + 1, w - 1, 0};
    auto add = [&](int x, int y) { if ((x + y) & 1) return; const int i = y * w + x; if (std::find(last.begin(), last.end(), i) == last.end()) o.push_back(i); };
    if (h & 1) { for (int y = h - 1; y >= 0; --y) for (int x = 0; x < w; ++x) add(x, y); } else for (int x = 0; x < w; ++x) for (int y = 0; y < h; ++y) add(x, y);
    o.insert(o.end(), last.begin(), last.end()); return o;
}

bool message(const std::vector<int>& w, DecodeResult& o) {
    enum { A, B, C, X }; int set = C, n = int(w.size()), i = 0, macro = 0; bool full = false;
    auto put = [&](int c) { if (o.payloadLen < int(sizeof o.payload)) o.payload[o.payloadLen++] = char(c); else full = true; }; auto text = [&](const char* s) { while (*s) put(*s++); };
    auto pair = [&](int v) { if (v > 99) return false; put('0' + v / 10); put('0' + v % 10); return true; };
    auto inA = [&](int v, int add) { if (v > 95) return false; put((v < 64 ? v + 32 : v - 64) + add); return true; };
    auto inB = [&](int v, int add) { if (v < 96) put(v + 32 + add); else if (v == 96) text("\r\n"); else if (v < 101) put("\t\x1C\x1D\x1E"[v - 97]); else return false; return true; };
    int parts = 0; if (n > 2 && w[n - 1] == 108) { n -= 1; parts = 2; }                      // one of several symbols: its number and their count come last
    if (n && w[0] <= 100) o.isGs1 = true;                                                    // digits first, unless FNC1 says otherwise
    if (n && (w[0] == 107 || w[0] == 109)) i = 1;
    if (n > 2 && w[0] == 106 && w[1] >= 97 && w[1] <= 100) { macro = w[1]; i = 2; set = B; text("[)>\x1E"); if (macro < 100) { text(macro == 97 ? "05" : macro == 98 ? "06" : "12"); put(29); } }
    std::vector<int> bin; int eciBytes = 0, eci = 0;
    auto flush = [&]() {                                                                     // base 103 to base 259, one value less than there are words
        const int k = int(bin.size()); if (k == 1) return false; uint64_t v = 0; for (int b : bin) v = v * 103 + b;
        int d[5]; for (int q = k - 2; q >= 0; --q) { d[q] = int(v % 259); v /= 259; } if (v) return false;
        for (int q = 0; q < k - 1; ++q) { if (eciBytes) { if (d[q] > 255) return false; eci = eci << 8 | d[q]; if (!--eciBytes) o.eci = eci; } else if (d[q] > 255) { eciBytes = d[q] - 255; eci = 0; } else put(d[q]); }
        bin.clear(); return true;
    };
    auto digits = [&](int count) { while (count--) if (++i >= n || !pair(w[i])) return false; return true; };
    auto shiftB = [&](int count) { while (count--) if (++i >= n || !inB(w[i], 0)) return false; return true; };
    for (; i < n && !full; ++i) {
        const int v = w[i];
        if (set == X) {
            if (v < 103) { bin.push_back(v); if (bin.size() == 6 && !flush()) return false; continue; }
            if (!bin.empty() && !flush()) return false;
            if (v < 109) { if (!digits(v - 101)) return false; } else if (v == 109) set = A; else if (v == 110) set = B; else if (v == 111) set = C; else return false;
            continue;
        }
        if (v == 107) { put(29); continue; }
        if (v == 108) { if (i + 1 >= n) return false; if (w[i + 1] < 40) o.eci = w[++i]; else { if (i + 3 >= n) return false; o.eci = (w[i + 1] - 40) * 12769 + w[i + 2] * 113 + w[i + 3] + 40; i += 3; } continue; }
        if (v == 109) continue;
        if (v == 110 || v == 111) { if (++i >= n || !(v == 110 ? inA(w[i], 128) : w[i] < 96 && inB(w[i], 128))) return false; continue; }
        if (v == 112) { set = X; continue; }
        if (set == C) {
            if (v < 100) pair(v); else if (v == 100) { text("17"); if (!digits(3)) return false; text("10"); } else if (v == 101) set = A; else if (v == 106) set = B; else if (!shiftB(v - 101)) return false;
        } else if (v == 106) set = C;
        else if (v >= 103) { if (!digits(v - 101)) return false; }
        else if (v == 102) set = set == A ? B : A;
        else if (set == B) { if (v == 101) { if (++i >= n || !inA(w[i], 0)) return false; } else inB(v, 0); }
        else if (v > 95) { if (!shiftB(v - 95)) return false; } else inA(v, 0);
    }
    if (!bin.empty() && !flush()) return false;
    if (parts) { if (o.payloadLen < 2) return false; o.payloadLen -= 2; }
    if (macro) { if (macro < 100) put(30); put(4); }
    return !full && o.payloadLen > 0;
}

}  // namespace

bool decodeDotModules(const uint8_t* m, int w, int h, DecodeResult& out) {
    if (w < 5 || h < 5 || w > 200 || h > 200 || !((w + h) & 1)) return false;
    const int total = (w * h / 2 - 2) / 9; int d = 0; while (d + 1 + 3 + (d + 1) / 2 <= total) ++d; if (d < 1) return false;
    const std::vector<int>& at = orderOf(w, h); const int ecc = 3 + d / 2, words = d + 1 + ecc, step = (words + 111) / 112;
    std::vector<int> a(words); int bad = 0; a[0] = m[at[0]] << 1 | m[at[1]];
    for (int k = 1; k < words; ++k) { int v = 0; for (int b = 0; b < 9; ++b) v = v << 1 | (m[at[2 + 9 * (k - 1) + b]] != 0); a[k] = W.v[v]; bad += a[k] < 0; }
    if (bad > ecc - step) return false;
    int fixed = 0, left = 0;
    for (int s = 0; s < step; ++s) {
        const int N = (words - s + step - 1) / step, D = (d + 1 - s + step - 1) / step, E = N - D; std::vector<int> b(N), lost;
        for (int i = 0; i < N; ++i) { b[i] = a[s + i * step]; if (b[i] < 0) { b[i] = 0; lost.push_back(i); } }
        const int spare = std::min(E, 2), f = F.decode(b, E, lost, spare); if (f < 0) return false;
        const int wrong = std::max(0, f - int(lost.size())); fixed += f; left += E - int(lost.size()) - 2 * wrong; for (int i = 0; i < N; ++i) a[s + i * step] = b[i];
    }
    // A random pattern is a valid word with a chance of 113 in 512; every check word not used up adds almost seven bits.
    const float evidence = 2.18f * (words - 1 - bad) + 6.8f * left - 4.f * bad; if (evidence < 34) return false;
    if (a[0] > 3) return false;
    static const int weight[4] = {0, 3, 7, 17}; std::vector<int> t(d); for (int i = 0; i < d; ++i) t[i] = ((a[i + 1] - weight[a[0]] * i) % 113 + 113) % 113;
    out = DecodeResult{}; out.format = Format::DotCode; out.correctedCw = fixed; out.erasuresUsed = bad; out.evidenceBits = evidence;
    return message(t, out);
}

void findDotCodes(const std::function<const GrayImage&()>& image, const std::vector<Dot>& all, std::vector<DotCodeResult>& out) {
    // --- the same dot may have been found on two pyramid levels ---
    constexpr float cell = 16; float mx = 0, my = 0; for (const Dot& d : all) { mx = std::max(mx, d.x); my = std::max(my, d.y); }
    const int bw = int(mx / cell) + 1, bh = int(my / cell) + 1; std::vector<int> head(bw * bh, -1), next; std::vector<Dot> dots; next.reserve(all.size()); dots.reserve(all.size());
    auto nearby = [&](float x, float y, float r, auto f) {
        const int a0 = std::max(0, int((x - r) / cell)), a1 = std::min(bw - 1, int((x + r) / cell)), b0 = std::max(0, int((y - r) / cell)), b1 = std::min(bh - 1, int((y + r) / cell));
        for (int b = b0; b <= b1; ++b) for (int a = a0; a <= a1; ++a) for (int i = head[b * bw + a]; i >= 0; i = next[i]) f(i);
    };
    for (const Dot& d : all) { bool twice = false; nearby(d.x, d.y, d.r, [&](int i) { twice |= std::hypot(dots[i].x - d.x, dots[i].y - d.y) < .8f * std::max(d.r, dots[i].r); }); if (!twice) { int& h = head[int(d.y / cell) * bw + int(d.x / cell)]; next.push_back(h); h = int(dots.size()); dots.push_back(d); } }
    const int n = int(dots.size()); if (n < 14) return;
    std::vector<int> tries(n); struct Node { int dot, i, j; float ax, ay, bx, by; }; std::vector<Node> net; std::vector<uint8_t> taken(401 * 401);
    auto like = [&](const Dot& a, const Dot& b) { return a.inverse == b.inverse && a.r < 1.8f * b.r && b.r < 1.8f * a.r; };
    for (int s = 0; s < n; ++s) {
        if (tries[s] >= 2) continue;
        const Dot& S = dots[s]; struct V { float x, y, l; }; std::vector<V> v;
        nearby(S.x, S.y, 5 * S.r, [&](int i) { const float x = dots[i].x - S.x, y = dots[i].y - S.y, l = std::hypot(x, y); if (i != s && l > 1.9f * S.r && l < 5 * S.r && like(S, dots[i])) v.push_back({x, y, l}); });
        std::sort(v.begin(), v.end(), [](const V& a, const V& b) { return a.l < b.l; }); if (v.size() > 6) v.resize(6);
        int pairs = 0; bool done = false;
        for (size_t p = 0; p < v.size() && !done; ++p) for (size_t q = 0; q < p && !done && pairs < 5; ++q) {
            const V &a = v[p], &b = v[q]; if (a.l > 1.35f * b.l || std::fabs(a.x * b.x + a.y * b.y) > .35f * a.l * b.l) continue;
            // --- grow the diagonal grid from here: places next to each other, or two apart where one is empty ---
            // In a true grid half of the places around are taken, and the ones halfway between never are.
            int have = 0, wrong = 0; const float near = .28f * b.l;
            for (int k = 0; k < 12; ++k) {
                static const float at[12][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}, {1, 1}, {1, -1}, {-1, 1}, {-1, -1}, {.5f, .5f}, {.5f, -.5f}, {-.5f, .5f}, {-.5f, -.5f}};
                bool hit = false; const float x = S.x + at[k][0] * a.x + at[k][1] * b.x, y = S.y + at[k][0] * a.y + at[k][1] * b.y; nearby(x, y, near, [&](int t) { hit |= std::hypot(dots[t].x - x, dots[t].y - y) < near; }); (k < 8 ? have : wrong) += hit;
            }
            if (have < 4 || wrong) continue;
            for (const Node& k : net) taken[(k.i + 200) * 401 + k.j + 200] = 0;
            ++pairs; net.clear(); taken[200 * 401 + 200] = 1; net.push_back({s, 0, 0, a.x, a.y, b.x, b.y});
            for (size_t k = 0; k < net.size() && net.size() < 12000; ++k) {
                static const int8_t way[20][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}, {1, 1}, {1, -1}, {-1, 1}, {-1, -1}, {2, 0}, {-2, 0}, {0, 2}, {0, -2}, {1, 2}, {2, 1}, {-1, 2}, {2, -1}, {1, -2}, {-2, 1}, {-1, -2}, {-2, -1}};
                const Node N = net[k]; const float tol = .28f * std::min(std::hypot(N.ax, N.ay), std::hypot(N.bx, N.by));
                for (const auto& w : way) {
                    const int i = N.i + w[0], j = N.j + w[1]; if (std::abs(i) > 199 || std::abs(j) > 199) continue; const int at = (i + 200) * 401 + j + 200; if (taken[at]) continue;
                    const float x = dots[N.dot].x + w[0] * N.ax + w[1] * N.bx, y = dots[N.dot].y + w[0] * N.ay + w[1] * N.by; int best = -1; float off = tol;
                    nearby(x, y, tol, [&](int t) { const float o = std::hypot(dots[t].x - x, dots[t].y - y); if (o < off && like(S, dots[t])) { off = o; best = t; } }); if (best < 0) continue;
                    taken[at] = 1; Node M = N; M.dot = best; M.i = i; M.j = j; const float g = .3f / (w[0] * w[0] + w[1] * w[1]), ex = dots[best].x - x, ey = dots[best].y - y;
                    M.ax += g * w[0] * ex; M.ay += g * w[0] * ey; M.bx += g * w[1] * ex; M.by += g * w[1] * ey; net.push_back(M);
                }
            }
            for (const Node& k : net) ++tries[k.dot];
            if (net.size() < 14) continue;
            // --- projective map from grid to image by least squares; columns c = i + j, rows r = i - j ---
            int c0 = 999, c1 = -999, r0 = 999, r1 = -999; for (const Node& k : net) { const int c = k.i + k.j, r = k.i - k.j; c0 = std::min(c0, c); c1 = std::max(c1, c); r0 = std::min(r0, r); r1 = std::max(r1, r); }
            if (c1 - c0 < 4 || r1 - r0 < 4 || c1 - c0 > 199 || r1 - r0 > 199) continue;
            const float full = float(net.size()) / (.5f * (c1 - c0 + 1) * (r1 - r0 + 1)); if (full < .3f) continue;
            const double mc = .5 * (c0 + c1), mr = .5 * (r0 + r1), sc = 2. / std::max(c1 - c0, r1 - r0), ox = S.x, oy = S.y; double H[8] = {}; bool fit = true;
            for (int pass = 0; pass < 2 && fit; ++pass) {
                double M[8][9] = {}; const double lim = .3 * .7 * std::hypot(a.x, a.y);
                for (const Node& k : net) {
                    const double u = (k.i + k.j - mc) * sc, t = (k.i - k.j - mr) * sc, x = dots[k.dot].x - ox, y = dots[k.dot].y - oy;
                    if (pass) { const double z = H[6] * u + H[7] * t + 1; if (std::hypot((H[0] * u + H[1] * t + H[2]) / z - x, (H[3] * u + H[4] * t + H[5]) / z - y) > lim) continue; }
                    const double A[2][9] = {{u, t, 1, 0, 0, 0, -u * x, -t * x, x}, {0, 0, 0, u, t, 1, -u * y, -t * y, y}}; for (const auto& e : A) for (int i = 0; i < 8; ++i) for (int j = 0; j < 9; ++j) M[i][j] += e[i] * e[j];
                }
                for (int i = 0; i < 8 && fit; ++i) { int g = i; for (int k = i + 1; k < 8; ++k) if (std::fabs(M[k][i]) > std::fabs(M[g][i])) g = k; std::swap(M[i], M[g]); if (std::fabs(M[i][i]) < 1e-9) { fit = false; break; } for (int k = 0; k < 8; ++k) if (k != i) { const double f = M[k][i] / M[i][i]; for (int j = i; j < 9; ++j) M[k][j] -= f * M[i][j]; } }
                if (fit) for (int i = 0; i < 8; ++i) H[i] = M[i][8] / M[i][i];
            }
            if (!fit) continue;
            auto place = [&](double c, double r, float& x, float& y) { const double u = (c - mc) * sc, t = (r - mr) * sc, z = 1 / (H[6] * u + H[7] * t + 1); x = float((H[0] * u + H[1] * t + H[2]) * z + ox); y = float((H[3] * u + H[4] * t + H[5]) * z + oy); };
            // --- a place carries a dot if it is darker than the four places beside it, which are always empty ---
            constexpr int E = 2; const int gw = c1 - c0 + 1 + 2 * E, gh = r1 - r0 + 1 + 2 * E; const GrayImage& img = image(); const float sg = S.inverse ? -1.f : 1.f, w0 = .3f * S.r;
            std::vector<float> g(gw * gh), dark; std::vector<uint8_t> dot(gw * gh); for (int y = 0; y < gh; ++y) for (int x = 0; x < gw; ++x) { float px, py; place(x + c0 - E, y + r0 - E, px, py); g[y * gw + x] = sg * .25f * (img.at(px - w0, py) + img.at(px + w0, py) + img.at(px, py - w0) + img.at(px, py + w0)); }
            auto even = [&](int x, int y) { return !((x + c0 - E + y + r0 - E) & 1); };
            std::vector<float> beside(gw * gh); for (int y = 1; y + 1 < gh; ++y) for (int x = 1; x + 1 < gw; ++x) if (even(x, y)) beside[y * gw + x] = .25f * (g[y * gw + x - 1] + g[y * gw + x + 1] + g[(y - 1) * gw + x] + g[(y + 1) * gw + x]);
            for (const Node& k : net) { const int at = (k.i - k.j - r0 + E) * gw + k.i + k.j - c0 + E; dark.push_back(beside[at] - g[at]); }
            std::nth_element(dark.begin(), dark.begin() + dark.size() / 2, dark.end()); const float con = dark[dark.size() / 2]; if (con < 10) continue;
            for (int y = 1; y + 1 < gh; ++y) for (int x = 1; x + 1 < gw; ++x) if (even(x, y)) dot[y * gw + x] = beside[y * gw + x] - g[y * gw + x] > .5f * con;
            // --- the outermost row or column may be missing or too much; four ways round, mirrored or not ---
            static DotCodeResult res; std::vector<uint8_t> m;
            for (int change = 0; change < 4 && !done; ++change) for (int e = 0; e < 81 && !done; ++e) {
                const int d[4] = {e % 3 - 1, e / 3 % 3 - 1, e / 9 % 3 - 1, e / 27 - 1}; if (std::abs(d[0]) + std::abs(d[1]) + std::abs(d[2]) + std::abs(d[3]) != change) continue;
                const int x0 = E + d[0], x1 = gw - 1 - E + d[1], y0 = E + d[2], y1 = gh - 1 - E + d[3], w = x1 - x0 + 1, h = y1 - y0 + 1; if (w < 5 || h < 5 || !((w + h) & 1)) continue;
                for (int o = 0; o < 8 && !done; ++o) {              // bit 0: columns reversed, 1: rows reversed, 2: rows become columns
                    const int W2 = o & 4 ? h : w, H2 = o & 4 ? w : h; auto source = [&](int x, int y, int& a, int& b) { if (o & 4) std::swap(x, y); a = o & 1 ? x1 - x : x0 + x; b = o & 2 ? y1 - y : y0 + y; };
                    int sx, sy; source(0, 0, sx, sy); if (!even(sx, sy)) continue;
                    m.assign(W2 * H2, 0); for (int y = 0; y < H2; ++y) for (int x = y & 1; x < W2; x += 2) { source(x, y, sx, sy); m[y * W2 + x] = dot[sy * gw + sx]; }
                    if (!decodeDotModules(m.data(), W2, H2, res.message)) continue;
                    done = true; res.width = W2; res.height = H2; res.inverse = S.inverse;
                    const double corner[4][2] = {{0, 0}, {1, 0}, {1, 1}, {0, 1}}; for (int k = 0; k < 4; ++k) {
                        source(int(corner[k][0]) * (W2 - 1), int(corner[k][1]) * (H2 - 1), sx, sy); const double x = sx + (sx == x0 ? -.5 : .5), y = sy + (sy == y0 ? -.5 : .5); place(x + c0 - E, y + r0 - E, res.quad[2 * k], res.quad[2 * k + 1]); }
                    const float turn = (res.quad[2] - res.quad[0]) * (res.quad[7] - res.quad[1]) - (res.quad[3] - res.quad[1]) * (res.quad[6] - res.quad[0]); res.message.mirrored = turn < 0; out.push_back(res);
                    for (const Node& k : net) tries[k.dot] = 9;
                }
            }
        }
    }
}

}  // namespace dm
