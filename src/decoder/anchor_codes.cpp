#include "anchor_codes.h"
#include "qr_decoder.h"
#include "reed_solomon.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace dm {
namespace {

const uint8_t kRw[32] = {43, 59, 77, 99, 139, 43, 59, 77, 99, 139, 27, 43, 59, 77, 99, 139, 27, 43, 59, 77, 99, 139, 43, 59, 77, 99, 139, 43, 59, 77, 99, 139};
const uint8_t kRh[32] = {7, 7, 7, 7, 7, 9, 9, 9, 9, 9, 11, 11, 11, 11, 11, 11, 13, 13, 13, 13, 13, 13, 15, 15, 15, 15, 15, 17, 17, 17, 17, 17};
// Check words per block, blocks and data words per block of the first group, blocks of the second group (one word more).
const uint8_t kRec[2][32][4] = {
    {{7,1,6,0},{9,1,12,0},{12,1,20,0},{16,1,28,0},{24,1,44,0},{9,1,12,0},{12,1,21,0},{18,1,31,0},{24,1,42,0},{18,1,31,1},{8,1,7,0},{12,1,19,0},{16,1,31,0},{24,1,43,0},{16,1,28,1},{24,2,42,0},
     {9,1,12,0},{14,1,27,0},{22,1,38,0},{16,1,26,1},{20,1,36,1},{20,2,35,1},{18,1,33,0},{26,1,48,0},{18,1,33,1},{24,2,44,0},{24,2,42,1},{22,1,39,0},{16,2,28,0},{22,2,39,0},{20,2,33,1},{20,4,38,0}},
    {{10,1,3,0},{14,1,7,0},{22,1,10,0},{30,1,14,0},{22,2,12,0},{14,1,7,0},{22,1,11,0},{16,1,8,1},{22,2,11,0},{22,3,11,0},{10,1,5,0},{20,1,11,0},{16,1,7,1},{22,1,11,1},{30,1,14,1},{30,3,14,0},
     {14,1,7,0},{28,1,13,0},{20,2,10,0},{28,1,14,1},{26,1,11,2},{28,2,13,2},{18,1,7,1},{24,2,13,0},{24,2,10,1},{22,4,12,0},{26,1,13,4},{20,1,10,1},{30,2,14,0},{28,1,12,2},{26,4,14,0},{26,2,12,4}}};

int aztecLayers(int idx) { return idx < kAztecFull0 ? idx - kAztec0 + 1 : idx - kAztecFull0 + 1; }

Layout build(int idx) {
    Layout L; auto& f = L.fn;
    auto set = [&](int c, int r, int v) { if (c >= 0 && r >= 0 && c < L.w && r < L.h) f[r * L.w + c] = int8_t(v); };
    auto square = [&](int c, int r, int radius, int darkMask) { for (int y = -radius; y <= radius; ++y) for (int x = -radius; x <= radius; ++x) set(c + x, r + y, darkMask >> std::max(std::abs(x), std::abs(y)) & 1 ? 1 : -1); };
    if (idx < kRmqr0) {
        L.w = L.h = 11 + 2 * idx; f.assign(L.w * L.h, 0); L.ax = L.ay = 3.5f;
        for (int i = 0; i < L.w; ++i) { set(i, 0, i & 1 ? -1 : 1); set(0, i, i & 1 ? -1 : 1); }
        for (int i = 1; i < 9; ++i) { set(i, 8, 2); set(8, i, 2); }
        square(3, 3, 4, 0b01011);
    } else if (idx < kAztec0) {
        const int v = idx - kRmqr0, w = L.w = kRw[v], h = L.h = kRh[v]; f.assign(w * h, 0); L.ax = L.ay = 3.5f;
        for (int i = 0; i < w; ++i) { set(i, 0, i & 1 ? -1 : 1); set(i, h - 1, i & 1 ? -1 : 1); }
        for (int i = 0; i < h; ++i) { set(0, i, i & 1 ? -1 : 1); set(w - 1, i, i & 1 ? -1 : 1); }
        static const int pos[6][4] = {{21}, {19, 39}, {25, 51}, {23, 49, 75}, {27, 55, 83, 111}, {}}; const int k = w == 43 ? 0 : w == 59 ? 1 : w == 77 ? 2 : w == 99 ? 3 : w == 139 ? 4 : 5;
        for (int j = 0; j < 4 && pos[k][j]; ++j) {
            const int c = pos[k][j]; for (int i = 0; i < h; ++i) set(c, i, i & 1 ? -1 : 1);
            for (int y = 0; y < 3; ++y) for (int x = -1; x <= 1; ++x) { const int e = y == 1 && x == 0 ? -1 : 1; set(c + x, y, e); set(c + x, h - 1 - y, e); }
        }
        square(3, 3, 4, 0b01011);
        if (h == 7) for (int i = 0; i < 8; ++i) set(i, 6, i < 7 ? 1 : -1);
        for (int i = 0; i < 3; ++i) { set(w - 1 - i, 0, 1); set(w - 1, i, 1); if (h >= 11) set(i, h - 1, 1), set(0, h - 1 - i, 1); }
        set(w - 2, 1, -1); if (h >= 11) set(1, h - 2, -1);
        if (h == 9) { set(0, 8, 1); set(1, 8, 1); set(2, 8, 1); }
        square(w - 3, h - 3, 2, 0b101);
        for (int y = 1; y < 6; ++y) for (int x = 8; x < 11; ++x) { set(x, y, 2); set(w - 1 - x + 3, h - 1 - y, 2); }
        for (int i = 0; i < 3; ++i) { set(11, 1 + i, 2); set(w - 5 + i, h - 6, 2); }
    } else {
        const bool full = idx >= kAztecFull0; const int n = aztecLayers(idx);
        const int D = L.w = L.h = full ? 4 * n + 2 * ((2 * n + 6) / 15) + 15 : 4 * n + 11, m = D / 2, R = full ? 7 : 5; f.assign(D * D, 0); L.ax = L.ay = m + .5f;
        if (full) for (int g = m % 16; g < D; g += 16) for (int i = 0; i < D; ++i) { set(g, i, (i - m) & 1 ? -1 : 1); set(i, g, (i - m) & 1 ? -1 : 1); }
        for (int i = -R; i <= R; ++i) if (!full || i) { set(m + i, m - R, 2); set(m + i, m + R, 2); set(m - R, m + i, 2); set(m + R, m + i, 2); }
        square(m, m, R - 1, 0b1010101);
        for (int k = 0; k < 4; ++k) {  // orientation marks: 3, 2, 1 and 0 dark modules, clockwise from the top left
            static const int8_t on[4][3] = {{1, 1, 1}, {0, 1, 1}, {1, 0, 0}, {0, 0, 0}}; static const int8_t s[4][2] = {{-1, -1}, {1, -1}, {1, 1}, {-1, 1}};
            const int x = m + s[k][0] * R, y = m + s[k][1] * R; const bool side = k & 1;  // neighbours: before and after the corner, clockwise
            const int x0 = side ? x - s[k][0] : x, y0 = side ? y : y - s[k][1], x1 = side ? x : x - s[k][0], y1 = side ? y - s[k][1] : y;
            set(x0, y0, on[k][0] ? 1 : -1); set(x, y, on[k][1] ? 1 : -1); set(x1, y1, on[k][2] ? 1 : -1);
        }
    }
    const bool centred = idx >= kAztec0; const int w = L.w, h = L.h;
    for (int r = -1; r <= h; ++r) for (int c = -1; c <= w; ++c) {
        const bool out = r < 0 || c < 0 || r == h || c == w; const int e = out ? -1 : f[r * w + c]; if (e != 1 && e != -1) continue;
        if (out && centred) continue;  // Aztec has no quiet zone
        const int reach = centred ? std::max(std::abs(r - h / 2), std::abs(c - w / 2)) : std::max({r + 1, c + 1, 7});
        L.points.push_back({uint8_t(c + 1), uint8_t(r + 1), int8_t(e), uint8_t(reach)});
    }
    std::stable_sort(L.points.begin(), L.points.end(), [](auto& a, auto& b) { return a.reach < b.reach; });
    return L;
}

struct Maps { std::vector<uint16_t> m[kRmqr0 + 32]; Maps(); };
Maps::Maps() {
    for (int i = 0; i < kAztec0; ++i) {
        const Layout& L = anchorLayout(i); const int from = i < kRmqr0 ? L.w - 1 : L.w - 2; bool up = true;
        for (int x = from; x > 0; x -= 2, up = !up) for (int k = 0; k < L.h; ++k) for (int j = 0; j < 2; ++j) { const int y = up ? L.h - 1 - k : k; if (x - j >= 0 && !L.fn[y * L.w + x - j]) m[i].push_back(uint16_t(y * L.w + x - j)); }
    }
}
const Maps& maps() { static const Maps m; return m; }

float evidence(int len, int ecc, int errors, float bits) { float s = bits * ecc; for (int i = 0; i < errors; ++i) s -= bits + std::log2(float(len - i) / float(i + 1)); return s; }

bool decodeMicro(const uint8_t* z, int v, int info, int t, DecodeResult& o) {
    static const uint8_t kData[8] = {3, 5, 4, 11, 9, 16, 14, 10}, kEcc[8] = {2, 5, 6, 6, 8, 8, 10, 14}, kMask[4] = {1, 4, 6, 7};
    const int sym = info >> 2, nd = kData[sym], ne = kEcc[sym], D = 11 + 2 * v; const auto& M = maps().m[v]; const bool half = v == 0 || v == 2;
    uint8_t cw[24]; int at = 0;
    for (int i = 0; i < nd + ne; ++i) { const int nb = half && i == nd - 1 ? 4 : 8; int x = 0; for (int k = 0; k < nb; ++k, ++at) { const int p = M[at]; x = x << 1 | int((z[p] > t) != qrMasked(kMask[info & 3], p / D, p % D)); } cw[i] = uint8_t(nb == 4 ? x << 4 : x); }
    const int e = qrRsDecode(cw, nd + ne, ne); if (e < 0 || (v == 0 && e)) return false;
    static const uint8_t kMaxFix[8] = {0, 1, 2, 2, 4, 3, 5, 7}; if (e > kMaxFix[sym]) return false;  // the rest is reserved for detection
    if (half && cw[nd - 1] & 15) return false;
    static const QrModes kM[4] = {{0, {3, 0, 0, 0}, 3}, {1, {4, 3, 0, 0}, 5}, {2, {5, 4, 4, 3}, 7}, {3, {6, 5, 5, 4}, 9}};
    o.correctedCw = e; o.minSpare = ne - 2 * e; o.evidenceBits = evidence(nd + ne, ne, e, 8);
    return qrSegments(cw, nd * 8 - (half ? 4 : 0), kM[v], false, o);
}

bool decodeRmqr(const uint8_t* z, int v, int info, int t, DecodeResult& o) {
    const auto& M = maps().m[kRmqr0 + v]; const int w = kRw[v]; const uint8_t* E = kRec[info >> 5][v];
    const int ecc = E[0], nb = E[1] + E[3], total = int(M.size() / 8); uint8_t raw[300], blk[160], data[300]; int out = 0; float bits = 0;
    for (int i = 0; i < total; ++i) { int x = 0; for (int k = 0; k < 8; ++k) { const int p = M[i * 8 + k]; x = x << 1 | int((z[p] > t) != qrMasked(4, p / w, p % w)); } raw[i] = uint8_t(x); }
    o.correctedCw = 0; o.minSpare = 99;
    for (int b = 0; b < nb; ++b) {
        const int nd = E[2] + (b >= E[1]), len = nd + ecc;
        for (int i = 0; i < nd; ++i) blk[i] = raw[i < E[2] ? i * nb + b : E[2] * nb + b - E[1]];
        for (int i = 0; i < ecc; ++i) blk[nd + i] = raw[E[2] * nb + E[3] + i * nb + b];
        const int e = qrRsDecode(blk, len, ecc); if (e < 0) return false;
        o.correctedCw += e; o.minSpare = std::min(o.minSpare, ecc - 2 * e); bits += evidence(len, ecc, e, 8); std::memcpy(data + out, blk, nd); out += nd;
    }
    static const uint8_t kN[32] = {4, 5, 6, 7, 7, 5, 6, 7, 7, 8, 4, 6, 7, 7, 8, 8, 5, 6, 7, 7, 8, 8, 7, 7, 8, 8, 9, 7, 8, 8, 8, 9}, kA[32] = {3, 5, 5, 6, 6, 5, 5, 6, 6, 7, 4, 5, 6, 6, 7, 7, 5, 6, 6, 7, 7, 8, 6, 7, 7, 7, 8, 6, 7, 7, 8, 8};
    static const uint8_t kB[32] = {3, 4, 5, 5, 6, 4, 5, 5, 6, 6, 3, 5, 5, 6, 6, 7, 4, 5, 6, 6, 7, 7, 6, 6, 7, 7, 7, 6, 6, 7, 7, 8}, kK[32] = {2, 3, 4, 5, 5, 3, 4, 5, 5, 6, 2, 4, 5, 5, 6, 6, 3, 5, 5, 6, 6, 7, 5, 5, 6, 6, 7, 5, 6, 6, 6, 7};
    o.evidenceBits = bits;
    return qrSegments(data, out * 8, QrModes{3, {kN[v], kA[v], kB[v], kK[v]}, 3}, true, o);
}

bool aztecText(const std::vector<uint8_t>& b, DecodeResult& o) {
    enum { U, L, M, D, P }; int mode = U, back = -1; size_t at = 0; o.payloadLen = 0; o.isGs1 = false; o.eci = -1;
    auto left = [&] { return int(b.size() - at); };
    auto get = [&](int k) { int v = 0; while (k--) v = v << 1 | (at < b.size() ? b[at++] : 0); return v; };
    auto put = [&](int c) { if (o.payloadLen < DecodeResult::kMaxPayload) o.payload[o.payloadLen++] = char(c); };
    auto bytes = [&] { int n = get(5); if (!n) n = get(11) + 31; if (left() < 8 * n) return false; while (n--) put(get(8)); return true; };
    bool gs1 = false;
    while (left() >= (mode == D ? 4 : 5)) {
        const int now = mode, c = get(now == D ? 4 : 5); if (back >= 0) { mode = back; back = -1; }
        auto shift = [&](int to) { back = mode; mode = to; };
        if (now == P) {
            static const char s[] = "\0\r\0\0\0\0!\"#$%&'()*+,-./:;<=>?[]{}";
            if (c == 0) {
                const int k = get(3); if (k == 7) return false;
                if (!k) { if (o.payloadLen == 0) gs1 = true; else put(0x1D); }
                else { int e = 0; for (int i = 0; i < k; ++i) { const int q = get(4) - 2; if (q < 0 || q > 9) return false; e = 10 * e + q; } o.eci = e; }
            } else if (c == 31) mode = U;
            else if (c >= 2 && c <= 5) { put("\r.,:"[c - 2]); put(c == 2 ? '\n' : ' '); }
            else put(s[c]);
        } else if (now == D) { if (c == 0) shift(P); else if (c == 1) put(' '); else if (c < 12) put('0' + c - 2); else if (c == 12) put(','); else if (c == 13) put('.'); else if (c == 14) mode = U; else shift(U); }
        else if (c == 0) shift(P);
        else if (c == 31) { if (left() < 5 || !bytes()) { if (left() < 8) break; return false; } }
        else if (now == M) { if (c == 28) mode = L; else if (c == 29) mode = U; else if (c == 30) mode = P; else put(c == 1 ? ' ' : c < 15 ? c - 1 : c < 20 ? c + 12 : "@\\^_`|~\177"[c - 20]); }
        else if (c == 1) put(' ');
        else if (c < 28) put((now == U ? 'A' : 'a') + c - 2);
        else if (c == 28) { if (now == U) mode = L; else shift(U); }
        else mode = c == 29 ? M : D;
    }
    o.isGs1 = gs1; return o.payloadLen > 0;
}

bool decodeAztec(const uint8_t* z, int idx, int info, int t, DecodeResult& o) {
    const bool full = idx >= kAztecFull0; const int n = aztecLayers(idx), nd = (full ? info & 2047 : info & 63) + 1, D = anchorLayout(idx).w, base = (full ? 14 : 11) + 4 * n;
    const int size = n <= 2 ? 6 : n <= 8 ? 8 : n <= 22 ? 10 : 12, total = ((full ? 112 : 88) + 16 * n) * n, words = total / size, ecc = words - nd;
    if (ecc < 3) return false;
    std::vector<int> pos(base);
    for (int i = 0; i < base; ++i) { if (!full) { pos[i] = i; continue; } const int k = i < base / 2 ? base / 2 - 1 - i : i - base / 2, off = k + k / 15 + 1; pos[i] = i < base / 2 ? D / 2 - off : D / 2 + off; }
    std::vector<uint8_t> bit(total); int at = 0;
    for (int i = 0; i < n; ++i) {
        const int row = (n - i) * 4 + (full ? 12 : 9), lo = 2 * i, hi = base - 1 - lo;
        for (int s = 0; s < 4; ++s) for (int j = 0; j < row; ++j) for (int k = 0; k < 2; ++k) {
            const int c = s == 0 ? lo + k : s == 1 ? lo + j : s == 2 ? hi - k : hi - j, r = s == 0 ? lo + j : s == 1 ? hi - k : s == 2 ? hi - j : lo + k;
            bit[at++] = z[pos[r] * D + pos[c]] > t;
        }
    }
    std::vector<uint16_t> w(words); at = total % size; for (auto& x : w) { int v = 0; for (int k = 0; k < size; ++k) v = v << 1 | bit[at++]; x = uint16_t(v); }
    static const RsField f6(0x43, 64, 1), f8(0x12D, 256, 1), f10(0x409, 1024, 1), f12(0x1069, 4096, 1);
    const int e = (size == 6 ? f6 : size == 8 ? f8 : size == 10 ? f10 : f12).decode(w.data(), words, ecc); if (e < 0) return false;
    o.correctedCw = e; o.minSpare = ecc - 2 * e; o.evidenceBits = evidence(words, ecc, e, float(size));
    std::vector<uint8_t> b; const int all = (1 << size) - 1;
    for (int i = 0; i < nd; ++i) { const int v = w[i]; if (v == 0 || v == all) return false; const bool stuffed = v == 1 || v == all - 1; for (int k = size - 1; k >= int(stuffed); --k) b.push_back(v >> k & 1); }
    return aztecText(b, o);
}

uint64_t aztecMode(int info, bool full) {
    static const RsField f(0x13, 16, 1); const int nd = full ? 4 : 2, ne = full ? 6 : 5; uint16_t a[10] = {};
    int g[7] = {1}; for (int i = 1, r = 2; i <= ne; ++i, r = f.mul(r, 2)) for (int j = i; j >= 1; --j) g[j] ^= f.mul(g[j - 1], r);
    int d[10] = {}; for (int i = 0; i < nd; ++i) a[i] = d[i] = info >> (4 * (nd - 1 - i)) & 15;
    for (int i = 0; i < nd; ++i) { const int q = d[i]; for (int j = 0; j <= ne; ++j) d[i + j] ^= f.mul(q, g[j]); }
    uint64_t v = 0; for (int i = 0; i < nd + ne; ++i) v = v << 4 | (i < nd ? a[i] : d[i]);
    return v;
}
int bch(int data, int dataBits, int poly, int eccBits) { int r = data << eccBits; for (int i = dataBits + eccBits - 1; i >= eccBits; --i) if (r >> i & 1) r ^= poly << (i - eccBits); return data << eccBits | r; }

}  // namespace

const Layout& anchorLayout(int idx) { static const auto all = [] { std::vector<Layout> v; for (int i = 0; i < kNumLayouts; ++i) v.push_back(build(i)); return v; }(); return all[idx]; }
Format anchorFormat(int idx) { return idx < kRmqr0 ? Format::MicroQRCode : idx < kAztec0 ? Format::RMQRCode : Format::Aztec; }

uint64_t anchorInfoWord(int kind, int info) {
    return kind == 0 ? bch(info, 5, 0x537, 10) ^ 0x4445 : kind == 1 ? bch(info, 6, 0x1F25, 12) ^ 0x1FAB2 : aztecMode(info, kind == 3);
}
int anchorLayoutOf(int kind, int info) {
    static const uint8_t v[8] = {0, 1, 1, 2, 2, 3, 3, 3};
    if (kind == 0) return v[info >> 2];
    if (kind == 1) return kRmqr0 + (info & 31);
    const bool full = kind == 3; const int n = full ? (info >> 11) + 1 : (info >> 6) + 1, nd = (full ? info & 2047 : info & 63) + 1;
    const int size = n <= 2 ? 6 : n <= 8 ? 8 : n <= 22 ? 10 : 12, words = ((full ? 112 : 88) + 16 * n) * n / size;
    return nd + 3 > words ? -1 : (full ? kAztecFull0 : kAztec0) + n - 1;
}

bool decodeAnchor(const uint8_t* z, int idx, int info, int shift, float fit, DecodeResult& o) {
    const int t = 128 + shift; o.isGs1 = false; o.padValid = true; o.numPads = 0; o.eci = -1; o.erasuresUsed = 0; o.sizeIdx = -1;
    const bool ok = idx < kRmqr0 ? decodeMicro(z, idx, info, t, o) : idx < kAztec0 ? decodeRmqr(z, idx - kRmqr0, info, t, o) : decodeAztec(z, idx, info, t, o);
    if (!ok) return false;
    o.format = anchorFormat(idx);
    // The few check words of small symbols prove little, so the fixed pattern has to be all the better.
    return o.padValid && (o.evidenceBits >= 40 || (o.evidenceBits >= 24 && fit > .9f) || (o.evidenceBits >= 14 && fit > .96f));
}

}  // namespace dm
