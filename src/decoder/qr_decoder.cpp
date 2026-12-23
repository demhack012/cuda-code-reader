#include "qr_decoder.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <vector>

namespace dm {
namespace {

struct Gf {
    uint8_t exp[512], log[256];
    constexpr Gf() : exp{}, log{} {
        int x = 1;
        for (int i = 0; i < 255; ++i) { exp[i] = exp[i + 255] = uint8_t(x); log[x] = uint8_t(i); x <<= 1; if (x & 256) x ^= 0x11D; }
    }
};
constexpr Gf gf;
inline uint8_t mul(uint8_t a, uint8_t b) { return a && b ? gf.exp[gf.log[a] + gf.log[b]] : 0; }

constexpr int8_t kEcc[4][40] = {  // check codewords per block, levels L M Q H
    {7,10,15,20,26,18,20,24,30,18,20,24,26,30,22,24,28,30,28,28,28,28,30,30,26,28,30,30,30,30,30,30,30,30,30,30,30,30,30,30},
    {10,16,26,18,24,16,18,22,22,26,30,22,22,24,24,28,28,26,26,26,26,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28,28},
    {13,22,18,26,18,24,18,22,20,24,28,26,24,20,30,24,28,28,26,30,28,30,30,30,30,28,30,30,30,30,30,30,30,30,30,30,30,30,30,30},
    {17,28,22,16,22,28,26,26,24,28,24,28,22,24,24,30,28,28,26,28,30,24,30,30,30,30,30,30,30,30,30,30,30,30,30,30,30,30,30,30}};
constexpr int8_t kBlocks[4][40] = {
    {1,1,1,1,1,2,2,2,2,4,4,4,4,4,6,6,6,6,7,8,8,9,9,10,12,12,12,13,14,15,16,17,18,19,19,20,21,22,24,25},
    {1,1,1,2,2,4,4,4,5,5,5,8,9,9,10,10,11,13,14,16,17,17,18,20,21,23,25,26,28,29,31,33,35,37,38,40,43,45,47,49},
    {1,1,2,2,4,4,6,6,8,8,8,10,12,16,12,17,16,18,21,20,23,23,25,27,29,34,34,35,38,40,43,45,48,51,53,56,59,62,65,68},
    {1,1,2,4,4,4,5,6,8,8,11,11,16,16,18,16,19,21,25,25,25,34,30,32,35,37,40,42,45,48,51,54,57,60,63,66,70,74,77,81}};

// Division table per generator: remainder update in 4 words.
struct RsTable {
    alignas(32) uint8_t row[31][256][32] = {};
    RsTable() {
        for (int n = 2; n <= 30; ++n) {
            uint8_t g[31] = {1};
            for (int i = 0; i < n; ++i) for (int j = i + 1; j >= 1; --j) g[j] ^= mul(g[j - 1], gf.exp[i]);
            for (int f = 0; f < 256; ++f) for (int j = 0; j < n; ++j) row[n][f][j] = mul(uint8_t(f), g[j + 1]);
        }
    }
};
const RsTable& rsTable() { static const RsTable t; return t; }

// Order of the data bits: module index (row*dim+col) for every codeword bit, plus the mask-relevant position.
struct Map { std::vector<uint16_t> bit; int codewords = 0; };
struct Maps {
    Map v[41];
    Maps() {
        for (int ver = 1; ver <= 40; ++ver) {
            const int D = qrDim(ver); std::vector<uint8_t> fn(D * D, 0);
            auto rect = [&](int r, int c, int h, int w) { for (int y = std::max(r, 0); y < std::min(r + h, D); ++y) for (int x = std::max(c, 0); x < std::min(c + w, D); ++x) fn[y * D + x] = 1; };
            rect(0, 0, 9, 9); rect(0, D - 8, 9, 8); rect(D - 8, 0, 8, 9);
            rect(6, 0, 1, D); rect(0, 6, D, 1);
            const int n = qrAlignCount(ver);
            for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) if (!qrAlignSkip(n, i, j)) rect(qrAlignPos(ver, i) - 2, qrAlignPos(ver, j) - 2, 5, 5);
            if (ver >= 7) { rect(0, D - 11, 6, 3); rect(D - 11, 0, 3, 6); }
            for (int right = D - 1; right >= 1; right -= 2) {
                if (right == 6) right = 5;
                const bool up = ((right + 1) & 2) == 0;
                for (int k = 0; k < D; ++k) for (int j = 0; j < 2; ++j) { const int y = up ? D - 1 - k : k, x = right - j; if (!fn[y * D + x]) v[ver].bit.push_back(uint16_t(y * D + x)); }
            }
            v[ver].codewords = int(v[ver].bit.size() / 8);
        }
    }
};
const Maps& maps() { static const Maps m; return m; }

inline bool masked(int m, int r, int c) {
    switch (m) {
        case 0: return (r + c) % 2 == 0;  case 1: return r % 2 == 0;  case 2: return c % 3 == 0;  case 3: return (r + c) % 3 == 0;
        case 4: return (r / 2 + c / 3) % 2 == 0;  case 5: return r * c % 2 + r * c % 3 == 0;  case 6: return (r * c % 2 + r * c % 3) % 2 == 0;
        default: return ((r + c) % 2 + r * c % 3) % 2 == 0;
    }
}

int formatWord(int data) { int r = data; for (int i = 0; i < 10; ++i) r = r << 1 ^ (r >> 9) * 0x537; return (data << 10 | r) ^ 0x5412; }

struct Bits {
    const uint8_t* d; int bits, at = 0;
    int left() const { return bits - at; }
    int get(int k) { int v = 0; for (; k > 0; --k, ++at) v = v << 1 | (at < bits ? d[at >> 3] >> (7 - (at & 7)) & 1 : 0); return v; }
};

// One segment of c characters. mode: 1 numeric, 2 alphanumeric, 4 bytes, 8 kanji.
bool segment(Bits& b, int mode, int c, bool fnc1, DecodeResult& o) {
    static const char kAn[] = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ $%*+-./:";
    auto put = [&](int c) { if (o.payloadLen < DecodeResult::kMaxPayload) o.payload[o.payloadLen++] = char(c); };
    if (mode == 1) {
        if (b.left() < c / 3 * 10 + (c % 3 ? c % 3 * 3 + 1 : 0)) return false;
        for (; c >= 3; c -= 3) { const int v = b.get(10); if (v > 999) return false; put('0' + v / 100); put('0' + v / 10 % 10); put('0' + v % 10); }
        if (c == 2) { const int v = b.get(7); if (v > 99) return false; put('0' + v / 10); put('0' + v % 10); }
        if (c == 1) { const int v = b.get(4); if (v > 9) return false; put('0' + v); }
    } else if (mode == 2) {
        if (b.left() < c / 2 * 11 + c % 2 * 6) return false;
        const int from = o.payloadLen;
        for (; c >= 2; c -= 2) { const int v = b.get(11); if (v >= 45 * 45) return false; put(kAn[v / 45]); put(kAn[v % 45]); }
        if (c) { const int v = b.get(6); if (v >= 45) return false; put(kAn[v]); }
        if (fnc1) {  // "%" separates GS1 fields, "%%" is a percent sign
            int w = from;
            for (int i = from; i < o.payloadLen; ++i) { char x = o.payload[i]; if (x == '%') { if (i + 1 < o.payloadLen && o.payload[i + 1] == '%') ++i; else x = 0x1D; } o.payload[w++] = x; }
            o.payloadLen = w;
        }
    } else if (mode == 4) { if (b.left() < 8 * c) return false; while (c--) put(b.get(8)); }
    else { if (b.left() < 13 * c) return false; while (c--) { const int v = b.get(13); int s = (v / 0xC0) << 8 | v % 0xC0; s += s < 0x1F00 ? 0x8140 : 0xC140; put(s >> 8); put(s & 255); } }
    return true;
}

bool message(const uint8_t* cw, int n, int ver, DecodeResult& o) {
    Bits b{cw, 8 * n}; const int g = ver < 10 ? 0 : ver < 27 ? 1 : 2; bool fnc1 = false;
    o.payloadLen = 0; o.isGs1 = false; o.eci = -1; o.padValid = true; o.numPads = 0;
    while (b.left() >= 4) {
        const int mode = b.get(4);
        if (mode == 0) break;
        if (mode == 5) { o.isGs1 = fnc1 = true; continue; }
        if (mode == 9) { b.get(8); fnc1 = true; continue; }
        if (mode == 3) { b.get(16); continue; }
        if (mode == 7) { int v = b.get(8); if (v >> 7 == 0) o.eci = v; else if (v >> 6 == 2) o.eci = (v & 63) << 8 | b.get(8); else if (v >> 5 == 6) o.eci = (v & 31) << 16 | b.get(16); else return false; continue; }
        if (mode != 1 && mode != 2 && mode != 4 && mode != 8) return false;
        static const int kLen[4][3] = {{10, 12, 14}, {9, 11, 13}, {8, 16, 16}, {8, 10, 12}};
        int c = b.get(kLen[mode == 1 ? 0 : mode == 2 ? 1 : mode == 4 ? 2 : 3][g]);
        if (!segment(b, mode, c, fnc1, o)) return false;
    }
    b.at = (b.at + 7) & ~7;
    for (int i = 0; b.left() >= 8; ++i) { if (b.get(8) != (i & 1 ? 0x11 : 0xEC)) o.padValid = false; ++o.numPads; }
    return o.payloadLen > 0;
}

bool decodeOriented(const uint8_t* z, int D, int t, bool mirror, DecodeResult& o) {
    const int ver = (D - 17) / 4;
    auto dark = [&](int r, int c) { return (mirror ? z[c * D + r] : z[r * D + c]) > t; };
    int f1 = 0, f2 = 0;  // two copies of the format information, most significant bit first
    static const int kR[15] = {8, 8, 8, 8, 8, 8, 8, 8, 7, 5, 4, 3, 2, 1, 0}, kC[15] = {0, 1, 2, 3, 4, 5, 7, 8, 8, 8, 8, 8, 8, 8, 8};
    for (int i = 0; i < 15; ++i) { f1 = f1 << 1 | int(dark(kR[i], kC[i])); f2 = f2 << 1 | int(i < 7 ? dark(D - 1 - i, 8) : dark(8, D - 15 + i)); }
    int best = 99, fmt = 0;
    for (int k = 0; k < 32; ++k) { static const auto W = [] { struct { int w[32]; } x{}; for (int i = 0; i < 32; ++i) x.w[i] = formatWord(i); return x; }();
        const int d = std::min(std::popcount(unsigned(f1 ^ W.w[k])), std::popcount(unsigned(f2 ^ W.w[k]))); if (d < best) best = d, fmt = k; }
    if (best > 3) return false;
    static const int kLevel[4] = {1, 0, 3, 2};
    const int lv = kLevel[fmt >> 3], mask = fmt & 7, ecc = kEcc[lv][ver - 1], nb = kBlocks[lv][ver - 1];
    const Map& M = maps().v[ver]; const int total = M.codewords;
    static thread_local uint8_t raw[3720], blk[160], data[3720];
    for (int i = 0; i < total; ++i) {
        int v = 0; for (int k = 0; k < 8; ++k) { const int p = M.bit[i * 8 + k], r = p / D, c = p % D; v = v << 1 | int(dark(r, c) != masked(mask, r, c)); }
        raw[i] = uint8_t(v);
    }
    const int shortLen = total / nb, nShort = nb - total % nb, dShort = shortLen - ecc; int out = 0; float bits = 0; o.correctedCw = 0; o.minSpare = 99;
    for (int b = 0; b < nb; ++b) {
        const int nd = dShort + (b >= nShort), len = nd + ecc;
        for (int i = 0; i < nd; ++i) blk[i] = raw[i < dShort ? i * nb + b : dShort * nb + b - nShort];
        for (int i = 0; i < ecc; ++i) blk[nd + i] = raw[total - ecc * nb + i * nb + b];
        const int e = qrRsDecode(blk, len, ecc);
        if (e < 0) return false;
        o.correctedCw += e; o.minSpare = std::min(o.minSpare, ecc - 2 * e);
        bits += 8.f * ecc; for (int i = 0; i < e; ++i) bits -= 8.f + std::log2(float(len - i) / float(i + 1));
        std::memcpy(data + out, blk, nd); out += nd;
    }
    o.format = Format::QRCode; o.sizeIdx = -1; o.mirrored = mirror; o.erasuresUsed = 0; o.evidenceBits = bits;
    return message(data, out, ver, o);
}

}  // namespace

int qrRsDecode(uint8_t* a, int len, int n) {
    alignas(32) uint8_t reg[160 + 64] = {};
    const auto& T = rsTable().row[n]; uint8_t* r = reg;
    for (int i = 0; i < len - n; ++i, ++r) {
        const uint8_t* row = T[a[i] ^ r[0]];
        for (int j = 0; j < 32; j += 8) { uint64_t x, y; std::memcpy(&x, r + 1 + j, 8); std::memcpy(&y, row + j, 8); x ^= y; std::memcpy(r + 1 + j, &x, 8); }
    }
    uint8_t any = 0; for (int i = 0; i < n; ++i) any |= (r[i] ^= a[len - n + i]);
    if (!any) return 0;
    uint8_t S[30], C[32] = {1}, B[32] = {1}, W[32];
    for (int i = 0; i < n; ++i) { uint8_t s = 0; for (int j = 0; j < n; ++j) s = uint8_t(mul(s, gf.exp[i]) ^ r[j]); S[i] = s; }
    int L = 0, m = 1; uint8_t bb = 1;
    for (int k = 0; k < n; ++k) {
        uint8_t d = S[k]; for (int i = 1; i <= L; ++i) d ^= mul(C[i], S[k - i]);
        if (!d) { ++m; continue; }
        const uint8_t q = mul(d, gf.exp[255 - gf.log[bb]]);
        std::memcpy(W, C, 32);
        for (int i = 0; i + m < 32; ++i) C[i + m] ^= mul(q, B[i]);
        if (2 * L <= k) { L = k + 1 - L; std::memcpy(B, W, 32); bb = d; m = 1; } else ++m;
    }
    if (2 * L > n) return -1;
    uint8_t om[30] = {}; for (int i = 0; i < L; ++i) for (int j = 0; j <= i; ++j) om[i] ^= mul(C[j], S[i - j]);
    int found = 0; int pos[16]; uint8_t val[16];
    for (int p = 0; p < len && found <= L; ++p) {  // X = alpha^(len-1-p)
        const int x = (255 - (len - 1 - p) % 255) % 255; uint8_t v = 0; for (int i = L; i >= 0; --i) v = uint8_t(mul(v, gf.exp[x]) ^ C[i]);
        if (v) continue;
        if (found == L) return -1;
        uint8_t num = 0, den = 0; for (int i = L - 1; i >= 0; --i) num = uint8_t(mul(num, gf.exp[x]) ^ om[i]);
        for (int i = 1; i <= L; i += 2) den ^= mul(C[i], gf.exp[(i - 1) * x % 255]);
        if (!den) return -1;
        pos[found] = p; val[found++] = mul(mul(num, gf.exp[255 - gf.log[den]]), gf.exp[(255 - x) % 255]);
    }
    if (found != L) return -1;
    for (int i = 0; i < L; ++i) a[pos[i]] ^= val[i];
    return L;
}

bool decodeQr(const uint8_t* soft, int dim, int shift, DecodeResult& out) {
    if (dim < 21 || dim > kQrMaxDim || (dim & 3) != 1) return false;
    return decodeOriented(soft, dim, 128 + shift, false, out) || decodeOriented(soft, dim, 128 + shift, true, out);
}
bool qrMasked(int m, int r, int c) { return masked(m, r, c); }
bool qrSegments(const uint8_t* cw, int bits, const QrModes& q, bool rmqr, DecodeResult& o) {
    Bits b{cw, bits}; bool fnc1 = false; o.payloadLen = 0; o.isGs1 = false; o.eci = -1; o.padValid = true; o.numPads = 0;
    for (;;) {
        if (b.left() < q.terminator) { while (b.left()) if (b.get(1)) return false; return o.payloadLen > 0; }
        const int from = b.at; int m = b.get(q.modeBits);
        if (rmqr) {
            if (m == 0) break;
            if (m == 5) { o.isGs1 = fnc1 = true; continue; }
            if (m == 6) { b.get(8); fnc1 = true; continue; }
            if (m == 7) { const int v = b.get(8); if (v >> 7 == 0) o.eci = v; else if (v >> 6 == 2) o.eci = (v & 63) << 8 | b.get(8); else if (v >> 5 == 6) o.eci = (v & 31) << 16 | b.get(16); else return false; continue; }
            --m;
        }
        if (!q.count[m]) return false;
        const int c = b.get(q.count[m]);
        if (c == 0) { if (rmqr || m) return false; b.at = from; if (b.get(q.terminator)) return false; break; }
        if (!segment(b, 1 << m, c, fnc1, o)) return false;
    }
    b.at = (b.at + 7) & ~7;
    for (int i = 0; b.left() >= 8; ++i) { if (b.get(8) != (i & 1 ? 0x11 : 0xEC)) o.padValid = false; ++o.numPads; }
    return o.payloadLen > 0;
}
void qrWarmup() { rsTable(); maps(); }

}  // namespace dm
