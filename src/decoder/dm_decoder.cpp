#include "dm_decoder.h"
#include "rs_ecc200.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace dm {
namespace {

// ISO/IEC 16022 Annex F placement, recorded as module indices instead of codewords.
class Placement {
public:
    Placement(int nrow, int ncol) : R(nrow), C(ncol), seen(size_t(nrow * ncol), 0) {
        int row = 4, col = 0;
        do {
            if (row == R && col == 0) corner1();
            if (row == R - 2 && col == 0 && C % 4) corner2();
            if (row == R - 2 && col == 0 && C % 8 == 4) corner3();
            if (row == R + 4 && col == 2 && C % 8 == 0) corner4();
            do {
                if (row < R && col >= 0 && !seen[row * C + col]) utah(row, col);
                row -= 2; col += 2;
            } while (row >= 0 && col < C);
            row += 1; col += 3;
            do {
                if (row >= 0 && col < C && !seen[row * C + col]) utah(row, col);
                row += 2; col -= 2;
            } while (row < R && col >= 0);
            row += 3; col += 1;
        } while (row < R || col < C);
    }
    std::vector<std::pair<int, int>> bits;  // (row, col) in the data matrix, 8 per codeword

private:
    void mod(int r, int c) {
        if (r < 0) { r += R; c += 4 - ((R + 4) % 8); }
        if (c < 0) { c += C; r += 4 - ((C + 4) % 8); }
        if (r >= R) r -= R;  // some DMRE sizes, ISO/IEC 21471 annex E
        seen[r * C + c] = 1;
        bits.emplace_back(r, c);
    }
    void utah(int r, int c) {
        mod(r - 2, c - 2); mod(r - 2, c - 1); mod(r - 1, c - 2); mod(r - 1, c - 1);
        mod(r - 1, c); mod(r, c - 2); mod(r, c - 1); mod(r, c);
    }
    void corner1() {
        mod(R - 1, 0); mod(R - 1, 1); mod(R - 1, 2); mod(0, C - 2);
        mod(0, C - 1); mod(1, C - 1); mod(2, C - 1); mod(3, C - 1);
    }
    void corner2() {
        mod(R - 3, 0); mod(R - 2, 0); mod(R - 1, 0); mod(0, C - 4);
        mod(0, C - 3); mod(0, C - 2); mod(0, C - 1); mod(1, C - 1);
    }
    void corner3() {
        mod(R - 3, 0); mod(R - 2, 0); mod(R - 1, 0); mod(0, C - 2);
        mod(0, C - 1); mod(1, C - 1); mod(2, C - 1); mod(3, C - 1);
    }
    void corner4() {
        mod(R - 1, 0); mod(R - 1, C - 1); mod(0, C - 3); mod(0, C - 2);
        mod(0, C - 1); mod(1, C - 3); mod(1, C - 2); mod(1, C - 1);
    }
    int R, C;
    std::vector<uint8_t> seen;
};

struct Maps {
    std::vector<uint16_t> m[kNumSizes];
    Maps() {
        for (int i = 0; i < kNumSizes; ++i) {
            const SymbolInfo& s = kSymbols[i];
            Placement p(s.regRows * s.nRegRows, s.regCols * s.nRegCols);
            for (auto [r, c] : p.bits) {
                int fr = r + 1 + 2 * (r / s.regRows), fc = c + 1 + 2 * (c / s.regCols);
                m[i].push_back(uint16_t(fr * s.cols + fc));
            }
        }
    }
};
const Maps& maps() { static const Maps m; return m; }

struct Out {
    DecodeResult& r;
    bool ok = true;
    void put(int c) {
        if (r.payloadLen < DecodeResult::kMaxPayload) r.payload[r.payloadLen++] = char(c);
        else ok = false;
    }
};

constexpr char kShift2[] = "!\"#$%&'()*+,-./:;<=>?@[\\]^_";  // values 0..26

// C40/Text segment. Returns the new read position.
int decodeC40Text(const uint8_t* cw, int i, int n, bool text, Out& o) {
    int shift = 0, upper = 0;
    while (i + 1 < n) {
        if (cw[i] == 254) return i + 1;
        int v = cw[i] * 256 + cw[i + 1] - 1;
        i += 2;
        int c[3] = {v / 1600, (v / 40) % 40, v % 40};
        if (v < 0 || c[0] >= 40) { o.ok = false; return i; }
        for (int x : c) {
            int ch = -1;
            switch (shift) {
            case 0:
                if (x < 3) { shift = x + 1; continue; }
                ch = x == 3 ? ' ' : x < 14 ? '0' + x - 4 : (text ? 'a' : 'A') + x - 14;
                break;
            case 1: if (x < 32) ch = x; break;
            case 2:
                if (x < 27) ch = kShift2[x];
                else if (x == 27) { o.put(0x1D); shift = 0; upper = 0; continue; }  // FNC1
                else if (x == 30) { upper = 128; shift = 0; continue; }
                break;
            case 3:
                if (x < 32) {
                    if (!text) ch = 96 + x;
                    else ch = x == 0 ? '`' : x <= 26 ? 'A' + x - 1 : "{|}~\x7f"[x - 27];
                }
                break;
            }
            shift = 0;
            if (ch < 0) { o.ok = false; return i; }
            o.put(ch + upper);
            upper = 0;
        }
    }
    // One trailing codeword (if any) is ASCII unless it is an explicit unlatch.
    if (i < n && cw[i] == 254) ++i;
    return i;
}

int decodeX12(const uint8_t* cw, int i, int n, Out& o) {
    while (i + 1 < n) {
        if (cw[i] == 254) return i + 1;
        int v = cw[i] * 256 + cw[i + 1] - 1;
        i += 2;
        int c[3] = {v / 1600, (v / 40) % 40, v % 40};
        if (v < 0 || c[0] >= 40) { o.ok = false; return i; }
        for (int x : c) o.put(x < 4 ? "\r*> "[x] : x < 14 ? '0' + x - 4 : 'A' + x - 14);
    }
    if (i < n && cw[i] == 254) ++i;
    return i;
}

int decodeEdifact(const uint8_t* cw, int i, int n, Out& o) {
    while (i + 2 < n) {  // fewer than 3 codewords left: remainder is ASCII
        uint32_t w = cw[i] << 16 | cw[i + 1] << 8 | cw[i + 2];
        for (int k = 0; k < 4; ++k) {
            int v = (w >> (18 - 6 * k)) & 63;
            if (v == 31) return i + std::min(k + 1, 3);  // skip the rest of the current byte
            o.put(v & 32 ? v : v | 64);
        }
        i += 3;
    }
    return i;
}

int unrandom255(int v, int pos1) { return (v - ((149 * pos1) % 255 + 1)) & 0xFF; }

int decodeBase256(const uint8_t* cw, int i, int n, Out& o) {
    if (i >= n) { o.ok = false; return i; }
    int len = unrandom255(cw[i], i + 1);
    ++i;
    if (len == 0) len = n - i;
    else if (len >= 250) {
        if (i >= n) { o.ok = false; return i; }
        len = 250 * (len - 249) + unrandom255(cw[i], i + 1);
        ++i;
    }
    if (i + len > n) { o.ok = false; return n; }
    for (int e = i + len; i < e; ++i) o.put(unrandom255(cw[i], i + 1));
    return i;
}

int parseEci(const uint8_t* cw, int& i, int n) {
    if (i >= n) return -1;
    int a = cw[i++];
    if (a >= 1 && a <= 127) return a - 1;
    if (a < 128 || a > 207 || i >= n) return -1;
    int b = cw[i++];
    if (b < 1 || b > 254) return -1;
    if (a <= 191) return (a - 128) * 254 + b - 1 + 127;
    if (i >= n) return -1;
    int c = cw[i++];
    if (c < 1 || c > 254) return -1;
    int v = (a - 192) * 64516 + (b - 1) * 254 + c - 1 + 16383;
    return v <= 999999 ? v : -1;
}

}  // namespace

const uint16_t* placementMap(int sizeIdx) { return maps().m[sizeIdx].data(); }

void decoderWarmup() { maps(); rsWarmup(); }

bool decodeCodewords(const uint8_t* cw, int n, DecodeResult& r) {
    r.payloadLen = 0;
    r.isGs1 = false;
    r.padValid = true;
    r.numPads = 0;
    r.eci = -1;
    Out o{r};
    int i = 0, upper = 0, fnc1Pos = 0;
    bool macro = false;
    if (n > 4 && cw[0] == 233) { i = 4; fnc1Pos = 4; }  // structured append header
    if (cw[0] == 234) { i = 1; fnc1Pos = 1; }
    while (i < n && o.ok) {
        int c = cw[i++];
        if (upper && !(c >= 1 && c <= 128)) return false;
        if (c >= 1 && c <= 128) { o.put(c - 1 + upper); upper = 0; continue; }
        if (c >= 130 && c <= 229) { o.put('0' + (c - 130) / 10); o.put('0' + (c - 130) % 10); continue; }
        switch (c) {
        case 129:
            for (int p = i; p < n; ++p) {  // 253-state randomised padding (Annex B.1)
                int v = 129 + (149 * (p + 1)) % 253 + 1;
                if (v > 254) v -= 254;
                r.padValid &= cw[p] == v;
            }
            r.numPads = n - i + 1;
            i = n;
            break;
        case 230: i = decodeC40Text(cw, i, n, false, o); break;
        case 231: i = decodeBase256(cw, i, n, o); break;
        case 232:
            if (i - 1 == fnc1Pos) r.isGs1 = true;
            else o.put(0x1D);
            break;
        case 235: upper = 128; break;
        case 236: case 237:
            if (i != 1) return false;
            for (char ch : {'[', ')', '>', '\x1E', '0', char('5' + c - 236), '\x1D'}) o.put(ch);
            macro = true;
            break;
        case 238: i = decodeX12(cw, i, n, o); break;
        case 239: i = decodeC40Text(cw, i, n, true, o); break;
        case 240: i = decodeEdifact(cw, i, n, o); break;
        case 241:
            r.eci = parseEci(cw, i, n);
            if (r.eci < 0) return false;
            break;
        case 254:
            if (i == n) break;  // some encoders emit a redundant final unlatch
            return false;
        default: return false;
        }
    }
    if (macro) { o.put(0x1E); o.put(0x04); }
    return o.ok && !upper && r.payloadLen > 0;
}

float evidence(int n, int k, int t, int ne) {
    float bits = 8.f * (ne - k);
    for (int i = 0; i < t; ++i) bits -= 8.f + std::log2(float(n - k - i) / float(i + 1));
    return bits;
}

bool decodeBlock(int sizeIdx, uint8_t* cw, const uint8_t* erased, int nErased, const int16_t* known, DecodeResult& out) {
    const SymbolInfo& si = kSymbols[sizeIdx]; const int n = si.dataCw + si.eccCw;
    if (si.blocks != 1) return false;
    uint8_t orig[kMaxBlockLen]; bool isEr[kMaxBlockLen] = {}; int unsure = 0, outside = 0;
    std::copy(cw, cw + n, orig);
    for (int i = 0; i < nErased; ++i) isEr[erased[i]] = true;
    if (rsDecode(cw, n, si.eccCw, erased, nErased) < 0) return false;
    out.correctedCw = 0;
    for (int i = 0; i < n; ++i) {
        const bool changed = cw[i] != orig[i]; out.correctedCw += changed;
        if (known && known[i] >= 0) { if (changed) return false; continue; }
        ++unsure; outside += changed && !isEr[i];
    }
    out.sizeIdx = sizeIdx; out.mirrored = false; out.erasuresUsed = nErased; out.minSpare = si.eccCw - nErased - 2 * outside;
    out.evidenceBits = evidence(unsure, nErased, outside, si.eccCw);
    return decodeCodewords(cw, si.dataCw, out) && out.padValid;
}

bool decodeModules(int sizeIdx, const uint8_t* mod, const uint8_t* conf, bool transpose,
                   DecodeScratch& s, DecodeResult& out) {
    const SymbolInfo& si = kSymbols[sizeIdx];
    const uint16_t* map = placementMap(sizeIdx);
    const int rows = si.rows, cols = si.cols;
    if (transpose && rows != cols) return false;
    // Mirroring swaps the two L arms: (r, c) -> (N-1-c, N-1-r) keeps L-corner bottom-left.
    auto at = [&](int m) {
        if (!transpose) return m;
        int r = m / cols, c = m % cols;
        return (cols - 1 - c) * cols + (cols - 1 - r);
    };
    auto codeword = [&](int k) {
        const uint16_t* m = map + k * 8; int v = 0;
        if (!transpose) for (int b = 0; b < 8; ++b) v = v << 1 | (mod[m[b]] != 0);
        else for (int b = 0; b < 8; ++b) v = v << 1 | (mod[at(m[b])] != 0);
        return uint8_t(v);
    };
    auto confidence = [&](int k) { uint8_t c = 255; for (int b = 0; b < 8; ++b) c = std::min(c, conf[at(map[k * 8 + b])]); return c; };

    const int nb = si.blocks, ne = si.eccPerBlock;
    // 144x144 exists in two ECC interleavings: ISO (restarts at block 0) and the widespread
    // "de facto" one (continues from the short data blocks). Both are accepted.
    for (int variant = 0; variant < (sizeIdx == kSize144 ? 2 : 1); ++variant) {
        out.correctedCw = out.erasuresUsed = 0;
        out.minSpare = 255;
        out.evidenceBits = 0;
        bool ok = true;
        for (int b = 0; b < nb && ok; ++b) {  // a hopeless grid is given up after its first block
            uint8_t blk[kMaxBlockLen], orig[kMaxBlockLen], order[kMaxBlockLen];
            int idx[kMaxBlockLen], nd = 0, len;
            for (int k = b; k < si.dataCw; k += nb) idx[nd++] = k;
            len = nd;
            for (int k = variant ? (b - si.dataCw % nb + nb) % nb : b; k < si.eccCw; k += nb) idx[len++] = si.dataCw + k;
            for (int i = 0; i < len; ++i) orig[i] = blk[i] = codeword(idx[i]);
            // With confidences the caller has already tried the plain decode.
            int e = conf && nb == 1 ? -1 : rsDecode(blk, len, ne), used = 0;
            if (e < 0 && conf) {
                uint8_t bc[kMaxBlockLen];
                for (int i = 0; i < len; ++i) { order[i] = uint8_t(i); bc[i] = confidence(idx[i]); }
                std::sort(order, order + len, [&](int a, int c) { return bc[a] != bc[c] ? bc[a] < bc[c] : a < c; });
                // Keep a quarter of the check codewords spare. With only two left most random blocks
                // "decode", which proves nothing and drags hopeless multi-block grids to the end.
                for (int k : {ne / 4, ne / 2, 3 * ne / 4}) {
                    if (k <= used || 8 * (ne - k) * nb < 30) continue;
                    used = k;
                    e = rsDecode(blk, len, ne, order, used);
                    if (e >= 0) break;
                }
            }
            if (e < 0) { ok = false; break; }
            int outside = e;
            if (used) {  // changes outside the erasure list count as full errors
                bool isEr[kMaxBlockLen] = {};
                for (int i = 0; i < used; ++i) isEr[order[i]] = true;
                outside = 0;
                for (int i = 0; i < len; ++i) outside += orig[i] != blk[i] && !isEr[i];
            }
            out.minSpare = std::min(out.minSpare, ne - used - 2 * outside);
            // Random data matches some codeword within t free errors with probability
            // C(N,t) * 255^t / 256^(nEcc - erasures).
            float bits = 8.f * (ne - used);
            for (int i = 0; i < outside; ++i) bits -= 8.f + std::log2(float(len - used - i) / float(i + 1));
            out.evidenceBits += bits;
            out.correctedCw += e;
            out.erasuresUsed += used;
            for (int i = 0; i < nd; ++i) s.data[idx[i]] = blk[i];
        }
        if (!ok) continue;
        out.sizeIdx = sizeIdx;
        out.mirrored = transpose;
        if (!decodeCodewords(s.data, si.dataCw, out)) return false;
        if (out.padValid) out.evidenceBits += 8.f * out.numPads;
        return true;
    }
    return false;
}

}  // namespace dm
