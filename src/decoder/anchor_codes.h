// Types with a single target pattern whose neighbourhood tells the symbol size: Micro QR, rMQR and Aztec.
#pragma once
#include "dm_decoder.h"
#include <vector>

namespace dm {

// Layouts: 0-3 Micro QR M1-M4, 4-35 rMQR versions 1-32, 36-39 compact Aztec 1-4 layers, 40-71 full Aztec 1-32 layers.
inline constexpr int kMicro0 = 0, kRmqr0 = 4, kAztec0 = 36, kAztecFull0 = 40, kNumLayouts = 72;
inline constexpr int kMaxLayoutModules = 151 * 151;

struct LayoutPoint { uint8_t c, r; int8_t e; uint8_t reach; };  // module + 1 (0 = one outside), e: +1 dark, -1 light; distance from the target
struct Layout {
    int w, h;
    float ax, ay;                      // centre of the target pattern
    std::vector<int8_t> fn;            // per module: 0 data, +-1 fixed dark/light, 2 format information
    std::vector<LayoutPoint> points;   // fixed modules and one module of quiet zone, nearest to the target first
};
const Layout& anchorLayout(int idx);
Format anchorFormat(int idx);

// Format information as printed. info: 5 bits for Micro QR, 6 for rMQR, 8 / 16 for Aztec.
uint64_t anchorInfoWord(int kind, int info);  // kind 0 Micro QR, 1 rMQR, 2 compact Aztec, 3 full Aztec (first module = top bit)
// Calls f(column, row) for the modules of the format information, relative to the centre for Aztec.
template <class F> void anchorInfoCells(int kind, F f) {
    if (kind == 0) { for (int i = 1; i < 9; ++i) f(i, 8); for (int i = 7; i > 0; --i) f(8, i); }
    else if (kind == 1) { for (int r = 3; r > 0; --r) f(11, r); for (int c = 10; c > 7; --c) for (int r = 5; r > 0; --r) f(c, r); }
    else { const int R = kind == 3 ? 7 : 5, n = R - 2; for (int s = 0; s < 4; ++s) for (int i = -n; i <= n; ++i) if (i || kind == 2) { if (s == 0) f(i, -R); else if (s == 1) f(R, i); else if (s == 2) f(-i, R); else f(-R, -i); } }
}
int anchorLayoutOf(int kind, int info);       // -1: no such symbol

// soft as in decodeQr. fit: share of fixed modules that read right.
bool decodeAnchor(const uint8_t* soft, int idx, int info, int shift, float fit, DecodeResult& out);

}  // namespace dm
