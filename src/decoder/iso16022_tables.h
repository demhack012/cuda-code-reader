// ISO/IEC 16022 ECC 200 symbol attributes (24 square + 6 rectangular sizes) and ISO/IEC 21471 (18 more rectangles).
#pragma once
#include <cstdint>

namespace dm {

struct SymbolInfo {
    uint8_t rows, cols;        // full symbol incl. finder/clock and alignment bars
    uint8_t regRows, regCols;  // data region size (without its 1-module border)
    uint8_t nRegRows, nRegCols;
    uint16_t dataCw, eccCw;    // totals
    uint8_t blocks, eccPerBlock;
};

#define DM_SYMBOL_TABLE                                                                   \
    {10, 10, 8, 8, 1, 1, 3, 5, 1, 5}, {12, 12, 10, 10, 1, 1, 5, 7, 1, 7},                 \
    {14, 14, 12, 12, 1, 1, 8, 10, 1, 10}, {16, 16, 14, 14, 1, 1, 12, 12, 1, 12},          \
    {18, 18, 16, 16, 1, 1, 18, 14, 1, 14}, {20, 20, 18, 18, 1, 1, 22, 18, 1, 18},         \
    {22, 22, 20, 20, 1, 1, 30, 20, 1, 20}, {24, 24, 22, 22, 1, 1, 36, 24, 1, 24},         \
    {26, 26, 24, 24, 1, 1, 44, 28, 1, 28}, {32, 32, 14, 14, 2, 2, 62, 36, 1, 36},         \
    {36, 36, 16, 16, 2, 2, 86, 42, 1, 42}, {40, 40, 18, 18, 2, 2, 114, 48, 1, 48},        \
    {44, 44, 20, 20, 2, 2, 144, 56, 1, 56}, {48, 48, 22, 22, 2, 2, 174, 68, 1, 68},       \
    {52, 52, 24, 24, 2, 2, 204, 84, 2, 42}, {64, 64, 14, 14, 4, 4, 280, 112, 2, 56},      \
    {72, 72, 16, 16, 4, 4, 368, 144, 4, 36}, {80, 80, 18, 18, 4, 4, 456, 192, 4, 48},     \
    {88, 88, 20, 20, 4, 4, 576, 224, 4, 56}, {96, 96, 22, 22, 4, 4, 696, 272, 4, 68},     \
    {104, 104, 24, 24, 4, 4, 816, 336, 6, 56}, {120, 120, 18, 18, 6, 6, 1050, 408, 6, 68},\
    {132, 132, 20, 20, 6, 6, 1304, 496, 8, 62}, {144, 144, 22, 22, 6, 6, 1558, 620, 10, 62},\
    {8, 18, 6, 16, 1, 1, 5, 7, 1, 7}, {8, 32, 6, 14, 1, 2, 10, 11, 1, 11},                \
    {12, 26, 10, 24, 1, 1, 16, 14, 1, 14}, {12, 36, 10, 16, 1, 2, 22, 18, 1, 18},         \
    {16, 36, 14, 16, 1, 2, 32, 24, 1, 24}, {16, 48, 14, 22, 1, 2, 49, 28, 1, 28}, /* from here on ISO/IEC 21471 (DMRE) */        \
    {8, 48, 6, 22, 1, 2, 18, 15, 1, 15}, {8, 64, 6, 14, 1, 4, 24, 18, 1, 18}, {8, 80, 6, 18, 1, 4, 32, 22, 1, 22}, \
    {8, 96, 6, 22, 1, 4, 38, 28, 1, 28}, {8, 120, 6, 18, 1, 6, 49, 32, 1, 32}, {8, 144, 6, 22, 1, 6, 63, 36, 1, 36}, \
    {12, 64, 10, 14, 1, 4, 43, 27, 1, 27}, {12, 88, 10, 20, 1, 4, 64, 36, 1, 36}, {16, 64, 14, 14, 1, 4, 62, 36, 1, 36}, \
    {20, 36, 18, 16, 1, 2, 44, 28, 1, 28}, {20, 44, 18, 20, 1, 2, 56, 34, 1, 34}, {20, 64, 18, 14, 1, 4, 84, 42, 1, 42}, \
    {22, 48, 20, 22, 1, 2, 72, 38, 1, 38}, {24, 48, 22, 22, 1, 2, 80, 41, 1, 41}, {24, 64, 22, 14, 1, 4, 108, 46, 1, 46}, \
    {26, 40, 24, 18, 1, 2, 70, 38, 1, 38}, {26, 48, 24, 22, 1, 2, 90, 42, 1, 42}, {26, 64, 24, 14, 1, 4, 118, 50, 1, 50}

inline constexpr int kNumSizes = 48;
inline constexpr int kNumSquare = 24;
inline constexpr int kNumRect = kNumSizes - kNumSquare;
inline constexpr int kSize144 = 23;
inline constexpr int kMaxModules = 144 * 144;
inline constexpr int kMaxCodewords = 1558 + 620;
inline constexpr int kMaxBlockLen = 255;
inline constexpr int kMaxEccPerBlock = 68;

inline constexpr SymbolInfo kSymbols[kNumSizes] = {DM_SYMBOL_TABLE};

constexpr int findSize(int rows, int cols) {
    for (int i = 0; i < kNumSizes; ++i)
        if (kSymbols[i].rows == rows && kSymbols[i].cols == cols) return i;
    return -1;
}

}  // namespace dm
