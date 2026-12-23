// Linear barcodes from the edge positions of one scan line.
#pragma once
#include "dm_decoder.h"

namespace dm {

constexpr unsigned formatBit(Format f) { return 1u << int(f); }

struct LinearResult {
    static constexpr int kMaxText = 100;
    Format format;
    bool gs1 = false;
    bool inverse = false;     // light bars on dark
    char text[kMaxText];
    int len = 0;
    int first = 0, last = 0;  // edge indices of the outer edges, first < last
    float error = 0;          // largest per-character deviation, in squared modules
    std::string_view view() const { return {text, size_t(len)}; }
};

// edges: ascending positions where the scan line changes between light and dark; firstDark: dark after edges[0].
// Tries both reading directions and both polarities. Returns the number of codes found.
int decodeLinear(const float* edges, int n, bool firstDark, unsigned formats, LinearResult* out, int maxOut);

}  // namespace dm
