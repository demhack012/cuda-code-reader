// GS1 DataBar (ISO/IEC 24724): Omnidirectional, Stacked, Limited, Expanded and Expanded Stacked.
#pragma once
#include "linear_decoder.h"
#include <vector>

namespace dm {

// One finder pattern with its one or two characters, as seen on one scan line. A symbol consists of 2 to 11 of them, which
// may be spread over several rows.
struct BarPair {
    bool expanded, inverse;
    int finder;            // 1.., negative if it is laid out right to left
    int value[2], check[2];// expanded: left and right character; otherwise outer and inner one. value -1 = missing
    int first, last;       // edges, in the reading direction of the symbol
    float module;          // in edge units
};
int findBarPairs(const float* edges, int n, bool firstDark, BarPair* out, int maxOut);

// The same pair on neighbouring lines, with its place in the image. d: unit vector in the symbol's reading direction.
struct PairSeen { BarPair p; float x, y, dx, dy, len, module, lo, hi; int votes; };
void addBarPair(std::vector<PairSeen>& all, const PairSeen& q);

struct DataBarResult { LinearResult r; float quad[8]; };
// Takes the pairs of complete symbols out of `all`.
bool assembleDataBar(std::vector<PairSeen>& all, unsigned formats, DataBarResult& out);

// DataBar Limited has no such pairs: 45 elements in one row, starting with the first bar at element k.
struct LimitedScan { int first, last; char text[17]; };
bool decodeDataBarLimited(const float* w, int n, int k, LimitedScan& out);

}  // namespace dm
