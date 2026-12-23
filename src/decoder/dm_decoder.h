// Host-side ECC 200 decoder: sampled modules -> codewords -> RS -> message.
#pragma once
#include "gs1_parser.h"
#include "iso16022_tables.h"

#include <cstdint>
#include <string_view>

namespace dm {

struct DecodeResult {
    static constexpr int kMaxPayload = 3200;
    char payload[kMaxPayload];
    int payloadLen = 0;
    int sizeIdx = -1;
    bool isGs1 = false;
    bool mirrored = false;
    bool padValid = true;      // padding codewords match the 253-state sequence
    int numPads = 0;
    int eci = -1;
    int correctedCw = 0;       // codewords changed by RS
    int erasuresUsed = 0;
    int minSpare = 0;          // min over blocks of nEcc - 2*errors - erasures
    float evidenceBits = 0;    // -log2 of the chance that random modules decode with this much repair
    std::string_view text() const { return {payload, size_t(payloadLen)}; }
    const char* aim() const { return isGs1 ? "]d2" : "]d1"; }
};

struct DecodeScratch {
    uint8_t data[kMaxCodewords];
};

// modules: rows*cols bytes, row-major, row 0 = clock row (top), column 0 = solid L arm; nonzero = dark.
// conf: optional per-module confidence (0 = ambiguous). Enables erasure decoding.
// transpose: read the grid as its mirror image (square symbols only).
bool decodeModules(int sizeIdx, const uint8_t* modules, const uint8_t* conf, bool transpose,
                   DecodeScratch& s, DecodeResult& out);

// Decodes data codewords (after RS) into out.payload.
bool decodeCodewords(const uint8_t* cw, int n, DecodeResult& out);

// module index (row*cols+col in the full symbol) of each codeword bit, MSB first: [codeword*8+bit].
const uint16_t* placementMap(int sizeIdx);

void decoderWarmup();

}  // namespace dm
