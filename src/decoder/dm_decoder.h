// Host-side ECC 200 decoder: sampled modules -> codewords -> RS -> message.
#pragma once
#include "gs1_parser.h"
#include "iso16022_tables.h"

#include <cstdint>
#include <string_view>

namespace dm {

enum class Format : uint8_t { DataMatrix, QRCode, Code128, EAN13, EAN8, UPCE, Code39, ITF, Code93, Codabar, Count };  // EAN13 includes UPC-A
constexpr unsigned formatBit(Format f) { return 1u << int(f); }
constexpr unsigned kAllFormats = formatBit(Format::Count) - 1;
constexpr unsigned kLinearFormats = kAllFormats & ~(formatBit(Format::DataMatrix) | formatBit(Format::QRCode));
inline const char* formatName(Format f) {
    static const char* n[] = {"DataMatrix", "QR Code", "Code 128", "EAN-13", "EAN-8", "UPC-E", "Code 39", "ITF", "Code 93", "Codabar"};
    static_assert(sizeof n / sizeof *n == size_t(Format::Count));
    return n[int(f)];
}

struct DecodeResult {
    static constexpr int kMaxPayload = 7120;  // the largest QR code holds 7089 digits
    Format format = Format::DataMatrix;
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
    const char* aim() const {
        switch (format) {
            case Format::QRCode: return isGs1 ? "]Q3" : "]Q1";
            case Format::Code128: return isGs1 ? "]C1" : "]C0";
            case Format::EAN13: case Format::UPCE: return "]E0";
            case Format::EAN8: return "]E4";
            case Format::Code39: return "]A0";
            case Format::ITF: return "]I0";
            case Format::Code93: return "]G0";
            case Format::Codabar: return "]F0";
            default: return isGs1 ? "]d2" : "]d1";
        }
    }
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
