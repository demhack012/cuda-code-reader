// Host-side ECC 200 decoder: sampled modules -> codewords -> RS -> message.
#pragma once
#include "gs1_parser.h"
#include "iso16022_tables.h"

#include <cstdint>
#include <string_view>

namespace dm {

enum class Format : uint8_t { DataMatrix, QRCode, Code128, EAN13, EAN8, UPCE, Code39, ITF, Code93, Codabar,
    Code11, MSI, Industrial25, Matrix25, Pharmacode,
    DataBar, DataBarLimited, DataBarExpanded,
    MicroQRCode, RMQRCode, Aztec, PDF417, MicroPDF417,
    USPostal, RoyalMail, JapanPost, AustraliaPost, MaxiCode, HanXin, DotCode, Count };  // EAN13 includes UPC-A
constexpr unsigned formatBit(Format f) { return 1u << int(f); }
constexpr unsigned kAllFormats = formatBit(Format::Count) - 1;
// Types without a dependable check of their own. Off by default, since other patterns can pass for one of them.
// Industrial25 includes 2 of 5 IATA, Matrix25 includes Data Logic. Check digits of these types stay in the text.
constexpr unsigned kWeakFormats = formatBit(Format::Code11) | formatBit(Format::MSI) | formatBit(Format::Industrial25) | formatBit(Format::Matrix25) | formatBit(Format::Pharmacode);
// Types that few places need. Off by default to save time. USPostal: POSTNET, PLANET and Intelligent Mail; RoyalMail: the
// 4-state customer code and the Dutch KIX.
constexpr unsigned kPostalFormats = formatBit(Format::USPostal) | formatBit(Format::RoyalMail) | formatBit(Format::JapanPost) | formatBit(Format::AustraliaPost);
constexpr unsigned kRareFormats = kPostalFormats | formatBit(Format::MaxiCode) | formatBit(Format::HanXin) | formatBit(Format::DotCode);
constexpr unsigned kDefaultFormats = kAllFormats & ~kWeakFormats & ~kRareFormats;
constexpr unsigned kAnchorFormats = formatBit(Format::MicroQRCode) | formatBit(Format::RMQRCode) | formatBit(Format::Aztec);
constexpr unsigned kStackedFormats = formatBit(Format::PDF417) | formatBit(Format::MicroPDF417);  // found by scan lines, too
constexpr unsigned kLinearFormats = kAllFormats & ~(formatBit(Format::DataMatrix) | formatBit(Format::QRCode) | kAnchorFormats);
inline const char* formatName(Format f) {
    static const char* n[] = {"DataMatrix", "QR Code", "Code 128", "EAN-13", "EAN-8", "UPC-E", "Code 39", "ITF", "Code 93", "Codabar",
        "Code 11", "MSI", "2 of 5 Industrial", "2 of 5 Matrix", "Pharmacode",
        "DataBar", "DataBar Limited", "DataBar Expanded",
        "Micro QR Code", "rMQR Code", "Aztec", "PDF417", "MicroPDF417",
        "US Postal", "Royal Mail", "Japan Post", "Australia Post", "MaxiCode", "Han Xin", "DotCode"};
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
    char addOn[6] = "";        // EAN/UPC: the 2 or 5 digits of an add-on symbol, if there is one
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
            case Format::Aztec: return isGs1 ? "]z1" : "]z0";
            case Format::QRCode: case Format::MicroQRCode: case Format::RMQRCode: return isGs1 ? "]Q3" : "]Q1";
            case Format::Code128: return isGs1 ? "]C1" : "]C0";
            case Format::EAN13: case Format::UPCE: return "]E0";
            case Format::EAN8: return "]E4";
            case Format::Code39: return "]A0";
            case Format::ITF: return "]I0";
            case Format::Code93: return "]G0";
            case Format::Codabar: return "]F0";
            case Format::Code11: return "]H0";
            case Format::MSI: return "]M0";
            case Format::Industrial25: return "]S0";
            case Format::DataBar: case Format::DataBarLimited: case Format::DataBarExpanded: return "]e0";
            case Format::PDF417: case Format::MicroPDF417: return "]L2";
            case Format::MaxiCode: return "]U0";
            case Format::HanXin: return "]h0";
            case Format::DotCode: return isGs1 ? "]J1" : "]J0";
            case Format::USPostal: case Format::RoyalMail: case Format::JapanPost: case Format::AustraliaPost: return "]X0";
            case Format::Matrix25: case Format::Pharmacode: return "]X0";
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

// One Reed-Solomon block of nd + ne codewords with nErased places of unknown value (for square symbols up to 26 x 26).
// known: codewords that were filled in from elsewhere (>= 0), nullptr = none; they prove nothing and must not change.
bool decodeBlock(int sizeIdx, uint8_t* cw, const uint8_t* erased, int nErased, const int16_t* known, DecodeResult& out);

// Bits of evidence left when n uncertain codewords, k of them erased, needed t corrections.
float evidence(int n, int k, int t, int ne);

// Decodes data codewords (after RS) into out.payload.
bool decodeCodewords(const uint8_t* cw, int n, DecodeResult& out);

// module index (row*cols+col in the full symbol) of each codeword bit, MSB first: [codeword*8+bit].
const uint16_t* placementMap(int sizeIdx);

void decoderWarmup();

}  // namespace dm
