// QR Code: sampled modules -> codewords -> Reed-Solomon -> message.
#pragma once
#include "dm_decoder.h"
#include "qr_tables.h"

namespace dm {

// soft: dim*dim samples, row-major, 128 = threshold, larger = darker. shift moves the threshold.
// Also tries the mirror image. out.evidenceBits says how unlikely the result is for random modules.
bool decodeQr(const uint8_t* soft, int dim, int shift, DecodeResult& out);

// Reed-Solomon over GF(256) with p(x)=0x11D and roots alpha^0..alpha^(n-1). Returns corrections or -1.
int qrRsDecode(uint8_t* block, int len, int nEcc);

bool qrMasked(int mask, int r, int c);

// Mode bits, count lengths (numeric, alphanumeric, byte, kanji) and terminator length of Micro QR and rMQR.
struct QrModes { int modeBits; uint8_t count[4]; int terminator; };
bool qrSegments(const uint8_t* cw, int bits, const QrModes& m, bool rmqr, DecodeResult& out);

void qrWarmup();  // builds the module maps of all versions

}  // namespace dm
