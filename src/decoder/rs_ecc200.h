// Reed-Solomon over GF(256), p(x)=0x12D, alpha=2, roots alpha^1..alpha^n (ECC 200).
#pragma once
#include <cstdint>

namespace dm {

// Corrects a systematic block in place (highest-degree coefficient first; len = data + nEcc).
// erasures: positions (0-based from block start) known to be unreliable.
// Returns the number of corrected codewords, or -1 if uncorrectable.
int rsDecode(uint8_t* block, int len, int nEcc, const uint8_t* erasures = nullptr, int nErasures = 0);

// Scalar reference implementation of rsDecode (used without AVX2 and as a cross-check in the tests).
int rsDecodeScalar(uint8_t* block, int len, int nEcc, const uint8_t* erasures = nullptr, int nErasures = 0);

// Computes nEcc check codewords for data.
void rsEncode(const uint8_t* data, int nData, int nEcc, uint8_t* ecc);

// Builds LUTs up front so the first frame does not pay for them.
void rsWarmup();

}  // namespace dm
