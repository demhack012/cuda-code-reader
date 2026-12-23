#pragma once
#include <cstdint>
#include <string_view>

namespace dm {

struct Gs1Element {
    char ai[5];           // NUL-terminated application identifier
    uint8_t valid;        // value satisfies length / charset / check digit / date rules
    uint16_t offset, len; // value location inside the payload
};

struct Gs1Fields {
    static constexpr int kMax = 64;
    Gs1Element el[kMax];
    int count = 0;
    bool wellFormed = false;  // whole message parsed as AIs and every element is valid
};

// payload: message without the leading FNC1; later FNC1s are 0x1D.
void parseGs1(std::string_view payload, Gs1Fields& out);
bool gs1Mod10Valid(std::string_view digits);

}  // namespace dm
