// Postal codes: evenly spaced bars of equal width whose height carries the data. A scan line finds the bars; their upper
// and lower ends are measured in the image.
#pragma once
#include "dm_decoder.h"
#include "gray_image.h"
#include <functional>

namespace dm {

// edges as in decodeLinear, at (ox, oy) + p * (dx, dy). quad: outline of the code.
// image is only asked for if there are evenly spaced bars.
bool decodePostal(const std::function<const GrayImage&()>& image, const float* edges, int n, bool firstDark, float ox, float oy, float dx, float dy, unsigned formats, DecodeResult& out, float* quad, bool& inverse);

// bars: 1 = reaches up, 2 = reaches down. twoState: only the upper ends differ (POSTNET, PLANET). A KIX
// code is valid from both ends, so its bars must come from left to right in the image; the others find their direction.
bool decodePostalBars(const uint8_t* bars, int n, bool twoState, unsigned formats, DecodeResult& out);

}  // namespace dm
