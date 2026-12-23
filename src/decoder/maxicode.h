// MaxiCode: 33 rows of hexagons around a round target. The GPU finds the target, the CPU measures the rest in the image.
#pragma once
#include "dm_decoder.h"
#include "gray_image.h"

namespace dm {

// (x, y): centre of the target, module: rough width of a hexagon, both px. quad: outline of the code.
bool decodeMaxiCode(const GrayImage& img, float x, float y, float module, bool inverse, DecodeResult& out, float* quad);

// 33 x 30 modules, 1 = dark. Exposed for tests.
bool decodeMaxiModules(const uint8_t* m, DecodeResult& out);

}  // namespace dm
