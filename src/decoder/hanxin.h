// Han Xin code: four corner patterns, each a 3 x 3 block beside two nested angles. The GPU finds them, the CPU combines
// them and reads the modules in the image.
#pragma once
#include "dm_decoder.h"
#include "gray_image.h"
#include <vector>

namespace dm {

// (x, y): centre of the block. (ux, uy): unit vector to one of its two angles; the other lies a quarter turn further.
struct HanXinCorner { float x, y, ux, uy, module; bool inverse; };
struct HanXinResult { DecodeResult message; float quad[8]; int size; bool inverse, mirrored; };

// Measures the axes of a corner found by the GPU; false if it is none.
bool alignHanXin(const GrayImage& img, HanXinCorner& c);

// Finds one code among the corners, removes its corners from the list and returns true; call again for the next one.
bool findHanXin(const GrayImage& img, std::vector<HanXinCorner>& corners, HanXinResult& out);

// size x size modules, 1 = dark. Exposed for tests.
bool decodeHanXinModules(const uint8_t* m, int size, DecodeResult& out);

}  // namespace dm
