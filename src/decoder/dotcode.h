// DotCode: round dots on every other place of a grid, no finder pattern. The GPU lists isolated dots, the CPU finds the
// grid they lie on.
#pragma once
#include "dm_decoder.h"
#include "gray_image.h"
#include <functional>
#include <vector>

namespace dm {

struct Dot { float x, y, r; bool inverse; };
struct DotCodeResult { DecodeResult message; float quad[8]; int width, height; bool inverse; };
void findDotCodes(const std::function<const GrayImage&()>& image, const std::vector<Dot>& dots, std::vector<DotCodeResult>& out);

// w x h places, 1 = dot, upright (place 0, 0 carries a dot or could). Exposed for tests.
bool decodeDotModules(const uint8_t* m, int w, int h, DecodeResult& out);

}  // namespace dm
