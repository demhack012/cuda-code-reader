// Read access to the camera image for types that the CPU measures itself.
#pragma once
#include <algorithm>
#include <cstdint>

namespace dm {

struct GrayImage {
    const uint8_t* p; int w, h, pitch;
    // bilinear; (0, 0) is the corner of the first pixel, as in the GPU's textures
    float at(float x, float y) const {
        x = std::clamp(x - .5f, 0.f, float(w - 1) - .001f); y = std::clamp(y - .5f, 0.f, float(h - 1) - .001f);
        const int ix = int(x), iy = int(y); const float fx = x - ix, fy = y - iy; const uint8_t* a = p + size_t(iy) * pitch + ix; const uint8_t* b = a + pitch;
        return (a[0] * (1 - fx) + a[1] * fx) * (1 - fy) + (b[0] * (1 - fx) + b[1] * fx) * fy;
    }
};

}  // namespace dm
