/* Test-only wrapper around the Zint library bundled with zxing-cpp: draws reference symbols for every type. */
#include "zint.h"
#include <string.h>
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif
/* Writes one byte per module (1 = dark), row by row, and the height of every row in modules. mode: zint input_mode.
   opt: option_1..3 (0 = default for option_2 and 3, -1 for option_1). Returns 0, or a zint error code. */
API int zintref_encode(int symbology, int mode, int opt1, int opt2, int opt3, const unsigned char* data, int len,
                       unsigned char* out, int cap, int* rows, int* cols, float* rowHeight, char* error) {
    struct zint_symbol* s = ZBarcode_Create(); int r, x, y;
    s->symbology = symbology; s->input_mode = mode; s->option_1 = opt1; s->option_2 = opt2; if (opt3) s->option_3 = opt3;
    if (symbology == 57 && (opt1 == 2 || opt1 == 3)) { /* MaxiCode: the primary message comes first, up to a line feed */
        const unsigned char* e = memchr(data, '\n', len); const int n = e ? (int)(e - data) : 0;
        memcpy(s->primary, data, n); s->primary[n] = 0; data += n + 1; len -= n + 1;
    }
    r = ZBarcode_Encode(s, data, len);
    if (error) { strncpy(error, s->errtxt, 99); error[99] = 0; }
    if (r < ZINT_ERROR && s->rows * s->width <= cap) {
        for (y = 0; y < s->rows; ++y) {
            rowHeight[y] = s->row_height[y];
            for (x = 0; x < s->width; ++x) out[y * s->width + x] = (unsigned char)(s->encoded_data[y][x >> 3] >> (x & 7) & 1);
        }
        *rows = s->rows; *cols = s->width; r = 0;
    } else if (r < ZINT_ERROR) r = 99;
    ZBarcode_Delete(s);
    return r;
}
