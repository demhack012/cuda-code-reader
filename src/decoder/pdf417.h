// PDF417 (ISO/IEC 15438) and MicroPDF417 (ISO/IEC 24728), put together from scan lines that each cross one or a few rows.
#pragma once
#include "dm_decoder.h"
#include <vector>

namespace dm {

// What one scan line saw of a symbol, in the reading direction of the symbol.
struct PdfLine {
    static constexpr int kMaxItems = 34;
    bool micro, inverse, fromStop;         // fromStop: columns are counted back from the stop pattern
    int variants[6], rowOf[6][2], nVar;    // MicroPDF417: sizes this line fits, with the row at the left and right side
    int n; bool hasStop;                   // items; the last one is the right row indicator if hasStop
    int16_t value[kMaxItems]; int8_t cluster[kMaxItems];  // -1: not readable
    bool along;                            // its direction was measured from the rows
    float x0, y0, x1, y1, dx, dy, module;  // outer edges of the line within the symbol, unit direction, pixels
};

// edges: ascending positions where the line changes between light and dark; position p lies at (ox, oy) + p * (dx, dy).
void addPdfLines(std::vector<PdfLine>& all, const float* edges, int n, bool firstDark, float ox, float oy, float dx, float dy, unsigned formats, int starts = 3, bool along = true);
// starts: bit 0 / 1 = codewords may start at even / odd edges

struct PdfResult { DecodeResult* message; float quad[8]; int rows, cols; bool inverse; };
// Lines of one symbol: same direction and size, their ends side by side. u, v: along the lines and across them.
struct PdfGroup { std::vector<int> lines; float vlo, vhi, ulo, uhi; bool used; };  // ends of the outermost lines
void groupPdf(const std::vector<PdfLine>& all, std::vector<PdfGroup>& groups);
// Reads one group, together with groups that only saw the stop pattern of the same symbol.
bool decodePdf(const std::vector<PdfLine>& all, std::vector<PdfGroup>& groups, PdfGroup& group, PdfResult& out);

}  // namespace dm
