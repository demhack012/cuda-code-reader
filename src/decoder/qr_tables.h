// QR Code (ISO/IEC 18004, model 2) layout facts shared by the CPU decoder and the kernels.
#pragma once
#ifdef __CUDACC__
#define DM_HD __host__ __device__
#else
#define DM_HD
#endif

namespace dm {
constexpr int kQrMaxDim = 177;
constexpr int kQrMaxModules = kQrMaxDim * kQrMaxDim;

DM_HD constexpr int qrDim(int version) { return 17 + 4 * version; }
// Alignment pattern centres (row/column index); i runs over 0..qrAlignCount-1.
DM_HD constexpr int qrAlignCount(int v) { return v == 1 ? 0 : v / 7 + 2; }
DM_HD constexpr int qrAlignPos(int v, int i) {
    const int n = qrAlignCount(v), step = v == 32 ? 26 : (v * 4 + n * 2 + 1) / (n * 2 - 2) * 2;
    return i == 0 ? 6 : qrDim(v) - 7 - (n - 1 - i) * step;
}
// An alignment pattern would collide with one of the three finders here.
DM_HD constexpr bool qrAlignSkip(int n, int i, int j) { return (i == 0 && j == 0) || (i == 0 && j == n - 1) || (i == n - 1 && j == 0); }
}  // namespace dm
