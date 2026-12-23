// Reed-Solomon over GF(2^m) for the types whose field is not the one of DataMatrix or QR.
#pragma once
#include <cstdint>
#include <vector>

namespace dm {

class RsField {
public:
    RsField(int poly, int size, int firstRoot) : n(size - 1), b(firstRoot), ex(2 * size), lg(size) {
        for (int i = 0, x = 1; i < n; ++i) { ex[i] = ex[i + n] = uint16_t(x); lg[x] = uint16_t(i); x <<= 1; if (x >= size) x ^= poly; }
    }
    int mul(int x, int y) const { return x && y ? ex[lg[x] + lg[y]] : 0; }
    // a[0] belongs to the highest power. Returns the number of corrected words or -1.
    int decode(uint16_t* a, int len, int ecc) const {
        std::vector<int> S(ecc); bool any = false;
        for (int i = 0; i < ecc; ++i) { const int r = (i + b) % n; int s = 0; for (int j = 0; j < len; ++j) s = (s ? ex[lg[s] + r] : 0) ^ a[j]; S[i] = s; any |= s != 0; }
        if (!any) return 0;
        std::vector<int> C(ecc + 2), B(ecc + 2), T; C[0] = B[0] = 1; int L = 0, m = 1, bb = 1;
        for (int k = 0; k < ecc; ++k) {
            int d = S[k]; for (int i = 1; i <= L; ++i) d ^= mul(C[i], S[k - i]);
            if (!d) { ++m; continue; }
            const int q = mul(d, ex[n - lg[bb]]); T = C;
            for (int i = 0; i + m < ecc + 2; ++i) C[i + m] ^= mul(q, B[i]);
            if (2 * L <= k) { L = k + 1 - L; B = T; bb = d; m = 1; } else ++m;
        }
        if (2 * L > ecc) return -1;
        std::vector<int> om(L); for (int i = 0; i < L; ++i) for (int j = 0; j <= i; ++j) om[i] ^= mul(C[j], S[i - j]);
        std::vector<int> pos, val;
        for (int p = 0; p < len; ++p) {
            const int e = (len - 1 - p) % n, x = (n - e) % n;  // X^-1 = alpha^x
            int v = 0; for (int i = L; i >= 0; --i) v = (v ? ex[lg[v] + x] : 0) ^ C[i];
            if (v) continue;
            int num = 0, den = 0; for (int i = L - 1; i >= 0; --i) num = (num ? ex[lg[num] + x] : 0) ^ om[i];
            for (int i = 1; i <= L; i += 2) den ^= mul(C[i], ex[(i - 1) * x % n]);
            if (!den) return -1;
            pos.push_back(p); val.push_back(mul(mul(num, ex[n - lg[den]]), ex[((1 - b) * e % n + n) % n]));
        }
        if (int(pos.size()) != L) return -1;
        for (int i = 0; i < L; ++i) a[pos[i]] ^= uint16_t(val[i]);
        return L;
    }
private:
    int n, b; std::vector<uint16_t> ex, lg;
};

}  // namespace dm
