// Reed-Solomon over a prime field with the primitive element 3 and roots 3^1..3^ecc: PDF417 (929) and DotCode (113).
#pragma once
#include <algorithm>
#include <vector>

namespace dm {

class RsPrime {
public:
    explicit RsPrime(int p) : kP(p), ex(2 * p), lg(p) { for (int i = 0, x = 1; i < kP - 1; ++i) { ex[i] = ex[i + kP - 1] = x; lg[x] = i; x = x * 3 % kP; } }
    // bad: known bad words. At least spare check words are kept back. Returns the number of corrected words or -1.
    int decode(std::vector<int>& a, int ecc, const std::vector<int>& bad, int spare) const {
        const int n = int(a.size()), e = int(bad.size());
        if (e > ecc - spare) return -1;
        auto mul = [&](int x, int y) { return x && y ? ex[lg[x] + lg[y]] : 0; }; auto inv = [&](int x) { return ex[(kP - 1 - lg[x]) % (kP - 1)]; };
        std::vector<int> S(ecc); bool any = false;
        for (int j = 0; j < ecc; ++j) { int s = 0; const int r = ex[j + 1]; for (int i = 0; i < n; ++i) s = (mul(s, r) + a[i]) % kP; S[j] = s; any |= s != 0; }
        if (!any) return 0;
        std::vector<int> C(ecc + 2), B, D; C[0] = 1;
        for (int p : bad) { const int X = ex[(n - 1 - p) % (kP - 1)]; for (int i = ecc; i > 0; --i) C[i] = (C[i] + kP - mul(C[i - 1], X)) % kP; }
        B = C; int L = e, m = 1, b = 1;
        for (int k = e; k < ecc; ++k) {
            int d = 0; for (int i = 0; i <= L; ++i) d += mul(C[i], S[k - i]); d %= kP;
            if (!d) { ++m; continue; }
            const int q = mul(d, inv(b)); D = C;
            for (int i = 0; i + m < ecc + 2; ++i) C[i + m] = (C[i + m] + kP - mul(q, B[i])) % kP;
            if (2 * L <= k + e) { L = k + 1 + e - L; B = D; b = d; m = 1; } else ++m;
        }
        if (2 * (L - e) + e > ecc - spare) return -1;
        std::vector<int> om(ecc); for (int i = 0; i < ecc; ++i) { int s = 0; for (int j = 0; j <= std::min(i, L); ++j) s += mul(C[j], S[i - j]); om[i] = s % kP; }
        int found = 0, changed = 0;
        for (int p = 0; p < n; ++p) {
            const int x = ex[(kP - 1 - (n - 1 - p) % (kP - 1)) % (kP - 1)]; int v = 0; for (int i = L; i >= 0; --i) v = (mul(v, x) + C[i]) % kP;
            if (v) continue;
            int o = 0, d = 0; for (int i = ecc - 1; i >= 0; --i) o = (mul(o, x) + om[i]) % kP;
            for (int i = L; i >= 1; --i) d = (mul(d, x) + i * C[i]) % kP;
            if (!d) return -1;
            ++found; const int y = mul(o, inv(d)); if (y) { a[p] = (a[p] + y) % kP; ++changed; }   // error = -omega / lambda'
        }
        return found == L ? changed : -1;
    }
private:
    int kP; std::vector<int> ex, lg;
};

}  // namespace dm
