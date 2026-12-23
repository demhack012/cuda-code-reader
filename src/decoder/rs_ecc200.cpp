#include "rs_ecc200.h"
#include "iso16022_tables.h"

#include <algorithm>
#include <cstring>
#include <memory>
#include <immintrin.h>
#ifdef _MSC_VER
#include <intrin.h>
#define DM_AVX2
#else
#define DM_AVX2 __attribute__((target("avx2")))
#endif

namespace dm {
namespace {

struct GF {
    uint8_t exp[512];
    uint8_t log[256];
    constexpr GF() : exp{}, log{} {
        int x = 1;
        for (int i = 0; i < 255; ++i) {
            exp[i] = exp[i + 255] = uint8_t(x);
            log[x] = uint8_t(i);
            x <<= 1;
            if (x & 0x100) x ^= 0x12D;
        }
        exp[510] = exp[511] = 0;
    }
};
constexpr GF gf;

inline uint8_t mul(uint8_t a, uint8_t b) { return (a && b) ? gf.exp[gf.log[a] + gf.log[b]] : 0; }
inline uint8_t inv(uint8_t a) { return gf.exp[255 - gf.log[a]]; }
inline int mod255(int x) { while (x >= 255) x -= 255; return x; }

// Per-generator byte tables: row[f] = f * g(x) (without the monic term), padded for wide XORs.
constexpr int kStride = 72;
struct GenTable { alignas(64) uint8_t row[256][kStride]; };

struct Tables {
    std::unique_ptr<GenTable> gen[kMaxEccPerBlock + 1];
    Tables() {
        for (const auto& s : kSymbols)
            if (!gen[s.eccPerBlock]) build(s.eccPerBlock);
    }
    void build(int n) {
        uint8_t g[kMaxEccPerBlock + 1] = {1};  // g[0] is the leading coefficient
        for (int i = 1; i <= n; ++i)
            for (int j = i; j >= 1; --j) g[j] ^= mul(g[j - 1], gf.exp[i]);
        gen[n] = std::make_unique<GenTable>();
        std::memset(gen[n].get(), 0, sizeof(GenTable));
        for (int f = 0; f < 256; ++f)
            for (int j = 0; j < n; ++j) gen[n]->row[f][j] = mul(uint8_t(f), g[j + 1]);
    }
};
const Tables& tables() { static const Tables t; return t; }

// LFSR division: remainder of data(x) * x^n by g(x).
void remainder(const uint8_t* data, int nData, int n, uint8_t* out) {
    const GenTable& t = *tables().gen[n];
    // A sliding register avoids shifting n bytes per input codeword.
    alignas(64) uint8_t reg[kMaxBlockLen + 2 * kStride] = {};
    uint8_t* r = reg;
    for (int i = 0; i < nData; ++i, ++r) {
        const uint8_t* row = t.row[data[i] ^ r[0]];
        for (int j = 0; j < kStride; j += 8) {
            uint64_t a, b;
            std::memcpy(&a, r + 1 + j, 8);
            std::memcpy(&b, row + j, 8);
            a ^= b;
            std::memcpy(r + 1 + j, &a, 8);
        }
    }
    std::memcpy(out, r, n);
}

}  // namespace

namespace {
// Constant multiplication by nibble tables, and rows of powers for syndromes / root search.
struct Simd {
    alignas(32) uint8_t nib[256][32];                    // a*x for low nibble x | a*(x<<4)
    alignas(32) uint8_t synRow[kMaxEccPerBlock][96];     // [e][i] = alpha^(e*(i+1))
    alignas(32) uint8_t rootRow[kMaxEccPerBlock + 1][256];  // [j][m] = alpha^(-j*m), m = degree of a position
    bool ok;
    Simd() {
        for (int a = 0; a < 256; ++a) for (int x = 0; x < 16; ++x) { nib[a][x] = mul(uint8_t(a), uint8_t(x)); nib[a][16 + x] = mul(uint8_t(a), uint8_t(x << 4)); }
        for (int e = 0; e < kMaxEccPerBlock; ++e) for (int i = 0; i < 96; ++i) synRow[e][i] = gf.exp[e * (i + 1) % 255];
        for (int j = 0; j <= kMaxEccPerBlock; ++j) for (int m = 0; m < 256; ++m) rootRow[j][m] = gf.exp[(255 - j * m % 255) % 255];
#ifdef _MSC_VER
        int r[4]; __cpuidex(r, 0, 0); ok = r[0] >= 7;
        if (ok) { __cpuidex(r, 1, 0); ok = (r[2] >> 27 & 1) && (_xgetbv(0) & 6) == 6; }
        if (ok) { __cpuidex(r, 7, 0); ok = r[1] >> 5 & 1; }
#else
        ok = __builtin_cpu_supports("avx2");
#endif
    }
};
const Simd& simd() { static const Simd s; return s; }

struct CMul { __m256i lo, hi; };
DM_AVX2 inline CMul cm(const Simd& S, uint8_t a) {
    __m256i t = _mm256_load_si256((const __m256i*)S.nib[a]);
    return {_mm256_permute2x128_si256(t, t, 0x00), _mm256_permute2x128_si256(t, t, 0x11)};
}
DM_AVX2 inline __m256i mulv(const CMul& c, __m256i v) {
    const __m256i m = _mm256_set1_epi8(15);
    return _mm256_xor_si256(_mm256_shuffle_epi8(c.lo, _mm256_and_si256(v, m)), _mm256_shuffle_epi8(c.hi, _mm256_and_si256(_mm256_srli_epi16(v, 4), m)));
}
DM_AVX2 inline void addMul(const Simd& S, uint8_t* d, const uint8_t* s, uint8_t a, int bytes) {  // d ^= a * s
    if (!a) return;
    const CMul c = cm(S, a);
    for (int i = 0; i < bytes; i += 32)
        _mm256_storeu_si256((__m256i*)(d + i), _mm256_xor_si256(_mm256_loadu_si256((const __m256i*)(d + i)), mulv(c, _mm256_loadu_si256((const __m256i*)(s + i)))));
}

DM_AVX2 int decodeAvx2(uint8_t* block, int len, int n, const uint8_t* erasures, int nEras) {
    if (nEras > n) return -1;
    const Simd& S = simd();
    uint8_t rem[kMaxEccPerBlock], any = 0;
    remainder(block, len - n, n, rem);
    for (int i = 0; i < n; ++i) any |= (rem[i] ^= block[len - n + i]);
    if (!any) return 0;
    alignas(32) uint8_t syn[96 + 32] = {};
    for (int j = 0; j < n; ++j) addMul(S, syn, S.synRow[n - 1 - j], rem[j], 96);
    std::memset(syn + n, 0, sizeof syn - n);

    // Erasure locator and Forney syndromes: the first nEras terms drop out.
    uint8_t gamma[96 + 32] = {1};
    for (int e = 0; e < nEras; ++e) { uint8_t t[129] = {}; std::memcpy(t + 1, gamma, 97); addMul(S, gamma, t, gf.exp[len - 1 - erasures[e]], 96); }
    uint8_t mod[192 + 32] = {};
    if (nEras) { for (int i = 0; i <= nEras; ++i) addMul(S, mod + i, syn, gamma[i], 96); }
    else std::memcpy(mod, syn, n);
    const int m = n - nEras, t = m / 2;

    // Reformulated inversionless Berlekamp-Massey: only constant-by-vector products.
    alignas(32) uint8_t delta[128 + 32] = {}, theta[128 + 32] = {}, nd[160];
    std::memcpy(delta, mod + nEras, 2 * t); std::memcpy(theta, mod + nEras, 2 * t);
    delta[3 * t] = 1; theta[3 * t] = 1;
    uint8_t g = 1; int k = 0;
    const int bytes = 3 * t + 1;
    for (int r = 0; r < 2 * t; ++r) {
        const uint8_t d0 = delta[0];
        const CMul cg = cm(S, g), cd = cm(S, d0);
        for (int i = 0; i < bytes; i += 32)
            _mm256_store_si256((__m256i*)(nd + i), _mm256_xor_si256(mulv(cg, _mm256_loadu_si256((const __m256i*)(delta + i + 1))), mulv(cd, _mm256_load_si256((const __m256i*)(theta + i)))));
        for (int i = bytes; i < 160; ++i) nd[i] = 0;
        if (d0 && k >= 0) { std::memmove(theta, delta + 1, bytes); theta[bytes - 1] = 0; std::memset(theta + bytes, 0, 160 - bytes); g = d0; k = -k - 1; }
        else ++k;
        std::memcpy(delta, nd, 160);
    }
    uint8_t sigma[64] = {}; int ds = 0;
    for (int i = 0; i <= t; ++i) if ((sigma[i] = delta[t + i])) ds = i;
    if (!sigma[0]) return -1;
    // Full locator = errors * erasures, normalised is not required for root finding or Forney.
    uint8_t lam[192 + 32] = {};
    for (int i = 0; i <= ds; ++i) addMul(S, lam + i, gamma, sigma[i], 96);
    const int deg = ds + nEras;
    if (!deg || deg > n) return -1;

    alignas(32) uint8_t val[256] = {};
    const int span = (len + 31) & ~31;
    for (int j = 0; j <= deg; ++j) addMul(S, val, S.rootRow[j], lam[j], span);
    int posn[kMaxEccPerBlock + 1], cnt = 0;
    for (int b = 0; b < span; b += 32) {
        uint32_t z = uint32_t(_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_load_si256((const __m256i*)(val + b)), _mm256_setzero_si256())));
        while (z) {
            unsigned long q;
#ifdef _MSC_VER
            _BitScanForward(&q, z);
#else
            q = __builtin_ctz(z);
#endif
            z &= z - 1;
            if (b + int(q) < len) { if (cnt == deg) return -1; posn[cnt++] = b + int(q); }  // degree of the error position
        }
    }
    if (cnt != deg) return -1;
    uint8_t omega[192 + 32] = {};
    for (int i = 0; i <= deg; ++i) addMul(S, omega + i, syn, lam[i], 96);
    uint8_t mag[kMaxEccPerBlock + 1]; int fixed = 0;
    for (int e = 0; e < cnt; ++e) {
        uint8_t num = 0, den = 0;
        for (int i = 0; i < deg; ++i) num ^= mul(omega[i], S.rootRow[i][posn[e]]);
        for (int i = 1; i <= deg; i += 2) den ^= mul(lam[i], S.rootRow[i - 1][posn[e]]);
        if (!den) return -1;
        mag[e] = mul(num, inv(den));
    }
    for (int e = 0; e < cnt; ++e) if (mag[e]) { block[len - 1 - posn[e]] ^= mag[e]; ++fixed; }
    remainder(block, len - n, n, rem);
    if (std::memcmp(rem, block + len - n, n)) {
        for (int e = 0; e < cnt; ++e) block[len - 1 - posn[e]] ^= mag[e];
        return -1;
    }
    return fixed;
}
}  // namespace

void rsWarmup() { tables(); simd(); }

int rsDecode(uint8_t* block, int len, int n, const uint8_t* erasures, int nEras) {
    return simd().ok ? decodeAvx2(block, len, n, erasures, nEras) : rsDecodeScalar(block, len, n, erasures, nEras);
}

void rsEncode(const uint8_t* data, int nData, int nEcc, uint8_t* ecc) { remainder(data, nData, nEcc, ecc); }

int rsDecodeScalar(uint8_t* block, int len, int n, const uint8_t* erasures, int nEras) {
    if (nEras > n) return -1;
    // Fast path: re-encode and compare. Zero difference <=> all syndromes zero.
    uint8_t rem[kMaxEccPerBlock];
    remainder(block, len - n, n, rem);
    uint8_t any = 0;
    for (int i = 0; i < n; ++i) any |= (rem[i] ^= block[len - n + i]);
    if (!any) return 0;

    // r(x) = q(x)g(x) + rem(x), so syndromes only need the n remainder terms.
    uint8_t syn[kMaxEccPerBlock];  // syn[i] = r(alpha^(i+1))
    for (int i = 0; i < n; ++i) {
        uint8_t s = 0;
        for (int j = 0; j < n; ++j) s = (s ? gf.exp[gf.log[s] + i + 1] : 0) ^ rem[j];
        syn[i] = s;
    }

    // Berlekamp-Massey seeded with the erasure locator. X_k = alpha^(len-1-pos).
    constexpr int M = kMaxEccPerBlock + 2;
    uint8_t lambda[M] = {1}, b[M], t[M];
    for (int e = 0; e < nEras; ++e) {
        int xl = len - 1 - erasures[e];
        for (int j = e + 1; j >= 1; --j)
            if (lambda[j - 1]) lambda[j] ^= gf.exp[gf.log[lambda[j - 1]] + xl];
    }
    std::memcpy(b, lambda, sizeof b);
    int el = nEras;
    for (int r = nEras + 1; r <= n; ++r) {
        uint8_t d = 0;
        for (int i = 0; i < r; ++i) d ^= mul(lambda[i], syn[r - i - 1]);
        if (!d) {
            std::memmove(b + 1, b, M - 1);
            b[0] = 0;
            continue;
        }
        t[0] = lambda[0];
        for (int i = 0; i < M - 1; ++i) t[i + 1] = lambda[i + 1] ^ mul(d, b[i]);
        if (2 * el <= r + nEras - 1) {
            el = r + nEras - el;
            uint8_t di = inv(d);
            for (int i = 0; i < M; ++i) b[i] = mul(lambda[i], di);
        } else {
            std::memmove(b + 1, b, M - 1);
            b[0] = 0;
        }
        std::memcpy(lambda, t, sizeof lambda);
    }
    int deg = 0;
    for (int i = 0; i < M; ++i)
        if (lambda[i]) deg = i;
    if (deg == 0 || deg > n || 2 * deg - nEras > n) return -1;

    // Chien search restricted to positions that exist in this shortened block.
    int pos[kMaxEccPerBlock + 1], cnt = 0;
    for (int p = 0; p < len; ++p) {
        int xi = mod255(255 - (len - 1 - p));  // log of X^-1
        uint8_t v = 1;
        for (int j = 1, e = xi; j <= deg; ++j, e = mod255(e + xi))
            if (lambda[j]) v ^= gf.exp[gf.log[lambda[j]] + e];
        if (!v) {
            if (cnt == deg) return -1;
            pos[cnt++] = p;
        }
    }
    if (cnt != deg) return -1;

    // Forney with first consecutive root alpha^1: e = Omega(X^-1) / Lambda'(X^-1).
    uint8_t omega[kMaxEccPerBlock] = {};
    for (int i = 0; i < std::min(deg, n); ++i)
        for (int j = 0; j <= i; ++j) omega[i] ^= mul(syn[i - j], lambda[j]);
    int corrected = 0;
    uint8_t mag[kMaxEccPerBlock + 1];
    for (int k = 0; k < cnt; ++k) {
        int xi = mod255(255 - (len - 1 - pos[k]));
        uint8_t num = 0, den = 0;
        for (int i = 0, e = 0; i < deg; ++i, e = mod255(e + xi))
            if (omega[i]) num ^= gf.exp[gf.log[omega[i]] + e];
        for (int i = 1, e = 0; i <= deg; i += 2, e = mod255(e + mod255(2 * xi)))
            if (lambda[i]) den ^= gf.exp[gf.log[lambda[i]] + e];
        if (!den) return -1;
        mag[k] = mul(num, inv(den));
    }
    for (int k = 0; k < cnt; ++k)
        if (mag[k]) { block[pos[k]] ^= mag[k]; ++corrected; }

    // Verify: a wrong locator can still have enough roots.
    remainder(block, len - n, n, rem);
    for (int i = 0; i < n; ++i)
        if (rem[i] != block[len - n + i]) {
            for (int k = 0; k < cnt; ++k) block[pos[k]] ^= mag[k];
            return -1;
        }
    return corrected;
}

}  // namespace dm
