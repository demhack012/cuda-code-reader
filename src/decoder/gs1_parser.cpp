#include "gs1_parser.h"

#include <cstring>

namespace dm {
namespace {

enum Kind : uint8_t { N = 1, X = 2, Check = 4, Date = 8, Fixed = 16 };
struct Rule { const char* lo; const char* hi; uint8_t aiLen, minLen, maxLen, kind; };

// Ranges compare on the leading strlen(lo) digits. More specific rules come first.
constexpr Rule kRules[] = {
    {"00", "00", 2, 18, 18, N | Check | Fixed}, {"01", "03", 2, 14, 14, N | Check | Fixed},
    {"10", "10", 2, 1, 20, X},                  {"11", "13", 2, 6, 6, N | Date | Fixed},
    {"15", "17", 2, 6, 6, N | Date | Fixed},    {"20", "20", 2, 2, 2, N | Fixed},
    {"21", "22", 2, 1, 20, X},                  {"235", "235", 3, 1, 28, X},
    {"240", "241", 3, 1, 30, X},                {"242", "242", 3, 1, 6, N},
    {"243", "243", 3, 1, 20, X},                {"250", "251", 3, 1, 30, X},
    {"253", "253", 3, 13, 30, X},               {"254", "254", 3, 1, 20, X},
    {"255", "255", 3, 13, 25, N},               {"30", "30", 2, 1, 8, N},
    {"31", "36", 4, 6, 6, N | Fixed},           {"37", "37", 2, 1, 8, N},
    {"390", "390", 4, 1, 15, N},                {"391", "391", 4, 3, 18, N},
    {"392", "392", 4, 1, 15, N},                {"393", "393", 4, 3, 18, N},
    {"394", "394", 4, 4, 4, N},                 {"395", "395", 4, 6, 6, N},
    {"400", "401", 3, 1, 30, X},                {"402", "402", 3, 17, 17, N | Check},
    {"403", "403", 3, 1, 30, X},                {"410", "417", 3, 13, 13, N | Check | Fixed},
    {"420", "420", 3, 1, 20, X},                {"421", "421", 3, 4, 12, X},
    {"422", "422", 3, 3, 3, N},                 {"423", "423", 3, 3, 15, N},
    {"424", "424", 3, 3, 3, N},                 {"425", "425", 3, 3, 15, N},
    {"426", "426", 3, 3, 3, N},                 {"427", "427", 3, 1, 3, X},
    {"43", "43", 4, 1, 70, X},                  {"7001", "7001", 4, 13, 13, N},
    {"7002", "7002", 4, 1, 30, X},              {"7003", "7003", 4, 10, 10, N},
    {"70", "72", 4, 1, 90, X},                  {"703", "703", 4, 4, 30, X},
    {"710", "717", 3, 1, 20, X},                {"8001", "8001", 4, 14, 14, N},
    {"8005", "8005", 4, 6, 6, N},               {"8006", "8006", 4, 18, 18, N},
    {"8017", "8018", 4, 18, 18, N | Check},     {"80", "80", 4, 1, 90, X},
    {"81", "82", 4, 1, 70, X},                  {"90", "90", 2, 1, 30, X},
    {"91", "99", 2, 1, 90, X},
};

const Rule* findRule(std::string_view s) {
    for (const Rule& r : kRules) {
        size_t n = std::strlen(r.lo);
        if (s.size() < r.aiLen || s.size() < n) continue;
        if (std::memcmp(s.data(), r.lo, n) >= 0 && std::memcmp(s.data(), r.hi, n) <= 0) {
            bool digits = true;
            for (int i = 0; i < r.aiLen; ++i) digits &= s[i] >= '0' && s[i] <= '9';
            if (digits) return &r;
        }
    }
    return nullptr;
}

bool charset82(char c) {
    if ((c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')) return true;
    return c && std::strchr("!\"%&'()*+,-./_:;<=>?", c) != nullptr;
}

bool validDate(std::string_view d) {  // YYMMDD; DD=00 means "end of month"
    int m = (d[2] - '0') * 10 + d[3] - '0', day = (d[4] - '0') * 10 + d[5] - '0';
    constexpr int dim[13] = {0, 31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    return m >= 1 && m <= 12 && day <= dim[m];
}

}  // namespace

bool gs1Mod10Valid(std::string_view d) {
    int sum = 0, w = 1;
    for (size_t i = d.size(); i-- > 0; w = 4 - w) {
        if (d[i] < '0' || d[i] > '9') return false;
        sum += (d[i] - '0') * w;
    }
    return !d.empty() && sum % 10 == 0;
}

void parseGs1(std::string_view p, Gs1Fields& out) {
    out.count = 0;
    out.wellFormed = false;
    size_t i = 0;
    bool ok = !p.empty();
    while (i < p.size()) {
        if (p[i] == 0x1D) { ++i; continue; }  // tolerated after fixed-length elements
        const Rule* r = findRule(p.substr(i));
        if (!r || out.count == Gs1Fields::kMax) return;
        Gs1Element& e = out.el[out.count++];
        std::memcpy(e.ai, p.data() + i, r->aiLen);
        e.ai[r->aiLen] = 0;
        i += r->aiLen;
        size_t end = p.find('\x1D', i);
        if (end == std::string_view::npos) end = p.size();
        if ((r->kind & Fixed) && end > i + r->maxLen) end = i + r->maxLen;
        std::string_view v = p.substr(i, end - i);
        e.offset = uint16_t(i);
        e.len = uint16_t(v.size());
        bool good = v.size() >= r->minLen && v.size() <= r->maxLen;
        for (char c : v) good &= (r->kind & N) ? (c >= '0' && c <= '9') : charset82(c);
        if (good && (r->kind & Check)) good = gs1Mod10Valid(v);
        if (good && (r->kind & Date)) good = validDate(v);
        e.valid = good;
        ok &= good;
        i = end;
    }
    out.wellFormed = ok && out.count > 0;
}

}  // namespace dm
