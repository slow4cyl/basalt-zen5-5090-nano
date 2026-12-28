// Standalone sector arithmetic and timing check. Build against one source tree at a time.
// The oracle reads canonical MXFP4 bytes, with no sector address or Plan lookup.
#include "down.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <limits>

namespace s = basalt::kernels::cpu::sectors;
namespace {
constexpr int R = 768, B = 128, K = 32;
static_assert(std::endian::native == std::endian::little && std::numeric_limits<float>::is_iec559);
static_assert(sizeof(float) == 4 && sizeof(double) == 8);
constexpr uint32_t poison = 0x7fc055aaU;
static_assert(s::kPlane == R * B * 17 && s::kStride == B * 17 && s::kTile == 64 * B * 17);
alignas(64) uint8_t original[s::kPlane], workspace[s::kPlane + 128];
alignas(64) uint8_t qbuf[34 * B + 64];
alignas(64) float storage[R + 64], expected[R], part[2][8][64];
float scale[B][171];
bool seen[2][8][65];
int direct = 0, rows = 0, ranges = 0;
int bench_count = 0;
uint32_t state = 0x51524311u;
uint32_t next() {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}
uint32_t bits(float x) { return std::bit_cast<uint32_t>(x); }
void check(bool ok, const char* what, int n, int i, int j) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s case=%d i=%d j=%d\n", what, n, i, j);
        std::exit(1);
    }
}
void value(float got, float ref, const char* what, int n, int r, int leg) {
    if (!std::isfinite(ref) || !std::isfinite(got) || bits(got) != bits(ref)) {
        std::fprintf(stderr, "FAIL %s case=%d row=%d leg=%d got=%08x want=%08x\n",
                     what, n, r, leg, unsigned(bits(got)), unsigned(bits(ref)));
        std::exit(1);
    }
}
// Each of the 16 independent lists sees each length once in cases 0..64.
// Additional cases exercise uniform empty, singleton, pairs, odd, 63, 64,
// all-zero half scales with nonzero bytes, and a singleton at k=63.
int wanted(int n, int a, int g) {
    if (n == 73) return bench_count;
    constexpr int uniform[] = {0, 1, 2, 3, 63, 64, 0, 1};
    return n < 65 ? (n + 17 * a + 7 * g) % 65 : uniform[n - 65];
}
float half_scale(unsigned d) {
    const int e = int(d >> 10), m = int(d & 1023u);
    return e == 0 ? std::ldexp(float(m), -24) : std::ldexp(float(1024 + m), e - 25);
}
void inputs(uint8_t* q, int n) {
    constexpr uint16_t scales[] = {1, 0x3ff, 0x400, 0x2d57, 0x31ab, 0x3c01, 0x43ff, 0x4400};
    std::memset(q, 0, B * 34);
    for (int b = 0; b < B; ++b) {
        const int a = b & 1, k = b / 2;
        const uint16_t d = n == 71 ? 0 : scales[(b * 5 + n) & 7];
        auto* row = q + b * 34;
        std::memcpy(row, &d, 2);
        for (int e = 48; e <= 170; ++e) scale[b][e] = std::ldexp(half_scale(d), e - 128);
        for (int g = 0; g < 8; ++g) {
            const int rank = ((2*n + 1)*k + 11*g + 13*a + n) & 63;
            const bool active = n == 72 ? k == 63 : (n == 71 || rank < wanted(n, a, g));
            if (!active) continue;
            const int mode = (n + k + 3*g + a) & 3;
            for (int t = 0; t < 4; ++t) {
                if ((mode == 0 && t >= 2) || (mode == 1 && t < 2) || (mode == 2 && t != ((n + k) & 3))) continue;
                row[2 + 4*g + t] = uint8_t(1u + next() % 127u);
            }
        }
    }
}
struct Error {
    int count = 0, zeros = 0;
    double max_abs = 0, max_rel = 0, max_zero = 0, max_scaled = 0;
    void observe(float got, double y, double magnitude, int n, int r) {
        const double e = std::abs(double(got) - y);
        check(std::isfinite(e) && std::isfinite(magnitude), "nonfinite", n, r, count);
        max_abs = std::max(max_abs, e);
        if (y != 0.0) max_rel = std::max(max_rel, e / std::abs(y));
        else {
            ++zeros;
            max_zero = std::max(max_zero, e);
        }
        if (magnitude != 0.0) max_scaled = std::max(max_scaled, e / magnitude);
        // At most 64 dependent FMAs, a parity add and three tree levels.
        check(e <= 4.1e-6 * magnitude, "FP64 bound", n, r, count);
        ++count;
    }
} sums64, products64;

struct Compare {
    std::FILE* file = nullptr;
    bool reading = false;
    int words = 0;
    void open(const char* name, bool compare) {
        reading = compare;
        file = std::fopen(name, compare ? "rb" : "wbx");
        if (!file) { std::perror("sector output"); std::exit(1); }
    }
    void record(const float* x, int len, int n) {
        if (!file) return;
        if (reading) {
            float ref[R];
            check(len <= R && std::fread(ref, sizeof(float), len, file) == size_t(len), "short input", n, words, len);
            for (int i = 0; i < len; ++i) value(x[i], ref[i], "baseline bits", n, i, words);
        } else {
            check(std::fwrite(x, sizeof(float), len, file) == size_t(len), "write", n, words, len);
        }
        words += len;
    }
    void close() {
        if (!file) return;
        if (reading) check(std::fgetc(file) == EOF && !std::ferror(file), "trailing input", 0, words, 0);
        check(words == 73 * (1024 + R) && std::fclose(file) == 0, "close", 0, words, 0);
    }
} baseline;

// Decode both formats directly. The reference visits columns in increasing
// order, without consulting any Plan, packed scales or vector accumulator.
double partial64[2][8][64], absolute64[2][8][64];
double row64[R], absolute_row[R];
void dequantized(const uint8_t* q, int tile0) {
    constexpr double magnitude[8] = {0., 0.5, 1., 1.5, 2., 3., 4., 6.};
    double input[B][K], powers[256]{};
    for (int e = 48; e <= 170; ++e) powers[e] = std::ldexp(1., e - 127);
    for (int b = 0; b < B; ++b) {
        const uint8_t* src = q + b * 34;
        const int d = int(src[0]) + 256 * int(src[1]);
        const double unit = d < 1024 ? std::ldexp(double(d), -24)
                                     : std::ldexp(1. + (d % 1024) / 1024., d / 1024 - 15);
        for (int j = 0; j < K; ++j) input[b][j] = double(src[2 + j]) * unit;
    }
    for (int r = 0; r < R; ++r) {
        double y = 0., size = 0.;
        double leg[2][8]{}, weight[2][8]{};
        const bool selected = tile0 <= r && r < tile0 + 64;
        for (int b = 0; b < B; ++b) {
            const auto* p = original + 17 * (r * B + b);
            const double unit = powers[p[0]];
            for (int j = 0; j < K; ++j) {
                const int code = (p[1 + j % 16] >> (4 * (j / 16))) & 15;
                const double w = (code < 8 ? 1. : -1.) * magnitude[code & 7] * unit;
                const double term = w * input[b][j];
                y += term;
                size += std::abs(term);
                if (selected) {
                    leg[b % 2][j / 4] += term;
                    weight[b % 2][j / 4] += std::abs(term);
                }
            }
        }
        row64[r] = y;
        absolute_row[r] = size;
        if (selected)
            for (int a = 0; a < 2; ++a) for (int g = 0; g < 8; ++g) {
                partial64[a][g][r-tile0] = leg[a][g];
                absolute64[a][g][r-tile0] = weight[a][g];
            }
    }
}

void reference(const uint8_t* q, int tile0) {
    constexpr int lut[16] = {0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12};
    for (int r = 0; r < R; ++r) {
        float acc[2][8]{};
        for (int b = 0; b < B; ++b) {
            const uint8_t* w = original + (r * B + b) * 17;
            const float d = scale[b][w[0]];
            if (d == 0) continue;
            const uint8_t* x = q + b * 34 + 2;
            for (int g = 0; g < 8; ++g) {
                int dot = 0;
                for (int j = 4*g; j < 4*g+4; ++j) {
                    const unsigned m = (w[1 + (j & 15)] >> (j >= 16 ? 4 : 0)) & 15u;
                    dot += int(x[j]) * lut[m];
                }
                acc[b & 1][g] = std::fma(d, float(dot), acc[b & 1][g]);
            }
        }
        if (r >= tile0 && r < tile0 + 64)
            for (int a = 0; a < 2; ++a)
                for (int g = 0; g < 8; ++g) part[a][g][r-tile0] = acc[a][g];
        float sums[8];
        for (int g = 0; g < 8; ++g) sums[g] = acc[0][g] + acc[1][g];
        for (int stride = 4; stride; stride /= 2)
            for (int g = 0; g < stride; ++g) sums[g] += sums[g + stride];
        expected[r] = sums[0];
    }
}
void products(const uint8_t* plane, const s::Plan& plan, int n, int tile0) {
    for (int h = 0; h < 2; ++h) {
        alignas(64) uint16_t indices[32];
        for (int i = 0; i < 16; ++i) {
            indices[2*i] = uint16_t(16*h + 2*(i & 7) + i/8);
            indices[2*i+1] = uint16_t(indices[2*i] + 32);
        }
        const auto order = _mm512_load_si512(indices);
        for (int a = 0; a < 2; ++a) for (int g = 0; g < 8; ++g) {
            int used = plan.used[a][g];
            check(used == wanted(n, a, g), "count", n, a, g);
            seen[a][g][used] = true;
            const auto* lane = plane + (tile0/64) * s::kTile + a * s::kParity;
            s::Pair p = s::product(lane, plan.terms[a][g], used, g, h, order);
            alignas(64) float got[32];
            _mm512_store_ps(got, p.a);
            _mm512_store_ps(got + 16, p.b);
            for (int i = 0; i < 32; ++i) {
                value(got[i], part[a][g][32*h+i], "product", n, tile0+32*h+i, 8*a+g);
                products64.observe(got[i], partial64[a][g][32*h+i], absolute64[a][g][32*h+i], n, tile0+32*h+i);
                ++direct;
            }
            baseline.record(got, 32, n);
        }
    }
}
void output(const uint8_t* plane, const s::Plan& plan, int n, int lo, int hi) {
    std::fill_n(storage, R+64, std::bit_cast<float>(poison));
    const int offset = 16 + ((n + ranges) & 15);
    s::apply(plane, plan, storage + offset, lo, hi);
    for (int i = 0; i < R+64; ++i) {
        const int r = i - offset;
        if (r >= lo && r < hi) {
            value(storage[i], expected[r], "apply", n, r, ranges);
            ++rows;
        } else check(bits(storage[i]) == poison, "guard", n, r, ranges);
    }
    if (lo == 0 && hi == R) {
        for (int r = 0; r < R; ++r) sums64.observe(storage[offset+r], row64[r], absolute_row[r], n, r);
        baseline.record(storage + offset, R, n);
    }
    ++ranges;
}

// The pool invokes apply independently for each token. Pass the same input
// through every slot, among different neighboring plans, with varied cuts.
int positions = 0;
void slot_check(const uint8_t* plane, const uint8_t* q, int n) {
    constexpr int M = 8;
    alignas(64) uint8_t inputs_by_slot[M][B*34];
    s::Plan plans[M];
    alignas(64) float dst[M][R];
    for (int width = 1; width <= M; ++width) for (int at = 0; at < width; ++at) {
        for (int i = 0; i < width; ++i) {
            auto* input = inputs_by_slot[i];
            if (i == at) std::memcpy(input, q, B*34);
            else {
                std::memset(input, 0, B*34);
                input[i*34+1] = 0x3c;
                input[i*34+2+i] = 1;
            }
            s::prepare(input, plans[i]);
            check(plans[i].valid, "slot plan", n, width, i);
            std::fill_n(dst[i], R, std::bit_cast<float>(poison));
        }
        for (int i = 0; i < width; ++i) {
            const int cut = (73 * width + 31 * i) % R;
            s::apply(plane, plans[i], dst[i], 0, cut);
            s::apply(plane, plans[i], dst[i], cut, R);
        }
        for (int r = 0; r < R; ++r) value(dst[at][r], expected[r], "slot", n, r, at);
        ++positions;
    }
}

void bench() {
    constexpr int reps = 64;
    std::memcpy(workspace, original, s::kPlane);
    check(s::arrange(workspace), "bench arrange", 0, 0, 0);
    // Read the pointer each time to keep calls observable in optimized builds.
    auto* volatile apply = &s::apply;
    for (int n : {1, 16, 32, 33, 63, 64, -1}) {
        bench_count = n;
        inputs(qbuf, n == -1 ? 7 : 73);
        s::Plan plan{};
        s::prepare(qbuf, plan);
        check(plan.valid, "bench plan", n, 0, 0);
        int active = 0, terms = 0;
        for (int b = 0; b < B; ++b)
            for (int j = 0; j < K; ++j) active += qbuf[b*34+2+j] != 0;
        for (auto& group : plan.used) for (int count : group) terms += count;
        check(n < 0 || terms == 16 * n, "bench terms", n, terms, 0);
        check(active >= terms && active <= 4*terms, "bench inputs", n, active, terms);
        reference(qbuf, 0);
        for (int i = 0; i < 4; ++i) apply(workspace, plan, storage, 0, R);
        const auto begin = std::chrono::steady_clock::now();
        for (int i = 0; i < reps; ++i) apply(workspace, plan, storage, 0, R);
        const auto end = std::chrono::steady_clock::now();
        const double us = std::chrono::duration<double, std::micro>(end - begin).count() / reps;
        check(us > 0. && std::isfinite(us), "timer", n, 0, 0);
        uint64_t hash = 14695981039346656037ull;
        for (int r = 0; r < R; ++r) {
            value(storage[r], expected[r], "bench bits", n, r, -1);
            hash = (hash ^ bits(storage[r])) * 1099511628211ull;
        }
        // Useful work counts a multiply and an add per nonzero activation and output.
        std::printf("{\"n\":%d,\"terms\":%d,\"active\":%d,\"rows\":%d,\"reps\":%d,"
                    "\"us\":%.12g,\"useful_tflops\":%.12g,\"checksum\":%llu}\n",
                    n, terms, active, R, reps, us, (2. * active * R) / (us * 1.e6),
                    static_cast<unsigned long long>(hash));
    }
}
} // namespace

int main(int argc, char** argv) {
    const bool timing = argc == 2 && std::strcmp(argv[1], "--bench") == 0;
    if (argc == 3 && (!std::strcmp(argv[1], "--dump") || !std::strcmp(argv[1], "--compare")))
        baseline.open(argv[2], std::strcmp(argv[1], "--compare") == 0);
    else if (argc != 1 && !timing) {
        std::fprintf(stderr, "usage: sectors [--dump NEW_FILE | --compare FILE | --bench]\n");
        return 2;
    }
    for (int i = 0; i < R*B; ++i) {
        auto* w = original + 17*i;
        w[0] = uint8_t(i % 17 == 0 ? 48 : i % 19 == 0 ? 170 : 98 + next() % 59);
        for (int j = 1; j <= 16; ++j) w[j] = uint8_t(next());
    }
    if (timing) {
        bench();
        return 0;
    }
    constexpr int cuts[][2] = {{0,0},{1,1},{768,768},{0,1},{767,768},{0,32},{32,64},{31,33},
        {63,65},{95,166},{1,767},{73,768},{384,416},{704,767},{0,768}};
    for (int n = 0; n < 73; ++n) {
        auto* plane = workspace + (n % 3) * 64;
        std::memcpy(plane, original, s::kPlane);
        check(s::arrange(plane), "arrange", n, 0, 0);
        uint8_t* q = qbuf + ((13*n) & 63);
        inputs(q, n);
        s::Plan plan{};
        s::prepare(q, plan);
        check(plan.valid, "prepare", n, 0, 0);
        const int tile0 = ((5*n) % 12) * 64;
        dequantized(q, tile0);
        reference(q, tile0);
        products(plane, plan, n, tile0);
        if (n == 0 || n == 31 || n == 64 || n >= 68) slot_check(plane, q, n);
        for (const auto& cut : cuts) output(plane, plan, n, cut[0], cut[1]);
    }
    for (int a = 0; a < 2; ++a) for (int g = 0; g < 8; ++g)
        for (int n = 0; n <= 64; ++n) check(seen[a][g][n], "coverage", n, a, g);
    baseline.close();
    check(sums64.count == 73 * R && products64.count == 73 * 1024 && positions == 8 * 36,
          "incomplete", direct, sums64.count, positions);
    std::printf("{\"parity\":true,\"cases\":73,\"product_f32\":%d,\"apply_f32\":%d,"
                "\"ranges\":%d,\"slot_positions\":%d,\"rows_fp64\":%d,"
                "\"max_abs\":%.17g,\"max_rel\":%.17g,\"max_scaled\":%.17g,"
                "\"zero_refs\":%d,\"max_zero\":%.17g,"
                "\"product_max_abs\":%.17g,\"product_max_rel\":%.17g,"
                "\"product_max_scaled\":%.17g,\"product_zero_refs\":%d,"
                "\"product_max_zero\":%.17g,\"baseline_words\":%d%s}\n",
                direct, rows, ranges, positions, sums64.count,
                sums64.max_abs, sums64.max_rel, sums64.max_scaled, sums64.zeros, sums64.max_zero,
                products64.max_abs, products64.max_rel, products64.max_scaled, products64.zeros,
                products64.max_zero, baseline.reading ? baseline.words : 0,
                baseline.reading ? ",\"baseline_max_abs\":0,\"baseline_max_rel\":0" : "");
    return 0;
}
