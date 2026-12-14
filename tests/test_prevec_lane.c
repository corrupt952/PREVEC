/* SPDX-License-Identifier: Apache-2.0 */
#include "test_prevec_middle.h"

#include <stdio.h>

static uint64_t next_random(uint64_t *s) {
    *s += 0x9E3779B97F4A7C15ULL;
    uint64_t z = *s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static bool round_trip(uint32_t a_bits, const uint16_t v[16], uint8_t base, uint32_t side_index, bool *escaped) {
    static uint16_t side[(1U << 8) * PREVEC_LANE_COLS];
    uint8_t  a[PREVEC_LANE_MAX_BYTES_A], b[PREVEC_LANE_MAX_BYTES_B];
    uint16_t out[PREVEC_LANE_COLS];

    *escaped = !prevec_lane_encode(a_bits, v, base, a, b);
    if (*escaped) {
        memcpy(side + side_index * PREVEC_LANE_COLS, v, sizeof(out));
        prevec_lane_encode_side(a_bits, side_index, a, b);
    }
    prevec_lane_decode(a_bits, a, b, base, side, out);
    if (memcmp(out, v, sizeof(out)) != 0) return false;

    prevec_lane_middle_b(a_bits, b);
    prevec_lane_decode(a_bits, a, b, base, side, out);
    const int32_t half = (int32_t)prevec_lane_half(a_bits);
    for (uint32_t c = 0; c < PREVEC_LANE_COLS; c++) {
        const bool is_nan = (v[c] & 0x7FFFU) > 0x7F80U;
        if (is_nan) continue;
        const int32_t error = (int32_t)(out[c] & 0x7FFFU) - (int32_t)(v[c] & 0x7FFFU);
        if (error <= -half || error > half || (out[c] ^ v[c]) >> 15 || (*escaped && error != 0)) return false;
    }
    return true;
}

static uint32_t count_escapes(uint32_t a_bits, const uint16_t *row, uint32_t cols, uint8_t base) {
    uint8_t  a[PREVEC_LANE_MAX_BYTES_A], b[PREVEC_LANE_MAX_BYTES_B];
    uint32_t n = 0;
    for (uint32_t c = 0; c < cols; c += PREVEC_LANE_COLS) n += !prevec_lane_encode(a_bits, row + c, base, a, b);
    return n;
}

static bool check_base(uint32_t a_bits, uint64_t *seed) {
    uint16_t row[512];
    for (uint32_t round = 0; round < 2000; round++) {
        const uint32_t low = 1U + (uint32_t)(next_random(seed) % 230U), spread = 1U + round % 24U;
        for (uint32_t c = 0; c < 512; c++) {
            const uint64_t r = next_random(seed);
            const uint32_t exponent = r % 100U < 3U ? (uint32_t)(r >> 8) % 256U : low + (uint32_t)(r >> 8) % spread;
            row[c] = (uint16_t)((r >> 40 & 0x80FFU) | (exponent & 0xFFU) << 7);
        }
        uint32_t least = 512;
        for (uint32_t base = 1; base < 256; base++) {
            const uint32_t n = count_escapes(a_bits, row, 512, (uint8_t)base);
            least = n < least ? n : least;
        }
        const uint8_t base = prevec_lane_choose_base(a_bits, row, 512);
        if (base == 0 || count_escapes(a_bits, row, 512, base) != least) return false;
    }
    return true;
}

static bool check_split(uint32_t a_bits) {
    uint64_t seed = 1, inside = 0, escapes = 0;
    bool escaped;

    for (uint32_t pass = 0; pass < 2; pass++) {
        for (uint32_t base = 1; base < 256; base++) {
            const uint32_t fill = pass == 1U || (base & 1U) ? 0x40U : 0U;
            for (uint32_t x = 0; x < 65536; x++) {
                uint16_t v[PREVEC_LANE_COLS];
                for (uint32_t c = 0; c < PREVEC_LANE_COLS; c++) v[c] = (uint16_t)(base << 7 | fill);
                v[x % PREVEC_LANE_COLS] = (uint16_t)x;
                if (!round_trip(a_bits, v, (uint8_t)base, x & 255U, &escaped)) {
                    fprintf(stderr, "FAIL: value 0x%04x with row exponent %u, fill 0x%02x\n", x, base, fill);
                    return false;
                }
                escaped ? escapes++ : inside++;
            }
        }
    }

    static const uint32_t indices[] = {0U, 255U, 256U, 0xFFFFU, 65536U, 0xFFFFFFU, 16777216U, 0xDEADBEEFU, 0xFFFFFFFFU};
    for (uint32_t i = 0; i < sizeof(indices) / sizeof(indices[0]); i++) {
        uint8_t a[PREVEC_LANE_MAX_BYTES_A], b[PREVEC_LANE_MAX_BYTES_B];
        prevec_lane_encode_side(a_bits, indices[i], a, b);
        if (!prevec_lane_in_side_table(a_bits, a) || prevec_lane_side_index(a) != indices[i]) {
            fprintf(stderr, "FAIL: side index %u does not read back\n", indices[i]);
            return false;
        }
    }

    for (uint32_t i = 0; i < 4U; i++) {
        uint8_t a[PREVEC_LANE_MAX_BYTES_A] = {0};
        a[prevec_lane_bytes_a(a_bits) - 4U + i] = 1;
        if (prevec_lane_in_side_table(a_bits, a)) {
            fprintf(stderr, "FAIL: a lane is in the side table although byte %u of its last 4 is not 0\n", i);
            return false;
        }
    }

    for (uint32_t i = 0; i < 4000000U; i++) {
        const uint8_t base = (uint8_t)(100U + next_random(&seed) % 28U);
        const uint32_t outliers = (i & 3U) == 0U ? (uint32_t)(next_random(&seed) % 17U) : 0U;
        uint16_t v[PREVEC_LANE_COLS];
        for (uint32_t c = 0; c < PREVEC_LANE_COLS; c++) {
            const uint64_t r = next_random(&seed);
            v[c] = c < outliers ? (uint16_t)r : (uint16_t)(((r >> 32) & 0x8000U) | (((uint32_t)base << 7) + r % (prevec_lane_u_max(a_bits) + 1U)));
        }
        if (!round_trip(a_bits, v, base, i & 255U, &escaped)) {
            fprintf(stderr, "FAIL: random lane %u\n", i);
            return false;
        }
        escaped ? escapes++ : inside++;
    }

    if (!check_base(a_bits, &seed)) {
        fprintf(stderr, "FAIL: another row exponent leaves fewer lanes for the side table\n");
        return false;
    }
    if (inside == 0 || escapes == 0) {
        fprintf(stderr, "FAIL: one of the two encodings was never used\n");
        return false;
    }
    printf("%u+%u lane round trip: OK (%llu packed, %llu in the side table)\n", a_bits, PREVEC_LANE_CELL_BITS - a_bits,
           (unsigned long long)inside, (unsigned long long)escapes);
    return true;
}

static bool check_fixed_lane(uint32_t a_bits, uint32_t half, const uint8_t *expected_a, const uint8_t *expected_b) {
    static const uint16_t cells[PREVEC_LANE_COLS] = {
        0x8A5, 0x120, 0x19B, 0x216, 0x291, 0xB0C, 0x387, 0x402, 0x47D, 0x4F8, 0xD73, 0x5EE, 0x669, 0x6E4, 0x75F, 0xFDA,
    };
    const uint32_t base = 100;
    uint16_t v[PREVEC_LANE_COLS], out[PREVEC_LANE_COLS];
    for (uint32_t c = 0; c < PREVEC_LANE_COLS; c++) {
        v[c] = (uint16_t)((cells[c] & 0x800U) << 4 | ((base << 7) + (cells[c] & 0x7FFU) - half));
    }
    uint8_t a[PREVEC_LANE_MAX_BYTES_A], b[PREVEC_LANE_MAX_BYTES_B];
    if (!prevec_lane_encode(a_bits, v, (uint8_t)base, a, b)) {
        fprintf(stderr, "FAIL: the fixed lane of %u+%u is in the side table\n", a_bits, 12U - a_bits);
        return false;
    }
    if (memcmp(a, expected_a, 2U * a_bits) != 0 || memcmp(b, expected_b, 2U * (12U - a_bits)) != 0) {
        fprintf(stderr, "FAIL: the fixed lane of %u+%u has other bytes than the layout says\n", a_bits, 12U - a_bits);
        return false;
    }
    prevec_lane_decode(a_bits, expected_a, expected_b, (uint8_t)base, NULL, out);
    if (memcmp(out, v, sizeof(out)) != 0) {
        fprintf(stderr, "FAIL: the bytes of the layout of %u+%u do not decode to the fixed lane\n", a_bits, 12U - a_bits);
        return false;
    }
    return true;
}

int main(void) {
    static const uint8_t a84[16] = {0x8A, 0x12, 0x19, 0x21, 0x29, 0xB0, 0x38, 0x40, 0x47, 0x4F, 0xD7, 0x5E, 0x66, 0x6E, 0x75, 0xFD};
    static const uint8_t b84[8]  = {0x05, 0x6B, 0xC1, 0x27, 0x8D, 0xE3, 0x49, 0xAF};
    static const uint8_t a66[12] = {0x89, 0x11, 0x19, 0x23, 0x2A, 0xB2, 0x3B, 0x43, 0x45, 0x4F, 0xD5, 0x5F};
    static const uint8_t b66[12] = {0x05, 0x6B, 0xC1, 0x27, 0x8D, 0xE3, 0x49, 0xAF, 0xB6, 0xB2, 0x71, 0x61};
    return check_fixed_lane(8, 8, a84, b84) && check_fixed_lane(6, 32, a66, b66) && check_split(8) && check_split(6) ? 0 : 1;
}
