/* SPDX-License-Identifier: Apache-2.0 */
/*
 * Layout of the 8+4 and the 6+6 split. 16 columns form a lane: 2 * a_bits bytes in Region A, 2 * b_bits bytes in Region B.
 * Every weight is a cell of 12 bits: sign, code(4), low(7).
 *
 *   bf16 & 0x7FFF = (base << 7) - half + (code << 7 | low), half = 1 << (b_bits - 1)
 *
 *   8+4  A[c]                      cell[11:4] of column c
 *        B nibble c                cell[3:0] of column c
 *
 *   6+6  A[c], bits 2-7            cell[11:6] of column c, for c < 12
 *        A[k], A[4+k], A[8+k], bits 0-1   cell[11:10], cell[9:8], cell[7:6] of column 12 + k
 *        B nibble c                cell[3:0] of column c
 *        B[8+k], bits 2i and 2i+1  cell[5:4] of column 4 * i + k
 *
 * The half makes Region A alone the nearest value. When a weight does not fit, the last 4 bytes of A are 0 and the first 4
 * hold an index into the side table, which stores the 16 weights as plain BF16. A lane whose own last 4 bytes would be 0
 * goes there too.
 */
#ifndef PREVEC_LANE_H
#define PREVEC_LANE_H

#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#define PREVEC_LANE_COLS        16U
#define PREVEC_LANE_CELL_BITS   12U
#define PREVEC_LANE_MAX_BYTES_A 16U
#define PREVEC_LANE_MAX_BYTES_B 12U

static inline uint32_t prevec_lane_bytes_a(uint32_t a_bits) { return 2U * a_bits; }
static inline uint32_t prevec_lane_bytes_b(uint32_t a_bits) { return 2U * (PREVEC_LANE_CELL_BITS - a_bits); }
static inline uint32_t prevec_lane_half(uint32_t a_bits)    { return 1U << (PREVEC_LANE_CELL_BITS - a_bits - 1U); }
static inline uint32_t prevec_lane_u_max(uint32_t a_bits)   { return 2047U - prevec_lane_half(a_bits); }

/* At least 1: the shader adds it to two weights in one 32-bit word. */
static inline uint8_t prevec_lane_choose_base(uint32_t a_bits, const uint16_t *row, uint32_t cols) {
    const uint32_t u_max = prevec_lane_u_max(a_bits);
    int32_t change[257] = {0};
    for (uint32_t c = 0; c < cols; c += PREVEC_LANE_COLS) {
        uint32_t least = 0x7FFFU, most = 0;
        for (uint32_t k = 0; k < PREVEC_LANE_COLS; k++) {
            const uint32_t v = row[c + k] & 0x7FFFU;
            least = v < least ? v : least;
            most  = v > most ? v : most;
        }
        const uint32_t first = most > u_max + 128U ? (most - u_max + 127U) >> 7 : 1U;
        const uint32_t last  = least >> 7;
        if (first > last) continue;
        change[first]++;
        change[last + 1U]--;
    }
    int32_t fits = 0, best = 0;
    uint8_t base = 1;
    for (uint32_t b = 1; b < 256; b++) {
        fits += change[b];
        if (fits > best) {
            best = fits;
            base = (uint8_t)b;
        }
    }
    return base;
}

static inline bool prevec_lane_in_side_table(uint32_t a_bits, const uint8_t *a) {
    const uint8_t *last = a + prevec_lane_bytes_a(a_bits) - 4U;
    return (last[0] | last[1] | last[2] | last[3]) == 0;
}

static inline uint32_t prevec_lane_side_index(const uint8_t *a) {
    return a[0] | (uint32_t)a[1] << 8 | (uint32_t)a[2] << 16 | (uint32_t)a[3] << 24;
}

static inline bool prevec_lane_encode(uint32_t a_bits, const uint16_t v[16], uint8_t base_exp, uint8_t *a, uint8_t *b) {
    memset(a, 0, prevec_lane_bytes_a(a_bits));
    memset(b, 0, prevec_lane_bytes_b(a_bits));
    for (uint32_t c = 0; c < PREVEC_LANE_COLS; c++) {
        const int32_t u = (int32_t)(v[c] & 0x7FFFU) - ((int32_t)base_exp << 7);
        if (u < 0 || u > (int32_t)prevec_lane_u_max(a_bits)) return false;
        const uint32_t cell = (uint32_t)(v[c] >> 15) << 11 | ((uint32_t)u + prevec_lane_half(a_bits));
        b[c >> 1] |= (uint8_t)((cell & 15U) << ((c & 1U) * 4U));
        if (a_bits == 8U) {
            a[c] = (uint8_t)(cell >> 4);
            continue;
        }
        const uint32_t i = c >> 2, k = c & 3U;
        b[8U + k] |= (uint8_t)((cell >> 4 & 3U) << (2U * i));
        if (i < 3U) {
            a[c] |= (uint8_t)(cell >> 6 << 2);
        } else {
            for (uint32_t w = 0; w < 3U; w++) a[4U * w + k] |= (uint8_t)(cell >> (10U - 2U * w) & 3U);
        }
    }
    return !prevec_lane_in_side_table(a_bits, a);
}

static inline void prevec_lane_encode_side(uint32_t a_bits, uint32_t index, uint8_t *a, uint8_t *b) {
    memset(a, 0, prevec_lane_bytes_a(a_bits));
    memset(b, 0, prevec_lane_bytes_b(a_bits));
    for (uint32_t i = 0; i < 4U; i++) a[i] = (uint8_t)(index >> (8U * i));
}

static inline void prevec_lane_decode(uint32_t a_bits, const uint8_t *a, const uint8_t *b, uint8_t base_exp,
                                      const uint16_t *side, uint16_t v[16]) {
    if (prevec_lane_in_side_table(a_bits, a)) {
        memcpy(v, side + (size_t)prevec_lane_side_index(a) * PREVEC_LANE_COLS, PREVEC_LANE_COLS * sizeof(uint16_t));
        return;
    }
    for (uint32_t c = 0; c < PREVEC_LANE_COLS; c++) {
        uint32_t cell = b[c >> 1] >> ((c & 1U) * 4U) & 15U;
        const uint32_t i = c >> 2, k = c & 3U;
        if (a_bits == 8U) {
            cell |= (uint32_t)a[c] << 4;
        } else {
            cell |= (uint32_t)(b[8U + k] >> (2U * i) & 3U) << 4;
            cell |= i < 3U ? (uint32_t)(a[c] >> 2) << 6 : (a[k] & 3U) << 10 | (a[4U + k] & 3U) << 8 | (a[8U + k] & 3U) << 6;
        }
        v[c] = (uint16_t)((cell & 0x800U) << 4 | (((uint32_t)base_exp << 7) - prevec_lane_half(a_bits) + (cell & 0x7FFU)));
    }
}

#endif
