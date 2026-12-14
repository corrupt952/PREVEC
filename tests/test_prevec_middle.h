/* SPDX-License-Identifier: Apache-2.0 */
#pragma once

#include "prevec_lane.h"

/* what Region B holds in a draft, which does not read it */
static inline void prevec_lane_middle_b(uint32_t a_bits, uint8_t *b) {
    memset(b, a_bits == 8U ? 0x88 : 0, 8);
    if (a_bits != 8U) memset(b + 8, 0xAA, 4);
}
