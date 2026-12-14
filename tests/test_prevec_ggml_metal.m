/* SPDX-License-Identifier: Apache-2.0 */

#include "test_prevec_common.h"

#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-metal.h"
#include "ggml-metal-device.h"
#include "ggml-metal-impl.h"

#include <mach/mach.h>
#include <math.h>
#include <pthread.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { N_USED = 2 };
enum { MODE_DRAFT = 0, MODE_EXACT = 1, MODE_VERIFY = 2 };

/* relative to the sum of |w x| of the same output, so that a row of small values is not judged by the largest row.
   A different order of additions measured up to 4e-7 */
#define SAME_BITS   0.0
#define ORDER_ERROR 1e-6

/* a draft is off by at most half of what Region B holds, and a weight is at least 128 of these steps */
static double draft_error(void) {
    return prevec_lane_half(a_bits) / 128.0;
}

typedef void * (*load_fn_t)(ggml_backend_dev_t, const char *, bool, size_t);
typedef size_t (*estimate_fn_t)(ggml_backend_dev_t, const char *, bool, size_t);
typedef bool   (*attach_fn_t)(void *, struct ggml_tensor *);
typedef void   (*attach_kept_fn_t)(struct ggml_tensor * const *, size_t);
typedef void   (*set_mode_fn_t)(ggml_backend_t, int);
typedef void   (*free_fn_t)(void *);

static load_fn_t        prevec_load;
static estimate_fn_t    prevec_estimate;
static attach_fn_t      prevec_attach;
static attach_kept_fn_t prevec_attach_kept;
static set_mode_fn_t    prevec_set_mode;
static free_fn_t        prevec_free;

static _Thread_local ggml_backend_t backend;

static struct ggml_context * new_context(void) {
    struct ggml_init_params params = {
        .mem_size   = ggml_tensor_overhead() * 32 + ggml_graph_overhead(),
        .mem_buffer = NULL,
        .no_alloc   = true,
    };
    return ggml_init(params);
}

static bool with_residual = false;

enum { SHARED_INPUT = 1, INPUT_PER_USED_EXPERT = N_USED };
static int moe_inputs = SHARED_INPUT;

static int inputs_per_column(const struct ggml_tensor * weight) {
    return weight->ne[2] > 1 ? moe_inputs : 1;
}

static void compute(struct ggml_tensor ** weights, int n_weights, int n_col, const float * input, float * output) {
    const bool is_moe = weights[0]->ne[2] > 1;
    const int64_t cols = weights[0]->ne[0];
    struct ggml_context * ctx = new_context();
    struct ggml_tensor * x   = is_moe ? ggml_new_tensor_3d(ctx, GGML_TYPE_F32, cols, moe_inputs, n_col) : ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cols, n_col);
    struct ggml_tensor * ids = is_moe ? ggml_new_tensor_2d(ctx, GGML_TYPE_I32, N_USED, n_col) : NULL;
    struct ggml_tensor * residual = with_residual ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, weights[0]->ne[1], n_col) : NULL;
    struct ggml_tensor * y[4];
    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    for (int i = 0; i < n_weights; i++) {
        y[i] = is_moe ? ggml_mul_mat_id(ctx, weights[i], x, ids) : ggml_mul_mat(ctx, weights[i], x);
        if (residual) {
            y[i] = ggml_add(ctx, y[i], residual);
        }
        ggml_build_forward_expand(gf, y[i]);
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    ggml_backend_tensor_set(x, input, 0, ggml_nbytes(x));
    if (residual) {
        float * values = malloc(ggml_nbytes(residual));
        for (int64_t i = 0; i < ggml_nelements(residual); i++) {
            values[i] = (float)((i * 7919) % 1000) / 777.0f - 0.6f;
        }
        ggml_backend_tensor_set(residual, values, 0, ggml_nbytes(residual));
        free(values);
    }
    if (is_moe) {
        int32_t * used = malloc(ggml_nbytes(ids));
        for (int i = 0; i < n_col; i++) {
            used[i * N_USED + 0] = i % N_EXPERT;
            used[i * N_USED + 1] = (i + 1) % N_EXPERT;
        }
        ggml_backend_tensor_set(ids, used, 0, ggml_nbytes(ids));
        free(used);
    }
    if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "FATAL: ggml_backend_graph_compute failed\n");
        exit(1);
    }
    for (int i = 0; i < n_weights; i++) {
        ggml_backend_tensor_get(y[i], output, 0, ggml_nbytes(y[i]));
        output += ggml_nelements(y[i]);
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

static void compute_reference(struct ggml_tensor * bf16, int n_col, const float * input, float * output, double * scale) {
    const size_t cols = (size_t)bf16->ne[0], rows = (size_t)bf16->ne[1];
    const int n_used = bf16->ne[2] > 1 ? N_USED : 1;
    const int n_inputs = inputs_per_column(bf16);
    uint16_t * w = malloc(ggml_nbytes(bf16));
    ggml_backend_tensor_get(bf16, w, 0, ggml_nbytes(bf16));
    for (int i = 0; i < n_col; i++) {
        for (int u = 0; u < n_used; u++) {
            const size_t expert = n_used > 1 ? (size_t)(i + u) % N_EXPERT : 0;
            const float * x = input + (size_t)(i * n_inputs + u % n_inputs) * cols;
            for (size_t r = 0; r < rows; r++) {
                const uint16_t * row = w + (expert * rows + r) * cols;
                double sum = 0.0, magnitude = 0.0;
                for (size_t c = 0; c < cols; c++) {
                    const uint32_t bits = (uint32_t)row[c] << 16;
                    float value;
                    memcpy(&value, &bits, sizeof(value));
                    const double product = (double)value * (double)x[c];
                    sum       += product;
                    magnitude += fabs(product);
                }
                *output++ = (float)sum;
                *scale++  = magnitude;
            }
        }
    }
    free(w);
}

static size_t count_different(const float * a, const float * b, size_t n) {
    size_t n_different = 0;
    for (size_t i = 0; i < n; i++) {
        n_different += memcmp(&a[i], &b[i], sizeof(float)) != 0;
    }
    return n_different;
}

static void check(const char * what, struct ggml_tensor * bf16, struct ggml_tensor ** prevec, int n_prevec, int n_col, double max_error) {
    const size_t n_input = (size_t)bf16->ne[0] * n_col * inputs_per_column(bf16);
    const size_t n       = (size_t)bf16->ne[1] * n_col * (bf16->ne[2] > 1 ? N_USED : 1);
    float * input    = malloc(n_input * sizeof(float));
    float * expected = malloc(n * sizeof(float));
    float * actual   = malloc(n * n_prevec * sizeof(float));
    for (size_t i = 0; i < n_input; i++) {
        input[i] = (float)(next_random() >> 8) / (float)(1u << 23) - 1.0f;
    }
    compute(&bf16, 1, n_col, input, expected);
    compute(prevec, n_prevec, n_col, input, actual);

    size_t n_different = 0;
    for (size_t i = 0; i < n * n_prevec; i++) {
        n_different += memcmp(&expected[i % n], &actual[i], sizeof(float)) != 0;
    }
    /* the BF16 kernels for wide inputs are off by up to 2e-3 themselves, so other bits are compared with the true sums */
    double * scale = malloc(n * sizeof(double));
    if (n_different > 0) {
        compute_reference(bf16, n_col, input, expected, scale);
    }
    double largest = 0.0, error = 0.0;
    for (size_t i = 0; i < n; i++) {
        largest = fmax(largest, fabs((double)expected[i]));
    }
    for (size_t i = 0; n_different > 0 && i < n * n_prevec; i++) {
        const double d = fabs((double)expected[i % n] - (double)actual[i]);
        error        = isfinite(d) ? fmax(error, d / scale[i % n]) : INFINITY;
    }
    free(scale);
    /* a draft that changes nothing did not follow the mode */
    const bool ok = largest > 0.0 && (max_error == SAME_BITS ? n_different == 0 : error <= max_error) &&
                    (max_error <= ORDER_ERROR || n_different > 0);
    report(ok, what, n_col, n_different, n * n_prevec, error);
    free(input);
    free(expected);
    free(actual);
}

enum { VERIFY_MIN_COL = 2, VERIFY_MAX_COL = 16 };

static size_t n_standard_differs = 0;

static void report_premise(void) {
    const bool ok = n_standard_differs > 0;
    report(ok, "premise: llama.cpp adds several columns in another order than one", 0, ok ? 0 : 1, 1, 0.0);
    n_standard_differs = 0;
}

/* the standard BF16 kernel gives other bits for several columns than for one */
static void check_verify(const char * what, struct ggml_tensor * bf16, struct ggml_tensor ** prevec, int n_prevec, int n_col) {
    if (n_col < VERIFY_MIN_COL || n_col > VERIFY_MAX_COL) {
        check(what, bf16, prevec, n_prevec, n_col, n_col == 1 ? SAME_BITS : ORDER_ERROR);
        return;
    }
    const size_t cols = (size_t)bf16->ne[0], rows = (size_t)bf16->ne[1], n = rows * n_col;
    float * input    = malloc(cols * n_col * sizeof(float));
    float * single   = malloc(n * sizeof(float));
    float * standard = malloc(n * sizeof(float));
    float * actual   = malloc(n * n_prevec * sizeof(float));
    for (size_t i = 0; i < cols * n_col; i++) {
        input[i] = (float)(next_random() >> 8) / (float)(1u << 23) - 1.0f;
    }
    for (int i = 0; i < n_col; i++) {
        compute(&bf16, 1, 1, input + (size_t)i * cols, single + (size_t)i * rows);
    }
    compute(&bf16, 1, n_col, input, standard);
    compute(prevec, n_prevec, n_col, input, actual);
    size_t n_different = 0;
    for (int k = 0; k < n_prevec; k++) {
        n_different += count_different(single, actual + k * n, n);
    }
    n_standard_differs += count_different(single, standard, n);
    report(n_different == 0, what, n_col, n_different, n * n_prevec, 0.0);
    free(input);
    free(single);
    free(standard);
    free(actual);
}

static void * load_container(const char * path, bool core_only) {
    return prevec_load(ggml_backend_get_device(backend), path, core_only, 0);
}

static void * load(const char * path, struct ggml_tensor * linear, struct ggml_tensor * experts) {
    void * ctx = load_container(path, false);
    if (!ctx || !prevec_attach(ctx, linear) || (experts && !prevec_attach(ctx, experts))) {
        fprintf(stderr, "FATAL: cannot load %s\n", path);
        exit(1);
    }
    return ctx;
}

static void compute_each(struct ggml_tensor ** weights, int n_weights, int n_col, float ** inputs, float ** outputs) {
    struct ggml_context * ctx = new_context();
    struct ggml_tensor * x[4];
    struct ggml_tensor * y[4];
    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    for (int i = 0; i < n_weights; i++) {
        x[i] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, weights[i]->ne[0], n_col);
        y[i] = ggml_mul_mat(ctx, weights[i], x[i]);
        ggml_build_forward_expand(gf, y[i]);
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    for (int i = 0; i < n_weights; i++) {
        ggml_backend_tensor_set(x[i], inputs[i], 0, ggml_nbytes(x[i]));
    }
    if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "FATAL: ggml_backend_graph_compute failed\n");
        exit(1);
    }
    for (int i = 0; i < n_weights; i++) {
        ggml_backend_tensor_get(y[i], outputs[i], 0, ggml_nbytes(y[i]));
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

static void check_each(const char * what, struct ggml_tensor ** bf16, struct ggml_tensor ** prevec, int n_weights, int n_col) {
    float * inputs[4], * expected[4], * actual[4];
    size_t n_different = 0, n = 0;
    for (int i = 0; i < n_weights; i++) {
        const size_t n_input  = (size_t)bf16[i]->ne[0] * n_col;
        const size_t n_output = (size_t)bf16[i]->ne[1] * n_col;
        inputs[i]   = malloc(n_input * sizeof(float));
        expected[i] = malloc(n_output * sizeof(float));
        actual[i]   = malloc(n_output * sizeof(float));
        for (size_t j = 0; j < n_input; j++) {
            inputs[i][j] = (float)(next_random() >> 8) / (float)(1u << 23) - 1.0f;
        }
    }
    compute_each(bf16, n_weights, n_col, inputs, expected);
    compute_each(prevec, n_weights, n_col, inputs, actual);
    for (int i = 0; i < n_weights; i++) {
        const size_t n_output = (size_t)bf16[i]->ne[1] * n_col;
        for (size_t j = 0; j < n_output; j++) {
            n_different += memcmp(&expected[i][j], &actual[i][j], sizeof(float)) != 0;
        }
        n += n_output;
        free(inputs[i]);
        free(expected[i]);
        free(actual[i]);
    }
    report(n_different == 0, what, n_col, n_different, n, 0.0);
}

static void run_pair(const char * tool, NSString * dir) {
    static const int columns[] = { 1, 2, 5, 9, 17, 65, 200 };
    enum { BIG_ROWS = 521, BIG_COLS = 1024, SMALL_ROWS = 137, SMALL_COLS = 256 };

    NSString * model = [dir stringByAppendingPathComponent:@"pair.gguf"];
    const size_t big_bytes   = (size_t)BIG_ROWS * BIG_COLS * sizeof(uint16_t);
    const size_t small_bytes = (size_t)SMALL_ROWS * SMALL_COLS * sizeof(uint16_t);
    uint16_t * big   = malloc(big_bytes);
    uint16_t * small = malloc(small_bytes);
    fill_weights(big, BIG_ROWS, BIG_COLS);
    fill_weights(small, SMALL_ROWS, SMALL_COLS);
    spec_t specs[8];
    int n = 0;
    specs[n++] = (spec_t){ LINEAR_NAME,       GGML_TYPE_BF16, 2, { BIG_COLS, BIG_ROWS, 1 },     big };
    specs[n++] = (spec_t){ SMALL_LINEAR_NAME, GGML_TYPE_BF16, 2, { SMALL_COLS, SMALL_ROWS, 1 }, small };
    if (!write_gguf(model.UTF8String, specs, add_extras(specs, n), 0, 0, false)) {
        fprintf(stderr, "FATAL: cannot write to %s\n", dir.UTF8String);
        exit(1);
    }

    struct ggml_context * ctx = new_context();
    struct ggml_tensor * bf16[2] = { ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, BIG_COLS, BIG_ROWS), ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, SMALL_COLS, SMALL_ROWS) };
    struct ggml_tensor * packed[2] = { ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, BIG_COLS, BIG_ROWS), ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, SMALL_COLS, SMALL_ROWS) };
    ggml_set_name(packed[0], LINEAR_NAME);
    ggml_set_name(packed[1], SMALL_LINEAR_NAME);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    ggml_backend_buffer_clear(buf, 0);
    ggml_backend_tensor_set(bf16[0], big, 0, big_bytes);
    ggml_backend_tensor_set(bf16[1], small, 0, small_bytes);

    prevec_set_mode(backend, MODE_EXACT);
    NSString * path = [dir stringByAppendingPathComponent:@"pair.pvx"];
    pack(tool, model, path);
    void * container = load_container(path.UTF8String, false);
    if (!container || !prevec_attach(container, packed[0]) || !prevec_attach(container, packed[1])) {
        fprintf(stderr, "FATAL: cannot load %s\n", path.UTF8String);
        exit(1);
    }
    printf("two matrices in one container, %d x %d and %d x %d\n", BIG_ROWS, BIG_COLS, SMALL_ROWS, SMALL_COLS);
    struct ggml_tensor * bf16_reversed[2]   = { bf16[1], bf16[0] };
    struct ggml_tensor * packed_reversed[2] = { packed[1], packed[0] };
    for (size_t i = 0; i < sizeof(columns) / sizeof(columns[0]); i++) {
        check_each("big, then small", bf16, packed, 2, columns[i]);
        check_each("small, then big", bf16_reversed, packed_reversed, 2, columns[i]);
    }
    prevec_free(container);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    free(big);
    free(small);
}

static void set_draft_weights(struct ggml_tensor * t, NSString * pvx, const char * name) {
    NSData * file = read_bytes(pvx);
    const uint8_t * bytes = file.bytes;
    const struct ggml_prevec_header * h  = file.bytes;
    const struct ggml_prevec_entry * toc = (const struct ggml_prevec_entry *)(bytes + sizeof(*h));
    uint8_t middle[PREVEC_LANE_MAX_BYTES_B];
    prevec_lane_middle_b(a_bits, middle);
    for (uint32_t i = 0; i < h->n_entries; i++) {
        if (strcmp(toc[i].name, name) != 0) {
            continue;
        }
        const size_t n = (size_t)toc[i].rows * toc[i].cols;
        uint16_t * w = malloc(n * sizeof(uint16_t));
        for (size_t c = 0; c < n; c += PREVEC_LANE_COLS) {
            const uint8_t * a = bytes + toc[i].a_offset + c / PREVEC_LANE_COLS * prevec_lane_bytes_a(a_bits);
            prevec_lane_decode(a_bits, a, middle, bytes[toc[i].base_exp_offset + c / toc[i].cols],
                               (const uint16_t *)(bytes + toc[i].side_offset), w + c);
        }
        ggml_backend_tensor_set(t, w, toc[i].expert * n * sizeof(uint16_t), n * sizeof(uint16_t));
        free(w);
    }
}

static size_t estimate(const char * pvx, const char * cold_ssd, size_t kept_bytes) {
    if (cold_ssd) {
        setenv("LLAMA_PREVEC_COLD_SSD", cold_ssd, 1);
    }
    const size_t bytes = prevec_estimate(ggml_backend_get_device(backend), pvx, false, kept_bytes);
    unsetenv("LLAMA_PREVEC_COLD_SSD");
    return bytes;
}

static void check_choice_of_ssd(const char * dense, const char * with_experts) {
    /* no GPU has this much, so nothing fits next to it */
    const size_t too_much  = (size_t)1 << 50;
    const size_t in_memory = estimate(dense, "0", 0), on_ssd = estimate(dense, "1", 0);
    const struct { const char * what; bool ok; } choices[] = {
        { "a dense model that fits stays in memory",             in_memory != on_ssd && estimate(dense, NULL, 0) == in_memory },
        { "a dense model that does not fit goes to the SSD",     in_memory != on_ssd && estimate(dense, NULL, too_much) == on_ssd },
        { "COLD_SSD=0 keeps a model that does not fit in memory", in_memory != on_ssd && estimate(dense, "0", too_much) == in_memory },
        { "experts that do not fit stay in memory",              estimate(with_experts, NULL, too_much) == estimate(with_experts, "0", 0) },
    };
    for (size_t i = 0; i < sizeof(choices) / sizeof(choices[0]); i++) {
        report(choices[i].ok, choices[i].what, 0, choices[i].ok ? 0 : 1, 1, 0.0);
    }
}

static void run_size(const char * tool, NSString * dir, int rows, int cols, bool with_experts) {
    static const int columns[] = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 65, 128, 200, 512 };
    const size_t n_columns = sizeof(columns) / sizeof(columns[0]);

    NSString * model    = [dir stringByAppendingPathComponent:@"model.gguf"];
    const size_t bytes  = (size_t)rows * cols * sizeof(uint16_t);
    uint16_t * linear   = malloc(bytes);
    uint16_t * experts  = malloc(N_EXPERT * bytes);
    fill_weights(linear, rows, cols);
    fill_weights(experts, (size_t)N_EXPERT * rows, cols);
    NSString * dense    = [dir stringByAppendingPathComponent:@"dense.gguf"];
    if (!write_matrices(model.UTF8String, rows, cols, linear, with_experts ? experts : NULL) ||
        !write_matrices(dense.UTF8String, rows, cols, linear, NULL)) {
        fprintf(stderr, "FATAL: cannot write to %s\n", dir.UTF8String);
        exit(1);
    }

    struct ggml_context * ctx = new_context();
    struct ggml_tensor * bf16_linear  = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, cols, rows);
    struct ggml_tensor * bf16_experts = ggml_new_tensor_3d(ctx, GGML_TYPE_BF16, cols, rows, N_EXPERT);
    struct ggml_tensor * draft_linear  = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, cols, rows);
    struct ggml_tensor * draft_experts = ggml_new_tensor_3d(ctx, GGML_TYPE_BF16, cols, rows, N_EXPERT);
    struct ggml_tensor * linears[2] = { ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, cols, rows), ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, cols, rows) };
    struct ggml_tensor * moe        = ggml_new_tensor_3d(ctx, GGML_TYPE_BF16, cols, rows, N_EXPERT);
    ggml_set_name(linears[0], LINEAR_NAME);
    ggml_set_name(linears[1], LINEAR_NAME);
    ggml_set_name(moe, EXPERTS_NAME);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    /* the PREVEC tensors stay zero, so that reading them instead of the container cannot pass */
    ggml_backend_buffer_clear(buf, 0);
    ggml_backend_tensor_set(bf16_linear, linear, 0, bytes);
    ggml_backend_tensor_set(bf16_experts, experts, 0, N_EXPERT * bytes);

    NSString * path = [dir stringByAppendingPathComponent:@"model.pvx"];
    pack(tool, model, path);
    printf("%d x %d\n", rows, cols);
    check_region0("Region 0 equals the input", path, model);
    {
        NSData * file = read_bytes(path);
        const struct ggml_prevec_header * h = file.bytes;
        const size_t scratch = cols % 64 != 0 ? (size_t)rows * cols * sizeof(uint16_t) : 0;
        const size_t want = h->region_a_size + h->region_b_size + scratch;
        const size_t got  = prevec_estimate(ggml_backend_get_device(backend), path.UTF8String, false, 0);
        report(got == want, "the estimate counts the expanded matrix of a width other than 64", 0, got == want ? 0 : 1, 1, 0.0);
    }
    void * memory = load(path.UTF8String, linears[0], with_experts ? moe : NULL);
    set_draft_weights(draft_linear, path, LINEAR_NAME);
    set_draft_weights(draft_experts, path, EXPERTS_NAME);

    for (size_t i = 0; i < n_columns; i++) {
        const int n_col = columns[i];
        prevec_set_mode(backend, MODE_EXACT);
        check("exact", bf16_linear, &linears[0], 1, n_col, SAME_BITS);
        with_residual = true;
        check("exact, residual", bf16_linear, &linears[0], 1, n_col, SAME_BITS);
        with_residual = false;
        if (with_experts) {
            check("exact, experts", bf16_experts, &moe, 1, n_col, SAME_BITS);
            moe_inputs = INPUT_PER_USED_EXPERT;
            check("exact, experts, own inputs", bf16_experts, &moe, 1, n_col, SAME_BITS);
            moe_inputs = SHARED_INPUT;
        }
        prevec_set_mode(backend, MODE_VERIFY);
        check_verify("verify", bf16_linear, &linears[0], 1, n_col);
        if (with_experts) {
            check("verify, experts", bf16_experts, &moe, 1, n_col, SAME_BITS);
            moe_inputs = INPUT_PER_USED_EXPERT;
            check("verify, experts, own inputs", bf16_experts, &moe, 1, n_col, SAME_BITS);
            moe_inputs = SHARED_INPUT;
        }
    }

    report_premise();

    NSString * ssd_path = [dir stringByAppendingPathComponent:@"model-ssd.pvx"];
    pack(tool, dense, ssd_path);
    setenv("LLAMA_PREVEC_COLD_SSD", "1", 1);
    void * ssd = load(ssd_path.UTF8String, linears[1], NULL);
    setenv("LLAMA_PREVEC_COLD_SSD", "0", 1);
    void * in_memory = load_container(ssd_path.UTF8String, false);
    unsetenv("LLAMA_PREVEC_COLD_SSD");
    const bool from_ssd = in_memory && ggml_metal_prevec_size(ssd) != ggml_metal_prevec_size(in_memory);
    report(from_ssd, "the SSD file is read from the SSD", 0, from_ssd ? 0 : 1, 1, 0.0);
    prevec_free(in_memory);
    if (with_experts) {
        check_choice_of_ssd(ssd_path.UTF8String, path.UTF8String);
    }

    printf("both containers together, from memory and from the SSD, %d x %d\n", rows, cols);
    for (size_t i = 0; i < n_columns; i++) {
        prevec_set_mode(backend, MODE_EXACT);
        check("exact", bf16_linear, linears, 2, columns[i], SAME_BITS);
        prevec_set_mode(backend, MODE_VERIFY);
        check_verify("verify", bf16_linear, linears, 2, columns[i]);
    }
    n_standard_differs = 0;
    prevec_set_mode(backend, MODE_DRAFT);
    for (int s = 0; s < 2; s++) {
        const bool rounds = has_lane_outside_side_table(s == 0 ? path : ssd_path, LINEAR_NAME);
        for (size_t i = 0; i < n_columns; i++) {
            check(s == 0 ? "draft" : "draft, SSD", bf16_linear, &linears[s], 1, columns[i], rounds ? draft_error() : SAME_BITS);
            check("draft equals Region A", draft_linear, &linears[s], 1, columns[i], columns[i] == 1 || columns[i] > 8 ? SAME_BITS : ORDER_ERROR);
        }
    }
    if (with_experts) {
        for (size_t i = 0; i < n_columns; i++) {
            check("draft, experts", bf16_experts, &moe, 1, columns[i], draft_error());
            check("draft experts equal A", draft_experts, &moe, 1, columns[i], SAME_BITS);
            moe_inputs = INPUT_PER_USED_EXPERT;
            check("draft experts equal A, own inputs", draft_experts, &moe, 1, columns[i], SAME_BITS);
            moe_inputs = SHARED_INPUT;
        }
    }

    prevec_free(memory);
    prevec_free(ssd);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    free(linear);
    free(experts);
}

/* the kernel depends on the column count: the widths of 192 columns that run_size does not reach */
static void run_kernel_choices(const char * tool, NSString * dir) {
    static const struct { int rows, cols, columns[4]; } cases[] = {
        { 137, 192, { 2, 3, 12 } },
    };
    prevec_set_mode(backend, MODE_EXACT);
    for (size_t c = 0; c < sizeof(cases) / sizeof(cases[0]); c++) {
        const int rows = cases[c].rows, cols = cases[c].cols;
        NSString * model   = [dir stringByAppendingPathComponent:@"choices.gguf"];
        const size_t bytes = (size_t)rows * cols * sizeof(uint16_t);
        uint16_t * linear  = malloc(bytes);
        fill_weights(linear, rows, cols);
        if (!write_matrices(model.UTF8String, rows, cols, linear, NULL)) {
            fprintf(stderr, "FATAL: cannot write to %s\n", dir.UTF8String);
            exit(1);
        }
        struct ggml_context * ctx = new_context();
        struct ggml_tensor * bf16   = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, cols, rows);
        struct ggml_tensor * packed = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, cols, rows);
        ggml_set_name(packed, LINEAR_NAME);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        ggml_backend_buffer_clear(buf, 0);
        ggml_backend_tensor_set(bf16, linear, 0, bytes);
        NSString * path = [dir stringByAppendingPathComponent:@"choices.pvx"];
        pack(tool, model, path);
        printf("%d x %d\n", rows, cols);
        void * container = load(path.UTF8String, packed, NULL);
        for (const int * n_col = cases[c].columns; *n_col != 0; n_col++) {
            check("exact", bf16, &packed, 1, *n_col, SAME_BITS);
        }
        prevec_free(container);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        free(linear);
    }
}

static void run_empty_side_table(const char * tool, NSString * dir) {
    enum { ROWS = 64, COLS = 1024 };
    static uint16_t w[ROWS * COLS];
    for (size_t i = 0; i < ROWS * COLS; i++) {
        const uint32_t v = next_random();
        w[i] = (uint16_t)((v >> 31) << 15 | (110u + (v >> 8) % 6u) << 7 | ((v >> 16) & 0x7Fu));
    }
    NSString * model = [dir stringByAppendingPathComponent:@"even.gguf"];
    NSString * path  = [dir stringByAppendingPathComponent:@"even.pvx"];
    write_matrices(model.UTF8String, ROWS, COLS, w, NULL);
    pack(tool, model, path);
    NSData * file = read_bytes(path);
    const struct ggml_prevec_header * h = file.bytes;
    const struct ggml_prevec_entry * e = (const struct ggml_prevec_entry *)((const uint8_t *)file.bytes + sizeof(*h));
    const uint64_t end = e->side_offset + GGML_PREVEC_SIDE_BYTES;
    const bool ok = e->n_side == 0 && e->side_offset > e->a_offset && end <= h->region_a_offset + h->region_a_size;
    printf("no lane in the side table, %d x %d\n", ROWS, COLS);
    report(ok, "the side table is not empty", 0, ok ? 0 : 1, 1, 0.0);

    struct ggml_context * ctx = new_context();
    struct ggml_tensor * bf16   = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, COLS, ROWS);
    struct ggml_tensor * packed = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, COLS, ROWS);
    ggml_set_name(packed, LINEAR_NAME);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    ggml_backend_buffer_clear(buf, 0);
    ggml_backend_tensor_set(bf16, w, 0, sizeof(w));
    void * container = load(path.UTF8String, packed, NULL);
    prevec_set_mode(backend, MODE_EXACT);
    check("exact", bf16, &packed, 1, 1, SAME_BITS);
    check("exact", bf16, &packed, 1, 128, SAME_BITS);
    prevec_free(container);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

/* the last 4 bytes of Region A decide whether a lane is in the side table: lanes in which every choice of the words is 0 */
static void run_zero_words(const char * tool, NSString * dir) {
    enum { N_VALUES = 5, LANES = 50, ROWS = 13, COLS = LANES * PREVEC_LANE_COLS, BASE = 110 };
    const uint32_t values[N_VALUES] = { 0, 928, 1184, 1760, prevec_lane_u_max(a_bits) };
    static uint16_t w[ROWS * COLS];
    for (size_t i = 0; i < ROWS * COLS; i++) {
        size_t choice = i / PREVEC_LANE_COLS;
        for (size_t group = i % PREVEC_LANE_COLS / 4; group > 0; group--) {
            choice /= N_VALUES;
        }
        w[i] = (uint16_t)((BASE << 7) + values[choice % N_VALUES]);
    }
    NSString * model = [dir stringByAppendingPathComponent:@"zero-words.gguf"];
    NSString * path  = [dir stringByAppendingPathComponent:@"zero-words.pvx"];
    write_matrices(model.UTF8String, ROWS, COLS, w, NULL);
    pack(tool, model, path);
    NSData * file = read_bytes(path);
    const struct ggml_prevec_entry * e = (const struct ggml_prevec_entry *)((const uint8_t *)file.bytes + sizeof(struct ggml_prevec_header));
    const uint8_t * a = (const uint8_t *)file.bytes + e->a_offset;
    const uint32_t n_words = prevec_lane_bytes_a(a_bits) / 4;
    size_t n_zero[4] = { 0 };
    for (size_t l = 0; l < ROWS * LANES; l++) {
        const uint8_t * lane = a + l * prevec_lane_bytes_a(a_bits);
        for (uint32_t i = 0; i < n_words && !prevec_lane_in_side_table(a_bits, lane); i++) {
            static const uint8_t zero[4];
            n_zero[i] += memcmp(lane + 4 * i, zero, sizeof(zero)) == 0;
        }
    }
    bool ok = e->n_side > 0 && e->n_side < ROWS * LANES;
    for (uint32_t i = 0; i + 1 < n_words; i++) {
        ok &= n_zero[i] > 0;
    }
    printf("lanes with words of 0 in Region A, %d x %d\n", ROWS, COLS);
    report(ok, "each word is 0 outside the side table", 0, ok ? 0 : 1, 1, 0.0);

    struct ggml_context * ctx = new_context();
    struct ggml_tensor * bf16   = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, COLS, ROWS);
    struct ggml_tensor * draft  = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, COLS, ROWS);
    struct ggml_tensor * packed = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, COLS, ROWS);
    ggml_set_name(packed, LINEAR_NAME);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    ggml_backend_buffer_clear(buf, 0);
    ggml_backend_tensor_set(bf16, w, 0, sizeof(w));
    void * container = load(path.UTF8String, packed, NULL);
    set_draft_weights(draft, path, LINEAR_NAME);
    prevec_set_mode(backend, MODE_EXACT);
    check("exact", bf16, &packed, 1, 1, SAME_BITS);
    check("exact", bf16, &packed, 1, 128, SAME_BITS);
    prevec_set_mode(backend, MODE_DRAFT);
    check("draft equals Region A", draft, &packed, 1, 1, SAME_BITS);
    prevec_set_mode(backend, MODE_EXACT);
    prevec_free(container);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

static size_t count_threads(void) {
    thread_act_array_t threads = NULL;
    mach_msg_type_number_t n = 0;
    if (task_threads(mach_task_self(), &threads, &n) != KERN_SUCCESS) {
        fprintf(stderr, "FATAL: cannot count the threads\n");
        exit(1);
    }
    for (mach_msg_type_number_t i = 0; i < n; i++) {
        mach_port_deallocate(mach_task_self(), threads[i]);
    }
    vm_deallocate(mach_task_self(), (vm_address_t)threads, n * sizeof(threads[0]));
    return n;
}

/* a load that leaves a thread behind hangs the process after about 90 loads, so stop long before that */
static void run_many_loads(NSString * dir) {
    enum { N_LOADS = 120, MAX_NEW_THREADS = 16 };
    NSString * path = [dir stringByAppendingPathComponent:@"even.pvx"];
    const size_t before = count_threads();
    int n_loads = 0;
    while (n_loads < N_LOADS && count_threads() < before + MAX_NEW_THREADS) {
        void * container = load_container(path.UTF8String, false);
        if (!container) {
            break;
        }
        prevec_free(container);
        n_loads++;
    }
    printf("%d loads in one process, %zu threads before and %zu after\n", n_loads, before, count_threads());
    report(n_loads == N_LOADS, "many loads", 0, (size_t)(N_LOADS - n_loads), N_LOADS, 0.0);
}

typedef struct {
    ggml_backend_t       backend;
    struct ggml_tensor * weight;
    int                  n_col;
    const float *        input;
    const float *        expected;
    size_t               n_different;
} worker_t;

enum { N_REPEAT = 50 };

static void * run_worker(void * arg) {
    worker_t * w = arg;
    backend = w->backend;
    const size_t n = (size_t)w->weight->ne[1] * w->n_col;
    float * actual = malloc(n * sizeof(float));
    for (int i = 0; i < N_REPEAT; i++) {
        @autoreleasepool {
            compute(&w->weight, 1, w->n_col, w->input, actual);
        }
        w->n_different += count_different(w->expected, actual, n);
    }
    free(actual);
    return NULL;
}

typedef struct {
    ggml_backend_t        backend;
    struct ggml_tensor ** weights;
    int                   n_weights;
    int                   n_col;
    const float *         input;
    const float *         expected;
    size_t                n;
    size_t                n_different;
} many_worker_t;

static void * run_many_worker(void * arg) {
    many_worker_t * w = arg;
    backend = w->backend;
    float * actual = malloc(w->n * sizeof(float));
    for (int i = 0; i < N_REPEAT; i++) {
        @autoreleasepool {
            compute(w->weights, w->n_weights, w->n_col, w->input, actual);
        }
        w->n_different += count_different(w->expected, actual, w->n);
    }
    free(actual);
    return NULL;
}

static size_t count_different_when_queued(struct ggml_tensor ** weights, int n_weights, int n_col, const float * input, const float * expected) {
    enum { N_GRAPHS = 2, N_ROUNDS = 30 };
    struct ggml_context * ctx[N_GRAPHS];
    struct ggml_tensor * x[N_GRAPHS], * y[N_GRAPHS][4];
    struct ggml_cgraph * gf[N_GRAPHS];
    ggml_backend_buffer_t buf[N_GRAPHS];
    for (int g = 0; g < N_GRAPHS; g++) {
        ctx[g] = new_context();
        x[g]   = ggml_new_tensor_2d(ctx[g], GGML_TYPE_F32, weights[0]->ne[0], n_col);
        gf[g]  = ggml_new_graph(ctx[g]);
        for (int i = 0; i < n_weights; i++) {
            y[g][i] = ggml_mul_mat(ctx[g], weights[i], x[g]);
            ggml_build_forward_expand(gf[g], y[g][i]);
        }
        buf[g] = ggml_backend_alloc_ctx_tensors(ctx[g], backend);
        ggml_backend_tensor_set(x[g], input, 0, ggml_nbytes(x[g]));
    }
    for (int i = 0; i < N_ROUNDS * N_GRAPHS; i++) {
        if (ggml_backend_graph_compute_async(backend, gf[i % N_GRAPHS]) != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "FATAL: ggml_backend_graph_compute_async failed\n");
            exit(1);
        }
    }
    ggml_backend_synchronize(backend);
    size_t n_different = 0;
    for (int g = 0; g < N_GRAPHS; g++) {
        const float * want = expected;
        for (int i = 0; i < n_weights; i++) {
            const size_t n = ggml_nelements(y[g][i]);
            float * actual = malloc(n * sizeof(float));
            ggml_backend_tensor_get(y[g][i], actual, 0, ggml_nbytes(y[g][i]));
            n_different += count_different(want, actual, n);
            want += n;
            free(actual);
        }
        ggml_backend_buffer_free(buf[g]);
        ggml_free(ctx[g]);
    }
    return n_different;
}

/* the matrices of a container that stays on the SSD take turns in the slots of the backend that runs them: two backends must not share them */
static void run_ssd_two_backends(const char * tool, NSString * dir, const char * placement, int largest) {
    enum { COLS = 1024, N_COL = 5, N_W = 4 };
    /* with 901 rows, the largest starts off a 16 KiB page of the file in both splits */
    const int rows[N_W] = { largest, 1500, 1031, 901 };
    static const char * const names[N_W] = { LINEAR_NAME, SMALL_LINEAR_NAME, "blk.0.attn_v.weight", "blk.0.attn_output.weight" };
    NSString * model = [dir stringByAppendingPathComponent:@"ssd-two.gguf"];
    NSString * path  = [dir stringByAppendingPathComponent:@"ssd-two.pvx"];
    uint16_t * w[N_W];
    spec_t specs[8];
    int n_specs = 0;
    size_t n = 0;
    for (int i = 0; i < N_W; i++) {
        w[i] = malloc((size_t)rows[i] * COLS * sizeof(uint16_t));
        fill_weights(w[i], rows[i], COLS);
        specs[n_specs++] = (spec_t){ names[i], GGML_TYPE_BF16, 2, { COLS, rows[i], 1 }, w[i] };
        n += (size_t)rows[i] * N_COL;
    }
    if (!write_gguf(model.UTF8String, specs, add_extras(specs, n_specs), 0, 0, false)) {
        fprintf(stderr, "FATAL: cannot write to %s\n", dir.UTF8String);
        exit(1);
    }
    pack(tool, model, path);

    struct ggml_context * ctx = new_context();
    struct ggml_tensor * bf16[N_W], * packed[N_W];
    for (int i = 0; i < N_W; i++) {
        bf16[i]   = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, COLS, rows[i]);
        packed[i] = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, COLS, rows[i]);
        ggml_set_name(packed[i], names[i]);
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    ggml_backend_buffer_clear(buf, 0);
    for (int i = 0; i < N_W; i++) {
        ggml_backend_tensor_set(bf16[i], w[i], 0, (size_t)rows[i] * COLS * sizeof(uint16_t));
    }
    setenv("LLAMA_PREVEC_COLD_SSD", "1", 1);
    void * container = load_container(path.UTF8String, false);
    unsetenv("LLAMA_PREVEC_COLD_SSD");
    for (int i = 0; container && i < N_W; i++) {
        if (!prevec_attach(container, packed[i])) {
            container = NULL;
        }
    }
    if (!container) {
        fprintf(stderr, "FATAL: cannot load %s\n", path.UTF8String);
        exit(1);
    }

    printf("matrices on the SSD, two backends, %d x %d and three more, %s\n", rows[0], COLS, placement);
    setenv("LLAMA_PREVEC_COLD_SSD", "0", 1);
    void * in_memory = load_container(path.UTF8String, false);
    unsetenv("LLAMA_PREVEC_COLD_SSD");
    const bool smaller = in_memory && ggml_metal_prevec_size(container) < ggml_metal_prevec_size(in_memory);
    report(smaller, "two slots take less than Region B", 0, smaller ? 0 : 1, 1, 0.0);
    prevec_free(in_memory);
    ggml_backend_t first  = backend;
    ggml_backend_t second = ggml_backend_metal_init();
    float * input    = malloc((size_t)COLS * N_COL * sizeof(float));
    float * expected = malloc(n * sizeof(float));
    for (size_t i = 0; i < (size_t)COLS * N_COL; i++) {
        input[i] = (float)(next_random() >> 8) / (float)(1u << 23) - 1.0f;
    }
    prevec_set_mode(first, MODE_EXACT);
    prevec_set_mode(second, MODE_EXACT);
    compute(bf16, N_W, N_COL, input, expected);

    many_worker_t workers[2] = {
        { first,  packed, N_W, N_COL, input, expected, n, 0 },
        { second, packed, N_W, N_COL, input, expected, n, 0 },
    };
    pthread_t threads[2];
    for (int i = 0; i < 2; i++) {
        if (pthread_create(&threads[i], NULL, run_many_worker, &workers[i]) != 0) {
            fprintf(stderr, "FATAL: cannot start a thread\n");
            exit(1);
        }
    }
    for (int i = 0; i < 2; i++) {
        pthread_join(threads[i], NULL);
        report(workers[i].n_different == 0, i == 0 ? "SSD, first backend" : "SSD, second backend", N_COL, workers[i].n_different, N_REPEAT * n, 0.0);
    }
    backend = first;
    const size_t n_different = count_different_when_queued(packed, N_W, N_COL, input, expected);
    report(n_different == 0, "SSD, graphs queued without waiting", N_COL, n_different, 2 * n, 0.0);

    prevec_free(container);
    ggml_backend_free(second);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    for (int i = 0; i < N_W; i++) {
        free(w[i]);
    }
    free(input);
    free(expected);
}

static enum ggml_status compute_status(struct ggml_tensor * weight, bool is_view) {
    struct ggml_context * ctx = new_context();
    struct ggml_tensor * w = is_view ? ggml_view_2d(ctx, weight, weight->ne[0], weight->ne[1], weight->nb[1], 0) : weight;
    struct ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, weight->ne[0], 1);
    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, ggml_mul_mat(ctx, w, x));
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    ggml_backend_buffer_clear(buf, 0);
    const enum ggml_status status = ggml_backend_graph_compute(backend, gf);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return status;
}

static void expect_can_read(const char * what, const struct ggml_tensor * node, bool want) {
    const bool got = ggml_metal_prevec_can_read(node);
    report(got == want, what, 0, got == want ? 0 : 1, 1, 0.0);
}

/* a graph that reads a packed weight in a way no kernel supports must be refused: the weight has no data of its own */
static void run_unsupported_reads(void) {
    struct ggml_context * ctx = new_context();
    struct ggml_metal_prevec_desc     linear = { .magic = GGML_METAL_PREVEC_MAGIC, .rows = 32, .cols = 64 };
    struct ggml_metal_prevec_moe_desc moe    = { .magic = GGML_METAL_PREVEC_MOE_MAGIC, .rows = 32, .cols = 64, .n_expert = N_EXPERT };
    struct ggml_tensor * w   = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, 64, 32);
    struct ggml_tensor * e   = ggml_new_tensor_3d(ctx, GGML_TYPE_BF16, 64, 32, N_EXPERT);
    struct ggml_tensor * x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 3);
    struct ggml_tensor * xe  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 64, 1, 3);
    struct ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, N_USED, 3);
    w->extra = &linear;
    e->extra = &moe;
    struct ggml_tensor * view = ggml_view_2d(ctx, w, 64, 32, w->nb[1], 0);

    printf("what a packed weight may be read by\n");
    expect_can_read("mul_mat reads a weight", ggml_mul_mat(ctx, w, x), true);
    expect_can_read("mul_mat_id reads experts", ggml_mul_mat_id(ctx, e, xe, ids), true);
    expect_can_read("refuses mul_mat of a view", ggml_mul_mat(ctx, view, x), false);
    expect_can_read("refuses a weight as the input", ggml_mul_mat(ctx, x, w), false);

    struct ggml_tensor * x3      = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 64, 3, 2);
    struct ggml_tensor * wide    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 65, 3);
    struct ggml_tensor * strided = ggml_view_2d(ctx, wide, 64, 3, wide->nb[1], 0);
    struct ggml_tensor * spread  = ggml_view_3d(ctx, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 4, 64, 3), 1, 64, 3, 4 * sizeof(float), 4 * 64 * sizeof(float), 0);
    struct ggml_tensor * xe_wide = ggml_view_3d(ctx, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 65, 1, 3), 64, 1, 3, 65 * sizeof(float), 65 * sizeof(float), 0);
    expect_can_read("refuses a 3 dimensional input", ggml_mul_mat(ctx, w, x3), false);
    expect_can_read("refuses a 4 dimensional input", ggml_mul_mat(ctx, w, ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 64, 3, 1, 2)), false);
    expect_can_read("refuses an input in half precision", ggml_mul_mat(ctx, w, ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 64, 3)), false);
    expect_can_read("refuses an input with rows not a multiple of 16 bytes apart", ggml_mul_mat(ctx, w, strided), false);
    expect_can_read("refuses an input that is not contiguous in its rows", ggml_mul_mat(ctx, w, ggml_permute(ctx, spread, 2, 0, 1, 3)), false);
    expect_can_read("refuses experts for an input with rows not a multiple of 16 bytes apart", ggml_mul_mat_id(ctx, e, xe_wide, ids), false);
    struct ggml_tensor * xe_apart = ggml_view_3d(ctx, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 66, 1, 3), 64, 1, 3, 64 * sizeof(float), 66 * sizeof(float), 0);
    expect_can_read("refuses experts for an input with columns not a multiple of 16 bytes apart", ggml_mul_mat_id(ctx, e, xe_apart, ids), false);
    struct ggml_tensor * full_precision = ggml_mul_mat_id(ctx, e, xe, ids);
    ggml_prec_set_src(full_precision, GGML_PREC_F32, 1);
    expect_can_read("refuses experts for an input in full precision", full_precision, false);

    struct ggml_tensor * xe_one  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 64, 1, 1);
    struct ggml_tensor * ids_one = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, N_USED, 1);
    expect_can_read("refuses mul_mat of experts", ggml_mul_mat(ctx, e, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 64, 3, N_EXPERT)), false);
    expect_can_read("refuses mul_mat_id of a matrix", ggml_mul_mat_id(ctx, w, xe_one, ids_one), false);

    struct ggml_metal_prevec_desc     narrow     = { .magic = GGML_METAL_PREVEC_MAGIC, .rows = 32, .cols = 48 };
    struct ggml_metal_prevec_moe_desc narrow_moe = { .magic = GGML_METAL_PREVEC_MOE_MAGIC, .rows = 32, .cols = 48, .n_expert = N_EXPERT };
    const struct { const char * what; int cols, rows; void * extra; } matrices[] = {
        { "refuses a matrix with other rows than its container",    64, 16, &linear },
        { "refuses a matrix with other columns than its container", 32, 32, &linear },
        { "refuses a matrix with columns not by 32",                48, 32, &narrow },
    };
    for (size_t i = 0; i < sizeof(matrices) / sizeof(matrices[0]); i++) {
        struct ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, matrices[i].cols, matrices[i].rows);
        t->extra = matrices[i].extra;
        expect_can_read(matrices[i].what, ggml_mul_mat(ctx, t, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, matrices[i].cols, 3)), false);
    }
    const struct { const char * what; int cols, rows, n_expert; void * extra; } expert_sets[] = {
        { "refuses experts with other rows than their container",    64, 16, N_EXPERT,     &moe },
        { "refuses experts with other columns than their container", 32, 32, N_EXPERT,     &moe },
        { "refuses another number of experts than their container",  64, 32, N_EXPERT / 2, &moe },
        { "refuses experts with columns not by 32",                  48, 32, N_EXPERT,     &narrow_moe },
    };
    for (size_t i = 0; i < sizeof(expert_sets) / sizeof(expert_sets[0]); i++) {
        struct ggml_tensor * t = ggml_new_tensor_3d(ctx, GGML_TYPE_BF16, expert_sets[i].cols, expert_sets[i].rows, expert_sets[i].n_expert);
        t->extra = expert_sets[i].extra;
        expect_can_read(expert_sets[i].what, ggml_mul_mat_id(ctx, t, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, expert_sets[i].cols, 1, 3), ids), false);
    }
    ggml_free(ctx);
}

static bool never_abort(void * data) {
    (void)data;
    return false;
}

static void run_two_backends(const char * tool, NSString * dir) {
    enum { ROWS = 2053, COLS = 1024, N_COL = 5 };
    const size_t bytes = (size_t)ROWS * COLS * sizeof(uint16_t), n = (size_t)ROWS * N_COL;
    NSString * model = [dir stringByAppendingPathComponent:@"two.gguf"];
    NSString * path  = [dir stringByAppendingPathComponent:@"two.pvx"];
    uint16_t * w = malloc(bytes);
    fill_weights(w, ROWS, COLS);
    if (!write_matrices(model.UTF8String, ROWS, COLS, w, NULL)) {
        fprintf(stderr, "FATAL: cannot write to %s\n", dir.UTF8String);
        exit(1);
    }
    pack(tool, model, path);

    struct ggml_context * ctx = new_context();
    struct ggml_tensor * bf16   = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, COLS, ROWS);
    struct ggml_tensor * packed = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, COLS, ROWS);
    struct ggml_tensor * core  = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, COLS, ROWS);
    ggml_set_name(packed, LINEAR_NAME);
    ggml_set_name(core, LINEAR_NAME);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    ggml_backend_buffer_clear(buf, 0);
    ggml_backend_tensor_set(bf16, w, 0, bytes);
    void * container      = load_container(path.UTF8String, false);
    void * core_container = load_container(path.UTF8String, true);
    if (!container || !core_container || !prevec_attach(container, packed) || !prevec_attach(core_container, core)) {
        fprintf(stderr, "FATAL: cannot load %s\n", path.UTF8String);
        exit(1);
    }

    printf("two backends, %d x %d\n", ROWS, COLS);
    {
        NSData * file = read_bytes(path);
        const struct ggml_prevec_header * h = file.bytes;
        /* only the core-only file counts the scratch buffer of a draft here: 1024 columns need none for exact sums */
        const bool without_b = ggml_metal_prevec_size(core_container) + h->region_b_size == ggml_metal_prevec_size(container) + bytes;
        report(without_b, "a core-only file leaves Region B out", 0, without_b ? 0 : 1, 1, 0.0);
    }
    ggml_backend_t first  = backend;
    ggml_backend_t second = ggml_backend_metal_init();
    float * input  = malloc((size_t)COLS * N_COL * sizeof(float));
    float * exact  = malloc(n * sizeof(float));
    float * draft  = malloc(n * sizeof(float));
    float * actual = malloc(n * sizeof(float));
    for (size_t i = 0; i < (size_t)COLS * N_COL; i++) {
        input[i] = (float)(next_random() >> 8) / (float)(1u << 23) - 1.0f;
    }
    compute(&bf16, 1, N_COL, input, exact);
    prevec_set_mode(first, MODE_DRAFT);
    compute(&packed, 1, N_COL, input, draft);

    backend = second;
    compute(&packed, 1, N_COL, input, actual);
    size_t n_different = count_different(exact, actual, n);
    report(n_different == 0 && count_different(exact, draft, n) > 0, "the second stays exact", N_COL, n_different, n, 0.0);
    prevec_set_mode(second, MODE_EXACT);
    compute(&core, 1, N_COL, input, actual);
    n_different = count_different(draft, actual, n);
    report(n_different == 0, "a core-only file drafts", N_COL, n_different, n, 0.0);
    backend = first;

    worker_t workers[2] = {
        { first,  packed, N_COL, input, draft, 0 },
        { second, packed, N_COL, input, exact, 0 },
    };
    pthread_t threads[2];
    for (int i = 0; i < 2; i++) {
        if (pthread_create(&threads[i], NULL, run_worker, &workers[i]) != 0) {
            fprintf(stderr, "FATAL: cannot start a thread\n");
            exit(1);
        }
    }
    for (int i = 0; i < 2; i++) {
        pthread_join(threads[i], NULL);
        report(workers[i].n_different == 0, i == 0 ? "draft, two threads" : "exact, two threads", N_COL, workers[i].n_different, N_REPEAT * n, 0.0);
    }
    ggml_backend_metal_set_abort_callback(first, never_abort, NULL);
    compute(&packed, 1, N_COL, input, actual);
    ggml_backend_metal_set_abort_callback(first, NULL, NULL);
    n_different = count_different(draft, actual, n);
    report(n_different == 0, "draft with an abort callback", N_COL, n_different, n, 0.0);
    prevec_set_mode(first, MODE_EXACT);

    const bool view_ok = compute_status(packed, false) == GGML_STATUS_SUCCESS && compute_status(packed, true) == GGML_STATUS_FAILED;
    report(view_ok, "refuses a view of a weight", 1, view_ok ? 0 : 1, 1, 0.0);

    /* GGML_METAL_TENSOR_DISABLE is read only once, when the device is created */
    struct ggml_metal_device_props * props =
        (struct ggml_metal_device_props *)ggml_metal_device_get_props((ggml_metal_device_t)ggml_backend_get_device(backend)->context);
    const bool had_tensor = props->has_tensor;
    props->has_tensor = false;
    const bool is_refused = load_container(path.UTF8String, false) == NULL;
    props->has_tensor = had_tensor;
    report(is_refused, "refuses, no tensor API", 0, is_refused ? 0 : 1, 1, 0.0);

    prevec_free(container);
    prevec_free(core_container);
    ggml_backend_free(second);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    free(w);
    free(input);
    free(exact);
    free(draft);
    free(actual);
}

/* a file loaded without Region B has no exact sums to give: its experts must draft in every mode */
static void run_core_only_experts(const char * tool, NSString * dir) {
    enum { ROWS = 137, COLS = 768, N_COL = 4 };
    const size_t bytes = (size_t)ROWS * COLS * sizeof(uint16_t);
    const size_t n     = (size_t)ROWS * N_USED * N_COL;
    NSString * model = [dir stringByAppendingPathComponent:@"core-experts.gguf"];
    uint16_t * linear  = malloc(bytes);
    uint16_t * experts = malloc(N_EXPERT * bytes);
    fill_weights(linear, ROWS, COLS);
    fill_weights(experts, (size_t)N_EXPERT * ROWS, COLS);
    if (!write_matrices(model.UTF8String, ROWS, COLS, linear, experts)) {
        fprintf(stderr, "FATAL: cannot write to %s\n", dir.UTF8String);
        exit(1);
    }
    float * input  = malloc((size_t)COLS * N_COL * sizeof(float));
    float * exact  = malloc(n * sizeof(float));
    float * draft  = malloc(n * sizeof(float));
    float * actual = malloc(n * sizeof(float));
    for (size_t i = 0; i < (size_t)COLS * N_COL; i++) {
        input[i] = (float)(next_random() >> 8) / (float)(1u << 23) - 1.0f;
    }
    {
        NSString * path = [dir stringByAppendingPathComponent:@"core-experts.pvx"];
        pack(tool, model, path);
        struct ggml_context * ctx = new_context();
        struct ggml_tensor * bf16 = ggml_new_tensor_3d(ctx, GGML_TYPE_BF16, COLS, ROWS, N_EXPERT);
        struct ggml_tensor * full = ggml_new_tensor_3d(ctx, GGML_TYPE_BF16, COLS, ROWS, N_EXPERT);
        struct ggml_tensor * core = ggml_new_tensor_3d(ctx, GGML_TYPE_BF16, COLS, ROWS, N_EXPERT);
        ggml_set_name(full, EXPERTS_NAME);
        ggml_set_name(core, EXPERTS_NAME);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        ggml_backend_buffer_clear(buf, 0);
        ggml_backend_tensor_set(bf16, experts, 0, N_EXPERT * bytes);
        void * full_container = load_container(path.UTF8String, false);
        void * core_container = load_container(path.UTF8String, true);
        if (!full_container || !core_container || !prevec_attach(full_container, full) || !prevec_attach(core_container, core)) {
            fprintf(stderr, "FATAL: cannot load %s\n", path.UTF8String);
            exit(1);
        }
        printf("experts of a core-only file, %d x %d\n", ROWS, COLS);
        compute(&bf16, 1, N_COL, input, exact);
        prevec_set_mode(backend, MODE_DRAFT);
        compute(&full, 1, N_COL, input, draft);
        for (int mode = MODE_EXACT; mode <= MODE_VERIFY; mode++) {
            prevec_set_mode(backend, mode);
            compute(&core, 1, N_COL, input, actual);
            const size_t n_different = count_different(draft, actual, n);
            report(n_different == 0 && count_different(exact, draft, n) > 0, mode == MODE_EXACT ? "core-only, exact mode" : "core-only, verify mode", N_COL, n_different, n, 0.0);
        }
        prevec_set_mode(backend, MODE_EXACT);
        prevec_free(full_container);
        prevec_free(core_container);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    free(linear);
    free(experts);
    free(input);
    free(exact);
    free(draft);
    free(actual);
}

/* a draft is checked against single tokens, so a matrix that is not packed must add in the order of one column there too */
static void run_kept_matrix(enum ggml_type type, int rows, bool with_big) {
    enum { COLS = 2560, MAX_COL = 17, BIG_ROWS = 4096 };
    struct ggml_context * ctx = new_context();
    struct ggml_tensor * plain = ggml_new_tensor_2d(ctx, type, COLS, rows);
    struct ggml_tensor * kept  = ggml_new_tensor_2d(ctx, type, COLS, rows);
    struct ggml_tensor * big   = ggml_new_tensor_2d(ctx, type, COLS, BIG_ROWS);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    uint16_t * bf16 = malloc((size_t)rows * COLS * sizeof(uint16_t));
    float    * f32  = malloc((size_t)rows * COLS * sizeof(float));
    fill_weights(bf16, rows, COLS);
    ggml_bf16_to_fp32_row((const ggml_bf16_t *)bf16, f32, (int64_t)rows * COLS);
    const void * data = type == GGML_TYPE_BF16 ? (const void *)bf16 : (const void *)f32;
    ggml_backend_tensor_set(plain, data, 0, ggml_nbytes(plain));
    ggml_backend_tensor_set(kept, data, 0, ggml_nbytes(kept));
    struct ggml_tensor * together[2] = { kept, big };
    prevec_attach_kept(together, with_big ? 2 : 1);

    const size_t n_max = (size_t)rows * MAX_COL;
    float * input    = malloc((size_t)COLS * MAX_COL * sizeof(float));
    float * single   = malloc(n_max * sizeof(float));
    float * standard = malloc(n_max * sizeof(float));
    float * actual   = malloc(n_max * sizeof(float));
    for (size_t i = 0; i < (size_t)COLS * MAX_COL; i++) {
        input[i] = (float)(next_random() >> 8) / (float)(1u << 23) - 1.0f;
    }
    for (int i = 0; i < MAX_COL; i++) {
        compute(&plain, 1, 1, input + (size_t)i * COLS, single + (size_t)i * rows);
    }

    printf("a matrix that is not packed, %s, %d x %d\n", ggml_type_name(type), rows, COLS);
    for (int n_col = VERIFY_MIN_COL; n_col <= VERIFY_MAX_COL; n_col++) {
        const size_t n = (size_t)rows * n_col;
        prevec_set_mode(backend, MODE_VERIFY);
        compute(&plain, 1, n_col, input, standard);
        compute(&kept, 1, n_col, input, actual);
        n_standard_differs += count_different(single, standard, n);
        size_t n_different = count_different(with_big ? standard : single, actual, n);
        report(n_different == 0, with_big ? "verify, a tensor over 8 MiB too" : "verify, like one column", n_col, n_different, n, 0.0);
        prevec_set_mode(backend, MODE_EXACT);
        compute(&kept, 1, n_col, input, actual);
        n_different = count_different(standard, actual, n);
        report(n_different == 0, "exact, the standard kernel", n_col, n_different, n, 0.0);
    }
    report_premise();
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    free(bf16);
    free(f32);
    free(input);
    free(single);
    free(standard);
    free(actual);
}

static void run_loader_checks(const char * tool, NSString * dir) {
    enum { ROWS = 64, COLS = 256 };
    printf("the loader's refusals\n");
    NSString * model = [dir stringByAppendingPathComponent:@"tool.gguf"];
    NSString * pvx = [dir stringByAppendingPathComponent:@"tool.pvx"];
    uint16_t * linear  = malloc((size_t)ROWS * COLS * sizeof(uint16_t));
    uint16_t * experts = malloc((size_t)N_EXPERT * ROWS * COLS * sizeof(uint16_t));
    fill_weights(linear, ROWS, COLS);
    fill_weights(experts, (size_t)N_EXPERT * ROWS, COLS);
    if (!write_matrices(model.UTF8String, ROWS, COLS, linear, experts)) {
        fprintf(stderr, "FATAL: cannot write to %s\n", dir.UTF8String);
        exit(1);
    }
    pack(tool, model, pvx);
    NSData * file = read_bytes(pvx);

    for_each_damaged_file(file, ^(const char * what, NSData * bad, const char * message) {
        (void)message;
        NSString * path = [dir stringByAppendingPathComponent:@"refused.pvx"];
        [bad writeToFile:path atomically:NO];
        void * container = load_container(path.UTF8String, false);
        if (container) {
            prevec_free(container);
        }
        report(container == NULL, what, 0, container ? 1 : 0, 1, 0.0);
    });

    setenv("LLAMA_PREVEC_COLD_SSD", "1", 1);
    void * moe_ssd = load_container(pvx.UTF8String, false);
    unsetenv("LLAMA_PREVEC_COLD_SSD");
    report(moe_ssd == NULL, "loader refuses experts on the SSD", 0, moe_ssd ? 1 : 0, 1, 0.0);
    if (moe_ssd) {
        prevec_free(moe_ssd);
    }

    free(linear);
    free(experts);
}

static void run_split(const char * tool, NSString * dir) {
    static const int sizes[][2] = { { 136, 512 }, { 137, 768 }, { 137, 1056 }, { 131, 2592 } };
    for (size_t i = 0; i < sizeof(sizes) / sizeof(sizes[0]); i++) {
        run_size(tool, dir, sizes[i][0], sizes[i][1], true);
    }
    static const int tilings[][2] = { { 1, 32 }, { 3, 32 }, { 137, 256 }, { 137, 640 }, { 61, 2048 }, { 131, 8192 }, { 137, 1024 }, { 2053, 1024 }, { 4101, 1024 }, { 6151, 1024 } };
    for (size_t i = 0; i < sizeof(tilings) / sizeof(tilings[0]); i++) {
        run_size(tool, dir, tilings[i][0], tilings[i][1], false);
    }
    run_kernel_choices(tool, dir);
    run_empty_side_table(tool, dir);
    run_zero_words(tool, dir);
    run_many_loads(dir);
    run_two_backends(tool, dir);
    run_ssd_two_backends(tool, dir, "all four take turns in the slots", 2053);
    run_ssd_two_backends(tool, dir, "the largest stays in memory", 4101);
    run_core_only_experts(tool, dir);
    run_pair(tool, dir);
    run_loader_checks(tool, dir);
}

/* a Region larger than one Metal buffer is split in buffers that overlap by one matrix */
static void run_buffer_limit(const char * tool, NSString * dir) {
    enum { N = 4, ROWS = 137, COLS = 1024 };
    static const char * names[N] = { "blk.0.attn_q.weight", "blk.0.attn_k.weight", "blk.0.attn_v.weight", "blk.0.attn_output.weight" };
    const size_t bytes = (size_t)ROWS * COLS * sizeof(uint16_t);
    uint16_t * w[N];
    spec_t specs[16];
    int n = 0;
    for (int i = 0; i < N; i++) {
        w[i] = malloc(bytes);
        fill_weights(w[i], ROWS, COLS);
        specs[n++] = (spec_t){ names[i], GGML_TYPE_BF16, 2, { COLS, ROWS, 1 }, w[i] };
    }
    NSString * model = [dir stringByAppendingPathComponent:@"limit.gguf"];
    NSString * path  = [dir stringByAppendingPathComponent:@"limit.pvx"];
    if (!write_gguf(model.UTF8String, specs, add_extras(specs, n), 0, 0, false)) {
        fprintf(stderr, "FATAL: cannot write to %s\n", dir.UTF8String);
        exit(1);
    }
    pack(tool, model, path);

    struct ggml_context * ctx = new_context();
    struct ggml_tensor * bf16[N], * packed[N];
    for (int i = 0; i < N; i++) {
        bf16[i]   = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, COLS, ROWS);
        packed[i] = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, COLS, ROWS);
        ggml_set_name(packed[i], names[i]);
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    ggml_backend_buffer_clear(buf, 0);
    for (int i = 0; i < N; i++) {
        ggml_backend_tensor_set(bf16[i], w[i], 0, bytes);
    }

    struct ggml_metal_device_props * props =
        (struct ggml_metal_device_props *)ggml_metal_device_get_props((ggml_metal_device_t)ggml_backend_get_device(backend)->context);
    const size_t max_buffer_size = props->max_buffer_size;
    props->max_buffer_size = 300 * 1024;
    void * container = load_container(path.UTF8String, false);
    bool attached = container != NULL;
    for (int i = 0; attached && i < N; i++) {
        attached = prevec_attach(container, packed[i]);
    }
    report(attached, "loads in buffers of 300 KiB", 0, attached ? 0 : 1, 1, 0.0);
    if (attached) {
        printf("Regions larger than a buffer, %d x %d\n", ROWS, COLS);
        check_each("exact, split buffers", bf16, packed, N, 5);
        check_each("exact, split buffers", bf16, packed, N, 1);
    }
    props->max_buffer_size = 100 * 1024;
    void * refused = load_container(path.UTF8String, false);
    report(refused == NULL, "refuses a matrix over a buffer", 0, refused ? 1 : 0, 1, 0.0);
    props->max_buffer_size = max_buffer_size;

    if (container) {
        prevec_free(container);
    }
    if (refused) {
        prevec_free(refused);
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    for (int i = 0; i < N; i++) {
        free(w[i]);
    }
}

static void run_mixed_splits(const char * tool, NSString * dir) {
    static const int columns[] = { 1, 5, 17, 200 };
    enum { ROWS = 521, COLS = 1024 };
    NSString * model = [dir stringByAppendingPathComponent:@"mixed.gguf"];
    uint16_t * w = malloc((size_t)ROWS * COLS * sizeof(uint16_t));
    fill_weights(w, ROWS, COLS);
    if (!write_matrices(model.UTF8String, ROWS, COLS, w, NULL)) {
        fprintf(stderr, "FATAL: cannot write to %s\n", dir.UTF8String);
        exit(1);
    }

    struct ggml_context * ctx = new_context();
    struct ggml_tensor * bf16[2]   = { ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, COLS, ROWS), ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, COLS, ROWS) };
    struct ggml_tensor * packed[2] = { ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, COLS, ROWS), ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, COLS, ROWS) };
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    ggml_backend_buffer_clear(buf, 0);
    ggml_backend_tensor_set(bf16[0], w, 0, (size_t)ROWS * COLS * sizeof(uint16_t));
    ggml_backend_tensor_set(bf16[1], w, 0, (size_t)ROWS * COLS * sizeof(uint16_t));

    void * containers[2];
    static const uint32_t splits[2] = { 8, 6 };
    for (int i = 0; i < 2; i++) {
        a_bits = splits[i];
        NSString * path = [dir stringByAppendingPathComponent:[NSString stringWithFormat:@"mixed-%u.pvx", splits[i]]];
        pack(tool, model, path);
        ggml_set_name(packed[i], LINEAR_NAME);
        containers[i] = load_container(path.UTF8String, false);
        if (!containers[i] || !prevec_attach(containers[i], packed[i])) {
            fprintf(stderr, "FATAL: cannot load %s\n", path.UTF8String);
            exit(1);
        }
    }
    printf("an 8+4 and a 6+6 file in one run, %d x %d\n", ROWS, COLS);
    prevec_set_mode(backend, MODE_EXACT);
    struct ggml_tensor * reversed[2] = { packed[1], packed[0] };
    for (size_t i = 0; i < sizeof(columns) / sizeof(columns[0]); i++) {
        check_each("8+4, then 6+6", bf16, packed, 2, columns[i]);
        check_each("6+6, then 8+4", bf16, reversed, 2, columns[i]);
    }
    prevec_free(containers[0]);
    prevec_free(containers[1]);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    free(w);
}

static char work_dir[1024];

static void remove_work_dir(void) {
    [[NSFileManager defaultManager] removeItemAtPath:@(work_dir) error:nil];
}

int main(int argc, char ** argv) {
    if (argc != 2) {
        fprintf(stderr, "Usage: %s <prevec_pack>\n", argv[0]);
        return 2;
    }

    static const char * const variables[] = {
        "LLAMA_PREVEC_MODE", "LLAMA_PREVEC_COLD_SSD", "LLAMA_PREVEC_SELF_SPEC", "LLAMA_PREVEC_CONF_CUM", "LLAMA_PREVEC_CONF_TOK", "LLAMA_PREVEC_MIN_K",
    };
    for (size_t i = 0; i < sizeof(variables) / sizeof(variables[0]); i++) {
        unsetenv(variables[i]);
    }

    @autoreleasepool {
        backend = ggml_backend_metal_init();
        if (!backend) {
            fprintf(stderr, "FATAL: no Metal device\n");
            return 1;
        }
        ggml_backend_reg_t reg = ggml_backend_metal_reg();
        prevec_load        = (load_fn_t)        ggml_backend_reg_get_proc_address(reg, "ggml_backend_metal_prevec_load");
        prevec_estimate    = (estimate_fn_t)    ggml_backend_reg_get_proc_address(reg, "ggml_backend_metal_prevec_estimate");
        prevec_attach      = (attach_fn_t)     ggml_backend_reg_get_proc_address(reg, "ggml_metal_prevec_attach_tensor");
        prevec_attach_kept = (attach_kept_fn_t) ggml_backend_reg_get_proc_address(reg, "ggml_metal_prevec_attach_kept");
        prevec_set_mode    = (set_mode_fn_t)    ggml_backend_reg_get_proc_address(reg, "ggml_backend_metal_prevec_set_mode");
        prevec_free        = (free_fn_t)        ggml_backend_reg_get_proc_address(reg, "ggml_metal_prevec_free");
        if (!prevec_load || !prevec_estimate || !prevec_attach || !prevec_attach_kept || !prevec_set_mode || !prevec_free) {
            fprintf(stderr, "FATAL: this llama.cpp build has no PREVEC hooks\n");
            return 1;
        }
        if (!ggml_metal_device_get_props((ggml_metal_device_t)ggml_backend_get_device(backend)->context)->has_tensor) {
            fprintf(stderr, "FATAL: PREVEC needs the Metal tensor API (Apple M5 or newer)\n");
            ggml_backend_free(backend);
            return 1;
        }

        NSString * tmp = getenv("TMPDIR") ? @(getenv("TMPDIR")) : NSTemporaryDirectory();
        strlcpy(work_dir, [tmp stringByAppendingPathComponent:@"prevec-metal-test.XXXXXX"].UTF8String, sizeof(work_dir));
        if (!mkdtemp(work_dir)) {
            fprintf(stderr, "FATAL: cannot make a folder in %s\n", tmp.UTF8String);
            return 1;
        }
        atexit(remove_work_dir);
        NSString * dir = @(work_dir);
        fill_extras();

        static const uint32_t splits[] = { 8, 6 };
        for (size_t s = 0; s < sizeof(splits) / sizeof(splits[0]); s++) {
            a_bits = splits[s];
            printf("split %u+%u\n", a_bits, 12 - a_bits);
            run_split(argv[1], dir);
            run_buffer_limit(argv[1], dir);
        }
        run_mixed_splits(argv[1], dir);
        run_unsupported_reads();
        run_kept_matrix(GGML_TYPE_BF16, 515, false);
        run_kept_matrix(GGML_TYPE_F32, 128, false);
        run_kept_matrix(GGML_TYPE_BF16, 515, true);

        ggml_backend_free(backend);
        printf("%s: %d passed, %d failed\n", n_failed == 0 ? "OK" : "FAILED", n_passed, n_failed);
        return n_failed == 0 ? 0 : 1;
    }
}
