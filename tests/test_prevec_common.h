/* SPDX-License-Identifier: Apache-2.0 */
#pragma once

#import <Foundation/Foundation.h>

#include "ggml.h"
#include "gguf.h"
#include "ggml-prevec.h"
#include "test_prevec_middle.h"

#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { N_EXPERT = 4 };

#define LINEAR_NAME       "blk.0.attn_q.weight"
#define SMALL_LINEAR_NAME "blk.0.attn_k.weight"
#define EXPERTS_NAME      "blk.0.ffn_up_exps.weight"
#define NAME_KEY          "general.name"
#define NAME_VALUE        "kept"

static uint32_t a_bits = 8;
static int n_passed = 0;
static int n_failed = 0;

static inline uint32_t next_random(void) {
    static uint32_t state = 0x2545F491u;
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

static inline void fill_weights(uint16_t * w, size_t rows, size_t cols) {
    for (size_t r = 0; r < rows; r++) {
        const uint32_t top     = 112u + next_random() % 8u;
        const uint32_t percent = r % 8u == 0u ? 40u : 3u;
        for (size_t c = 0; c < cols; c++) {
            const uint32_t v   = next_random();
            const uint32_t exp = v % 100u < percent ? 90u + (v >> 8) % 35u : top - (v >> 8) % 6u;
            w[r * cols + c] = (uint16_t)((v >> 31) << 15 | exp << 7 | ((v >> 16) & 0x7Fu));
        }
    }
}

typedef struct {
    const char *   name;
    enum ggml_type type;
    int            n_dims;
    int64_t        ne[3];
    const void *   data;
} spec_t;

static float    extra_unaligned[9];
static uint16_t extra_embd[32 * 8];
static float    extra_norm[64];
static float    extra_router[64 * 4];

static inline void fill_extras(void) {
    for (int i = 0; i < 9; i++) {
        extra_unaligned[i] = (float)(next_random() >> 8) / (float)(1u << 23);
    }
    fill_weights(extra_embd, 8, 32);
    for (int i = 0; i < 64; i++) {
        extra_norm[i] = (float)(next_random() >> 8) / (float)(1u << 23);
    }
    for (int i = 0; i < 64 * 4; i++) {
        extra_router[i] = (float)(next_random() >> 8) / (float)(1u << 23) - 0.5f;
    }
}

static inline int add_extras(spec_t * specs, int n) {
    specs[n++] = (spec_t){ "rope_freqs.weight",         GGML_TYPE_F32,  1, { 9, 1, 1 },  extra_unaligned };
    specs[n++] = (spec_t){ "token_embd.weight",         GGML_TYPE_BF16, 2, { 32, 8, 1 }, extra_embd };
    specs[n++] = (spec_t){ "blk.0.attn_norm.weight",    GGML_TYPE_F32,  1, { 64, 1, 1 }, extra_norm };
    specs[n++] = (spec_t){ "blk.0.ffn_gate_inp.weight", GGML_TYPE_F32,  2, { 64, 4, 1 }, extra_router };
    return n;
}

static inline bool write_gguf(const char * path, const spec_t * specs, int n, uint32_t block_count, uint32_t nextn, bool split) {
    struct ggml_init_params params = { ggml_tensor_overhead() * (size_t)(n + 1), NULL, true };
    struct ggml_context * ctx = ggml_init(params);
    struct gguf_context * g   = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", "llama");
    gguf_set_val_str(g, NAME_KEY, NAME_VALUE);
    if (block_count) {
        gguf_set_val_u32(g, "llama.block_count", block_count);
    }
    if (nextn) {
        gguf_set_val_u32(g, "llama.nextn_predict_layers", nextn);
    }
    if (split) {
        gguf_set_val_u16(g, "split.count", 2);
        gguf_set_val_u16(g, "split.no", 0);
    }
    for (int i = 0; i < n; i++) {
        struct ggml_tensor * t = ggml_new_tensor(ctx, specs[i].type, specs[i].n_dims, specs[i].ne);
        ggml_set_name(t, specs[i].name);
        t->data = (void *)specs[i].data;
        gguf_add_tensor(g, t);
    }
    const bool ok = gguf_write_to_file(g, path, false);
    gguf_free(g);
    ggml_free(ctx);
    return ok;
}

static inline bool write_matrices(const char * path, int rows, int cols, const uint16_t * linear, const uint16_t * experts) {
    spec_t specs[8];
    int n = 0;
    specs[n++] = (spec_t){ LINEAR_NAME, GGML_TYPE_BF16, 2, { cols, rows, 1 }, linear };
    if (experts) {
        specs[n++] = (spec_t){ EXPERTS_NAME, GGML_TYPE_BF16, 3, { cols, rows, N_EXPERT }, experts };
    }
    return write_gguf(path, specs, add_extras(specs, n), 0, 0, false);
}

static inline void report(bool ok, const char * what, int n_col, size_t n_different, size_t n, double error) {
    n_passed += ok;
    n_failed += !ok;
    printf("  [%s] %-24s %3d columns: %zu of %zu values differ, error %.1e\n", ok ? "PASS" : "FAIL", what, n_col, n_different, n, error);
}

static inline NSData * read_bytes(NSString * path) {
    NSData * data = [NSData dataWithContentsOfFile:path];
    if (!data) {
        fprintf(stderr, "FATAL: cannot read %s\n", path.UTF8String);
        exit(1);
    }
    return data;
}

static inline NSTask * start_tool(const char * tool, NSArray<NSString *> * args, id out, id err) {
    NSTask * task = [[NSTask alloc] init];
    task.executableURL  = [NSURL fileURLWithPath:@(tool)];
    task.arguments      = args;
    task.standardOutput = out;
    task.standardError  = err;
    if (![task launchAndReturnError:nil]) {
        fprintf(stderr, "FATAL: cannot run %s\n", tool);
        exit(1);
    }
    return task;
}

enum { TOOL_TIMEOUT_SECONDS = 300 };

static inline void terminate_after_timeout(NSTask * task) {
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, (int64_t)TOOL_TIMEOUT_SECONDS * NSEC_PER_SEC), dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0), ^{
        if (task.isRunning) {
            [task terminate];
        }
    });
}

static inline int run_tool(const char * tool, NSArray<NSString *> * args, NSString ** err) {
    NSPipe * pipe = [NSPipe pipe];
    NSTask * task = start_tool(tool, args, [NSFileHandle fileHandleWithNullDevice], pipe);
    terminate_after_timeout(task);
    NSData * text = [pipe.fileHandleForReading readDataToEndOfFile];
    [task waitUntilExit];
    if (err) {
        *err = [[NSString alloc] initWithData:text encoding:NSUTF8StringEncoding];
    }
    return task.terminationReason == NSTaskTerminationReasonExit ? task.terminationStatus : -1;
}

static inline void pack(const char * tool, NSString * model, NSString * out) {
    NSString * err = nil;
    if (run_tool(tool, @[ @"--split", a_bits == 8 ? @"8+4" : @"6+6", model, out ], &err) != 0) {
        fprintf(stderr, "FATAL: cannot pack %s: %s\n", model.UTF8String, err.UTF8String);
        exit(1);
    }
}

static inline bool region0_matches(NSString * pvx, NSString * source, size_t * n_bad, size_t * n_tensors) {
    NSData * file = [NSData dataWithContentsOfFile:pvx];
    NSData * src  = [NSData dataWithContentsOfFile:source];
    const struct ggml_prevec_header * h = file.bytes;
    const struct ggml_prevec_entry * toc = (const struct ggml_prevec_entry *)((const uint8_t *)file.bytes + sizeof(*h));
    FILE * f = fopen(pvx.UTF8String, "rb");
    *n_bad     = 0;
    *n_tensors = 0;
    if (!f || fseeko(f, (off_t)h->region0_offset, SEEK_SET) != 0) {
        return false;
    }
    struct ggml_context * meta0 = NULL;
    struct ggml_context * metas = NULL;
    struct gguf_init_params p0 = { true, &meta0 };
    struct gguf_init_params ps = { true, &metas };
    struct gguf_context * g0 = gguf_init_from_file_ptr(f, p0);
    struct gguf_context * gs = gguf_init_from_file(source.UTF8String, ps);
    fclose(f);
    if (!g0 || !gs) {
        return false;
    }
    *n_tensors = (size_t)gguf_get_n_tensors(gs);
    const int64_t kv_name = gguf_find_key(g0, NAME_KEY);
    bool ok = gguf_get_n_tensors(g0) == gguf_get_n_tensors(gs) && gguf_get_n_kv(g0) == gguf_get_n_kv(gs) && kv_name >= 0 &&
              strcmp(gguf_get_val_str(g0, kv_name), NAME_VALUE) == 0;
    for (int64_t i = 0; ok && i < gguf_get_n_tensors(gs); i++) {
        const char * name = gguf_get_tensor_name(gs, i);
        const int64_t j   = gguf_find_tensor(g0, name);
        bool packed = false;
        for (uint32_t k = 0; k < h->n_entries; k++) {
            packed |= strncmp(toc[k].name, name, sizeof(toc[k].name)) == 0;
        }
        bool same = j >= 0 && gguf_get_tensor_type(g0, j) == gguf_get_tensor_type(gs, i) &&
                    gguf_get_tensor_size(g0, j) == gguf_get_tensor_size(gs, i) &&
                    memcmp(ggml_get_tensor(meta0, name)->ne, ggml_get_tensor(metas, name)->ne, sizeof(int64_t) * GGML_MAX_DIMS) == 0;
        const size_t n = gguf_get_tensor_size(gs, i);
        const uint64_t at0 = j >= 0 ? gguf_get_data_offset(g0) + gguf_get_tensor_offset(g0, j) : 0;
        const uint64_t ats = gguf_get_data_offset(gs) + gguf_get_tensor_offset(gs, i);
        if (same && packed) {
            same = at0 >= h->region0_offset + h->region0_size;
        } else if (same) {
            same = at0 + n <= (uint64_t)file.length && ats + n <= (uint64_t)src.length &&
                   memcmp((const uint8_t *)file.bytes + at0, (const uint8_t *)src.bytes + ats, n) == 0;
        }
        *n_bad += !same;
    }
    ok = ok && *n_bad == 0;
    gguf_free(g0);
    gguf_free(gs);
    ggml_free(meta0);
    ggml_free(metas);
    return ok;
}

static inline void check_region0(const char * what, NSString * pvx, NSString * source) {
    size_t n_bad = 0, n_tensors = 0;
    const bool ok = region0_matches(pvx, source, &n_bad, &n_tensors);
    report(ok, what, 0, n_bad, n_tensors, 0.0);
}

typedef void (^damaged_file_fn)(const char * what, NSData * bad, const char * message);

static inline void for_each_damaged_file(NSData * pvx, damaged_file_fn fn) {
    const struct ggml_prevec_header * h = pvx.bytes;
    const size_t entry0 = sizeof(*h);
    const struct ggml_prevec_entry * first = (const struct ggml_prevec_entry *)((const uint8_t *)pvx.bytes + entry0);
    NSData * (^changed)(size_t, const void *, size_t) = ^NSData *(size_t at, const void * bytes, size_t n) {
        NSMutableData * bad = [pvx mutableCopy];
        [bad replaceBytesInRange:NSMakeRange(at, n) withBytes:bytes];
        return bad;
    };

    const uint32_t many = 0xFFFFFFu, bad_version = 2, no_tensors = 0, zero = 0, odd_cols = first->cols - 1;
    const uint64_t huge = (uint64_t)pvx.length * 2;
    const uint8_t  bad_magic = 'X', old_core = 7, other_core = a_bits == 8 ? 6 : 8;
    const uint16_t other_split[2] = { other_core, (uint16_t)(12 - other_core) };
    const uint16_t other_b_bits = 5;
    const uint64_t shifted_offset = h->region0_offset + 64, shorter = h->region0_size - 64, longer = h->region0_size + GGML_PREVEC_REGION_ALIGN, empty = 0;
    uint8_t unterminated[sizeof(first->name)];
    memset(unterminated, 'x', sizeof(unterminated));

    const char * not_container = "not a .pvx container", * bad_split = "a split other than 8+4 and 6+6", * damaged = "incomplete or damaged";

    fn("loader refuses a bad magic", changed(0, &bad_magic, 1), not_container);
    fn("loader refuses another version", changed(offsetof(struct ggml_prevec_header, version), &bad_version, sizeof(bad_version)), "another version of the format");
    fn("loader refuses another split", changed(offsetof(struct ggml_prevec_header, a_bits), &old_core, 1), bad_split);
    fn("loader refuses a mixed split", changed(offsetof(struct ggml_prevec_header, a_bits), &other_core, 1), bad_split);
    fn("loader refuses the header of the other split", changed(offsetof(struct ggml_prevec_header, a_bits), other_split, sizeof(other_split)), "has a wrong side\n");
    fn("loader refuses a long TOC", changed(offsetof(struct ggml_prevec_header, n_entries), &many, sizeof(many)), damaged);
    fn("loader refuses no matrix", changed(offsetof(struct ggml_prevec_header, n_entries), &no_tensors, sizeof(no_tensors)), "no packed matrix");
    fn("loader refuses a long Region A", changed(offsetof(struct ggml_prevec_header, region_a_size), &huge, sizeof(huge)), damaged);
    fn("loader refuses another b_bits", changed(offsetof(struct ggml_prevec_header, b_bits), &other_b_bits, sizeof(other_b_bits)), bad_split);
    fn("loader refuses an empty Region 0", changed(offsetof(struct ggml_prevec_header, region0_size), &empty, sizeof(empty)), damaged);
    fn("loader refuses Region 0 over Region A", changed(offsetof(struct ggml_prevec_header, region0_size), &longer, sizeof(longer)), damaged);
    NSMutableData * unaligned = [pvx mutableCopy];
    [unaligned replaceBytesInRange:NSMakeRange(offsetof(struct ggml_prevec_header, region0_offset), sizeof(shifted_offset)) withBytes:&shifted_offset];
    [unaligned replaceBytesInRange:NSMakeRange(offsetof(struct ggml_prevec_header, region0_size), sizeof(shorter)) withBytes:&shorter];
    fn("loader refuses a region off 16 KiB", unaligned, damaged);

    fn("loader refuses a name without an end", changed(entry0 + offsetof(struct ggml_prevec_entry, name), unterminated, sizeof(unterminated)), "has a wrong name\n");
    fn("loader refuses no rows", changed(entry0 + offsetof(struct ggml_prevec_entry, rows), &zero, sizeof(zero)), "has a wrong shape\n");
    fn("loader refuses no columns", changed(entry0 + offsetof(struct ggml_prevec_entry, cols), &zero, sizeof(zero)), "has a wrong shape\n");
    fn("loader refuses columns not by 32", changed(entry0 + offsetof(struct ggml_prevec_entry, cols), &odd_cols, sizeof(odd_cols)), "has a wrong shape\n");

    const uint64_t ends[] = { h->region0_offset + h->region0_size, h->region_a_offset + h->region_a_size, h->region_b_offset + h->region_b_size,
                              sizeof(*h) + (uint64_t)h->n_entries * sizeof(struct ggml_prevec_entry) };
    uint64_t end = 0;
    for (size_t i = 0; i < sizeof(ends) / sizeof(ends[0]); i++) {
        end = ends[i] > end ? ends[i] : end;
    }
    fn("loader refuses one byte missing", [pvx subdataWithRange:NSMakeRange(0, end - 1)], damaged);
    fn("loader refuses half of Region B", [pvx subdataWithRange:NSMakeRange(0, h->region_b_offset + h->region_b_size / 2)], damaged);
    fn("loader refuses half of Region A", [pvx subdataWithRange:NSMakeRange(0, h->region_a_offset + h->region_a_size / 2)], damaged);
    fn("loader refuses half of the header", [pvx subdataWithRange:NSMakeRange(0, sizeof(struct ggml_prevec_header) / 2)], damaged);
    fn("loader refuses an empty file", [NSData data], not_container);

    const uint64_t outside = pvx.length;
    const struct { const char * what; size_t at; const char * message; } fields[] = {
        { "loader refuses row exponents outside",  offsetof(struct ggml_prevec_entry, base_exp_offset), "has a wrong base_exp\n" },
        { "loader refuses Region A outside",       offsetof(struct ggml_prevec_entry, a_offset),        "has a wrong a\n" },
        { "loader refuses the side table outside", offsetof(struct ggml_prevec_entry, side_offset),     "has a wrong side\n" },
        { "loader refuses Region B outside",       offsetof(struct ggml_prevec_entry, b_offset),        "has a wrong b\n" },
    };
    for (size_t i = 0; i < sizeof(fields) / sizeof(fields[0]); i++) {
        fn(fields[i].what, changed(entry0 + fields[i].at, &outside, sizeof(outside)), fields[i].message);
    }
    const struct { const char * what; size_t at; uint64_t value; const char * message; } off_part[] = {
        { "loader refuses row exponents off 64 bytes",  offsetof(struct ggml_prevec_entry, base_exp_offset), first->base_exp_offset + 1, "has a wrong base_exp\n" },
        { "loader refuses Region A off 64 bytes",       offsetof(struct ggml_prevec_entry, a_offset),        first->a_offset + 1,        "has a wrong a\n" },
        { "loader refuses a gap before Region A",       offsetof(struct ggml_prevec_entry, a_offset),        first->a_offset + 64,       "has a wrong a\n" },
        { "loader refuses the side table off 64 bytes", offsetof(struct ggml_prevec_entry, side_offset),     first->side_offset + 1,     "has a wrong side\n" },
        { "loader refuses Region B off 64 bytes",       offsetof(struct ggml_prevec_entry, b_offset),        first->b_offset + 1,        "has a wrong b\n" },
    };
    for (size_t i = 0; i < sizeof(off_part) / sizeof(off_part[0]); i++) {
        fn(off_part[i].what, changed(entry0 + off_part[i].at, &off_part[i].value, sizeof(uint64_t)), off_part[i].message);
    }
    NSMutableData * twice = [pvx mutableCopy];
    [twice replaceBytesInRange:NSMakeRange(entry0 + sizeof(struct ggml_prevec_entry), sizeof(struct ggml_prevec_entry)) withBytes:first];
    fn("loader refuses two rows for one matrix", twice, "are not those of the GGUF");
}

static inline size_t remove_partial_files(NSString * dir) {
    size_t n = 0;
    for (NSString * name in [[NSFileManager defaultManager] contentsOfDirectoryAtPath:dir error:nil]) {
        if ([name containsString:@".partial."] || [name containsString:@".regB."]) {
            [[NSFileManager defaultManager] removeItemAtPath:[dir stringByAppendingPathComponent:name] error:nil];
            n++;
        }
    }
    return n;
}

static inline bool remove_output(NSString * out) {
    const bool had_output = [[NSFileManager defaultManager] removeItemAtPath:out error:nil];
    return remove_partial_files(out.stringByDeletingLastPathComponent) > 0 || had_output;
}

static inline void expect_failure(const char * what, const char * tool, NSArray<NSString *> * args, NSString * out, const char * message) {
    NSString * err = nil;
    const int status = run_tool(tool, args, &err);
    const bool left  = remove_output(out);
    const bool ok    = status == 1 && [err containsString:@(message)] && !left;
    report(ok, what, 0, ok ? 0 : 1, 1, 0.0);
    if (!ok) {
        printf("    exit %d, left behind: %d, stderr: %s\n", status, left, err.UTF8String);
    }
}

static inline void expect_clean_stop(const char * what, const char * tool, NSArray<NSString *> * args, NSString * out) {
    enum { ATTEMPTS = 5 };
    for (int attempt = 1;; attempt++) {
        NSPipe * pipe = [NSPipe pipe];
        NSTask * task = start_tool(tool, args, pipe, [NSFileHandle fileHandleWithNullDevice]);
        terminate_after_timeout(task);
        [pipe.fileHandleForReading readDataOfLength:1];
        [pipe.fileHandleForReading closeFile];
        [task waitUntilExit];
        const bool left = remove_output(out);
        const bool done_before_pipe_closed = task.terminationReason == NSTaskTerminationReasonExit && task.terminationStatus == 0;
        if (done_before_pipe_closed && attempt < ATTEMPTS) {
            continue;
        }
        const bool ok   = task.terminationReason == NSTaskTerminationReasonExit && task.terminationStatus == 128 + SIGPIPE && !left;
        report(ok, what, 0, ok ? 0 : 1, 1, 0.0);
        if (!ok) {
            printf("    reason %ld, status %d, left behind: %d, attempt %d\n", (long)task.terminationReason, task.terminationStatus, left, attempt);
        }
        return;
    }
}

static inline size_t count_partial_files(NSString * dir) {
    size_t n = 0;
    for (NSString * name in [[NSFileManager defaultManager] contentsOfDirectoryAtPath:dir error:nil]) {
        n += [name containsString:@".partial."];
    }
    return n;
}

static inline void expect_clean_signal(const char * what, int sig, const char * tool, NSArray<NSString *> * args, NSString * out) {
    enum { ATTEMPTS = 20 };
    for (int attempt = 1;; attempt++) {
        NSTask * task = start_tool(tool, args, [NSFileHandle fileHandleWithNullDevice], [NSFileHandle fileHandleWithNullDevice]);
        terminate_after_timeout(task);
        while (task.isRunning && count_partial_files(out.stringByDeletingLastPathComponent) == 0) {
            usleep(500);
        }
        kill(task.processIdentifier, sig);
        [task waitUntilExit];
        const bool left = remove_output(out);
        const bool done_before_signal = task.terminationReason == NSTaskTerminationReasonExit && task.terminationStatus == 0;
        if (done_before_signal && attempt < ATTEMPTS) {
            continue;
        }
        const bool ok = task.terminationReason == NSTaskTerminationReasonExit && task.terminationStatus == 128 + sig && !left;
        report(ok, what, 0, ok ? 0 : 1, 1, 0.0);
        if (!ok) {
            printf("    reason %ld, status %d, left behind: %d, attempt %d\n", (long)task.terminationReason, task.terminationStatus, left, attempt);
        }
        return;
    }
}

static inline void expect_pack_failure(const char * what, const char * tool, NSString * input, NSString * out, const char * message) {
    expect_failure(what, tool, @[ input, out ], out, message);
}

/* a lane in the side table leaves bytes of Region A unused, so only another lane shows a changed byte */
static inline size_t first_lane(NSData * file, const struct ggml_prevec_entry * entry, bool in_side_table) {
    const uint8_t * a = (const uint8_t *)file.bytes + entry->a_offset;
    const size_t n_lanes = (size_t)entry->rows * entry->cols / PREVEC_LANE_COLS;
    size_t lane = 0;
    while (lane < n_lanes && prevec_lane_in_side_table(a_bits, a + lane * prevec_lane_bytes_a(a_bits)) != in_side_table) {
        lane++;
    }
    if (lane == n_lanes) {
        fprintf(stderr, "FATAL: %s lane of %s is in the side table\n", in_side_table ? "no" : "every", entry->name);
        exit(1);
    }
    return lane;
}

static inline bool has_lane_outside_side_table(NSString * pvx, const char * name) {
    NSData * file = read_bytes(pvx);
    const uint8_t * bytes = file.bytes;
    const struct ggml_prevec_header * h  = file.bytes;
    const struct ggml_prevec_entry * toc = (const struct ggml_prevec_entry *)(bytes + sizeof(*h));
    for (uint32_t i = 0; i < h->n_entries; i++) {
        if (strcmp(toc[i].name, name) != 0) {
            continue;
        }
        const size_t n_lanes = (size_t)toc[i].rows * toc[i].cols / PREVEC_LANE_COLS;
        for (size_t lane = 0; lane < n_lanes; lane++) {
            if (!prevec_lane_in_side_table(a_bits, bytes + toc[i].a_offset + lane * prevec_lane_bytes_a(a_bits))) {
                return true;
            }
        }
    }
    return false;
}

static inline void expect_verify_pass(const char * what, const char * tool, NSString * model, NSString * pvx) {
    NSString * err = nil;
    const int status = run_tool(tool, @[ @"--verify", model, pvx ], &err);
    report(status == 0, what, 0, status == 0 ? 0 : 1, 1, 0.0);
    if (status != 0) {
        printf("    exit %d, stderr: %s\n", status, err.UTF8String);
    }
}

static inline void expect_verify_refusal(const char * what, const char * tool, NSString * dir, NSString * model, NSData * bad, const char * message) {
    NSString * in = [dir stringByAppendingPathComponent:@"bad.pvx"];
    [bad writeToFile:in atomically:NO];
    expect_failure(what, tool, @[ @"--verify", model, in ], [dir stringByAppendingPathComponent:@"bad-out.pvx"], message);
}

static inline void expect_verify_failure(const char * what, const char * tool, NSString * dir, NSString * model, NSData * pvx, size_t at, const char * message) {
    NSMutableData * bad = [pvx mutableCopy];
    uint8_t byte;
    [bad getBytes:&byte range:NSMakeRange(at, 1)];
    byte ^= 1;
    [bad replaceBytesInRange:NSMakeRange(at, 1) withBytes:&byte];
    expect_verify_refusal(what, tool, dir, model, bad, message);
}
