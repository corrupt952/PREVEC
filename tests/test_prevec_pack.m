/* SPDX-License-Identifier: Apache-2.0 */

#include "test_prevec_common.h"

#include <sys/stat.h>

static char work_dir[1024];

static void remove_work_dir(void) {
    [[NSFileManager defaultManager] removeItemAtPath:@(work_dir) error:nil];
}

static void must_write(bool ok, NSString * path) {
    if (!ok) {
        fprintf(stderr, "FATAL: cannot write %s\n", path.UTF8String);
        exit(1);
    }
}

static uint64_t read_le(NSData * file, size_t at, size_t n) {
    const uint8_t * bytes = file.bytes;
    uint64_t v = 0;
    for (size_t i = n; i-- > 0;) {
        v = v << 8 | bytes[at + i];
    }
    return v;
}

static uint64_t align_up(uint64_t v, uint64_t align) {
    return (v + align - 1) / align * align;
}

/* the offsets are written out here, not taken from struct ggml_prevec_header, so that moving a field fails this check */
static void check_container_layout(NSData * file, uint32_t n_entries, uint32_t rows, uint32_t cols) {
    enum { HEADER = 64, ENTRY = 112, REGION = 16384 };
    const uint64_t region0 = read_le(file, 16, 8), size0 = read_le(file, 24, 8), region_a = read_le(file, 32, 8), size_a = read_le(file, 40, 8);
    const uint64_t region_b = read_le(file, 48, 8), size_b = read_le(file, 56, 8);
    const size_t first = HEADER;
    const uint64_t base_exp = read_le(file, first + 80, 8), a = read_le(file, first + 88, 8), side = read_le(file, first + 96, 8);
    const uint64_t bytes_a = (uint64_t)rows * cols / 8 * a_bits;
    bool ok = memcmp(file.bytes, "PVX1", 4) == 0 && read_le(file, 4, 4) == 1 && read_le(file, 8, 4) == n_entries &&
              read_le(file, 12, 2) == a_bits && read_le(file, 14, 2) == 12 - a_bits;
    ok = ok && region0 == align_up(HEADER + (uint64_t)ENTRY * n_entries, REGION) && size0 > 0 && memcmp((const uint8_t *)file.bytes + region0, "GGUF", 4) == 0;
    ok = ok && region_a == align_up(region0 + size0, REGION) && size_a > 0 && region_b == region_a + size_a && region_b % REGION == 0 && size_b > 0 && size_b % REGION == 0 && file.length == region_b + size_b;
    ok = ok && strcmp((const char *)file.bytes + first, LINEAR_NAME) == 0 && read_le(file, first + 64, 4) == rows && read_le(file, first + 68, 4) == cols &&
         read_le(file, first + 72, 4) == 0 && read_le(file, first + 76, 4) <= (uint64_t)rows * cols / 16;
    ok = ok && base_exp == region_a && a == base_exp + align_up(rows, 64) && side == a + align_up(bytes_a, 64) && read_le(file, first + 104, 8) == region_b;
    for (uint32_t e = 0; e < N_EXPERT; e++) {
        const size_t at = HEADER + (size_t)ENTRY * (1 + e);
        ok = ok && strcmp((const char *)file.bytes + at, EXPERTS_NAME) == 0 && read_le(file, at + 72, 4) == e;
    }
    report(ok, "container: byte layout", 0, ok ? 0 : 1, 1, 0.0);
}

static void check_packed_names(const char * tool, NSString * dir, int rows, int cols, const uint16_t * linear, const uint16_t * experts) {
    static const struct { const char * name; uint32_t n_matrices, n_packed; } cases[] = {
        { "output.weight", 1, 1 },
        { "blk.0.attn_q.weight", 1, 1 },
        { "blk.0.attn_k.weight", 1, 1 },
        { "blk.0.attn_v.weight", 1, 1 },
        { "blk.0.attn_output.weight", 1, 1 },
        { "blk.0.ffn_gate.weight", 1, 1 },
        { "blk.0.ffn_up.weight", 1, 1 },
        { "blk.0.ffn_down.weight", 1, 1 },
        { "blk.0.ffn_gate_exps.weight", N_EXPERT, N_EXPERT },
        { "blk.0.ffn_up_exps.weight", N_EXPERT, N_EXPERT },
        { "blk.0.ffn_down_exps.weight", N_EXPERT, N_EXPERT },
        { "blk.1.attn_q.weight", N_EXPERT, 0 },
        { "blk.1.ffn_up_exps.weight", 1, 0 },
        { "blk.1.attn_qkv.weight", 1, 0 },
    };
    enum { N_CASES = sizeof(cases) / sizeof(cases[0]) };
    spec_t specs[N_CASES];
    for (int i = 0; i < N_CASES; i++) {
        specs[i] = (spec_t){ cases[i].name, GGML_TYPE_BF16, 3, { cols, rows, cases[i].n_matrices }, cases[i].n_matrices > 1 ? experts : linear };
    }
    NSString * model = [dir stringByAppendingPathComponent:@"names.gguf"];
    NSString * pvx   = [dir stringByAppendingPathComponent:@"names.pvx"];
    must_write(write_gguf(model.UTF8String, specs, N_CASES, 0, 0, false), model);
    pack(tool, model, pvx);
    NSData * file = read_bytes(pvx);
    const struct ggml_prevec_header * h  = file.bytes;
    const struct ggml_prevec_entry * toc = (const struct ggml_prevec_entry *)((const uint8_t *)file.bytes + sizeof(*h));
    for (int i = 0; i < N_CASES; i++) {
        uint32_t n_found = 0;
        for (uint32_t k = 0; k < h->n_entries; k++) {
            n_found += strcmp(toc[k].name, cases[i].name) == 0;
        }
        char text[96];
        snprintf(text, sizeof(text), "%s %s", cases[i].n_packed > 0 ? "packs" : "keeps", cases[i].name);
        report(n_found == cases[i].n_packed, text, 0, n_found == cases[i].n_packed ? 0 : 1, 1, 0.0);
    }
    check_region0("Region 0 of every name", pvx, model);
}

/* 12 MTP blocks of 11 blocks cannot be true, so the packer has to pack all of them */
static void check_table_order(const char * tool, NSString * dir, int rows, int cols, const uint16_t * linear) {
    static const char * const names[] = { "output.weight", "blk.10.attn_q.weight", "blk.2.ffn_up.weight", "blk.2.attn_q.weight" };
    static const char * const sorted[] = { "blk.2.attn_q.weight", "blk.2.ffn_up.weight", "blk.10.attn_q.weight", "output.weight" };
    enum { N = sizeof(names) / sizeof(names[0]) };
    spec_t specs[N];
    for (int i = 0; i < N; i++) {
        specs[i] = (spec_t){ names[i], GGML_TYPE_BF16, 2, { cols, rows, 1 }, linear };
    }
    NSString * model = [dir stringByAppendingPathComponent:@"order.gguf"];
    NSString * pvx   = [dir stringByAppendingPathComponent:@"order.pvx"];
    must_write(write_gguf(model.UTF8String, specs, N, 11, 12, false), model);
    pack(tool, model, pvx);
    NSData * file = read_bytes(pvx);
    const struct ggml_prevec_header * h  = file.bytes;
    const struct ggml_prevec_entry * toc = (const struct ggml_prevec_entry *)((const uint8_t *)file.bytes + sizeof(*h));
    report(h->n_entries == N, "more MTP blocks than blocks", 0, h->n_entries == N ? 0 : 1, 1, 0.0);
    bool ok = h->n_entries == N;
    for (uint32_t i = 0; i < N && ok; i++) {
        ok = strcmp(toc[i].name, sorted[i]) == 0;
    }
    report(ok, "table: by layer, then by name", 0, ok ? 0 : 1, 1, 0.0);
}

/* the current directory and TMPDIR take no new file, so only a temporary file next to the output can work */
static void check_defaults(const char * tool, NSString * dir, NSString * model) {
    NSString * closed = [dir stringByAppendingPathComponent:@"closed"];
    mkdir(closed.UTF8String, 0500);
    NSString * out = [dir stringByAppendingPathComponent:@"defaults.pvx"];
    NSMutableDictionary * environment = [[NSProcessInfo processInfo].environment mutableCopy];
    environment[@"TMPDIR"] = closed;
    NSPipe * pipe = [NSPipe pipe];
    NSTask * task = [[NSTask alloc] init];
    task.executableURL       = [NSURL fileURLWithPath:@(tool)];
    task.currentDirectoryURL = [NSURL fileURLWithPath:closed];
    task.environment         = environment;
    task.arguments           = @[ model, out ];
    task.standardOutput      = pipe;
    task.standardError       = pipe;
    if (![task launchAndReturnError:nil]) {
        fprintf(stderr, "FATAL: cannot run %s\n", tool);
        exit(1);
    }
    terminate_after_timeout(task);
    NSString * said = [[NSString alloc] initWithData:[pipe.fileHandleForReading readDataToEndOfFile] encoding:NSUTF8StringEncoding];
    [task waitUntilExit];
    const bool packed = task.terminationReason == NSTaskTerminationReasonExit && task.terminationStatus == 0;
    report(packed, "temporary file next to the output", 0, packed ? 0 : 1, 1, 0.0);
    if (!packed) {
        printf("    exit %d: %s\n", task.terminationStatus, said.UTF8String);
        return;
    }
    NSData * file = read_bytes(out);
    const struct ggml_prevec_header * h  = file.bytes;
    const struct ggml_prevec_entry * toc = (const struct ggml_prevec_entry *)((const uint8_t *)file.bytes + sizeof(*h));
    report(h->a_bits == 8, "the default split is 8+4", 0, h->a_bits == 8 ? 0 : 1, 1, 0.0);
    double n_side = 0.0, n_lanes = 0.0;
    for (uint32_t i = 0; i < h->n_entries; i++) {
        n_side  += toc[i].n_side;
        n_lanes += (double)toc[i].rows * toc[i].cols / PREVEC_LANE_COLS;
    }
    NSString * share = [NSString stringWithFormat:@"lanes in the table: %.2f%%", 100.0 * n_side / n_lanes];
    const bool told = [said containsString:share] && [said containsString:[NSString stringWithFormat:@"Packed %@ (split=8+4)", out]];
    report(told, "says the split and the lanes in the table", 0, told ? 0 : 1, 1, 0.0);
    if (!told) {
        printf("    expected %s in: %s\n", share.UTF8String, said.UTF8String);
    }
}

static void check_pack_sh(const char * script, const char * tool, NSString * dir, NSString * model, NSString * pvx) {
    NSString * split = a_bits == 8 ? @"8+4" : @"6+6";
    NSString * out   = [dir stringByAppendingPathComponent:@"script.pvx"];
    setenv("PREVEC_PACK", tool, 1);
    int status = run_tool(script, @[ @"--gguf", model, @"--out", out, @"--split", split ], NULL);
    const bool same = status == 0 && [read_bytes(out) isEqualToData:read_bytes(pvx)];
    report(same, "pack.sh --split", 0, same ? 0 : 1, 1, 0.0);
    status = run_tool(script, @[ @"--gguf", model, @"--out", out ], NULL);
    const bool is_default = status == 0 && ((const struct ggml_prevec_header *)read_bytes(out).bytes)->a_bits == 8;
    report(is_default, "pack.sh without --split", 0, is_default ? 0 : 1, 1, 0.0);
    status = run_tool(script, @[ @"--verify", pvx, @"--gguf", model ], NULL);
    report(status == 0, "pack.sh --verify", 0, status == 0 ? 0 : 1, 1, 0.0);
    NSString * none = [dir stringByAppendingPathComponent:@"script-none.pvx"];
    expect_failure("pack.sh --verify with --split", script, @[ @"--verify", pvx, @"--gguf", model, @"--split", split ], none, "Usage:");
    setenv("PREVEC_PACK", [dir stringByAppendingPathComponent:@"missing"].UTF8String, 1);
    expect_failure("pack.sh without the packer", script, @[ @"--gguf", model, @"--out", none ], none, "Build it with: make prevec_pack");
    unsetenv("PREVEC_PACK");
}

/* gguf.cpp takes the alignment from the file it reads, so the one tensor goes into a file that already says 64 */
static bool write_gguf_aligned_to_64(const char * path, int rows, int cols, const uint16_t * linear) {
    struct gguf_context * g = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", "llama");
    gguf_set_val_u32(g, "general.alignment", 64);
    bool ok = gguf_write_to_file(g, path, false);
    gguf_free(g);
    struct gguf_init_params no_data = { true, NULL };
    g = ok ? gguf_init_from_file(path, no_data) : NULL;
    if (!g) {
        return false;
    }
    struct ggml_init_params params = { ggml_tensor_overhead() * 2, NULL, true };
    struct ggml_context * ctx = ggml_init(params);
    struct ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, cols, rows);
    ggml_set_name(t, LINEAR_NAME);
    t->data = (void *)linear;
    gguf_add_tensor(g, t);
    ok = gguf_get_alignment(g) == 64 && gguf_write_to_file(g, path, false);
    gguf_free(g);
    ggml_free(ctx);
    return ok;
}

static void run_tool_checks(const char * tool, const char * script, NSString * dir) {
    enum { ROWS = 70, COLS = 256 };
    NSString * model = [dir stringByAppendingPathComponent:@"tool.gguf"];
    NSString * out   = [dir stringByAppendingPathComponent:@"tool-out.pvx"];
    NSString * pvx = [dir stringByAppendingPathComponent:@"tool.pvx"];
    uint16_t * linear  = malloc((size_t)ROWS * COLS * sizeof(uint16_t));
    uint16_t * experts = malloc((size_t)N_EXPERT * ROWS * COLS * sizeof(uint16_t));
    fill_weights(linear, ROWS, COLS);
    fill_weights(experts, (size_t)N_EXPERT * ROWS, COLS);
    must_write(write_matrices(model.UTF8String, ROWS, COLS, linear, experts), model);
    pack(tool, model, pvx);
    check_region0("Region 0", pvx, model);
    const mode_t mask = umask(0);
    umask(mask);
    struct stat st;
    const bool mode_ok = stat(pvx.UTF8String, &st) == 0 && (st.st_mode & 0777) == (0666 & ~mask);
    report(mode_ok, "the output has the usual permissions", 0, mode_ok ? 0 : 1, 1, 0.0);
    size_t n_left = 0;
    for (NSString * name in [[NSFileManager defaultManager] contentsOfDirectoryAtPath:dir error:nil]) {
        n_left += [name hasPrefix:@"tool.pvx."];
    }
    report(n_left == 0, "no temporary file is left", 0, n_left == 0 ? 0 : 1, 1, 0.0);
    check_defaults(tool, dir, model);
    check_pack_sh(script, tool, dir, model, pvx);

    NSData * file = read_bytes(pvx);
    const struct ggml_prevec_header * h = file.bytes;
    const struct ggml_prevec_entry * toc = (const struct ggml_prevec_entry *)((const uint8_t *)file.bytes + sizeof(*h));
    check_container_layout(file, 1 + N_EXPERT, ROWS, COLS);
    bool experts_ok = h->n_entries == 1 + N_EXPERT && strcmp(toc[0].name, LINEAR_NAME) == 0;
    for (uint32_t e = 0; e < N_EXPERT && experts_ok; e++) {
        experts_ok = strcmp(toc[1 + e].name, EXPERTS_NAME) == 0 && toc[1 + e].expert == e && toc[1 + e].rows == ROWS;
    }
    report(experts_ok, "TOC: GGUF names, expert numbers", 0, experts_ok ? 0 : 1, 1, 0.0);
    const bool split_ok = h->a_bits == a_bits && h->b_bits == 12 - a_bits;
    report(split_ok, "header: the split", 0, split_ok ? 0 : 1, 1, 0.0);
    expect_failure("refuses another split", tool, @[ @"--split", @"7+4", model, out ], out, "not one of 8+4 and 6+6");

    expect_verify_pass("--verify", tool, model, pvx);
    const size_t lane = first_lane(file, toc, false);
    const size_t at_a = toc[0].a_offset + lane * prevec_lane_bytes_a(a_bits) + 5;
    const size_t at_b = toc[0].b_offset + lane * prevec_lane_bytes_b(a_bits) + 3;
    const size_t at_r = h->region0_offset + 40;
    const size_t at_t = h->region0_offset + h->region0_size - 40;
    expect_verify_failure("--verify finds a byte of Region A", tool, dir, model, file, at_a, "weights differ");
    expect_verify_failure("--verify finds a byte of Region B", tool, dir, model, file, at_b, "weights differ");
    const size_t index_high_byte = toc[0].a_offset + first_lane(file, toc, true) * prevec_lane_bytes_a(a_bits) + 3;
    expect_verify_failure("--verify finds an index outside the side table", tool, dir, model, file, index_high_byte, "has an index outside the table");
    expect_verify_failure("--verify finds a byte of the metadata", tool, dir, model, file, at_r, "metadata in Region 0 differs");
    expect_verify_failure("--verify finds a byte of a tensor", tool, dir, model, file, at_t, "blk.0.ffn_gate_inp.weight differs");
    expect_verify_failure("--verify finds another size of Region 0", tool, dir, model, file, offsetof(struct ggml_prevec_header, region0_size), "the size of Region 0 differs");
    expect_verify_failure("--verify finds another expert", tool, dir, model, file, sizeof(*h) + sizeof(struct ggml_prevec_entry) + offsetof(struct ggml_prevec_entry, expert),
                          "are not those of the GGUF");
    expect_failure("--verify, swapped arguments", tool, @[ @"--verify", pvx, model ], out, "is a .pvx file");
    check_packed_names(tool, dir, ROWS, COLS, linear, experts);

    NSMutableData * past_end = [file mutableCopy];
    const uint32_t n_side = toc[0].n_side;
    [past_end replaceBytesInRange:NSMakeRange(toc[0].a_offset + first_lane(file, toc, true) * prevec_lane_bytes_a(a_bits), sizeof(n_side)) withBytes:&n_side];
    expect_verify_refusal("--verify finds the first index past the side table", tool, dir, model, past_end, "has an index outside the table");
    NSMutableData * fewer = [file mutableCopy];
    const uint32_t n_fewer = h->n_entries - 1;
    [fewer replaceBytesInRange:NSMakeRange(offsetof(struct ggml_prevec_header, n_entries), sizeof(n_fewer)) withBytes:&n_fewer];
    expect_verify_refusal("--verify finds an expert missing", tool, dir, model, fewer, "lacks matrices of " EXPERTS_NAME);
    check_table_order(tool, dir, ROWS, COLS, linear);

    for_each_damaged_file(file, ^(const char * what, NSData * bad, const char * message) {
        NSString * path = [dir stringByAppendingPathComponent:@"refused.pvx"];
        [bad writeToFile:path atomically:NO];
        NSString * err = nil;
        const int status = run_tool(tool, @[ @"--verify", model, path ], &err);
        const bool ok = status == 1 && [err containsString:@(message)];
        char text[96];
        snprintf(text, sizeof(text), "%s, --verify", what);
        report(ok, text, 0, ok ? 0 : 1, 1, 0.0);
        if (!ok) {
            printf("    exit %d, stderr: %s\n", status, err.UTF8String);
        }
    });

    spec_t specs[8];
    int n = 0;
    NSString * f16 = [dir stringByAppendingPathComponent:@"f16.gguf"];
    uint16_t * zeros = calloc((size_t)ROWS * COLS, sizeof(uint16_t));
    specs[n++] = (spec_t){ LINEAR_NAME, GGML_TYPE_F16, 2, { COLS, ROWS, 1 }, zeros };
    must_write(write_gguf(f16.UTF8String, specs, add_extras(specs, n), 0, 0, false), f16);
    expect_pack_failure("refuses an F16 GGUF", tool, f16, out, "convert the model with --outtype bf16");
    expect_failure("--verify, a GGUF of another type", tool, @[ @"--verify", f16, pvx ], out, "is another matrix in");

    NSString * none = [dir stringByAppendingPathComponent:@"none.gguf"];
    must_write(write_gguf(none.UTF8String, specs, add_extras(specs, 0), 0, 0, false), none);
    expect_pack_failure("refuses a GGUF, no matrix", tool, none, out, "so this model is not supported");
    expect_failure("--verify, a GGUF without the matrix", tool, @[ @"--verify", none, pvx ], out, "has no tensor " LINEAR_NAME);

    NSString * narrow = [dir stringByAppendingPathComponent:@"narrow.gguf"];
    n = 0;
    specs[n++] = (spec_t){ LINEAR_NAME, GGML_TYPE_BF16, 2, { COLS - 1, ROWS, 1 }, linear };
    must_write(write_gguf(narrow.UTF8String, specs, add_extras(specs, n), 0, 0, false), narrow);
    expect_pack_failure("refuses a BF16 matrix of another width", tool, narrow, out, "multiple of 32");
    expect_failure("--verify, a GGUF of another width", tool, @[ @"--verify", narrow, pvx ], out, "is another matrix in");

    NSString * shorter = [dir stringByAppendingPathComponent:@"shorter.gguf"];
    n = 0;
    specs[n++] = (spec_t){ LINEAR_NAME, GGML_TYPE_BF16, 2, { COLS, ROWS - 1, 1 }, linear };
    must_write(write_gguf(shorter.UTF8String, specs, add_extras(specs, n), 0, 0, false), shorter);
    expect_failure("--verify, a GGUF with fewer rows", tool, @[ @"--verify", shorter, pvx ], out, "is another matrix in");

    NSString * half = [dir stringByAppendingPathComponent:@"half.gguf"];
    n = 0;
    specs[n++] = (spec_t){ LINEAR_NAME, GGML_TYPE_BF16, 2, { COLS, ROWS, 1 }, linear };
    specs[n++] = (spec_t){ EXPERTS_NAME, GGML_TYPE_BF16, 3, { COLS, ROWS, N_EXPERT / 2 }, experts };
    must_write(write_gguf(half.UTF8String, specs, add_extras(specs, n), 0, 0, false), half);
    expect_failure("--verify, a GGUF with fewer experts", tool, @[ @"--verify", half, pvx ], out, "are not those of the GGUF");

    NSString * aligned = [dir stringByAppendingPathComponent:@"aligned.gguf"];
    must_write(write_gguf_aligned_to_64(aligned.UTF8String, ROWS, COLS, linear), aligned);
    expect_pack_failure("refuses another data alignment", tool, aligned, out, "a data alignment other than 32");

    NSString * shard =[dir stringByAppendingPathComponent:@"shard.gguf"];
    n = 0;
    specs[n++] = (spec_t){ LINEAR_NAME, GGML_TYPE_BF16, 2, { COLS, ROWS, 1 }, linear };
    must_write(write_gguf(shard.UTF8String, specs, n, 0, 0, true), shard);
    expect_pack_failure("refuses a split GGUF", tool, shard, out, "split GGUF");

    expect_pack_failure("refuses a .pvx", tool, pvx, out, ".pvx file");

    NSString * text = [dir stringByAppendingPathComponent:@"text.gguf"];
    [@"not a model" writeToFile:text atomically:NO encoding:NSUTF8StringEncoding error:nil];
    expect_pack_failure("refuses a text file", tool, text, out, "not a GGUF");

    NSString * cut = [dir stringByAppendingPathComponent:@"cut.gguf"];
    NSData * whole = read_bytes(model);
    [[whole subdataWithRange:NSMakeRange(0, whole.length / 2)] writeToFile:cut atomically:NO];
    expect_pack_failure("refuses a truncated GGUF", tool, cut, out, "the file is truncated");

    expect_failure("refuses to overwrite its input", tool, @[ model, model ], out, "overwrite");
    expect_failure("refuses an empty output name", tool, @[ model, @"" ], out, "argument 2 is empty");
    expect_failure("refuses an option as the output", tool, @[ model, @"--help" ], @"--help", " [--split 8+4|6+6] <input-bf16.gguf> <output.pvx>\n");
    expect_failure("the usage has --verify", tool, @[], out, " --verify <input-bf16.gguf> <model.pvx>\n");

    NSString * notes = [dir stringByAppendingPathComponent:@"notes.txt"];
    [@"my notes" writeToFile:notes atomically:NO encoding:NSUTF8StringEncoding error:nil];
    const int notes_status = run_tool(tool, @[ model, notes ], NULL);
    const bool notes_kept  = notes_status == 1 && [read_bytes(notes) isEqualToData:[@"my notes" dataUsingEncoding:NSUTF8StringEncoding]];
    report(notes_kept, "refuses to replace another kind of file", 0, notes_kept ? 0 : 1, 1, 0.0);

    NSString * mtp     = [dir stringByAppendingPathComponent:@"mtp.gguf"];
    NSString * mtp_pvx = [dir stringByAppendingPathComponent:@"mtp.pvx"];
    n = 0;
    specs[n++] = (spec_t){ LINEAR_NAME, GGML_TYPE_BF16, 2, { COLS, ROWS, 1 }, linear };
    specs[n++] = (spec_t){ "blk.1.attn_q.weight", GGML_TYPE_BF16, 2, { COLS, ROWS, 1 }, linear };
    must_write(write_gguf(mtp.UTF8String, specs, n, 2, 1, false), mtp);
    pack(tool, mtp, mtp_pvx);
    NSData * mtp_file = read_bytes(mtp_pvx);
    const struct ggml_prevec_header * hm = mtp_file.bytes;
    const struct ggml_prevec_entry * tm = (const struct ggml_prevec_entry *)((const uint8_t *)mtp_file.bytes + sizeof(*hm));
    const bool only_trunk = hm->n_entries == 1 && strcmp(tm[0].name, LINEAR_NAME) == 0;
    report(only_trunk, "MTP block is not packed", 0, only_trunk ? 0 : 1, 1, 0.0);
    check_region0("MTP block stays in Region 0", mtp_pvx, mtp);

    enum { LONG_ROWS = 4096, LONG_COLS = 1024 };
    NSString * long_model = [dir stringByAppendingPathComponent:@"long.gguf"];
    uint16_t * long_weights = malloc((size_t)LONG_ROWS * LONG_COLS * sizeof(uint16_t));
    fill_weights(long_weights, LONG_ROWS, LONG_COLS);
    must_write(write_matrices(long_model.UTF8String, LONG_ROWS, LONG_COLS, long_weights, NULL), long_model);
    expect_clean_stop("stops clean, closed pipe", tool, @[ long_model, out ], out);
    static const struct { const char * what; int sig; } signals[] = {
        { "stops clean, SIGINT", SIGINT }, { "stops clean, SIGTERM", SIGTERM }, { "stops clean, SIGHUP", SIGHUP },
        { "stops clean, SIGQUIT", SIGQUIT }, { "stops clean, SIGXFSZ", SIGXFSZ },
    };
    for (size_t i = 0; i < sizeof(signals) / sizeof(signals[0]); i++) {
        expect_clean_signal(signals[i].what, signals[i].sig, tool, @[ long_model, out ], out);
    }
    free(long_weights);

    free(linear);
    free(experts);
    free(zeros);
}

int main(int argc, char ** argv) {
    if (argc != 3) {
        fprintf(stderr, "Usage: %s <prevec_pack> <pack.sh>\n", argv[0]);
        return 2;
    }
    @autoreleasepool {
        NSString * tmp = getenv("TMPDIR") ? @(getenv("TMPDIR")) : NSTemporaryDirectory();
        snprintf(work_dir, sizeof(work_dir), "%s/prevec-pack-test.XXXXXX", tmp.UTF8String);
        if (!mkdtemp(work_dir)) {
            fprintf(stderr, "FATAL: cannot create a directory in %s\n", tmp.UTF8String);
            return 1;
        }
        NSString * dir = @(work_dir);
        atexit(remove_work_dir);
        fill_extras();

        static const uint32_t splits[] = { 8, 6 };
        for (size_t s = 0; s < sizeof(splits) / sizeof(splits[0]); s++) {
            a_bits = splits[s];
            printf("split %u+%u\n", a_bits, 12 - a_bits);
            run_tool_checks(argv[1], argv[2], dir);
        }
        printf("%s: %d passed, %d failed\n", n_failed == 0 ? "OK" : "FAILED", n_passed, n_failed);
        return n_failed == 0 ? 0 : 1;
    }
}
