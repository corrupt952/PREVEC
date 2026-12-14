/* SPDX-License-Identifier: Apache-2.0 */
/*
 * Region 0 holds a GGUF with every tensor of the input. The packed matrices have their tensor info there but no data,
 * which Region A and B hold. The names in the table are the GGUF names, one entry per expert for a 3D tensor, the
 * expert number in the `expert` field.
 */
#include "ggml-prevec.h"
#include "prevec_lane.h"

#include "ggml.h"
#include "gguf.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <signal.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void die(const char *fmt, ...) __attribute__((noreturn, format(printf, 1, 2)));

static void die(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    fprintf(stderr, "Error: ");
    vfprintf(stderr, fmt, ap);
    fprintf(stderr, "\n");
    va_end(ap);
    exit(1);
}

static char g_partial_path[4096];
static char g_scratch_path[4096];

static void remove_partial_output(void) {
    if (g_partial_path[0]) unlink(g_partial_path);
    if (g_scratch_path[0]) unlink(g_scratch_path);
}

/* only async-signal-safe calls */
static void on_signal(int sig) {
    remove_partial_output();
    _exit(128 + sig);
}

static void install_signal_handlers(void) {
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = on_signal;
    sigemptyset(&sa.sa_mask);
    const int signals[] = { SIGINT, SIGTERM, SIGHUP, SIGQUIT, SIGPIPE, SIGXFSZ };
    for (size_t i = 0; i < sizeof(signals) / sizeof(signals[0]); i++) sigaction(signals[i], &sa, NULL);
}

static FILE *open_unique(const char *out_path, const char *suffix, char *path, size_t path_size) {
    if (snprintf(path, path_size, "%s.%s.XXXXXX", out_path, suffix) >= (int)path_size) {
        path[0] = '\0';
        errno = ENAMETOOLONG;
        return NULL;
    }
    int fd = mkstemp(path);
    if (fd < 0) {
        path[0] = '\0';
        return NULL;
    }
    const mode_t mask = umask(0);
    umask(mask);
    fchmod(fd, 0666 & ~mask);
    return fdopen(fd, "wb+");
}

static FILE *open_scratch(const char *out_path, const char *suffix) {
    FILE *f = open_unique(out_path, suffix, g_scratch_path, sizeof(g_scratch_path));
    if (g_scratch_path[0]) unlink(g_scratch_path);
    g_scratch_path[0] = '\0';
    return f;
}

static FILE *open_output(const char *out_path, FILE **region_b) {
    atexit(remove_partial_output);
    install_signal_handlers();
    FILE *out = open_unique(out_path, "partial", g_partial_path, sizeof(g_partial_path));
    if (out) *region_b = open_scratch(out_path, "regB");
    return out;
}

static bool is_same_file(const char *a, const char *b) {
    struct stat sa, sb;
    return stat(a, &sa) == 0 && stat(b, &sb) == 0 && sa.st_dev == sb.st_dev && sa.st_ino == sb.st_ino;
}

static void write_or_die(const void *data, size_t size, size_t count, FILE *out) {
    if (fwrite(data, size, count, out) != count) {
        perror("Error: write failed");
        exit(1);
    }
}

static void finish_output(FILE *out, uint64_t expected_size, uint64_t mismatches, const char *out_path) {
    struct stat st;
    if (fflush(out) != 0 || fstat(fileno(out), &st) != 0 || (uint64_t)st.st_size != expected_size || fclose(out) != 0) {
        die("the output file is incomplete");
    }
    if (mismatches != 0) die("%llu weights do not match the input", (unsigned long long)mismatches);
    if (rename(g_partial_path, out_path) != 0) {
        perror("Error: cannot move the output into place");
        exit(1);
    }
    g_partial_path[0] = '\0';
}

static void write_zeros(FILE *out, uint64_t count) {
    static const uint8_t z[16384] = {0};
    while (count > 0) {
        uint64_t chunk = (count > sizeof(z)) ? sizeof(z) : count;
        write_or_die(z, 1, (size_t)chunk, out);
        count -= chunk;
    }
}

static uint64_t align_file(FILE *out, uint64_t cur, uint64_t align) {
    const uint64_t aligned = (cur + (align - 1ULL)) & ~(align - 1ULL);
    if (aligned > cur) write_zeros(out, aligned - cur);
    return aligned;
}

static bool pread_full(int fd, void *buf, size_t len, uint64_t off) {
    uint8_t *p = (uint8_t *)buf;
    size_t done = 0;
    while (done < len) {
        ssize_t n = pread(fd, p + done, len - done, (off_t)(off + done));
        if (n <= 0) return false;
        done += (size_t)n;
    }
    return true;
}

typedef struct {
    uint32_t  a_bits, rows, cols;
    size_t    a_bytes, b_bytes;
    uint8_t  *base_exp, *a, *b;
    uint16_t *side;
    uint32_t  count, cap;
} packed_t;

static void *xalloc(size_t bytes) {
    void *p = calloc(bytes > 0 ? bytes : 1, 1);
    if (!p) die("out of memory");
    return p;
}

static void packed_init(packed_t *t, uint32_t a_bits, uint32_t rows, uint32_t cols) {
    memset(t, 0, sizeof(*t));
    const size_t lanes = (size_t)rows * cols / PREVEC_LANE_COLS;
    t->a_bits  = a_bits;
    t->rows    = rows;
    t->cols    = cols;
    t->a_bytes = lanes * prevec_lane_bytes_a(a_bits);
    t->b_bytes = lanes * prevec_lane_bytes_b(a_bits);
    t->base_exp = (uint8_t *)xalloc(rows);
    t->a = (uint8_t *)xalloc(t->a_bytes);
    t->b = (uint8_t *)xalloc(t->b_bytes);
}

static void packed_free(packed_t *t) {
    free(t->base_exp); free(t->a); free(t->b); free(t->side);
}

static void packed_reserve(packed_t *t, uint32_t count) {
    if (count <= t->cap) return;
    t->cap = (count > 2 * t->cap) ? count + 1024U : 2 * t->cap;
    void *p = realloc(t->side, (size_t)t->cap * PREVEC_LANE_COLS * sizeof(uint16_t));
    if (!p) die("out of memory");
    t->side = (uint16_t *)p;
}

static void packed_encode_row(packed_t *t, uint32_t r, const uint16_t *w) {
    const uint32_t cols = t->cols;
    const uint8_t  base = prevec_lane_choose_base(t->a_bits, w, cols);
    t->base_exp[r] = base;

    for (uint32_t c = 0; c < cols; c += PREVEC_LANE_COLS) {
        const size_t l = ((size_t)r * cols + c) / PREVEC_LANE_COLS;
        uint8_t *a = t->a + l * prevec_lane_bytes_a(t->a_bits), *b = t->b + l * prevec_lane_bytes_b(t->a_bits);
        if (prevec_lane_encode(t->a_bits, w + c, base, a, b)) continue;
        packed_reserve(t, t->count + 1);
        memcpy(t->side + (size_t)t->count * PREVEC_LANE_COLS, w + c, PREVEC_LANE_COLS * sizeof(uint16_t));
        prevec_lane_encode_side(t->a_bits, t->count++, a, b);
    }
}

static void packed_decode_row(const packed_t *t, uint32_t r, uint16_t *w) {
    const uint32_t cols = t->cols;
    const uint8_t  base = t->base_exp[r];

    for (uint32_t c = 0; c < cols; c += PREVEC_LANE_COLS) {
        const size_t l = ((size_t)r * cols + c) / PREVEC_LANE_COLS;
        prevec_lane_decode(t->a_bits, t->a + l * prevec_lane_bytes_a(t->a_bits), t->b + l * prevec_lane_bytes_b(t->a_bits), base, t->side, w + c);
    }
}

static uint64_t packed_count_mismatches(const packed_t *t, uint32_t r, const uint16_t *w, uint16_t *tmp) {
    uint64_t bad = 0;
    packed_decode_row(t, r, tmp);
    for (uint32_t c = 0; c < t->cols; c++) bad += tmp[c] != w[c];
    return bad;
}

static bool packed_read(packed_t *t, int fd, uint32_t a_bits, const struct ggml_prevec_entry *e) {
    packed_init(t, a_bits, e->rows, e->cols);
    packed_reserve(t, e->n_side);
    t->count = e->n_side;
    const size_t side_bytes = (size_t)t->count * PREVEC_LANE_COLS * sizeof(uint16_t);
    return pread_full(fd, t->base_exp, t->rows, e->base_exp_offset) && pread_full(fd, t->a, t->a_bytes, e->a_offset) &&
           pread_full(fd, t->b, t->b_bytes, e->b_offset) && (side_bytes == 0 || pread_full(fd, t->side, side_bytes, e->side_offset));
}

static bool packed_consistent(const packed_t *t) {
    const size_t lanes = (size_t)t->rows * t->cols / PREVEC_LANE_COLS;
    for (size_t l = 0; l < lanes; l++) {
        const uint8_t *a = t->a + l * prevec_lane_bytes_a(t->a_bits);
        if (prevec_lane_in_side_table(t->a_bits, a) && prevec_lane_side_index(a) >= t->count) return false;
    }
    return true;
}

static uint64_t write_part(FILE *f, uint64_t *cur, const void *data, size_t bytes) {
    *cur = align_file(f, *cur, GGML_PREVEC_PART_ALIGN);
    const uint64_t off = *cur;
    if (bytes > 0) write_or_die(data, 1, bytes, f);
    *cur += bytes;
    return off;
}

static uint64_t packed_write(const packed_t *t, struct ggml_prevec_entry *e, uint64_t *b_rel,
                             FILE *out, uint64_t *cur_a, FILE *outB, uint64_t *cur_b) {
    const size_t side_bytes = (size_t)t->count * PREVEC_LANE_COLS * sizeof(uint16_t);

    e->n_side          = t->count;
    e->base_exp_offset = write_part(out, cur_a, t->base_exp, t->rows);
    e->a_offset        = write_part(out, cur_a, t->a, t->a_bytes);
    /* never empty, so that the offset of the side table is always inside the Metal buffer */
    static const uint16_t no_lane[PREVEC_LANE_COLS];
    e->side_offset = t->count > 0 ? write_part(out, cur_a, t->side, side_bytes) : write_part(out, cur_a, no_lane, sizeof(no_lane));
    *b_rel         = write_part(outB, cur_b, t->b, t->b_bytes);
    return (uint64_t)t->rows + t->a_bytes + t->b_bytes + side_bytes;
}

typedef struct {
    FILE                     *f, *b;
    struct ggml_prevec_header hdr;
    struct ggml_prevec_entry *toc;
    uint64_t                 *b_rel;
    uint32_t                  n, next;
    uint64_t                  cur_a, cur_b;
    uint64_t                  outliers, elems, packed_bytes, linear_raw_bytes, mismatches;
} out_t;

static void out_begin(out_t *o, const char *path, uint32_t a_bits, uint32_t n) {
    memset(o, 0, sizeof(*o));
    memcpy(o->hdr.magic, GGML_PREVEC_MAGIC, sizeof(o->hdr.magic));
    o->hdr.version   = GGML_PREVEC_VERSION;
    o->hdr.n_entries = n;
    o->hdr.a_bits    = (uint16_t)a_bits;
    o->hdr.b_bits    = (uint16_t)(PREVEC_LANE_CELL_BITS - a_bits);
    o->n     = n;
    o->toc   = (struct ggml_prevec_entry *)xalloc((size_t)n * sizeof(struct ggml_prevec_entry));
    o->b_rel = (uint64_t *)xalloc((size_t)n * sizeof(uint64_t));
    o->f     = open_output(path, &o->b);
    if (!o->f || !o->b) die("cannot create the output next to %s: %s", path, strerror(errno));
    write_or_die(&o->hdr, sizeof(o->hdr), 1, o->f);
    write_or_die(o->toc, sizeof(struct ggml_prevec_entry), n, o->f);
    o->cur_a = sizeof(o->hdr) + (uint64_t)n * sizeof(struct ggml_prevec_entry);
}

static void out_region0_begin(out_t *o) {
    o->cur_a = align_file(o->f, o->cur_a, GGML_PREVEC_REGION_ALIGN);
    o->hdr.region0_offset = o->cur_a;
}

static void out_region0_end(out_t *o, uint64_t size) {
    o->hdr.region0_size = size;
    o->cur_a += size;
}

static void out_region_a_begin(out_t *o) {
    o->cur_a = align_file(o->f, o->cur_a, GGML_PREVEC_REGION_ALIGN);
    o->hdr.region_a_offset = o->cur_a;
}

static void out_add(out_t *o, const char *name, uint32_t expert, const packed_t *t) {
    if (o->next == o->n) die("more matrices than the table has room for");
    struct ggml_prevec_entry *e = &o->toc[o->next];
    strcpy(e->name, name);
    e->rows   = t->rows;
    e->cols   = t->cols;
    e->expert = expert;
    o->packed_bytes     += packed_write(t, e, &o->b_rel[o->next], o->f, &o->cur_a, o->b, &o->cur_b);
    o->outliers         += t->count;
    o->elems            += (uint64_t)t->rows * t->cols;
    o->linear_raw_bytes += (uint64_t)t->rows * t->cols * sizeof(uint16_t);
    o->next++;
}

static int out_finish(out_t *o, const char *path, uint64_t total_raw_bytes, double t0) {
    if (o->next != o->n) die("packed %u matrices, expected %u", o->next, o->n);
    o->cur_a = align_file(o->f, o->cur_a, GGML_PREVEC_REGION_ALIGN);
    o->hdr.region_a_size   = o->cur_a - o->hdr.region_a_offset;
    o->hdr.region_b_offset = o->cur_a;

    fflush(o->b);
    fseeko(o->b, 0, SEEK_SET);
    const size_t cap = 8 * 1024 * 1024;
    uint8_t *buf = (uint8_t *)xalloc(cap);
    uint64_t copied = 0;
    for (;;) {
        size_t nr = fread(buf, 1, cap, o->b);
        if (nr == 0) break;
        write_or_die(buf, 1, nr, o->f);
        copied += nr;
    }
    free(buf);
    fclose(o->b);
    if (copied != o->cur_b) die("Region B is incomplete");

    const uint64_t end = align_file(o->f, o->hdr.region_b_offset + copied, GGML_PREVEC_REGION_ALIGN);
    o->hdr.region_b_size = end - o->hdr.region_b_offset;
    for (uint32_t i = 0; i < o->n; i++) o->toc[i].b_offset = o->hdr.region_b_offset + o->b_rel[i];
    fseeko(o->f, 0, SEEK_SET);
    write_or_die(&o->hdr, sizeof(o->hdr), 1, o->f);
    write_or_die(o->toc, sizeof(struct ggml_prevec_entry), o->n, o->f);
    finish_output(o->f, end, o->mismatches, path);

    const struct ggml_prevec_header *h = &o->hdr;
    printf("Packed %s (split=%u+%u)\n", path, (unsigned)h->a_bits, (unsigned)h->b_bits);
    printf("  Linear Layers         :%6.1f MB -> %6.1f MB (%.2f%% of BF16, lanes in the table: %.2f%%)\n",
           (double)o->linear_raw_bytes / 1e6, (double)o->packed_bytes / 1e6,
           100.0 * (double)o->packed_bytes / (double)o->linear_raw_bytes,
           100.0 * (double)o->outliers / ((double)o->elems / PREVEC_LANE_COLS));
    printf("  Region 0 (GGUF)       : %6.1f MB [offset 0x%llx, 16KB-aligned]\n",
           (double)h->region0_size / 1e6, (unsigned long long)h->region0_offset);
    printf("  Region A (RAM %ub)     : %6.1f MB (%.1f%% of BF16) [offset 0x%llx, 16KB-aligned]\n",
           (unsigned)h->a_bits, (double)h->region_a_size / 1e6, 100.0 * (double)h->region_a_size / (double)total_raw_bytes,
           (unsigned long long)h->region_a_offset);
    printf("  Region B (SSD +%ub)    : %6.1f MB (%.1f%% of BF16) [offset 0x%llx, 16KB-aligned]\n",
           (unsigned)h->b_bits, (double)h->region_b_size / 1e6, 100.0 * (double)h->region_b_size / (double)total_raw_bytes,
           (unsigned long long)h->region_b_offset);
    printf("  Total File Size       : %6.1f MB -> %6.1f MB (%.2f%% of BF16)\n",
           (double)total_raw_bytes / 1e6, (double)end / 1e6, 100.0 * (double)end / (double)total_raw_bytes);
    printf("  Full Bit-Exact Check  : %llu mismatches across all %llu 2D weights | Time: %.2f s\n",
           (unsigned long long)o->mismatches, (unsigned long long)o->elems, now_sec() - t0);
    return 0;
}

/* the loader attaches by name what is in the table, so it has no list of its own that must match */
static const char *const LINEAR_SUFFIXES[] = {
    ".attn_q.weight", ".attn_k.weight", ".attn_v.weight", ".attn_output.weight",
    ".ffn_gate.weight", ".ffn_up.weight", ".ffn_down.weight",
};
static const char *const EXPERT_SUFFIXES[] = {
    ".ffn_gate_exps.weight", ".ffn_up_exps.weight", ".ffn_down_exps.weight",
};

enum { KIND_NONE = 0, KIND_LINEAR = 1, KIND_EXPERTS = 2 };

static bool has_suffix(const char *rest, const char *const *list, size_t n) {
    for (size_t i = 0; i < n; i++) {
        if (strcmp(rest, list[i]) == 0) return true;
    }
    return false;
}

static int matrix_kind(const char *name, int *layer) {
    *layer = INT_MAX;
    if (strcmp(name, "output.weight") == 0) return KIND_LINEAR;
    if (strncmp(name, "blk.", 4) != 0) return KIND_NONE;
    const char *p = name + 4;
    if (*p < '0' || *p > '9') return KIND_NONE;
    long v = 0;
    while (*p >= '0' && *p <= '9' && v < INT_MAX / 10) v = v * 10 + (*p++ - '0');
    *layer = (int)v;
    if (has_suffix(p, LINEAR_SUFFIXES, sizeof(LINEAR_SUFFIXES) / sizeof(LINEAR_SUFFIXES[0]))) return KIND_LINEAR;
    if (has_suffix(p, EXPERT_SUFFIXES, sizeof(EXPERT_SUFFIXES) / sizeof(EXPERT_SUFFIXES[0]))) return KIND_EXPERTS;
    return KIND_NONE;
}

/* The NextN/MTP blocks stay raw in Region 0: Metal never maps it, so they cost no memory unless MTP is used. */
static int packable_kind(const struct gguf_context *g, struct ggml_context *meta, int64_t i, int first_mtp_layer, int *layer) {
    const char *name = gguf_get_tensor_name(g, i);
    const struct ggml_tensor *t = ggml_get_tensor(meta, name);
    const int kind = matrix_kind(name, layer);
    if (kind != KIND_NONE && *layer != INT_MAX && *layer >= first_mtp_layer) return KIND_NONE;
    if (kind == KIND_NONE || gguf_get_tensor_type(g, i) != GGML_TYPE_BF16 || t->ne[0] % GGML_PREVEC_COL_ALIGN != 0 ||
        t->ne[1] <= 0 || t->ne[3] != 1 || (kind == KIND_LINEAR) != (t->ne[2] == 1)) {
        return KIND_NONE;
    }
    if (strlen(name) >= sizeof(((struct ggml_prevec_entry *)0)->name)) die("the name of %s does not fit in 63 bytes", name);
    return kind;
}

typedef struct {
    const char *name;
    int64_t     tensor;
    uint32_t    expert;
    int         layer;
    int         kind;
} unit_t;

static int unit_compare(const void *pa, const void *pb) {
    const unit_t *a = (const unit_t *)pa, *b = (const unit_t *)pb;
    if (a->layer != b->layer) return a->layer < b->layer ? -1 : 1;
    if (a->kind != b->kind)   return a->kind < b->kind ? -1 : 1;
    if (a->expert != b->expert) return a->expert < b->expert ? -1 : 1;
    return strcmp(a->name, b->name);
}

static uint32_t kv_uint(const struct gguf_context *g, const char *arch, const char *key) {
    char full[256];
    snprintf(full, sizeof(full), "%s.%s", arch, key);
    const int64_t k = gguf_find_key(g, full);
    if (k < 0) return 0;
    switch (gguf_get_kv_type(g, k)) {
        case GGUF_TYPE_UINT16: return gguf_get_val_u16(g, k);
        case GGUF_TYPE_UINT32: return gguf_get_val_u32(g, k);
        case GGUF_TYPE_INT32:  return (uint32_t)gguf_get_val_i32(g, k);
        case GGUF_TYPE_UINT64: return (uint32_t)gguf_get_val_u64(g, k);
        default:               return 0;
    }
}

static const char *arch_of(const struct gguf_context *g) {
    const int64_t ka = gguf_find_key(g, "general.architecture");
    return ka >= 0 && gguf_get_kv_type(g, ka) == GGUF_TYPE_STRING ? gguf_get_val_str(g, ka) : "";
}

typedef struct {
    const char          *path;
    struct ggml_context *meta;
    struct gguf_context *g;
    const uint8_t       *map;
    size_t               size;
} gguf_in_t;

static const uint8_t *gguf_in_data(const gguf_in_t *s, int64_t i) {
    return s->map + gguf_get_data_offset(s->g) + gguf_get_tensor_offset(s->g, i);
}

static void gguf_in_open(gguf_in_t *s, const char *path) {
    memset(s, 0, sizeof(*s));
    s->path = path;

    char magic[4] = {0};
    FILE *mf = fopen(path, "rb");
    if (!mf) { perror(path); exit(1); }
    const bool got_magic = fread(magic, 1, 4, mf) == 4;
    fclose(mf);
    if (got_magic && memcmp(magic, GGML_PREVEC_MAGIC, sizeof(magic)) == 0) die("%s is a .pvx file, give the BF16 GGUF it was made from", path);
    if (!got_magic || memcmp(magic, "GGUF", 4) != 0) die("%s is not a GGUF file", path);

    struct gguf_init_params params = { .no_alloc = true, .ctx = &s->meta };
    s->g = gguf_init_from_file(path, params);
    if (!s->g) die("cannot read %s as a GGUF file", path);
    if (gguf_find_key(s->g, "split.count") >= 0) die("%s is one shard of a split GGUF, convert the model into a single file", path);

    const int fd = open(path, O_RDONLY);
    struct stat st;
    if (fd < 0 || fstat(fd, &st) != 0) { perror(path); exit(1); }
    s->size = (size_t)st.st_size;
    s->map  = (const uint8_t *)mmap(NULL, s->size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (s->map == MAP_FAILED) { perror("mmap input"); exit(1); }
    close(fd);
    madvise((void *)s->map, s->size, MADV_SEQUENTIAL);

    for (int64_t i = 0; i < gguf_get_n_tensors(s->g); i++) {
        const size_t nbytes = gguf_get_tensor_size(s->g, i);
        const uint64_t off = gguf_get_data_offset(s->g) + gguf_get_tensor_offset(s->g, i);
        if (off + nbytes < off || off + nbytes > s->size) die("the data of %s lies outside %s, the file is truncated", gguf_get_tensor_name(s->g, i), path);
    }
}

static void gguf_in_close(gguf_in_t *s) {
    munmap((void *)s->map, s->size);
    gguf_free(s->g);
    ggml_free(s->meta);
}

static uint8_t *region0_meta(const gguf_in_t *s, const bool *is_packed, size_t *size) {
    struct gguf_context *g0 = gguf_init_empty();
    gguf_set_kv(g0, s->g);
    if (gguf_get_alignment(g0) != gguf_get_alignment(s->g)) die("%s sets a data alignment other than %d, which is not supported", s->path, GGUF_DEFAULT_ALIGNMENT);
    for (int pass = 0; pass < 2; pass++) {
        for (int64_t i = 0; i < gguf_get_n_tensors(s->g); i++) {
            if (is_packed[i] == (pass == 1)) gguf_add_tensor(g0, ggml_get_tensor(s->meta, gguf_get_tensor_name(s->g, i)));
        }
    }
    *size = gguf_get_meta_size(g0);
    uint8_t *bytes = (uint8_t *)xalloc(*size);
    gguf_get_meta_data(g0, bytes);
    gguf_free(g0);
    return bytes;
}

static void refuse_to_replace_other_files(const char *path) {
    struct stat st;
    if (lstat(path, &st) != 0) return;
    char magic[4];
    const int fd = S_ISREG(st.st_mode) ? open(path, O_RDONLY) : -1;
    if (fd < 0 || !pread_full(fd, magic, sizeof(magic), 0) || memcmp(magic, GGML_PREVEC_MAGIC, sizeof(magic)) != 0) {
        die("%s exists and is not a regular .pvx file, give another name for the output", path);
    }
    close(fd);
}

static int pack_gguf(uint32_t a_bits, const char *inArg, const char *outArg) {
    const double t0 = now_sec();
    if (is_same_file(inArg, outArg)) die("the output would overwrite the input %s", inArg);
    refuse_to_replace_other_files(outArg);

    gguf_in_t s;
    gguf_in_open(&s, inArg);
    const struct gguf_context *g = s.g;
    struct ggml_context *meta = s.meta;

    const int64_t n_tensors = gguf_get_n_tensors(g);
    const uint32_t n_blocks = kv_uint(g, arch_of(g), "block_count"), n_nextn = kv_uint(g, arch_of(g), "nextn_predict_layers");
    const int first_mtp_layer = n_nextn > 0 && n_nextn <= n_blocks ? (int)(n_blocks - n_nextn) : INT_MAX;
    bool *is_packed = (bool *)xalloc((size_t)n_tensors * sizeof(bool));
    size_t n_units = 0, n_packed_tensors = 0, n_bf16 = 0, n_narrow = 0, n_other_type = 0;
    uint64_t total_raw_bytes = 0;
    for (int64_t i = 0; i < n_tensors; i++) {
        total_raw_bytes += gguf_get_tensor_size(g, i);
        n_bf16 += gguf_get_tensor_type(g, i) == GGML_TYPE_BF16;
        int layer;
        const int kind = packable_kind(g, meta, i, first_mtp_layer, &layer);
        if (kind == KIND_NONE) {
            const bool is_named = matrix_kind(gguf_get_tensor_name(g, i), &layer) != KIND_NONE;
            const bool is_bf16  = gguf_get_tensor_type(g, i) == GGML_TYPE_BF16;
            n_other_type += is_named && !is_bf16;
            n_narrow     += is_named && is_bf16 && ggml_get_tensor(meta, gguf_get_tensor_name(g, i))->ne[0] % GGML_PREVEC_COL_ALIGN != 0;
            continue;
        }
        is_packed[i] = true;
        n_packed_tensors++;
        n_units += (size_t)ggml_get_tensor(meta, gguf_get_tensor_name(g, i))->ne[2];
    }
    if (n_units == 0 && n_narrow > 0) {
        die("%s has %zu BF16 matrices, but none has a width that is a multiple of %d, so none can be packed", inArg, n_narrow, GGML_PREVEC_COL_ALIGN);
    }
    if (n_units == 0 && n_other_type == 0) {
        die("%s has no BF16 matrix with a name and shape that can be packed, such as blk.0.attn_q.weight, so this model is not supported", inArg);
    }
    if (n_units == 0) {
        die("%s has no BF16 matrix to pack (%zu of %lld tensors are BF16), convert the model with --outtype bf16",
            inArg, n_bf16, (long long)n_tensors);
    }
    unit_t *units = (unit_t *)xalloc(n_units * sizeof(unit_t));
    size_t k = 0;
    for (int64_t i = 0; i < n_tensors; i++) {
        if (!is_packed[i]) continue;
        int layer;
        const int kind = packable_kind(g, meta, i, first_mtp_layer, &layer);
        const char *name = gguf_get_tensor_name(g, i);
        for (int64_t e = 0; e < ggml_get_tensor(meta, name)->ne[2]; e++) units[k++] = (unit_t){ name, i, (uint32_t)e, layer, kind };
    }
    qsort(units, n_units, sizeof(unit_t), unit_compare);

    const size_t align = gguf_get_alignment(g);
    size_t meta_size;
    uint8_t *meta_bytes = region0_meta(&s, is_packed, &meta_size);
    uint64_t region0_size = meta_size;
    for (int64_t i = 0; i < n_tensors; i++) {
        if (!is_packed[i]) region0_size += GGML_PAD(gguf_get_tensor_size(g, i), align);
    }

    printf("Packing %zu matrices from %s (%lld tensors, %lld stay in the GGUF, %zu of them BF16)\n", n_units, inArg, (long long)n_tensors,
           (long long)(n_tensors - (int64_t)n_packed_tensors), n_bf16 - n_packed_tensors);
    fflush(stdout);

    out_t o;
    out_begin(&o, outArg, a_bits, (uint32_t)n_units);
    out_region0_begin(&o);
    write_or_die(meta_bytes, 1, meta_size, o.f);
    for (int64_t i = 0; i < n_tensors; i++) {
        if (is_packed[i]) continue;
        const size_t n = gguf_get_tensor_size(g, i);
        write_or_die(gguf_in_data(&s, i), 1, n, o.f);
        write_zeros(o.f, GGML_PAD(n, align) - n);
    }
    out_region0_end(&o, region0_size);
    out_region_a_begin(&o);

    for (k = 0; k < n_units; k++) {
        const unit_t *u = &units[k];
        const struct ggml_tensor *t = ggml_get_tensor(meta, u->name);
        const uint32_t cols = (uint32_t)t->ne[0], rows = (uint32_t)t->ne[1];
        const uint16_t *w = (const uint16_t *)gguf_in_data(&s, u->tensor) + (size_t)u->expert * rows * cols;
        packed_t p;
        packed_init(&p, a_bits, rows, cols);
        uint16_t *wtmp = (uint16_t *)xalloc((size_t)cols * sizeof(uint16_t));
        for (uint32_t r = 0; r < rows; r++) {
            packed_encode_row(&p, r, w + (size_t)r * cols);
            o.mismatches += packed_count_mismatches(&p, r, w + (size_t)r * cols, wtmp);
        }
        free(wtmp);
        out_add(&o, u->name, u->expert, &p);
        packed_free(&p);
        if ((k + 1) % 50 == 0 || k + 1 == n_units) {
            printf("  [%zu/%zu] packed (%s)\n", k + 1, n_units, u->name);
            fflush(stdout);
        }
    }
    gguf_in_close(&s);
    free(meta_bytes);
    free(is_packed);
    free(units);
    return out_finish(&o, outArg, total_raw_bytes, t0);
}

typedef struct {
    const char               *path;
    int                       fd;
    struct ggml_prevec_header hdr;
    struct ggml_prevec_entry *toc;
} pvx_in_t;

static void pvx_in_open(pvx_in_t *p, const char *path) {
    memset(p, 0, sizeof(*p));
    p->path = path;

    struct stat st;
    p->fd = open(path, O_RDONLY);
    if (p->fd < 0 || fstat(p->fd, &st) != 0) { perror(path); exit(1); }
#ifdef F_NOCACHE
    (void)fcntl(p->fd, F_NOCACHE, 1);
#endif

    const uint64_t file_size = (uint64_t)st.st_size;
    struct ggml_prevec_header *h = &p->hdr;
    if (!pread_full(p->fd, h, file_size < sizeof(*h) ? (size_t)file_size : sizeof(*h), 0)) die("failed to read the header of %s", path);
    const char *why = ggml_prevec_check_header(h, file_size);
    if (why) die("%s: %s", path, why);

    const size_t toc_size = (size_t)h->n_entries * sizeof(struct ggml_prevec_entry);
    p->toc = (struct ggml_prevec_entry *)xalloc(toc_size);
    if (!pread_full(p->fd, p->toc, toc_size, sizeof(*h))) die("failed to read the table of %s", path);
    for (uint32_t i = 0; i < h->n_entries; i++) {
        why = ggml_prevec_check_entry(h, &p->toc[i]);
        if (why) die("%s: entry %u (%.63s) has a wrong %s", path, i, p->toc[i].name, why);
    }
}

static void pvx_in_close(pvx_in_t *p) {
    close(p->fd);
    free(p->toc);
}

static void pvx_in_read(const pvx_in_t *p, const struct ggml_prevec_entry *e, packed_t *t) {
    if (!packed_read(t, p->fd, p->hdr.a_bits, e)) die("failed reading planes for tensor %s", e->name);
    if (!packed_consistent(t)) die("%s has an index outside the table of tensor %s", p->path, e->name);
}

static bool same_bytes(int fd, uint64_t off, const uint8_t *data, uint64_t size) {
    const size_t cap = 8 * 1024 * 1024;
    uint8_t *buf = (uint8_t *)xalloc(cap);
    bool is_same = true;
    for (uint64_t done = 0; done < size && is_same;) {
        const size_t n = size - done > cap ? cap : (size_t)(size - done);
        is_same = pread_full(fd, buf, n, off + done) && memcmp(buf, data + done, n) == 0;
        done += n;
    }
    free(buf);
    return is_same;
}

static int verify_pvx(const char *gguf_path, const char *pvx_path) {
    const double t0 = now_sec();
    gguf_in_t s;
    gguf_in_open(&s, gguf_path);
    pvx_in_t p;
    pvx_in_open(&p, pvx_path);

    const int64_t n_tensors = gguf_get_n_tensors(s.g);
    int64_t *n_matrices = (int64_t *)xalloc((size_t)n_tensors * sizeof(int64_t));
    uint64_t n_weights = 0, n_wrong = 0;
    for (uint32_t k = 0; k < p.hdr.n_entries; k++) {
        const struct ggml_prevec_entry *e = &p.toc[k];
        const int64_t i = gguf_find_tensor(s.g, e->name);
        if (i < 0) die("%s has no tensor %s", gguf_path, e->name);
        const struct ggml_tensor *t = ggml_get_tensor(s.meta, e->name);
        if (t->type != GGML_TYPE_BF16 || t->ne[0] != e->cols || t->ne[1] != e->rows || t->ne[3] != 1) die("%s is another matrix in %s", e->name, gguf_path);
        if (e->expert != n_matrices[i] || e->expert >= t->ne[2]) die("the matrices of %s in %s are not those of the GGUF", e->name, pvx_path);
        n_matrices[i]++;

        packed_t pt;
        pvx_in_read(&p, e, &pt);
        const uint16_t *w = (const uint16_t *)gguf_in_data(&s, i) + (size_t)e->expert * e->rows * e->cols;
        uint16_t *wtmp = (uint16_t *)xalloc((size_t)e->cols * sizeof(uint16_t));
        uint64_t bad = 0;
        for (uint32_t r = 0; r < e->rows; r++) bad += packed_count_mismatches(&pt, r, w + (size_t)r * e->cols, wtmp);
        free(wtmp);
        packed_free(&pt);
        if (bad > 0) fprintf(stderr, "%s (matrix %u): %llu weights differ\n", e->name, e->expert, (unsigned long long)bad);
        n_wrong   += bad;
        n_weights += (uint64_t)e->rows * e->cols;
    }

    bool *is_packed = (bool *)xalloc((size_t)n_tensors * sizeof(bool));
    for (int64_t i = 0; i < n_tensors; i++) {
        const char *name = gguf_get_tensor_name(s.g, i);
        is_packed[i] = n_matrices[i] > 0;
        if (is_packed[i] && n_matrices[i] != ggml_get_tensor(s.meta, name)->ne[2]) die("%s lacks matrices of %s", pvx_path, name);
    }
    size_t meta_size;
    uint8_t *meta_bytes = region0_meta(&s, is_packed, &meta_size);
    const bool is_meta_same = meta_size <= p.hdr.region0_size && same_bytes(p.fd, p.hdr.region0_offset, meta_bytes, meta_size);
    if (!is_meta_same) fprintf(stderr, "the metadata in Region 0 differs\n");

    uint64_t off = meta_size;
    int64_t n_other = 0, n_other_wrong = 0;
    for (int64_t i = 0; i < n_tensors && is_meta_same; i++) {
        if (is_packed[i]) continue;
        const size_t n = gguf_get_tensor_size(s.g, i);
        n_other++;
        if (off + n > p.hdr.region0_size || !same_bytes(p.fd, p.hdr.region0_offset + off, gguf_in_data(&s, i), n)) {
            fprintf(stderr, "%s differs\n", gguf_get_tensor_name(s.g, i));
            n_other_wrong++;
        }
        off += GGML_PAD(n, gguf_get_alignment(s.g));
    }
    const bool is_size_same = off == p.hdr.region0_size;
    if (is_meta_same && !is_size_same) fprintf(stderr, "the size of Region 0 differs\n");

    const bool is_same = n_wrong == 0 && is_meta_same && is_size_same && n_other_wrong == 0;
    printf("%s %s %s: %llu of %llu packed weights differ, ", pvx_path, is_same ? "matches" : "does not match", gguf_path,
           (unsigned long long)n_wrong, (unsigned long long)n_weights);
    if (is_meta_same) {
        printf("%lld of %lld other tensors differ", (long long)n_other_wrong, (long long)n_other);
    } else {
        printf("the other tensors were not compared");
    }
    printf(" | Time: %.2f s\n", now_sec() - t0);
    free(meta_bytes);
    free(is_packed);
    free(n_matrices);
    pvx_in_close(&p);
    gguf_in_close(&s);
    return is_same ? 0 : 1;
}

static void usage(const char *prog) {
    fprintf(stderr, "Usage:\n"
                    "  %s [--split 8+4|6+6] <input-bf16.gguf> <output.pvx>\n"
                    "  %s --verify <input-bf16.gguf> <model.pvx>\n", prog, prog);
}

int main(int argc, char **argv) {
    for (int i = 1; i < argc; i++) {
        if (argv[i][0] == '\0') die("argument %d is empty", i);
    }
    if (argc == 4 && strcmp(argv[1], "--verify") == 0) return verify_pvx(argv[2], argv[3]);
    const bool has_split = argc == 5 && strcmp(argv[1], "--split") == 0;
    if (!has_split && argc != 3) {
        usage(argv[0]);
        return 1;
    }
    const char *split = has_split ? argv[2] : "8+4";
    const char *input = argv[has_split ? 3 : 1];
    const char *output = argv[has_split ? 4 : 2];
    if (input[0] == '-' || output[0] == '-') {
        usage(argv[0]);
        return 1;
    }
    const uint32_t a_bits = strcmp(split, "8+4") == 0 ? 8 : strcmp(split, "6+6") == 0 ? 6 : 0;
    if (a_bits == 0) die("the split %s is not one of 8+4 and 6+6", split);
    return pack_gguf(a_bits, input, output);
}
