/* SPDX-License-Identifier: Apache-2.0 */

#include "ggml.h"
#include "gguf.h"
#include "llama.h"
#include "llama-ext.h"
#include "ggml-prevec.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <dirent.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

extern char ** environ;

enum { N_EMBD = 256, N_FF = 256, N_VOCAB = 64, N_TOKENS = 8, N_EXPERT = 4, LAYER_EXPONENT = 126 };

static int n_passed = 0;
static int n_failed = 0;
static std::string work_dir;
static volatile pid_t running_server = 0;

static double seconds_now() {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double) t.tv_sec + (double) t.tv_nsec * 1e-9;
}

static std::string quoted(const std::string & text) {
    return "'" + text + "'";
}

static int free_port() {
    const int fd = socket(AF_INET, SOCK_STREAM, 0);
    struct sockaddr_in address = {};
    address.sin_family      = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    socklen_t length = sizeof(address);
    if (fd < 0 || bind(fd, (struct sockaddr *) &address, sizeof(address)) != 0 || getsockname(fd, (struct sockaddr *) &address, &length) != 0) {
        fprintf(stderr, "FATAL: cannot find a free port\n");
        exit(1);
    }
    close(fd);
    return ntohs(address.sin_port);
}

static void stop_running_server() {
    if (running_server > 0) {
        kill(running_server, SIGKILL);
        waitpid(running_server, nullptr, 0);
        running_server = 0;
    }
}

/* only async-signal-safe calls */
static void on_signal(int sig) {
    if (running_server > 0) {
        kill(running_server, SIGKILL);
    }
    _exit(128 + sig);
}

static uint32_t next_random() {
    static uint32_t state = 0x2545F491u;
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

static void fill_weights(std::vector<uint16_t> & w, size_t rows, size_t cols, uint32_t exponent) {
    w.resize(rows * cols);
    for (size_t i = 0; i < w.size(); i++) {
        const uint32_t v = next_random();
        w[i] = (uint16_t)((v >> 31) << 15 | (exponent - (v >> 8) % 6u) << 7 | ((v >> 16) & 0x7Fu));
    }
}

static void report(bool ok, const char * what, size_t n_different, size_t n) {
    n_passed += ok;
    n_failed += !ok;
    printf("  [%s] %-24s %zu of %zu logits differ\n", ok ? "PASS" : "FAIL", what, n_different, n);
}

struct model_shape {
    int64_t n_embd = N_EMBD;
    int64_t n_ff   = N_FF;
    int64_t n_head = 4;
};

static bool write_model(const char * path, bool moe, const std::string & arch = "llama", const model_shape & shape = model_shape()) {
    const int64_t n_embd = shape.n_embd, n_ff = shape.n_ff, n_head = shape.n_head;
    struct Matrix { std::string name; int64_t cols, rows; uint32_t exponent; int64_t n_expert; std::vector<uint16_t> data; };
    std::vector<Matrix> matrices = {
        { "token_embd.weight",   n_embd, N_VOCAB, 124, 0, {} },
        { "blk.0.attn_q.weight", n_embd, n_embd,  123, 0, {} },
        { "blk.0.attn_k.weight", n_embd, n_embd,  123, 0, {} },
        { "blk.0.attn_v.weight", n_embd, n_embd,  LAYER_EXPONENT, 0, {} },
        { "blk.0.attn_output.weight", n_embd, n_embd, LAYER_EXPONENT, 0, {} },
    };
    if (moe) {
        matrices.push_back({ "blk.0.ffn_gate_exps.weight", n_embd, n_ff, LAYER_EXPONENT, N_EXPERT, {} });
        matrices.push_back({ "blk.0.ffn_up_exps.weight",   n_embd, n_ff, LAYER_EXPONENT, N_EXPERT, {} });
        matrices.push_back({ "blk.0.ffn_down_exps.weight", n_ff, n_embd, LAYER_EXPONENT, N_EXPERT, {} });
    } else {
        matrices.push_back({ "blk.0.ffn_gate.weight", n_embd, n_ff, LAYER_EXPONENT, 0, {} });
        matrices.push_back({ "blk.0.ffn_up.weight",   n_embd, n_ff, LAYER_EXPONENT, 0, {} });
        matrices.push_back({ "blk.0.ffn_down.weight", n_ff, n_embd, LAYER_EXPONENT, 0, {} });
    }
    const std::vector<float> ones(n_embd, 1.0f);
    std::vector<float> router(n_embd * N_EXPERT);
    for (size_t i = 0; i < router.size(); i++) {
        router[i] = (float) (i * 7919 % 1000) / 1000.0f - 0.5f;
    }
    std::vector<std::pair<std::string, int64_t>> norms = { { "output_norm.weight", n_embd }, { "blk.0.attn_norm.weight", n_embd } };
    if (arch != "cohere2") {
        norms.push_back({ "blk.0.ffn_norm.weight", n_embd });
    }
    if (arch == "qwen3") {
        norms.push_back({ "blk.0.attn_q_norm.weight", n_embd / n_head });
        norms.push_back({ "blk.0.attn_k_norm.weight", n_embd / n_head });
    }
    const auto key = [&](const char * name) { return arch + "." + name; };

    struct ggml_init_params params = { ggml_tensor_overhead() * 32, nullptr, true };
    struct ggml_context * ctx = ggml_init(params);
    struct gguf_context * g   = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", arch.c_str());
    gguf_set_val_u32(g, key("context_length").c_str(), 4096);
    gguf_set_val_u32(g, key("embedding_length").c_str(), n_embd);
    gguf_set_val_u32(g, key("block_count").c_str(), 1);
    gguf_set_val_u32(g, key("feed_forward_length").c_str(), n_ff);
    gguf_set_val_u32(g, key("attention.head_count").c_str(), n_head);
    gguf_set_val_u32(g, key("attention.head_count_kv").c_str(), n_head);
    gguf_set_val_f32(g, key("attention.layer_norm_rms_epsilon").c_str(), 1e-5f);
    gguf_set_val_u32(g, key("rope.dimension_count").c_str(), n_embd / n_head);
    gguf_set_val_u32(g, key("vocab_size").c_str(), N_VOCAB);
    if (arch == "cohere2") {
        gguf_set_val_f32(g, key("attention.layer_norm_epsilon").c_str(), 1e-5f);
        gguf_set_val_u32(g, key("attention.sliding_window").c_str(), 4096);
        gguf_set_val_f32(g, key("logit_scale").c_str(), 1.0f);
    }
    std::vector<std::string> words;
    std::vector<const char *> pieces;
    std::vector<float> scores(N_VOCAB, 0.0f);
    std::vector<int32_t> types(N_VOCAB, 1);
    for (int i = 0; i < N_VOCAB; i++) {
        words.push_back(i == 0 ? "<unk>" : i == 1 ? "<s>" : i == 2 ? "</s>" : "t" + std::to_string(i));
    }
    for (const std::string & word : words) {
        pieces.push_back(word.c_str());
    }
    types[0] = 2;
    types[1] = 3;
    types[2] = 3;
    gguf_set_val_str(g, "tokenizer.ggml.model", "llama");
    gguf_set_arr_str(g, "tokenizer.ggml.tokens", pieces.data(), pieces.size());
    gguf_set_arr_data(g, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), scores.size());
    gguf_set_arr_data(g, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), types.size());
    gguf_set_val_u32(g, "tokenizer.ggml.unknown_token_id", 0);
    gguf_set_val_u32(g, "tokenizer.ggml.bos_token_id", 1);
    gguf_set_val_u32(g, "tokenizer.ggml.eos_token_id", 2);
    if (moe) {
        gguf_set_val_u32(g, key("expert_count").c_str(), N_EXPERT);
        gguf_set_val_u32(g, key("expert_used_count").c_str(), 2);
    }
    for (Matrix & m : matrices) {
        fill_weights(m.data, (size_t)m.rows * (m.n_expert ? (size_t)m.n_expert : 1), (size_t)m.cols, m.exponent);
        struct ggml_tensor * t = m.n_expert ? ggml_new_tensor_3d(ctx, GGML_TYPE_BF16, m.cols, m.rows, m.n_expert)
                                            : ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, m.cols, m.rows);
        ggml_set_name(t, m.name.c_str());
        t->data = m.data.data();
        gguf_add_tensor(g, t);
    }
    if (moe) {
        struct ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, N_EXPERT);
        ggml_set_name(t, "blk.0.ffn_gate_inp.weight");
        t->data = router.data();
        gguf_add_tensor(g, t);
    }
    for (const auto & norm : norms) {
        struct ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, norm.second);
        ggml_set_name(t, norm.first.c_str());
        t->data = (void *)ones.data();
        gguf_add_tensor(g, t);
    }
    const bool ok = gguf_write_to_file(g, path, false);
    gguf_free(g);
    ggml_free(ctx);
    return ok;
}

static bool decode(struct llama_context * ctx, llama_prevec_mode mode, std::vector<float> & logits) {
    llama_memory_clear(llama_get_memory(ctx), true);
    llama_set_prevec_mode(ctx, mode);
    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    for (int i = 0; i < N_TOKENS; i++) {
        const int32_t idx = llama_batch_ext_add_token(batch, 0, (llama_token)(i * 7 % N_VOCAB));
        const llama_pos pos = i;
        llama_batch_ext_set_pos(batch, idx, &pos);
    }
    llama_batch_ext_set_output_logits(batch, N_TOKENS - 1, true);
    const bool ok = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0;
    if (ok) {
        const float * out = llama_get_logits(ctx);
        logits.assign(out, out + N_VOCAB);
    }
    llama_batch_ext_free(batch);
    return ok;
}

static size_t count_different(const std::vector<float> & a, const std::vector<float> & b) {
    size_t n = 0;
    for (size_t i = 0; i < a.size(); i++) {
        n += memcmp(&a[i], &b[i], sizeof(float)) != 0;
    }
    return n;
}

static void stop_server(pid_t pid) {
    kill(pid, SIGTERM);
    for (int waited = 0; waitpid(pid, nullptr, WNOHANG) == 0; waited++) {
        if (waited == 100) {
            kill(pid, SIGKILL);
        }
        usleep(100000);
    }
    running_server = 0;
}

static bool server_says(const char * server, const std::string & model, const char * self_spec, const char * batch, const char * slots, const char * needle,
                        const char * spec_type = "none", const char * n_ctx = "64") {
    const int port = free_port();
    int fds[2];
    const pid_t pid = pipe(fds) == 0 ? fork() : -1;
    if (pid < 0) {
        fprintf(stderr, "FATAL: cannot start %s\n", server);
        exit(1);
    }
    if (pid == 0) {
        dup2(fds[1], 1);
        dup2(fds[1], 2);
        close(fds[0]);
        close(fds[1]);
        if (self_spec) {
            setenv("LLAMA_PREVEC_SELF_SPEC", self_spec, 1);
        } else {
            unsetenv("LLAMA_PREVEC_SELF_SPEC");
        }
        const std::string p = std::to_string(port);
        execl(server, server, "-m", model.c_str(), "-ngl", "99", "-c", n_ctx, "-b", batch, "-np", slots, "--spec-type", spec_type, "--host", "127.0.0.1", "--port", p.c_str(), (char *) nullptr);
        _exit(127);
    }
    running_server = pid;
    close(fds[1]);
    std::string log;
    char buf[4096];
    bool done = false;
    const double started = seconds_now();
    while (!done && seconds_now() - started < 60.0) {
        struct pollfd pfd = { fds[0], POLLIN, 0 };
        if (poll(&pfd, 1, 100) > 0) {
            const ssize_t n = read(fds[0], buf, sizeof(buf));
            if (n <= 0) {
                done = true;
            } else {
                log.append(buf, (size_t) n);
            }
        }
        done = done || log.find("model loaded") != std::string::npos || log.find(needle) != std::string::npos;
    }
    close(fds[0]);
    stop_server(pid);
    const bool said = log.find(needle) != std::string::npos;
    if (!said && (!done || log.find("n_slots = ") == std::string::npos)) {
        fprintf(stderr, "FATAL: the server did not get as far as its slots in %.0f seconds:\n%s\n", seconds_now() - started, log.c_str());
        exit(1);
    }
    return said;
}

static std::string run_shell(const std::string & command) {
    std::string out;
    if (FILE * p = popen(command.c_str(), "r")) {
        char buf[4096];
        for (size_t n; (n = fread(buf, 1, sizeof(buf), p)) > 0;) {
            out.append(buf, n);
        }
        pclose(p);
    }
    return out;
}

static std::string completion_command(int port, int n_prompt, int first_token, int n_predict) {
    std::string prompt;
    for (int i = 0; i < n_prompt; i++) {
        prompt += (i ? "," : "") + std::to_string(3 + (first_token + i * 7) % (N_VOCAB - 3));
    }
    return "curl -q --noproxy '*' -s -m 300 http://127.0.0.1:" + std::to_string(port) + "/completion -d '{\"prompt\":[" + prompt + "],\"n_predict\":" +
           std::to_string(n_predict) + ",\"temperature\":0,\"top_k\":1,\"seed\":1,\"ignore_eos\":true,\"cache_prompt\":false,\"return_tokens\":true}'";
}

static std::string array_of(const std::string & response, const std::string & name) {
    const size_t at = response.find("\"" + name + "\":[");
    if (at == std::string::npos) {
        return std::string();
    }
    int depth = 0;
    for (size_t i = at; i < response.size(); i++) {
        depth += (response[i] == '[') - (response[i] == ']');
        if (depth == 0 && response[i] == ']') {
            return response.substr(at, i - at + 1);
        }
    }
    return std::string();
}

static std::string tokens_of(const std::string & response) {
    return array_of(response, "tokens");
}

static pid_t start_server(const char * server, const std::string & model, const char * self_spec, int port) {
    const pid_t pid = fork();
    if (pid < 0) {
        fprintf(stderr, "FATAL: cannot start %s\n", server);
        exit(1);
    }
    if (pid == 0) {
        const int log_fd = open((work_dir + "/server.log").c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
        dup2(log_fd, 1);
        dup2(log_fd, 2);
        if (self_spec) {
            setenv("LLAMA_PREVEC_SELF_SPEC", self_spec, 1);
        }
        const std::string p = std::to_string(port);
        execl(server, server, "-m", model.c_str(), "-ngl", "99", "-c", "4096", "-b", "16", "-np", "2", "-lv", "5", "--host", "127.0.0.1", "--port", p.c_str(), (char *) nullptr);
        _exit(127);
    }
    running_server = pid;
    const double started = seconds_now();
    while (seconds_now() - started < 120.0) {
        if (waitpid(pid, nullptr, WNOHANG) == pid) {
            running_server = 0;
            break;
        }
        if (run_shell("curl -q --noproxy '*' -s -m 2 http://127.0.0.1:" + std::to_string(port) + "/health").find("ok") != std::string::npos) {
            return pid;
        }
        usleep(200000);
    }
    fprintf(stderr, "FATAL: the server did not get ready:\n%s\n", run_shell("tail -n 20 " + quoted(work_dir + "/server.log")).c_str());
    stop_running_server();
    exit(1);
}

static void wait_until_slot_is_busy(int port) {
    const double started = seconds_now();
    while (seconds_now() - started < 30.0) {
        if (run_shell("curl -q --noproxy '*' -s -m 2 http://127.0.0.1:" + std::to_string(port) + "/slots").find("\"is_processing\":true") != std::string::npos) {
            return;
        }
        usleep(20000);
    }
    fprintf(stderr, "FATAL: no slot started its work in 30 seconds\n");
    stop_running_server();
    exit(1);
}

static bool texts_are_the_same_when_mixed(const char * server, const std::string & model) {
    int port = free_port();
    std::string a_command = completion_command(port, 8, 3, 1500);
    std::string b_command = completion_command(port, 1200, 11, 40);
    pid_t pid = start_server(server, model, nullptr, port);
    const std::string a_plain = tokens_of(run_shell(a_command));
    const std::string b_plain = tokens_of(run_shell(b_command));
    stop_server(pid);

    port = free_port();
    a_command = completion_command(port, 8, 3, 1500);
    b_command = completion_command(port, 1200, 11, 40);
    pid = start_server(server, model, "4", port);
    const std::string a_alone = tokens_of(run_shell(a_command));
    const std::string b_alone = tokens_of(run_shell(b_command));
    FILE * a = popen(a_command.c_str(), "r");
    wait_until_slot_is_busy(port);
    FILE * b = popen(b_command.c_str(), "r");
    std::string a_out, b_out;
    char buf[4096];
    for (size_t n; a && (n = fread(buf, 1, sizeof(buf), a)) > 0;) {
        a_out.append(buf, n);
    }
    for (size_t n; b && (n = fread(buf, 1, sizeof(buf), b)) > 0;) {
        b_out.append(buf, n);
    }
    if (a) {
        pclose(a);
    }
    if (b) {
        pclose(b);
    }
    const std::string a_mixed = tokens_of(a_out);
    const std::string b_mixed = tokens_of(b_out);
    stop_server(pid);
    const std::string log = run_shell("cat " + quoted(work_dir + "/server.log"));
    if (a_plain.empty() || b_plain.empty() || a_alone.empty() || b_alone.empty()) {
        fprintf(stderr, "FATAL: the server did not answer: %zu, %zu, %zu and %zu bytes\n%s\n", a_plain.size(), b_plain.size(), a_alone.size(), b_alone.size(),
                run_shell("tail -n 20 " + quoted(work_dir + "/server.log")).c_str());
        exit(1);
    }
    report(a_plain == a_alone && b_plain == b_alone, "drafts, same as without", a_plain == a_alone ? 0 : 1, 1);
    const size_t launch_a = log.rfind("launch_slot_: id  0");
    const size_t launch_b = log.rfind("launch_slot_: id  1");
    const size_t done_a   = log.find("print_timing: id  0", launch_a);
    const size_t done_b   = log.find("print_timing: id  1", launch_b);
    const size_t drafts   = log.find("draft acceptance = ", launch_a);
    const bool overlapped = launch_a != std::string::npos && launch_b != std::string::npos && launch_b < done_a && launch_a < done_b;
    const bool drafted    = drafts != std::string::npos && atof(log.c_str() + drafts + strlen("draft acceptance = ")) > 0.0;
    size_t verify_alone = 0, prompt_batches = 0, verify_with_prompt = 0;
    for (size_t at = log.find("prevec batch: "); at != std::string::npos; at = log.find("prevec batch: ", at + 1)) {
        const std::string line = log.substr(at, log.find('\n', at) - at);
        const bool prompt = line.find("prompt = 1") != std::string::npos;
        const bool verify = line.find("mode = verify") != std::string::npos;
        prompt_batches += prompt;
        verify_alone += verify && !prompt;
        verify_with_prompt += verify && prompt;
    }
    printf("  mixed batches: verify without prompt %zu, with prompt %zu, verify among those %zu\n", verify_alone, prompt_batches, verify_with_prompt);
    return a_alone == a_mixed && b_alone == b_mixed && overlapped && drafted && verify_alone > 0 && prompt_batches > 0 && verify_with_prompt == 0;
}

/* with a limit no token reaches, every draft has to stop after min_k tokens: the check then has the sampled token and those */
static int longest_check(const char * server, const std::string & model, const char * limit, const char * min_k) {
    setenv(limit, "0.9999", 1);
    setenv("LLAMA_PREVEC_MIN_K", min_k, 1);
    const int port = free_port();
    const pid_t pid = start_server(server, model, "4", port);
    const bool answered = !tokens_of(run_shell(completion_command(port, 8, 3, 64))).empty();
    stop_server(pid);
    unsetenv(limit);
    unsetenv("LLAMA_PREVEC_MIN_K");
    const std::string log = run_shell("cat " + quoted(work_dir + "/server.log"));
    const std::string field = "prevec batch: n_tokens = ";
    int longest = 0;
    for (size_t at = log.find(field); at != std::string::npos; at = log.find(field, at + 1)) {
        longest = std::max(longest, atoi(log.c_str() + at + field.size()));
    }
    return answered ? longest : -1;
}

static void remove_dir(const std::string & dir) {
    if (DIR * d = opendir(dir.c_str())) {
        while (const dirent * e = readdir(d)) {
            if (strcmp(e->d_name, ".") != 0 && strcmp(e->d_name, "..") != 0) {
                unlink((dir + "/" + e->d_name).c_str());
            }
        }
        closedir(d);
    }
    rmdir(dir.c_str());
}

static void remove_work_dir() {
    remove_dir(work_dir);
}

static std::vector<uint8_t> read_file(const std::string & path) {
    std::vector<uint8_t> bytes;
    if (FILE * f = fopen(path.c_str(), "rb")) {
        uint8_t buf[65536];
        for (size_t n; (n = fread(buf, 1, sizeof(buf), f)) > 0;) {
            bytes.insert(bytes.end(), buf, buf + n);
        }
        fclose(f);
    }
    return bytes;
}

static bool write_file(const std::string & path, const std::vector<uint8_t> & bytes) {
    FILE * f = fopen(path.c_str(), "wb");
    const bool ok = f && fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size();
    if (f) {
        fclose(f);
    }
    return ok;
}

static bool loads(const std::string & path, const llama_model_params & params) {
    llama_model * model = llama_model_load_from_file(path.c_str(), params);
    llama_model_free(model);
    return model != nullptr;
}

static bool exact_logits(const std::string & path, std::vector<float> & logits) {
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 99;
    llama_model * model = llama_model_load_from_file(path.c_str(), mparams);
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = cparams.n_batch = cparams.n_ubatch = 64;
    llama_context * ctx = model ? llama_init_from_model(model, cparams) : nullptr;
    const bool ok = ctx && decode(ctx, LLAMA_PREVEC_MODE_EXACT, logits);
    llama_free(ctx);
    llama_model_free(model);
    return ok;
}

static void make_pvx(const char * pack, const std::string & split, const std::string & gguf, const std::string & pvx, bool moe, const std::string & arch = "llama", const model_shape & shape = model_shape()) {
    if (!write_model(gguf.c_str(), moe, arch, shape) || system((quoted(pack) + " --split " + split + " " + quoted(gguf) + " " + quoted(pvx) + " > /dev/null").c_str()) != 0) {
        fprintf(stderr, "FATAL: cannot make %s\n", pvx.c_str());
        exit(1);
    }
}

static bool run_split(const char * pack, const char * server, const std::string & split, const std::string & dir) {
    printf("split %s\n", split.c_str());
    const std::string gguf = dir + "/tiny-" + split + ".gguf";
    const std::string pvx  = dir + "/tiny-" + split + ".pvx";
    make_pvx(pack, split, gguf, pvx, false);

    struct llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 99;
    struct llama_model * model = llama_model_load_from_file(pvx.c_str(), mparams);
    if (!model) {
        fprintf(stderr, "FATAL: cannot load %s\n", pvx.c_str());
        return false;
    }
    struct llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx    = 64;
    cparams.n_batch  = 64;
    cparams.n_ubatch = 64;
    struct llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        fprintf(stderr, "FATAL: cannot make a context\n");
        return false;
    }

    printf("the mode of a context reaches the Metal backend\n");
    std::vector<float> exact, draft, verify, again;
    if (!decode(ctx, LLAMA_PREVEC_MODE_EXACT, exact) || !decode(ctx, LLAMA_PREVEC_MODE_DRAFT, draft) ||
        !decode(ctx, LLAMA_PREVEC_MODE_VERIFY, verify) || !decode(ctx, LLAMA_PREVEC_MODE_EXACT, again)) {
        fprintf(stderr, "FATAL: cannot decode\n");
        return false;
    }
    size_t n_different = count_different(exact, draft);
    report(n_different > 0, "draft is not exact", n_different, exact.size());
    const size_t n_verify = count_different(exact, verify), n_verify_draft = count_different(draft, verify);
    report(n_verify > 0 && n_verify_draft > 0, "verify is another mode", n_verify, exact.size());
    n_different = count_different(exact, again);
    report(n_different == 0, "exact again", n_different, exact.size());

    printf("the server reads LLAMA_PREVEC_SELF_SPEC for a .pvx file\n");
    const bool with_env    = server_says(server, pvx, "4", "2048", "1", "self-speculative decoding enabled");
    const bool without_env = server_says(server, pvx, nullptr, "2048", "1", "self-speculative decoding enabled");
    report(with_env, "self-speculation is on", with_env ? 0 : 1, 1);
    report(!without_env, "off without the variable", without_env ? 1 : 0, 1);
    const bool too_long = server_says(server, pvx, "16", "8", "1", "does not fit in the batch of 8 tokens");
    const bool fits     = server_says(server, pvx, "4", "8", "1", "does not fit in the batch");
    const bool shared   = server_says(server, pvx, "4", "8", "4", "using 1");
    const bool unreadable = server_says(server, pvx, "abc", "2048", "1", "LLAMA_PREVEC_SELF_SPEC takes a whole number above 0, ignoring 'abc'");
    const bool not_above_0 = server_says(server, pvx, "0", "2048", "1", "LLAMA_PREVEC_SELF_SPEC takes a whole number above 0, ignoring '0'");
    const bool misread = server_says(server, pvx, nullptr, "2048", "2", "invalid magic characters");
    const bool not_pvx = server_says(server, gguf, "4", "2048", "1", "LLAMA_PREVEC_SELF_SPEC is ignored: the model is not a .pvx file");
    setenv("LLAMA_PREVEC_MODE", "draft", 1);
    const bool core_only = server_says(server, pvx, "4", "2048", "1", "LLAMA_PREVEC_MODE=draft and LLAMA_PREVEC_SELF_SPEC cannot be used together");
    unsetenv("LLAMA_PREVEC_MODE");
    report(core_only, "a K for the core only is refused", core_only ? 0 : 1, 1);
    const bool other_draft = server_says(server, pvx, "4", "2048", "1", "LLAMA_PREVEC_SELF_SPEC is ignored: another speculative decoding is in use", "ngram-simple");
    report(other_draft, "a K next to another draft", other_draft ? 0 : 1, 1);
    report(!misread, "no error about the magic", misread ? 1 : 0, 1);
    report(not_pvx, "a K for a GGUF is said", not_pvx ? 0 : 1, 1);
    report(unreadable, "an unreadable K is said", unreadable ? 0 : 1, 1);
    report(not_above_0, "a K of 0 is said", not_above_0 ? 0 : 1, 1);
    report(too_long, "a draft longer than -b is cut", too_long ? 0 : 1, 1);
    report(!fits, "a draft that fits is left alone", fits ? 1 : 0, 1);
    report(shared, "the slots share -b", shared ? 0 : 1, 1);
    const bool at_most_64 = server_says(server, pvx, "100", "2048", "1", "(K_max=64, ", "none", "2048");
    report(at_most_64, "a K goes up to 64", at_most_64 ? 0 : 1, 1);

    printf("the limits that stop a draft early\n");
    const int by_token = longest_check(server, pvx, "LLAMA_PREVEC_CONF_TOK", "2");
    const int by_product = longest_check(server, pvx, "LLAMA_PREVEC_CONF_CUM", "1");
    printf("  longest check: %d tokens with CONF_TOK and MIN_K=2, %d with CONF_CUM and MIN_K=1\n", by_token, by_product);
    report(by_token == 3, "CONF_TOK and MIN_K", by_token == 3 ? 0 : 1, 1);
    report(by_product == 2, "CONF_CUM and MIN_K", by_product == 2 ? 0 : 1, 1);

    printf("a draft check and the prompt of another conversation in the same pass\n");
    const bool same_texts = texts_are_the_same_when_mixed(server, pvx);
    report(same_texts, "drafts, same texts", same_texts ? 0 : 1, 1);

    printf("the logits of a .pvx file and of its BF16 GGUF, for the architectures with other RoPE types\n");
    const model_shape one_row = { 32, 1, 1 };
    const struct { const char * name; const char * arch; bool moe; model_shape shape; } cases[] = {
        { "llama", "llama", false, model_shape() }, { "qwen3", "qwen3", false, model_shape() }, { "cohere2", "cohere2", false, model_shape() },
        { "a matrix of 1 x 32", "llama", false, one_row }, { "experts", "llama", true, model_shape() },
    };
    for (const auto & c : cases) {
        const std::string base = dir + "/" + c.arch + std::to_string(c.shape.n_ff) + (c.moe ? "-moe-" : "-") + split;
        make_pvx(pack, split, base + ".gguf", base + ".pvx", c.moe, c.arch, c.shape);
        std::vector<float> bf16_logits, pvx_logits;
        bool decoded = exact_logits(base + ".gguf", bf16_logits) && exact_logits(base + ".pvx", pvx_logits);
        size_t n_different = decoded ? count_different(bf16_logits, pvx_logits) : N_VOCAB;
        report(n_different == 0, c.name, n_different, N_VOCAB);
        if (c.moe) {
            continue;
        }
        setenv("LLAMA_PREVEC_COLD_SSD", "1", 1);
        decoded = decoded && exact_logits(base + ".pvx", pvx_logits);
        unsetenv("LLAMA_PREVEC_COLD_SSD");
        n_different = decoded ? count_different(bf16_logits, pvx_logits) : N_VOCAB;
        report(n_different == 0, (std::string(c.name) + ", SSD").c_str(), n_different, N_VOCAB);
    }

    printf("what a load says\n");
    static std::string logged;
    logged.clear();
    llama_log_set([](ggml_log_level, const char * text, void *) { logged += text; }, nullptr);
    mparams.progress_callback = [](float progress, void * last) {
        *(float *) last = progress;
        return true;
    };
    float last_progress = 0.0f;
    mparams.progress_callback_user_data = &last_progress;
    setenv("LLAMA_PREVEC_MODE", "exact", 1);
    llama_model_free(llama_model_load_from_file(pvx.c_str(), mparams));
    const bool warned_exact = logged.find("LLAMA_PREVEC_MODE takes") != std::string::npos;
    const float progress_at_end = last_progress;
    logged.clear();
    setenv("LLAMA_PREVEC_MODE", "drfat", 1);
    llama_model_free(llama_model_load_from_file(pvx.c_str(), mparams));
    const bool warned_typo = logged.find("LLAMA_PREVEC_MODE takes") != std::string::npos;
    const auto said_at_load = [&](const char * mode, const char * cold_ssd) {
        logged.clear();
        setenv("LLAMA_PREVEC_MODE", mode, 1);
        setenv("LLAMA_PREVEC_COLD_SSD", cold_ssd, 1);
        const bool loaded = loads(pvx, mparams);
        unsetenv("LLAMA_PREVEC_MODE");
        unsetenv("LLAMA_PREVEC_COLD_SSD");
        return loaded ? logged : std::string("not loaded");
    };
    const auto has = [](const std::string & text, const char * part) { return text.find(part) != std::string::npos; };
    const std::string with_ssd = said_at_load("exact", "1"), core_with_ssd = said_at_load("draft", "1"), with_typo = said_at_load("exact", "yes");
    const bool reads_ssd     = has(with_ssd, "COLD-SSD: ");
    const bool core_reads    = has(core_with_ssd, "COLD-SSD: ") || core_with_ssd == "not loaded";
    const bool warned_ssd    = has(with_typo, "LLAMA_PREVEC_COLD_SSD takes 1 or 0, ignoring 'yes'") && !has(with_typo, "COLD-SSD: ");
    const auto refuses_layers = [&](int n_gpu_layers, const char * message) {
        logged.clear();
        llama_model_params params = mparams;
        params.n_gpu_layers = n_gpu_layers;
        return !loads(pvx, params) && logged.find(message) != std::string::npos;
    };
    const bool no_layer  = refuses_layers(0, "is a PREVEC container, which only Metal can read: offload all layers with -ngl 99");
    const bool one_layer = refuses_layers(1, "is stored in a PREVEC container, which only Metal can read: offload all layers with -ngl 99");
    logged.clear();
    const llama_model_quantize_params qparams = llama_model_quantize_default_params();
    const bool quantized   = llama_model_quantize(pvx.c_str(), (dir + "/quantized.gguf").c_str(), &qparams) == 0;
    const bool says_packed = logged.find("so it cannot be quantized") != std::string::npos;
    llama_log_set(nullptr, nullptr);
    report(no_layer, "no layer on the GPU", no_layer ? 0 : 1, 1);
    report(one_layer, "a part of the layers", one_layer ? 0 : 1, 1);
    report(!quantized && says_packed, "a .pvx is not quantized", !quantized && says_packed ? 0 : 1, 1);
    report(progress_at_end >= 1.0f, "the progress reaches 100%", progress_at_end >= 1.0f ? 0 : 1, 1);
    report(warned_typo && !warned_exact, "an unknown mode is said", warned_typo && !warned_exact ? 0 : 1, 1);
    report(reads_ssd && !core_reads, "the core only ignores the SSD", reads_ssd && !core_reads ? 0 : 1, 1);
    report(warned_ssd, "an unknown COLD_SSD is said", warned_ssd ? 0 : 1, 1);

    printf("a table that does not belong to its GGUF\n");
    const std::string moe_pvx = dir + "/moe-" + split + ".pvx";
    const std::string bad_pvx = dir + "/bad.pvx";
    make_pvx(pack, split, dir + "/moe-" + split + ".gguf", moe_pvx, true);
    const std::vector<uint8_t> good_dense = read_file(pvx);
    const std::vector<uint8_t> good_moe   = read_file(moe_pvx);
    const size_t entry0 = sizeof(ggml_prevec_header);
    const bool moe_loads = loads(moe_pvx, mparams);
    report(moe_loads, "experts load", moe_loads ? 0 : 1, 1);

    std::vector<uint8_t> bad = good_dense;
    bad[entry0 + offsetof(ggml_prevec_entry, name) + 4] ^= 1;
    write_file(bad_pvx, bad);
    bool refused = !loads(bad_pvx, mparams);
    report(refused, "a name not in the GGUF", refused ? 0 : 1, 1);

    bad = good_dense;
    *(uint32_t *) &bad[entry0 + offsetof(ggml_prevec_entry, rows)] /= 2;
    write_file(bad_pvx, bad);
    refused = !loads(bad_pvx, mparams);
    report(refused, "a shape not the GGUF's", refused ? 0 : 1, 1);

    bad = good_dense;
    *(uint32_t *) &bad[offsetof(ggml_prevec_header, n_entries)] -= 1;
    write_file(bad_pvx, bad);
    refused = !loads(bad_pvx, mparams);
    report(refused, "a matrix row missing", refused ? 0 : 1, 1);

    bad = good_moe;
    *(uint32_t *) &bad[offsetof(ggml_prevec_header, n_entries)] -= 1;
    write_file(bad_pvx, bad);
    refused = !loads(bad_pvx, mparams);
    report(refused, "an expert row missing", refused ? 0 : 1, 1);

    llama_free(ctx);
    llama_model_free(model);
    return true;
}

int main(int argc, char ** argv) {
    if (argc != 3) {
        fprintf(stderr, "Usage: %s <prevec_pack> <llama-server>\n", argv[0]);
        return 2;
    }
    static const char * const variables[] = { "LLAMA_PREVEC_COLD_SSD", "LLAMA_PREVEC_MODE", "LLAMA_PREVEC_SELF_SPEC",
                                              "LLAMA_PREVEC_CONF_TOK", "LLAMA_PREVEC_CONF_CUM", "LLAMA_PREVEC_MIN_K" };
    for (const char * name : variables) {
        unsetenv(name);
    }
    std::vector<std::string> inherited;
    for (char ** e = environ; *e; e++) {
        if (strncmp(*e, "LLAMA_ARG_", 10) == 0 || strncmp(*e, "LLAMA_API_KEY=", 14) == 0) {
            inherited.push_back(std::string(*e, strchr(*e, '=') - *e));
        }
    }
    for (const std::string & name : inherited) {
        unsetenv(name.c_str());
    }
    const char * tmp = getenv("TMPDIR");
    work_dir = std::string(tmp ? tmp : "/tmp") + "/prevec-mode-" + std::to_string(getpid());
    if (mkdir(work_dir.c_str(), 0700) != 0) {
        fprintf(stderr, "FATAL: cannot make %s\n", work_dir.c_str());
        return 1;
    }
    llama_backend_init();
    atexit(remove_work_dir);
    atexit(stop_running_server);
    for (int sig : { SIGINT, SIGTERM, SIGHUP, SIGQUIT, SIGPIPE, SIGABRT }) {
        signal(sig, on_signal);
    }
    for (const char * split : { "8+4", "6+6" }) {
        if (!run_split(argv[1], argv[2], split, work_dir)) {
            return 1;
        }
    }
    llama_backend_free();
    printf("%s: %d passed, %d failed\n", n_failed == 0 ? "OK" : "FAILED", n_passed, n_failed);
    return n_failed == 0 ? 0 : 1;
}
