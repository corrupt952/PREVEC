# PREVEC

> [!NOTE]
> This is my year-end party trick for 2026. I set out to make an image format, and somehow ended up running BF16 LLMs in less memory and a little faster.

PREVEC is a container format that splits the BF16 matrix weights of an LLM into Region A (the core) and Region B (the delta), and keeps both in one file (`.pvx`). Read only the core and you get approximate weights. Read the delta too and you get the original BF16 back, bit for bit. You can read just the bits you need, when you need them, from wherever you put them (memory or SSD). It comes with a Metal patch for llama.cpp that reads this format. Self-speculative decoding (draft with the core, verify with everything) and keeping the delta on the SSD are just ways to use this format. MoE models work too.

The version is 0.1.0. It targets macOS on Apple Silicon with the Metal Tensor API (M5 or later).

![How PREVEC splits the bits, and how the file is laid out](docs/assets/architecture.svg)

## How it works

For each row, PREVEC picks one base exponent and writes every weight as n + m bits, using the difference from that base. Those bits are then split into a core of n bits and a delta of m bits. The core goes to Region A and the delta goes to Region B. A weight that does not fit in the range is an outlier, and its group of 16 weights stays as BF16 in a separate table.

The splits are `8+4` (the default) and `6+6`. Both divide the same 12 bits between A and B: 4 bits for the exponent difference, 1 sign bit, and 7 mantissa bits. With `6+6`, the part that stays in memory (A) is three quarters the size of `8+4`, and in return the core-only approximation is rougher. Weights are handled in groups of 16, called lanes. Only a group that has an outlier, or a group where the last 4 bytes of A happen to be 0, goes to the table as BF16. The packer prints the percentage of groups that went there as `lanes in the table`.

A `.pvx` file has these parts, in this order: a 64-byte header (the magic is `PVX1`, the format version is 1), a table with 112 bytes per matrix, Region 0 (a GGUF with the metadata, the tokenizer, the embeddings and so on), Region A (the core, the row bases and the outlier table; it stays in memory), and Region B (the delta; in memory or read from the SSD). Each region is aligned to 16 KiB. Regions A and B alone bring the matrix weights back to BF16. The header and the table are defined in `ggml/include/ggml-prevec.h`, which the patch adds to llama.cpp, and the weight layout is in `src/prevec_lane.h`.

Even with the same weights, floating-point sums change a little when you add in a different order. Generation without a draft adds in the same order as BF16 in llama.cpp. When a draft is verified, the packed matrices also give the same result as one token at a time, up to 16 tokens. But the parts that are not packed, such as attention, are computed differently depending on how many tokens go together, just like speculative decoding in llama.cpp. So the result can change a little, and where two candidates have almost the same probability, the text can come out different.

## What has been tested

The models tested are Qwen3 4B, 14B and 30B-A3B, Qwen4-35B-A3B, and DeepSeek-R1-Distill-Llama-70B. The only machine tested is an M5 Max (128 GB of memory, macOS 27.2.1). Other models and machines are not tested. For `6+6`, every weight was checked on Qwen3 4B, 14B and 30B-A3B. `6+6` on the 70B and on Qwen4 is not tested.

PREVEC refuses the following.

- Putting some of the layers on the CPU (at load). Please add `-ngl 99` and put all layers on the GPU.
- Machines without the Metal Tensor API (before M5) (at load).
- A `.pvx` file where the header, the table, or the position or size of a part does not add up (at load). The contents of the weights, such as the indexes into the outlier table, are not checked at load. Use `tools/pack.sh --verify` with the original GGUF to check the contents too.
- Splits other than `8+4` and `6+6` (at load and in the packer).
- Reading the delta of an MoE model from the SSD (at load).
- Quantizing a `.pvx` file (`llama-quantize`).

## Setup

You need the Xcode Command Line Tools, CMake (tested with 3.31 and 4.4), and uv (Python 3.11 to 3.13). If you use mise, `mise install` gives you CMake 3.31.12, the version in `mise.toml`. If you want to use the benchmark tool (`bench/`), please install `jq` too.

```bash
make llama
uv sync
make
```

`make llama` gets commit `e43fe3b` of llama.cpp, applies the changes in `patches/`, and builds it. `uv sync` uses `gguf-py` from that llama.cpp, so run it after `make llama`.

## Make a .pvx

First turn a BF16 model in Hugging Face format into a GGUF, then into a `.pvx`.

```bash
.venv/bin/python third_party/llama.cpp/convert_hf_to_gguf.py path/to/model \
  --outtype bf16 --outfile model-bf16.gguf
./tools/pack.sh --gguf model-bf16.gguf --out model.pvx
```

For `6+6`, add `--split 6+6`.

The packer decodes every weight it converted and checks that it matches the original BF16. You can also check a finished `.pvx` against the original GGUF later.

```bash
./tools/pack.sh --verify model.pvx --gguf model-bf16.gguf
```

Besides the original model, packing needs free space for the output, plus free space for a temporary file as large as Region B, both at the same time. The temporary file is created in the same place as the output.

## Run it

Start without a draft. All layers go on the GPU, so add `-ngl 99`.

```bash
third_party/llama.cpp/build/bin/llama-cli -m model.pvx -ngl 99 -p "Hello" --temp 0 --single-turn
```

### Self-speculative decoding

This drafts with the core, then reads the delta too and verifies. Set `LLAMA_PREVEC_SELF_SPEC` to K, the maximum number of draft tokens. K goes up to 64, and it is cut down to what fits in `-b` and `-np`. The 48 in the example below is for models that read the delta from the SSD, such as the 70B. Every verification reads the delta from the SSD, so it pays to verify many tokens at once. When K is 16 or more, one verification can cover 17 tokens or more, which is past the range where the result is the same as one token at a time.

![Self-speculative decoding, with the delta read from the SSD](docs/assets/self_speculation.svg)

```bash
LLAMA_PREVEC_COLD_SSD=1 LLAMA_PREVEC_SELF_SPEC=48 \
  third_party/llama.cpp/build/bin/llama-cli -m model.pvx -ngl 99 -c 8192 -n 256 \
  -p "Explain speculative decoding in two sentences." --temp 0 --single-turn
```

On a model with recurrent memory, `LLAMA_PREVEC_SELF_SPEC` only prints a warning, and the model runs without a draft.

### Environment variables

| Variable | Meaning |
| --- | --- |
| `LLAMA_PREVEC_SELF_SPEC` | The maximum number of draft tokens. Without it, self-speculative decoding is off. If you use another draft, such as `-md`, this variable is ignored with a warning |
| `LLAMA_PREVEC_MODE` | `exact` computes with everything (the default). `draft` computes with the core only and does not load Region B. It cannot be used together with `LLAMA_PREVEC_SELF_SPEC`. Any other value gives a warning and becomes `exact` |
| `LLAMA_PREVEC_COLD_SSD` | `1` reads the delta from the SSD (a few of the largest matrices can stay in memory), `0` keeps it in memory. Ignored with `LLAMA_PREVEC_MODE=draft`. Without it, the delta is read from the SSD only when the weights of a dense model do not fit in the memory the GPU can use. The context length is not counted, so if you raise `-c` and run out of memory, set it to `1`. An MoE model stays in memory without it, and is refused at load with `1`. Any other value is ignored with a warning |
| `LLAMA_PREVEC_CONF_TOK`, `LLAMA_PREVEC_CONF_CUM`, `LLAMA_PREVEC_MIN_K` | When to stop a draft early. `CONF_TOK` is the lower limit for the probability of one token, `CONF_CUM` for the product of the probabilities. `MIN_K` is the minimum number of tokens to draft before stopping |

### Draft with MTP

If the model has MTP, you can draft with MTP and verify with PREVEC. When the MTP comes in a separate GGUF, pass it with `-md`.

```bash
third_party/llama.cpp/build/bin/llama-cli -m model.pvx -md mtp.gguf \
  --spec-type draft-mtp --spec-draft-n-max 3 -ngl 99 -p "Hello" --temp 0 --single-turn
```

## Speed and memory

Measured on an M5 Max (128 GB of memory), macOS 27.2.1, with llama.cpp `e43fe3b` plus `patches/`. Each value is the average of two runs, rounded to an integer, always in the direction that is worse for PREVEC and better for BF16 (speed: PREVEC down, BF16 up; time, memory and file size: PREVEC up, BF16 down; only speeds below 10 keep one decimal place). There are two comparisons, without a draft and with speculative decoding, and each is next to BF16 under the same conditions.

### Without a draft

llama-bench, generating 128 tokens. Peak resident memory is the maximum resident set size from `/usr/bin/time -l`. Each cell is BF16 / 8+4 / 6+6.

| Model | File (GB) | Peak resident memory (GB) | Generation (tokens/s) |
| --- | --- | --- | --- |
| Qwen3-14B | 29 / 23 / 23 | 29 / 24 / 24 | 20 / 26 / 26 |
| Qwen3-30B-A3B | 61 / 47 / 47 | 60 / 47 / 47 | 76 / 91 / 90 |

### With speculative decoding

Generation in tokens/s. Each cell is BF16 / 8+4 / 6+6.

| Model and draft | Generation |
| --- | --- |
| Qwen3-14B, Qwen3-0.6B as the draft | 44 / 45 / 45 |
| Qwen3-14B, self-speculation (K=4) | none / 30 / 34 |

### Prompt processing time (ms)

llama-bench with `-b 2048 -ub 512`, without a draft. Each cell is BF16 / 8+4 / 6+6. `-` means the spread within one run, or the difference between the two runs, was over 8%, so it is left out.

| Model | 32 tokens | 512 tokens | 4096 tokens |
| --- | --- | --- | --- |
| Qwen3-14B | 121 / 75 / 77 | 327 / 299 / 310 | 2,900 / 2,718 / 2,825 |
| Qwen3-30B-A3B | - | 163 / 160 / 169 | 1,520 / 1,512 / 1,587 |

### Reading the delta from the SSD

DeepSeek-R1-Distill-Llama-70B, `8+4`, `-c 8192`, generating 256 tokens. The BF16 GGUF is about 141 GB and does not fit in 128 GB of memory, so there is no comparison with it.

| Setup | Generation (tokens/s) | Peak resident memory (GB) | File (GB) |
| --- | --- | --- | --- |
| Without a draft | 0.3 | 76 | 107 |
| Self-speculation (K=48) | 3.9 | 76 | 107 |

## Benchmark tool

After `make llama`, use `bench/llama_speed.sh`. It measures every model you give it twice, in order the first time and in reverse order the second time. Before each run it rests for 90 seconds and then waits until other programs leave the GPU and the CPU alone. It does not measure on battery or in low power mode. The results go to `speed.csv` in `tmp/results/speed_<date and time>/`, next to the output of every run. At the end it prints the averages, the peak resident memory and the file sizes. `spread` is the difference between the fastest and the slowest run. Run it with no arguments to see the usage.

| Table | Command |
| --- | --- |
| Without a draft, prompt processing time | `bench/llama_speed.sh model-bf16.gguf model-84.pvx model-66.pvx` |
| With speculative decoding | `bench/llama_speed.sh -f bench/prompts/meeting_ja.txt -n 300 -d draft.gguf -k 4 model-bf16.gguf model-84.pvx model-66.pvx` |
| Reading the delta from the SSD | `bench/llama_speed.sh -f prompt.txt -n 256 -c 8192 -k 48 -s model-84.pvx` |

## Tests

Run these after `make llama`. Without `third_party/llama.cpp`, `make` stops and says `run make llama first`.

- `make test` does not use the GPU. It checks the following for both `8+4` and `6+6`.
  - For every row base from 1 to 255, all 65,536 BF16 values are encoded, decoded, and come back the same. One fixed lane is also compared with its expected bytes (`test_prevec_lane`).
  - The output of the packer, `--verify`, and how damaged files are refused (`test_prevec_pack`).
- `make test-metal` uses the GPU. It makes small random models in `8+4` and `6+6`, and compares the results on the GPU with BF16 in llama.cpp. It also checks what is refused at load (`test_prevec_ggml_metal`), and includes tests that start a server (`test_prevec_mode`).

## License

Apache License 2.0. `patches/` is a derivative of llama.cpp, so it follows the MIT License in `patches/LICENSE`.
