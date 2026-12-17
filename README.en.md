# colab-hf-chat

[中文](README.md) | **English**

Run Hugging Face chat models on Google Colab GPUs and expose an OpenAI-compatible API locally over SSH port forwarding. The CLI automatically installs Google Colab CLI, guides you through Google authorization, and displays your remaining Compute Units (CU).

## AI Agent Onboarding (One-Prompt Setup)

If you use **Codex**, **Claude Code**, **Cursor**, or another coding agent, paste this single prompt to check prerequisites, install the CLI, and finish first-time setup:

```text
Install and initialize colab-hf-chat for me: first check Node.js 18+ and bash/curl/ssh (or initialized WSL 2 on Windows), run npm install -g colab-hf-chat --registry=https://registry.npmjs.org/, verify colab-hf-chat --help, then run colab-hf-chat usage to check Google Colab auth and remaining CU (if first-time login is required, show me the Google authorization URL and wait for my auth code). Once ready, give me the launch command (including optional HF_TOKEN for faster downloads) and how to connect my client to http://127.0.0.1:8000/v1. Reference: https://github.com/caicongyang/colab-hf-chat
```

The agent handles dependency checks, global installation, and Colab CLI setup automatically; on first run, you only need to open the Google authorization URL it prints and paste back the auth code.

## Installation & Quick Start

Requires Node.js 18+. macOS and Linux use native Bash, `curl`, and OpenSSH. Windows uses an initialized WSL 2 Linux distribution with WSL localhost forwarding enabled.

```bash
npm install -g colab-hf-chat --registry=https://registry.npmjs.org/
colab-hf-chat
```

1. On first run, follow the prompt to authorize Colab CLI with your Google account.
2. Press Enter at the model, backend, context length, GPU, and port prompts to use Strata v0.2.32 (unified main engine `0.1.81` + 2026-12-07 MTP + automatic 100% PLE RAM cache warming), `SC117/Qwen4-35B-A3B-abliterated-UD-GGUF:UD-IQ4_XS` (default uncensored build), 256K context (262,144 tokens, `q4_0` KV; enter `1` for 32K), an L4 GPU, and local port `8000`. Enter `2` for the official `unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS`, or `3` for `dealignai/Qwen4-35B-A3B-UNCENSORED-GGUF:Q4_K_M` (uncensored `llama.cpp`, faster cold start).
3. Once **API 已就绪** (API Ready) appears, set your OpenAI-compatible client's Base URL to `http://127.0.0.1:8000/v1` and the model to the API model ID shown in the terminal. If your client requires an API key, enter `local`.
4. Press **Ctrl+C** when finished to release the GPU session.

The first launch installs the inference engine and downloads model weights. The default Qwen4 setup supports Strata or llama.cpp, while other supported models launch via their existing routes. GPU availability is determined by Colab. The API listens on the local loopback address only.

## Screenshots

The terminal displays your Colab balance and prompts for model, backend, GPU, and local port.

![CLI startup and GPU allocation](docs/images/cli-startup.png)

Once the API is ready, the terminal prints the local Base URL and model ID.

![Local API ready](docs/images/api-ready.png)

## Adjusting Context Length

The default Qwen4-35B-A3B Strata setup defaults to **256K (262,144 tokens, `q4_0` KV)** in the interactive wizard; enter `1` for **32K (32,768 tokens, `int8` KV)**, or override via `COLAB_HF_MAX_MODEL_LEN`. Input and output share this limit.

```bash
COLAB_HF_MAX_MODEL_LEN=262144 colab-hf-chat
```

In Windows PowerShell, run `$env:COLAB_HF_MAX_MODEL_LEN = '262144'` before starting the CLI.

## Faster Hugging Face Downloads

The Qwen4 routes (Strata and `llama.cpp`) pre-download model weights using `aria2c` with 16 parallel connections (~2 minutes for 32.9 GB on Colab), and the vLLM route enables `hf_xet` (`HF_XET_HIGH_PERFORMANCE=1`). If Colab's shared IP hits anonymous rate limits, pass a free read-only Hugging Face token (optional — anonymous downloads continue to work when unset):

```bash
HF_TOKEN=hf_xxx colab-hf-chat
```

You can also set `HF_ENDPOINT` if you prefer a custom mirror. In Windows PowerShell, run `$env:HF_TOKEN = 'hf_xxx'` before starting the CLI.

## API Example

```bash
curl -fsS http://127.0.0.1:8000/v1/models
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b-ud-iq4_xs","messages":[{"role":"user","content":"Hello"}],"reasoning_effort":"none","max_tokens":64}'
```

## Check Colab Quota Only

```bash
colab-hf-chat usage
```

Displays remaining CU, current hourly burn rate, and active session count without allocating a GPU.

This project is an independent CLI that uses [Google Colab CLI](https://github.com/googlecolab/google-colab-cli) to manage runtimes, with inference engines powered by [Strata](https://github.com/Niko1221/Strata), [llama.cpp](https://github.com/ggml-org/llama.cpp), and [vLLM](https://docs.vllm.ai/).

## GGUF Models

GGUF model IDs use the `owner/model:quant_type` format. The 3 verified presets are:
- `1) SC117/Qwen4-35B-A3B-abliterated-UD-GGUF:UD-IQ4_XS` (default, uncensored, Strata / llama.cpp)
- `2) unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS` (official, Strata / llama.cpp)
- `3) dealignai/Qwen4-35B-A3B-UNCENSORED-GGUF:Q4_K_M` (uncensored, llama.cpp + CPU vision + q8_0 KV, ~4.6 min cold start on L4)

Other custom GGUF models launch via vLLM's GGUF plugin, where you can provide the original model repo at the tokenizer prompt; startup success depends on plugin support for the architecture/quantization and available GPU VRAM.

## Running Qwen4-35B-A3B on a Single L4

The default Strata v0.2.32 setup (unified main engine `0.1.81`, 2026-12-07 MTP weights; automatically evicts stale file page caches and warms 100% of the `11.52 GB` PLE table into RAM after launch to avoid SSD page faults when Colab disallows `mlock`) uses a 262,144-token (256K) context, concurrency 1, 4-bit (`q4_0`) KV cache, CPU vision, MTP, and reasoning disabled (choose `1` in the wizard or set `COLAB_HF_MAX_MODEL_LEN=32768` for 32K + `int8` KV). Both the model and inference engine are installed on the Colab instance. Strata's API model ID is `qwen4-35b-a3b-ud-iq4_xs`.

You can launch directly from the source directory or preselect `llama.cpp` via an environment variable:

```bash
./gpu-chat.sh
COLAB_HF_BACKEND=llama.cpp ./gpu-chat.sh
```

You can also enter `llama.cpp` at the interactive CLI backend prompt. That backend uses CUDA llama.cpp b12973, BF16 vision module, MTP depth 2 (both `SC117` and official `unsloth` pull from `main` and automatically include the 2026-12-07 MTP weights), and low reasoning effort, defaulting to **128K context (131,072 tokens, with `q4_0` KV + CPU vision + Flash Attention enabled automatically; enter `1` in the wizard for 32K)**. Its API model ID matches the selected repo ID, and individual requests can disable reasoning with the top-level field `"reasoning_effort": "none"`.

To switch back to 32K with `int8` KV, enter `1` at the context prompt or set `COLAB_HF_MAX_MODEL_LEN=32768`:

```bash
COLAB_HF_MAX_MODEL_LEN=32768 colab-hf-chat
```

## Colab L4 Benchmarks (Max Context)

Tested on the same L4 GPU (23,034 MiB visible VRAM) and request set, comparing each route at its verified **maximum context length**. All benchmarks ran with reasoning disabled and a 256-token output limit for both generation tests; generated code was used for speed measurement and not executed.

| Metric | Strata v0.2.32 (SC117 New MTP + 100% PLE RAM, **256K**) | llama.cpp b12973 (SC117 New MTP, **128K**) | Strata v0.2.28 (SC117 Old MTP, **256K**) | llama.cpp (dealignai Q4_K_M, **32K**) |
| --- | ---: | ---: | ---: | ---: |
| Context / KV cache | **256K** (`q4_0` KV) | 128K (`q4_0` KV) | 256K (`q4_0` KV) | 32K (`q8_0` KV) |
| Chinese generation (256 tok, unseen) | **98.5 tok/s** (warm 107.3) | 66.9 tok/s | 63.2 tok/s | 49.3 tok/s |
| Python code generation (256 tok, unseen) | **110.8 tok/s** | 73.6 tok/s | 72.9 tok/s | 50.1 tok/s |
| Short prompt prefill | **0.24 s** | ~1.33 s | ~1.24 s | ~1.31 s |
| Red image recognition (CPU vision) | Correct, 1.92 s | Correct, 1.43 s | Correct, 1.90 s | Correct, 1.44 s |
| Long-context needle test | **216,272 tok** / 100.86 s (2,243.3 tok/s, hit) | 114,475 tok / 59.93 s (1,996.5 tok/s, hit) | 228,875 tok / 101.94 s (2,311.3 tok/s, hit) | — |

- **Strata v0.2.32 256K**: `21,606 / 23,034 MiB` VRAM after launch, pinned to the official 2026-12-07 MTP revision (`252c8a4e`); because Colab containers disallow `mlock`, `strata-server.sh` automatically evicts unrelated file caches (`POSIX_FADV_DONTNEED`) and pre-warms 100% of the `11.52 GB` PLE table into RAM (~15 s), boosting brand-new unseen prompts from `26.5 / 28.5 tok/s` to **98.5 / 110.8 tok/s**.
- **llama.cpp b12973 128K**: verified across two runs with ~3 min cold start (`q4_0` KV + CPU vision + Flash Attention enabled automatically).
- **Official `unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS`**: also verified on Strata 256K (`q4_0` KV) with **242,052 input tokens** (`122.5 s` end-to-end, exact needle hit). Full-VRAM 256K `int8` KV and the original post's RTX 3090 peak throughput were not tested on Colab L4.

### Colab Connection Issues

- If Colab returns HTTP 503 during GPU allocation, the CLI reports that Colab is temporarily unavailable; retry launching the CLI later.
- If a Colab runtime does not expose `/colab/ssh` (HTTP 404), the CLI **automatically falls back to its built-in Jupyter proxy channel (no SSH required)** with full SSE streaming support. You can also force this transport with `COLAB_HF_TRANSPORT=jupyter colab-hf-chat`.
- If `colab ssh` returns HTTP 403 after allocation succeeds, check whether your local Colab CLI includes the SSH handshake fix, which preserves existing account authorization and SSH key verification. [Upstream fix PR](https://github.com/googlecolab/google-colab-cli/pull/325)
