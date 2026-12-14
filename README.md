# colab-hf-chat

**中文** | [English](README.en.md)

在 Google Colab GPU 上运行 Hugging Face 聊天模型，通过 SSH 转发在本机使用 OpenAI 兼容 API。CLI 可自动安装 Google Colab CLI、引导 Google 授权，并显示账户剩余 Compute Units（CU）。

## AI Agent 一键上手（Onboarding）

如果你正在使用 **Codex**、**Claude Code**、**Cursor** 或其他终端 AI Agent，直接发送下面这一条指令即可完成环境检查、安装与初始化：

```text
帮我安装并初始化 colab-hf-chat：先检查 Node.js 18+ 以及 bash/curl/ssh（Windows 需确认已初始化 WSL 2），然后执行 npm install -g colab-hf-chat --registry=https://registry.npmjs.org/ 安装 CLI 并验证 colab-hf-chat --help，再运行 colab-hf-chat usage 检查 Google Colab 授权与剩余 CU（如需首次授权，把 Google 授权链接发给我并等我贴回授权码），完成后告诉我启动命令（含可选 HF_TOKEN 加速方式）以及如何接入 http://127.0.0.1:8000/v1。参考：https://github.com/caicongyang/colab-hf-chat
```

Agent 会自动完成依赖检查、全局安装与 Colab CLI 配置；首次使用时，你只需点开它返回的 Google 授权链接并把授权码贴回即可。

## 安装和启动

需要 Node.js 18+。macOS 和 Linux 使用本机 Bash、curl 和 OpenSSH。Windows 使用已初始化的 WSL 2 Linux 发行版，并需要 WSL 的 localhost 转发。

```bash
npm install -g colab-hf-chat --registry=https://registry.npmjs.org/
colab-hf-chat
```

1. 首次使用时，按提示用自己的 Google 账号授权 Colab CLI。
2. 在模型、后端、上下文长度、GPU 和端口提示处直接回车，默认使用 Strata v0.2.30（含 2026-12-07 新版 MTP，L4 自动启用 `STRATA_SM89_PERF=0`）、`SC117/Qwen4-35B-A3B-abliterated-UD-GGUF:UD-IQ4_XS`（无审查版）、256K（262,144 tokens，q4_0 KV，输入 `1` 可选 32K）、L4 和本地端口 `8000`；模型提示处输入 `2` 可选官方原版 `unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS`，输入 `3` 可选 `dealignai/Qwen4-35B-A3B-UNCENSORED-GGUF:Q4_K_M`（无审查、`llama.cpp`，冷启动更快）。
3. 看到 **API 已就绪** 后，将 OpenAI 兼容客户端的 Base URL 设为 `http://127.0.0.1:8000/v1`，模型填终端显示的 API 模型 ID。若客户端要求 API Key，可填 `local`。
4. 使用结束后按 **Ctrl+C** 释放 GPU 会话。

首次启动会安装推理引擎并下载模型权重。默认 Qwen4 配置可选 Strata 或 llama.cpp，其他已支持的模型仍按原路由启动。GPU 可用性由 Colab 决定。API 监听本机回环地址。

## 运行截图

终端显示 Colab 额度，并提示选择模型、GPU 和本地端口。

![CLI 启动和 GPU 申请](docs/images/cli-startup.png)

API 就绪后，终端会显示本机 Base URL 和模型 ID。

![本地 API 已就绪](docs/images/api-ready.png)

## 调整上下文长度

默认 Qwen4-35B-A3B Strata 配置在交互向导中默认使用 **256K（262,144 tokens，`q4_0` KV）**，也可输入 `1` 切回 **32K（32,768 tokens，`int8` KV）**，或通过 `COLAB_HF_MAX_MODEL_LEN` 环境变量覆盖。输入与输出共享这个上限。

```bash
COLAB_HF_MAX_MODEL_LEN=262144 colab-hf-chat
```

在 Windows PowerShell 中运行 `$env:COLAB_HF_MAX_MODEL_LEN = '262144'`，再启动 CLI。

## 加速 Hugging Face 下载

Qwen4 路径（Strata 与 `llama.cpp`）默认通过 `aria2c` 16 并发分片预下载模型权重（Colab 上 32.9 GB 约 2 分钟），vLLM 路径默认开启 `hf_xet`（`HF_XET_HIGH_PERFORMANCE=1`）。如果 Colab 共享 IP 触发匿名限速，可提供免费的只读 Hugging Face Token（不设置也能正常匿名下载）：

```bash
HF_TOKEN=hf_xxx colab-hf-chat
```

如需指定镜像站，也可设置 `HF_ENDPOINT` 环境变量。在 Windows PowerShell 中运行 `$env:HF_TOKEN = 'hf_xxx'` 后再启动 CLI。

## 调用示例

```bash
curl -fsS http://127.0.0.1:8000/v1/models
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b-ud-iq4_xs","messages":[{"role":"user","content":"你好"}],"reasoning_effort":"none","max_tokens":64}'
```

## 只查 Colab 额度

```bash
colab-hf-chat usage
```

显示剩余 CU、当前每小时消耗和活跃会话数。此命令不申请 GPU。

本项目是独立 CLI，使用 [Google Colab CLI](https://github.com/googlecolab/google-colab-cli) 管理运行时，推理引擎支持 [Strata](https://github.com/Niko1221/Strata)、[llama.cpp](https://github.com/ggml-org/llama.cpp) 和 [vLLM](https://docs.vllm.ai/)。

## GGUF 模型

GGUF 模型 ID 使用 `owner/model:quant_type` 格式，最新实测通过的 3 个预设为：
- `1) SC117/Qwen4-35B-A3B-abliterated-UD-GGUF:UD-IQ4_XS`（默认，无审查，支持 Strata / llama.cpp）
- `2) unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS`（官方原版，支持 Strata / llama.cpp）
- `3) dealignai/Qwen4-35B-A3B-UNCENSORED-GGUF:Q4_K_M`（无审查，使用 llama.cpp + CPU 视觉 + q8_0 KV，L4 冷启动约 4.6 分钟）

如需运行其他自定义 GGUF 模型，将通过 vLLM 的 GGUF 插件启动，Tokenizer 提示处可填写对应的原始模型仓库；启动是否成功取决于插件对模型架构和量化类型的支持，以及 GPU 显存。

## 单张 L4 运行 Qwen4-35B-A3B

默认 Strata v0.2.30（引擎 0.1.79，内置 2026-12-07 新版 MTP，并默认设置 `STRATA_SM89_PERF=0` 以避免 L4 上 `sm_89` 4090 调优开关导致掉速）使用 262,144 tokens（256K）、单路并发、4-bit（`q4_0`）KV、CPU 视觉、MTP 和关闭思考（交互选 `1` 或设 `COLAB_HF_MAX_MODEL_LEN=32768` 可用 32K + `int8` KV）。模型和推理引擎安装在 Colab 实例上。Strata 的 API 模型 ID 是 `qwen4-35b-a3b-ud-iq4_xs`。

从源码目录可以直接启动，或通过环境变量预选 llama.cpp。

```bash
./gpu-chat.sh
COLAB_HF_BACKEND=llama.cpp ./gpu-chat.sh
```

交互 CLI 也可在后端提示中输入 `llama.cpp`。该后端使用 CUDA 版 llama.cpp b12973、BF16 视觉模块、MTP 深度 2（`SC117` 与官方 `unsloth` 均从 `main` 拉取，自动包含 2026-12-07 新版 MTP 权重）和低档思考，默认上下文为 **128K（131,072 tokens，自动启用 `q4_0` KV + CPU 视觉 + Flash Attention，交互选 `1` 可切回 32K）**。其 API 模型 ID 为所选仓库 ID，单次请求可用顶层字段 `"reasoning_effort": "none"` 关闭思考。

如需切回 32K + `int8` KV，可在交互提示中输入 `1`，或在启动时设置 `COLAB_HF_MAX_MODEL_LEN=32768`：

```bash
COLAB_HF_MAX_MODEL_LEN=32768 colab-hf-chat
```

## Colab L4 实测

同一张 L4（23,034 MiB 可见显存）、同一量化和同一组请求。32K 测试关闭思考，两项生成测试均设 256 个输出 token 上限。结果来自单轮对照，代码用于测速，未执行生成的测试代码。

| 32K 指标 | llama.cpp（SC117 新版 MTP） | Strata（SC117 无审查） | Strata（官方原版） | llama.cpp（dealignai Q4_K_M） | llama.cpp（官方旧版 MTP） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 中文生成 | **66.8 tok/s** | 59.8 tok/s | 61.1 tok/s | 49.3 tok/s | 45.7 tok/s |
| Python 代码生成 | **76.4 tok/s** | 72.1 tok/s | 73.3 tok/s | 50.1 tok/s | 57.1 tok/s |
| 文本首 token / 短请求 | 约 1.33 秒 | 约 1.16 秒 | 约 1.4 秒 | 约 1.31 秒 | 约 1.4 秒 |
| 红色图片识别 | 正确，1.41 秒 | 正确，1.87 秒 | 正确，2.23 秒 | 正确，1.44 秒 | 正确，1.50 秒 |

- **Strata v0.2.30 256K（SC117 新版 MTP + `STRATA_SM89_PERF=0`，`q4_0` KV）**：启动显存 `21,548 / 23,034 MiB`，短问 `0.33 s`，中文生成 **106.6 tok/s**（端到端 `97.2 tok/s`，MTP 接受率 `78.2%`）、Python 代码生成 **109.2 tok/s**（端到端 `96.7 tok/s`，MTP 接受率 `82.7%`）、红图识别 `0.40 s`；实际输入 **216,272 tokens**（预填充 `2,303.4 tok/s`），端到端 **94.35 秒**准确返回埋入验证码。
- **llama.cpp b12973 128K（SC117 新版 MTP，`q4_0` KV + CPU 视觉）**：两轮复测均通过，冷启动约 3 分钟，中文生成 **66.9 tok/s**、Python 代码生成 **73.6 tok/s**、红图识别 `1.43 s`；实际输入 **114,475 tokens**（预填充 `1,996.5 tok/s`），端到端 **59.93 秒**准确返回埋入验证码。
- **Strata v0.2.28 256K（SC117 旧版 MTP，`q4_0` KV）**：启动显存 `21,560 / 23,034 MiB`，中文生成 **63.2 tok/s**、Python 代码生成 **72.9 tok/s**、红图识别 `1.90 s`；实际输入 **228,875 tokens**（预填充 `2,311.3 tok/s`），端到端 **101.94 秒**准确返回埋入验证码。
- **Strata v0.2.27 256K（官方原版，`q4_0` KV）**：实际输入 **242,052 tokens**，端到端 **122.5 秒**，准确返回埋入的验证码。256K 全显存 int8 KV 和原帖的 RTX 3090 峰值速度未在 Colab L4 上验证。

### Colab 连接问题

- Colab 分配 GPU 返回 HTTP 503 时，CLI 会提示「Colab 暂时不可用」，可以稍后重新启动 CLI。
- 分配成功后如果 `colab ssh` 返回 HTTP 403，检查本机 Colab CLI 是否包含 SSH 握手修复。该修复保留原有的账号授权和 SSH 密钥验证。[上游修复提案](https://github.com/googlecolab/google-colab-cli/pull/325)
