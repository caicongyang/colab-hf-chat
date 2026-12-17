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
2. 在模型、后端、上下文长度、GPU 和端口提示处直接回车，默认使用 Strata v0.2.32（统一主引擎 `0.1.81` + 2026-12-07 新版 MTP + 启动后自动 100% 预热 PLE 词表至内存）、`SC117/Qwen4-35B-A3B-abliterated-UD-GGUF:UD-IQ4_XS`（无审查版）、256K（262,144 tokens，q4_0 KV，输入 `1` 可选 32K）、L4 和本地端口 `8000`；模型提示处输入 `2` 可选官方原版 `unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS`，输入 `3` 可选 `dealignai/Qwen4-35B-A3B-UNCENSORED-GGUF:Q4_K_M`（无审查、`llama.cpp`，冷启动更快）。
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

默认 Strata v0.2.32（统一主引擎 `0.1.81`，内置 2026-12-07 新版 MTP；启动后自动清理无关文件页缓存并将 `11.52 GB` PLE 词表 100% 预热进内存，避免 Colab 容器禁止 `mlock` 导致缺页掉速）使用 262,144 tokens（256K）、单路并发、4-bit（`q4_0`）KV、CPU 视觉、MTP 和关闭思考（交互选 `1` 或设 `COLAB_HF_MAX_MODEL_LEN=32768` 可用 32K + `int8` KV）。模型和推理引擎安装在 Colab 实例上。Strata 的 API 模型 ID 是 `qwen4-35b-a3b-ud-iq4_xs`。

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

## Colab L4 实测（最大上下文）

同一张 L4（23,034 MiB 可见显存）、同一组请求，按各路线实测可用的**最大上下文**对比。测试均关闭思考，两项生成测试均设 256 个输出 token 上限；代码用于测速，未执行生成的测试代码。

| 指标 | Strata v0.2.32（SC117 新版 MTP + 100% PLE 常驻，**256K**） | llama.cpp b12973（SC117 新版 MTP，**128K**） | Strata v0.2.28（SC117 旧版 MTP，**256K**） | llama.cpp（dealignai Q4_K_M，**32K**） |
| --- | ---: | ---: | ---: | ---: |
| 上下文 / KV 缓存 | **256K**（`q4_0` KV） | 128K（`q4_0` KV） | 256K（`q4_0` KV） | 32K（`q8_0` KV） |
| 中文生成（256 tok，全新未见） | **98.5 tok/s**（热词 107.3） | 66.9 tok/s | 63.2 tok/s | 49.3 tok/s |
| Python 代码生成（256 tok，全新未见） | **110.8 tok/s** | 73.6 tok/s | 72.9 tok/s | 50.1 tok/s |
| 文本短提示词 prefill | **0.24 秒** | 约 1.33 秒 | 约 1.24 秒 | 约 1.31 秒 |
| 红色图片识别（CPU 视觉） | 正确，1.92 秒 | 正确，1.43 秒 | 正确，1.90 秒 | 正确，1.44 秒 |
| 长上下文大海捞针 | **216,272 tok** / 100.86 秒（2,243.3 tok/s，命中） | 114,475 tok / 59.93 秒（1,996.5 tok/s，命中） | 228,875 tok / 101.94 秒（2,311.3 tok/s，命中） | — |

- **Strata v0.2.32 256K**：启动显存 `21,606 / 23,034 MiB`，使用官方 2026-12-07 新版 MTP 校验（`252c8a4e`）；Colab 容器默认禁止 `mlock`，脚本启动后会自动释放无关文件页缓存并把 `11.52 GB` PLE 词表 100% 预热进内存（约 15 秒），使全新未见提示词也能直接从冷态 `26.5 / 28.5 tok/s` 提速至 **98.5 / 110.8 tok/s**。
- **llama.cpp b12973 128K**：两轮复测均通过，冷启动约 3 分钟（自动启用 `q4_0` KV + CPU 视觉 + Flash Attention）。
- **官方原版 `unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS`**：Strata 256K（`q4_0` KV）同样通过大海捞针实测（实际输入 **242,052 tokens**，端到端 `122.5 s` 精准命中）。256K 全显存 `int8` KV 和原帖的 RTX 3090 峰值速度未在 Colab L4 上验证。

### Colab 连接问题

- Colab 分配 GPU 返回 HTTP 503 时，CLI 会提示「Colab 暂时不可用」，可以稍后重新启动 CLI。
- 如果 Colab 运行时未开放 `/colab/ssh`（返回 HTTP 404），CLI 会**自动切换为内置 Jupyter 代理通道（无需 SSH）**完成启动与本地端口转发（支持完整 SSE 流式输出），无需手动干预；也可通过 `COLAB_HF_TRANSPORT=jupyter colab-hf-chat` 强制使用该通道。
- 分配成功后如果 `colab ssh` 返回 HTTP 403，检查本机 Colab CLI 是否包含 SSH 握手修复。该修复保留原有的账号授权和 SSH 密钥验证。[上游修复提案](https://github.com/googlecolab/google-colab-cli/pull/325)
