# colab-hf-chat

在 Google Colab GPU 上运行 Hugging Face 聊天模型，通过 SSH 转发在本机使用 OpenAI 兼容 API。CLI 可自动安装 Google Colab CLI、引导 Google 授权，并显示账户剩余 Compute Units（CU）。

## 安装和启动

需要 Node.js 18+。macOS 和 Linux 使用本机 Bash、curl 和 OpenSSH。Windows 使用已初始化的 WSL 2 Linux 发行版，并需要 WSL 的 localhost 转发。

```bash
npm install -g colab-hf-chat --registry=https://registry.npmjs.org/
colab-hf-chat
```

1. 首次使用时，按提示用自己的 Google 账号授权 Colab CLI。
2. 输入公开的 Hugging Face 聊天模型 ID。默认使用 `unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS`、L4 GPU、32,768 tokens 上下文和本地端口 `8000`。
3. 看到 **API 已就绪** 后，将 OpenAI 兼容客户端的 Base URL 设为 `http://127.0.0.1:8000/v1`，模型填你输入的模型 ID。若客户端要求 API Key，可填 `local`。
4. 使用结束后按 **Ctrl+C** 释放 GPU 会话。

首次启动会安装推理引擎并下载模型权重。常规模型使用 vLLM，下文的 Qwen4 GGUF 配置使用 llama.cpp。GPU 可用性由 Colab 决定。API 监听本机回环地址。

## 运行截图

终端显示 Colab 额度，并提示选择模型、GPU 和本地端口。

![CLI 启动和 GPU 申请](docs/images/cli-startup.png)

API 就绪后，终端会显示本机 Base URL 和模型 ID。

![本地 API 已就绪](docs/images/api-ready.png)

## 调整上下文长度

默认 Qwen4 配置使用 32,768 tokens。手动选择 `huihui-ai/Huihui-Qwen3.5-4B-abliterated` 时使用 65,536 tokens，其他常规模型使用 4096 tokens。可通过环境变量覆盖。输入与输出共享这个上限。

```bash
COLAB_HF_MAX_MODEL_LEN=8192 colab-hf-chat
```

在 Windows PowerShell 中运行 `$env:COLAB_HF_MAX_MODEL_LEN = '8192'`，再启动 CLI。

## 调用示例

```bash
curl -fsS http://127.0.0.1:8000/v1/models
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS","messages":[{"role":"user","content":"你好"}],"reasoning_effort":"none","max_tokens":64}'
```

## 只查 Colab 额度

```bash
colab-hf-chat usage
```

显示剩余 CU、当前每小时消耗和活跃会话数。此命令不申请 GPU。

本项目是独立 CLI，使用 [Google Colab CLI](https://github.com/googlecolab/google-colab-cli) 管理运行时，推理引擎支持 [llama.cpp](https://github.com/ggml-org/llama.cpp) 和 [vLLM](https://docs.vllm.ai/)。

## GGUF 模型

模型 ID 使用 `owner/model:quant_type`，例如 `huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF:Q4_K`。Tokenizer 提示处可填写对应的原始模型仓库，例如 `Qwen/Qwen3.8-27B`。这些模型使用 vLLM 的 GGUF 插件。启动是否成功取决于插件对模型架构和量化类型的支持，以及 GPU 显存。

### 单张 L4 运行 Qwen4-35B-A3B

在向导里直接回车使用默认模型、L4 和 8000。也可以从源码目录运行：

```bash
./gpu-chat.sh
```

此配置使用 CUDA 版 llama.cpp b12973，默认 32,768 tokens、单路并发、BF16 视觉模块、MTP 深度 2 和低档思考。模型与视觉模块合计约 33 GB，下载到 Colab 本地盘，n-gram 嵌入表按需从盘读取。API 仍通过本机 SSH 转发，客户端的模型 ID 填完整的 `unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS`。

默认保留低档思考。单次请求如需关闭思考，发送顶层字段 `"reasoning_effort": "none"` 即可。

### Colab 连接问题

- `colab new` 返回 HTTP 503 时，运行时尚未就绪，可以稍后重试。
- 分配成功后如果 `colab ssh` 返回 HTTP 403，检查本机 Colab CLI 是否包含 SSH 握手修复。该修复保留原有的账号授权和 SSH 密钥验证。[上游修复提案](https://github.com/googlecolab/google-colab-cli/pull/325)
