# colab-hf-chat

在 Google Colab GPU 上运行 Hugging Face 聊天模型，通过 SSH 转发在本机使用 vLLM 的 OpenAI 兼容 API。CLI 可自动安装 Google Colab CLI、引导 Google 授权，并显示账户剩余 Compute Units（CU）。

## 安装和启动

需要 Node.js 18+。macOS 和 Linux 使用本机 Bash、curl 和 OpenSSH。Windows 使用已初始化的 WSL 2 Linux 发行版，并需要 WSL 的 localhost 转发。

```bash
npm install -g colab-hf-chat --registry=https://registry.npmjs.org/
colab-hf-chat
```

1. 首次使用时，按提示用自己的 Google 账号授权 Colab CLI。
2. 输入公开的 Hugging Face 聊天模型 ID。默认使用 `huihui-ai/Huihui-Qwen3.5-4B-abliterated`、L4 GPU、65,536 tokens 上下文和本地端口 `8000`。
3. 看到 **API 已就绪** 后，将 OpenAI 兼容客户端的 Base URL 设为 `http://127.0.0.1:8000/v1`，模型填你输入的模型 ID。若客户端要求 API Key，可填 `local`。
4. 使用结束后按 **Ctrl+C** 释放 GPU 会话。

首次启动会安装 vLLM 并下载模型权重。模型需受 vLLM 支持，并能放入所选 GPU 的显存。GPU 可用性由 Colab 决定。API 监听本机回环地址。

## 运行截图

终端显示 Colab 额度，并提示选择模型、GPU 和本地端口。

![CLI 启动和 GPU 申请](docs/images/cli-startup.png)

API 就绪后，终端会显示本机 Base URL 和模型 ID。

![本地 API 已就绪](docs/images/api-ready.png)

## 调整上下文长度

默认模型的上下文上限为 65,536 tokens，并启用 Qwen3 XML 工具调用和 Qwen3 推理解析。选择其他模型时默认上限为 4096 tokens。启动时可以覆盖此设置，例如改为 8192。vLLM 会按模型限制和显存检查设置，输入与输出共享这个上限。

```bash
COLAB_HF_MAX_MODEL_LEN=8192 colab-hf-chat
```

在 Windows PowerShell 中运行 `$env:COLAB_HF_MAX_MODEL_LEN = '8192'`，再启动 CLI。

## 调用示例

```bash
curl -fsS http://127.0.0.1:8000/v1/models
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"huihui-ai/Huihui-Qwen3.5-4B-abliterated","messages":[{"role":"user","content":"你好"}],"chat_template_kwargs":{"enable_thinking":false},"max_tokens":64}'
```

## 只查 Colab 额度

```bash
colab-hf-chat usage
```

显示剩余 CU、当前每小时消耗和活跃会话数。此命令不申请 GPU。

本项目是独立 CLI，使用 [Google Colab CLI](https://github.com/googlecolab/google-colab-cli) 和 [vLLM](https://docs.vllm.ai/)。

## GGUF 模型

模型 ID 使用 `owner/model:quant_type`，例如 `huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF:Q4_K`。Tokenizer 提示处可填写对应的原始模型仓库，例如 `Qwen/Qwen3.8-27B`。CLI 会安装 vLLM 的 GGUF 插件。GGUF 支持仍属实验性，架构、量化类型与 GPU 显存都会影响能否启动。
