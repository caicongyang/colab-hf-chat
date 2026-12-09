#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$PATH:$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin"

if ! command -v colab >/dev/null; then
  if ! command -v uv >/dev/null; then
    printf '首次运行需要 uv 来安装 Google Colab CLI。\n'
    read -r -p '从 Astral 官方站点下载并安装 uv？[y/N] ' answer
    case "$answer" in
      y|Y) curl -fsSL https://astral.sh/uv/install.sh | env UV_NO_MODIFY_PATH=1 UV_INSTALL_DIR="$HOME/.local/bin" sh ;;
      *) exit 0 ;;
    esac
  fi
  echo '正在安装最新 Google Colab CLI…'
  uv tool install -U google-colab-cli
  export PATH="$(uv tool dir --bin):$PATH"
fi

printf '\n首次使用时，打开 CLI 打印的 Google 链接，用 Google AI Pro 账号授权，再把授权码粘贴回此处。\n'
colab usage
if [[ "${1:-}" == usage ]]; then
  exit 0
fi
for tool in ssh ssh-keygen curl; do
  if ! command -v "$tool" >/dev/null; then
    echo "请先在当前系统安装 $tool。Ubuntu/WSL 可运行 sudo apt install openssh-client curl。" >&2
    exit 1
  fi
done
sc117_model="SC117/Qwen4-35B-A3B-abliterated-UD-GGUF:UD-IQ4_XS"
official_model="unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS"
dealignai_model="dealignai/Qwen4-35B-A3B-UNCENSORED-GGUF:Q4_K_M"
printf '\n请选择模型（也可直接输入其他公开的 Hugging Face 聊天模型 ID，GGUF 用 owner/model:量化类型）：\n'
printf '  1) %s（默认，无审查，Strata / llama.cpp）\n' "$sc117_model"
printf '  2) %s（官方原版，Strata / llama.cpp）\n' "$official_model"
printf '  3) %s（无审查，llama.cpp，启动快）\n' "$dealignai_model"
while true; do
  read -r -p "模型 [1，可填 1/2/3 或自定义 owner/model]: " model
  case "${model:-1}" in
    1) model="$sc117_model"; break ;;
    2) model="$official_model"; break ;;
    3) model="$dealignai_model"; break ;;
    *)
      if [[ "$model" =~ ^[[:alnum:]_.-]+/[[:alnum:]_.-]+(:[[:alnum:]_-]+)?$ ]]; then
        if [[ "$model" == *-[Gg][Gg][Uu][Ff] ]]; then
          echo "GGUF 需要指定量化类型，例如在仓库 ID 后添加 :Q4_K。"
          continue
        fi
        break
      fi
      echo '请输入 1、2、3，或 owner/model 格式的模型 ID。'
      ;;
  esac
done

tokenizer=""
if [[ "$model" == *:* &&
      "$model" != unsloth/Qwen4-35B-A3B-GGUF:* &&
      "$model" != SC117/Qwen4-35B-A3B-abliterated-UD-GGUF:* &&
      "$model" != dealignai/Qwen4-35B-A3B-UNCENSORED-GGUF:* ]]; then
  read -r -p 'Tokenizer 仓库 ID（GGUF 建议填写原始模型仓库）: ' tokenizer
fi

if [[ "$model" == "$sc117_model" || "$model" == "$official_model" ]]; then
  backend_prompt="${COLAB_HF_BACKEND:-strata}"
  while true; do
    read -r -p "Qwen4 后端 [${backend_prompt}，可填 strata 或 llama.cpp]: " backend
    backend="${backend:-$backend_prompt}"
    case "$backend" in
      strata|llama.cpp) export COLAB_HF_BACKEND="$backend"; break ;;
    esac
    echo "请输入 strata 或 llama.cpp。"
  done
  if [[ "$backend" == strata && -z "${COLAB_HF_MAX_MODEL_LEN:-}" ]]; then
    printf '\n请选择上下文长度：\n'
    printf '  1) 32K（32,768 tokens，int8 KV）\n'
    printf '  2) 256K（262,144 tokens，q4_0 KV，默认）\n'
    while true; do
      read -r -p "上下文长度 [2，可填 1/2]: " ctx_choice
      case "${ctx_choice:-2}" in
        1) export COLAB_HF_MAX_MODEL_LEN=32768; break ;;
        2) export COLAB_HF_MAX_MODEL_LEN=262144; break ;;
      esac
      echo "请输入 1 或 2。"
    done
  elif [[ "$backend" == llama.cpp && -z "${COLAB_HF_MAX_MODEL_LEN:-}" ]]; then
    printf '\n请选择上下文长度：\n'
    printf '  1) 32K（32,768 tokens）\n'
    printf '  2) 128K（131,072 tokens，q4_0 KV + CPU 视觉，默认）\n'
    while true; do
      read -r -p "上下文长度 [2，可填 1/2]: " ctx_choice
      case "${ctx_choice:-2}" in
        1) export COLAB_HF_MAX_MODEL_LEN=32768; break ;;
        2) export COLAB_HF_MAX_MODEL_LEN=131072; break ;;
      esac
      echo "请输入 1 或 2。"
    done
  fi
fi

read -r -p 'GPU [L4，可填 T4/G4/A100/H100]: ' gpu
read -r -p '本地端口 [8000]: ' port
export COLAB_USAGE_CHECKED=1
exec ./gpu-chat.sh "${gpu:-L4}" "$model" "${port:-8000}" "$tokenizer"
