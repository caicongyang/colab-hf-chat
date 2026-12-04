#!/usr/bin/env bash
set -euo pipefail

model="$1"
context="$3"
nvidia-smi
release=b12973
runtime="/content/qwen4-llama/$release"
mkdir -p "$runtime"

if [[ ! -f "$runtime/.installed" ]]; then
  for prefix in cudart- ''; do
    archive="${prefix}llama-$release-bin-ubuntu-cuda-12.8-x64.tar.gz"
    curl -fLS --retry 3 -o "$runtime/$archive" \
      "https://github.com/ggml-org/llama.cpp/releases/download/$release/$archive"
    tar -xzf "$runtime/$archive" --strip-components=1 -C "$runtime"
    rm "$runtime/$archive"
  done
  touch "$runtime/.installed"
fi

export LD_LIBRARY_PATH="$runtime${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LLAMA_CACHE="${LLAMA_CACHE:-/content/qwen4-llama/cache}"
mkdir -p "$LLAMA_CACHE"
exec "$runtime/llama-server" -hf "$model" --alias "$model" \
  --host 127.0.0.1 --port 8000 --ctx-size "$context" --parallel 1 \
  --mmproj-url "https://huggingface.co/${model%:*}/resolve/main/mmproj-BF16.gguf" \
  --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU \
  --spec-type draft-mtp --spec-draft-n-max 2 \
  --reasoning-effort low --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0
