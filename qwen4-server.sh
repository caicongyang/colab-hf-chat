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
export HF_XET_HIGH_PERFORMANCE=1
mkdir -p "$LLAMA_CACHE"

prefetch_gguf() {
  python3 -m pip install --quiet -U huggingface_hub hf_xet >&2
  python3 - "$1" "$2" <<'PY'
import os
import sys
from huggingface_hub import HfApi, hf_hub_download

spec, cache_root = sys.argv[1], sys.argv[2]
if ":" not in spec:
    sys.exit(1)
repo, quant = spec.split(":", 1)
q = quant.lower()
token = os.environ.get("HF_TOKEN") or None

files = HfApi(token=token).list_repo_files(repo)
ggufs = [f for f in files if f.lower().endswith(".gguf") and "mmproj" not in f.lower()]
matched = sorted(
    f for f in ggufs
    if f.lower().startswith(f"{q}/") or f"/{q}/" in f.lower()
)
if not matched:
    matched = sorted(
        f for f in ggufs
        if f"-{q}.gguf" in f.lower() or f"-{q}-" in f.lower() or f"_{q}.gguf" in f.lower()
    )
if not matched:
    sys.exit(1)

local_dir = os.path.join(cache_root, "hf", repo.replace("/", "--"))
os.makedirs(local_dir, exist_ok=True)
paths = [
    hf_hub_download(repo_id=repo, filename=f, local_dir=local_dir, token=token)
    for f in matched
]
mmproj = hf_hub_download(
    repo_id=repo, filename="mmproj-BF16.gguf", local_dir=local_dir, token=token
)
print(paths[0])
print(mmproj)
PY
}

model_args=()
if prefetched="$(prefetch_gguf "$model" "$LLAMA_CACHE")"; then
  local_model="$(printf '%s\n' "$prefetched" | sed -n '1p')"
  local_mmproj="$(printf '%s\n' "$prefetched" | sed -n '2p')"
  if [[ -f "$local_model" && -f "$local_mmproj" ]]; then
    model_args=(-m "$local_model" --mmproj "$local_mmproj")
  fi
fi
if (( ${#model_args[@]} == 0 )); then
  hf_base="${HF_ENDPOINT:-https://huggingface.co}"
  hf_base="${hf_base%/}"
  model_args=(-hf "$model" --mmproj-url "$hf_base/${model%:*}/resolve/main/mmproj-BF16.gguf")
fi

exec "$runtime/llama-server" "${model_args[@]}" --alias "$model" \
  --host 127.0.0.1 --port 8000 --ctx-size "$context" --parallel 1 \
  --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU \
  --spec-type draft-mtp --spec-draft-n-max 2 \
  --reasoning-effort low --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0
