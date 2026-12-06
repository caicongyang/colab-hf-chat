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
  if ! command -v aria2c >/dev/null 2>&1; then
    apt-get -qq update >/dev/null
    apt-get -qq install -y aria2 >/dev/null
  fi
  local repo="${1%%:*}"
  local hf_base="${HF_ENDPOINT:-https://huggingface.co}"
  hf_base="${hf_base%/}"
  local local_dir="$2/hf/${repo//\//--}"
  mkdir -p "$local_dir"

  local files_list
  files_list="$(python3 - "$1" "$hf_base" <<'PY'
import json
import os
import sys
import urllib.request

spec, hf_base = sys.argv[1], sys.argv[2]
if ":" not in spec:
    sys.exit(1)
repo, quant = spec.split(":", 1)
q = quant.lower()
headers = {}
token = os.environ.get("HF_TOKEN")
if token:
    headers["Authorization"] = f"Bearer {token}"

req = urllib.request.Request(f"{hf_base}/api/models/{repo}?blobs=false", headers=headers)
with urllib.request.urlopen(req, timeout=30) as r:
    data = json.load(r)
files = [s["rfilename"] for s in data.get("siblings", [])]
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
if not matched or "mmproj-BF16.gguf" not in files:
    sys.exit(1)
for f in matched:
    print(f)
PY
)" || return 1

  local aria_args=(-x 16 -s 16 -k 16M -c --summary-interval=20 --console-log-level=notice)
  if [[ -n "${HF_TOKEN:-}" ]]; then
    aria_args+=(--header="Authorization: Bearer $HF_TOKEN")
  fi

  local first_local="" rel out_name
  while IFS= read -r rel; do
    [[ -z "$rel" ]] && continue
    out_name="$(basename "$rel")"
    aria2c "${aria_args[@]}" -d "$local_dir" -o "$out_name" \
      "$hf_base/$repo/resolve/main/$rel" >&2
    if [[ -z "$first_local" ]]; then
      first_local="$local_dir/$out_name"
    fi
  done <<< "$files_list"

  aria2c "${aria_args[@]}" -d "$local_dir" -o "mmproj-BF16.gguf" \
    "$hf_base/$repo/resolve/main/mmproj-BF16.gguf" >&2

  printf '%s\n%s\n' "$first_local" "$local_dir/mmproj-BF16.gguf"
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
