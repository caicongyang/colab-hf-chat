#!/usr/bin/env bash
set -euo pipefail

model="$1"
context="$3"
is_sc117=0
if [[ "$model" == SC117/Qwen4-35B-A3B-abliterated-UD-GGUF:* ]]; then
  is_sc117=1
fi
kv=int8
if (( context >= 262144 )); then
  kv=q4_0
fi

nvidia-smi
cd /content
data_dir="/content/strata-data"
model_dir="$data_dir/models/qwen4-35b-a3b"
mkdir -p "$model_dir"

hf_base="${HF_ENDPOINT:-https://huggingface.co}"
hf_base="${hf_base%/}"
sc117_shard1="/content/sc117-shard1.gguf"
sc117_url="$hf_base/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF/resolve/main/UD-IQ4_XS/Qwen4-35B-A3B-abliterated-UD-IQ4_XS-00001-of-00002.gguf"

ensure_aria2() {
  if ! command -v aria2c >/dev/null 2>&1; then
    apt-get -qq update >/dev/null
    apt-get -qq install -y aria2 >/dev/null
  fi
}

aria2_fetch() {
  local out_dir="$1" out_name="$2" url="$3"
  local aria_args=(-x 16 -s 16 -k 16M -c --summary-interval=20 --console-log-level=notice)
  if [[ -n "${HF_TOKEN:-}" ]]; then
    aria_args+=(--header="Authorization: Bearer $HF_TOKEN")
  fi
  aria2c "${aria_args[@]}" -d "$out_dir" -o "$out_name" "$url"
}

prefetch_strata_aria2() {
  ensure_aria2
  local rev="252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c"
  local url_base="$hf_base/unsloth/Qwen4-35B-A3B-GGUF/resolve/$rev"
  aria2_fetch "$model_dir" "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf" \
    "$url_base/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
  aria2_fetch "$model_dir" "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf" \
    "$url_base/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"
  aria2_fetch "$model_dir" "mmproj-BF16.gguf" \
    "$url_base/mmproj-BF16.gguf"
  if [[ "$is_sc117" == 1 ]]; then
    aria2_fetch "/content" "sc117-shard1.gguf" "$sc117_url"
  fi
}

echo "正在通过 aria2c（16 并发）预下载 Qwen4-35B-A3B 模型文件…"
prefetch_strata_aria2 || echo "aria2c 预下载未完成，将由 Strata 内置下载器继续。" >&2

export STRATA_FEED=https://github.com/Niko1221/Strata/releases/download/v0.2.32
# Allow Strata to mlock the 10.7 GiB PLE table in RAM when permitted, preventing
# page-cache eviction during expert-arena loading (cold PLE drops decode to ~27 tok/s).
ulimit -l unlimited 2>/dev/null || true
curl -fLsS --retry 2 "$STRATA_FEED/install.sh" -o strata-installer.sh
sh strata-installer.sh

evict_and_warm_ple() {
  local warm="${1:-0}"
  python3 - "$model_dir" "$warm" <<'PY' || true
import os, sys, time
mdir = sys.argv[1]
warm = sys.argv[2] == "1"
ple = os.path.abspath(os.path.join(mdir, "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"))
for root_dir in ("/content", os.path.expanduser("~/.local")):
    for dirpath, _, filenames in os.walk(root_dir):
        for fn in filenames:
            p = os.path.abspath(os.path.join(dirpath, fn))
            if p == ple:
                continue
            try:
                if os.stat(p).st_size >= 1_000_000:
                    fd = os.open(p, os.O_RDONLY)
                    try:
                        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                    finally:
                        os.close(fd)
            except OSError:
                pass
if warm and os.path.exists(ple):
    t0 = time.perf_counter()
    with open(ple, "rb") as f:
        while f.read(16 * 1024 * 1024):
            pass
    print(f"已将 11.5 GB PLE 词表全量预热至内存（{time.perf_counter() - t0:.1f}s）。", flush=True)
PY
}

strata="$HOME/.local/bin/strata"
if [[ "$is_sc117" == 1 ]]; then
  echo "正在初始化 Strata 引擎与共享组件…"
  "$strata" launch --family qwen4-35b-a3b --model ud-iq4_xs \
    --data-dir "$data_dir" \
    --context "$context" --kv "$kv" --vision cpu --mtp on --parallel 1 --effort off \
    --tune skip --access local --port 8001 --no-tui --yes
  "$strata" launch --stop || true
  sleep 2

  if [[ ! -s "$sc117_shard1" ]]; then
    ensure_aria2
    aria2_fetch "/content" "sc117-shard1.gguf" "$sc117_url"
  fi
  echo "正在替换为 SC117 无审查分片 1 并重建 Strata pack…"
  mv -f "$sc117_shard1" "$model_dir/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
  rm -f "$model_dir"/trunk40*.gguf
  rm -rf "$data_dir/packs/qwen4-35b-a3b-ud-iq4_xs"

  split_py="$(find "$HOME/.local" /content -name qwen4_split_gguf.py 2>/dev/null | head -n 1)"
  pack_py="$(find "$HOME/.local" /content -name iq_pack.py 2>/dev/null | head -n 1)"
  python3 "$split_py" \
    --gguf "$model_dir/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf" \
    --out "$model_dir/trunk40-UD-IQ4_XS.gguf"
  python3 "$pack_py" \
    --gguf "$model_dir/trunk40-UD-IQ4_XS.gguf" \
    --out "$data_dir/packs/qwen4-35b-a3b-ud-iq4_xs" \
    --compat-bf16
fi

evict_and_warm_ple 0
"$strata" launch --family qwen4-35b-a3b --model ud-iq4_xs \
  --data-dir "$data_dir" \
  --context "$context" --kv "$kv" --vision cpu --mtp on --parallel 1 --effort off \
  --tune skip --access local --port 8000 --no-tui --yes
evict_and_warm_ple 1

# The launcher returns after starting a background service. Keep SSH open
# for port forwarding and let the local CLI release this Colab session.
while curl --noproxy '*' -fs --retry 2 --max-time 5 http://127.0.0.1:8000/v1/models >/dev/null; do
  sleep 10
done
echo "Strata API 已停止响应。" >&2
exit 1
