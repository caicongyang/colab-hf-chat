#!/usr/bin/env bash
set -euo pipefail

gpu="${1:-L4}"
model="${2:-SC117/Qwen4-35B-A3B-abliterated-UD-GGUF:UD-IQ4_XS}"
port="${3:-8000}"
tokenizer="${4:-}"
engine=vLLM
default_context=4096
if [[ "$model" == unsloth/Qwen4-35B-A3B-GGUF:* ||
      "$model" == SC117/Qwen4-35B-A3B-abliterated-UD-GGUF:* ||
      "$model" == dealignai/Qwen4-35B-A3B-UNCENSORED-GGUF:* ]]; then
  engine=llama.cpp
  default_context=32768
  if [[ "$model" == unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS || "$model" == SC117/Qwen4-35B-A3B-abliterated-UD-GGUF:UD-IQ4_XS ]]; then
    case "${COLAB_HF_BACKEND:-strata}" in
      strata) engine=Strata; default_context=262144 ;;
      llama.cpp) default_context=131072 ;;
      *) echo "COLAB_HF_BACKEND 必须是 strata 或 llama.cpp。" >&2; exit 2 ;;
    esac
  fi
fi
served_model="$model"
if [[ "$engine" == Strata ]]; then
  served_model=qwen4-35b-a3b-ud-iq4_xs
fi
if [[ "$model" == huihui-ai/Huihui-Qwen3.5-4B-abliterated ]]; then
  default_context=65536
fi
max_model_len="${COLAB_HF_MAX_MODEL_LEN:-$default_context}"
if [[ ! "$max_model_len" =~ ^[1-9][0-9]{0,8}$ ]]; then
  echo "COLAB_HF_MAX_MODEL_LEN 必须是正整数。" >&2
  exit 2
fi
if [[ ! "$model" =~ ^[[:alnum:]_.-]+/[[:alnum:]_.-]+(:[[:alnum:]_-]+)?$ ||
      ( -n "$tokenizer" && ! "$tokenizer" =~ ^[[:alnum:]_.-]+/[[:alnum:]_.-]+$ ) ||
      ! "$port" =~ ^[1-9][0-9]{0,4}$ ]] ||
    (( port > 65535 )); then
  echo "用法: $0 [GPU] [owner/model[:quant]] [local-port] [tokenizer]" >&2
  exit 2
fi

if command -v lsof >/dev/null &&
   lsof -nP -iTCP:"$port" -sTCP:LISTEN >/dev/null 2>&1; then
  echo "本地端口 $port 已被占用，请换一个端口。" >&2
  exit 1
fi

colab="$(command -v "${COLAB_BIN:-colab}")"
if [[ "${COLAB_USAGE_CHECKED:-}" != 1 ]]; then
  "$colab" usage
fi
session="hf-chat-$(date +%s)-$$"
scratch="$(mktemp -d)"
created=0
ssh_pid=""
cleanup() {
  # Ctrl+C reaches the whole terminal process group, including the Node wrapper.
  trap '' INT TERM HUP
  if [[ "$created" == 1 ]]; then
    "$colab" stop -s "$session" || echo "请手动停止 Colab 会话 $session" >&2
  fi
  if [[ -n "$ssh_pid" ]]; then
    kill "$ssh_pid" 2>/dev/null || true
    wait "$ssh_pid" 2>/dev/null || true
  fi
  rm -rf -- "$scratch"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP

ssh-keygen -q -t ed25519 -N '' -f "$scratch/key"
if "$colab" new -s "$session" --gpu "$gpu" 2>"$scratch/allocate.err"; then
  created=1
  cat "$scratch/allocate.err" >&2
else
  allocation_status=$?
  if grep -Eiq 'Service Unavailable|HTTP[[:space:]]+503([^0-9]|$)|503[[:space:]]+Server Error' "$scratch/allocate.err"; then
    printf 'Colab 暂时不可用（HTTP 503），未能分配 %s。请稍后重新启动 CLI 再试。\n' "$gpu" >&2
  else
    cat "$scratch/allocate.err" >&2
  fi
  exit "$allocation_status"
fi

# Each argument is shell-escaped before embedding it in the OpenSSH proxy command.
proxy="$(printf '%q ' "$colab" ssh --proxy-mode -s "$session" -i "$scratch/key")"
printf 'Colab 会话 %s，模型 %s。正在启动 %s，等待本地端口 %s 就绪。\n' \
  "$session" "$model" "$engine" "$port"
remote_script() {
  printf 'export HF_XET_HIGH_PERFORMANCE=1\n'
  if [[ -n "${HF_TOKEN:-}" ]]; then
    printf 'export HF_TOKEN=%q\n' "$HF_TOKEN"
  fi
  if [[ -n "${HF_ENDPOINT:-}" ]]; then
    printf 'export HF_ENDPOINT=%q\n' "$HF_ENDPOINT"
  fi
  case "$engine" in
    Strata) cat "$(dirname "$0")/strata-server.sh"; return ;;
    llama.cpp) cat "$(dirname "$0")/qwen4-server.sh"; return ;;
  esac
  cat <<'REMOTE'
set -euo pipefail
nvidia-smi
python -m pip install --quiet uv
python -m uv venv /tmp/hf-chat
packages=(vllm hf_xet)
model_args=()
if [[ "$1" == huihui-ai/Huihui-Qwen3-8B-abliterated-v2 ]]; then
  model_args+=(--enable-auto-tool-choice --tool-call-parser hermes)
elif [[ "$1" == huihui-ai/Huihui-Qwen3.5-4B-abliterated ]]; then
  model_args+=(--enable-auto-tool-choice --tool-call-parser qwen3_xml --reasoning-parser qwen3 --language-model-only)
fi
if [[ "$1" == *:* ]]; then
  packages+=(vllm-gguf-plugin)
  if [[ "$2" != "-" ]]; then
    model_args+=(--tokenizer "$2")
  fi
fi
python -m uv pip install --python /tmp/hf-chat/bin/python --torch-backend auto "${packages[@]}"
exec /tmp/hf-chat/bin/vllm serve "$1" \
  --host 127.0.0.1 --port 8000 --dtype half \
  --max-model-len "$3" --served-model-name "$1" "${model_args[@]+"${model_args[@]}"}"
REMOTE
}

remote_script > "$scratch/remote.sh"
base_url="http://127.0.0.1:$port/v1"
startup_timeout=600
if [[ "$engine" != vLLM ]]; then
  startup_timeout=1800
fi

wait_for_api() {
  local proc_pid="$1"
  local deadline=$((SECONDS + startup_timeout))
  while kill -0 "$proc_pid" 2>/dev/null; do
    if models="$(curl --noproxy '*' -fs --max-time 3 "$base_url/models")" &&
       printf '%s' "$models" | grep -Fq "\"$served_model\""; then
      printf '\nAPI 已就绪\nBase URL  %s\n模型       %s\nAPI Key    客户端必填时填 local\n按 Ctrl+C 停止并释放 GPU。\n\n' "$base_url" "$served_model"
      wait "$proc_pid"
      return $?
    fi
    if (( SECONDS >= deadline )); then
      echo "等待 API 就绪超过 $((startup_timeout / 60)) 分钟，即将释放 GPU。" >&2
      return 1
    fi
    sleep 3
  done
  return 2
}

start_jupyter_proxy() {
  local colab_py=""
  local first_line=""
  first_line="$(head -n 1 "$colab" 2>/dev/null || true)"
  if [[ "$first_line" == '#!'* ]]; then
    colab_py="${first_line#\#!}"
    colab_py="${colab_py#"${colab_py%%[![:space:]]*}"}"
    colab_py="${colab_py%% *}"
  fi
  if [[ -z "$colab_py" || ! -x "$colab_py" ]]; then
    colab_py="$(command -v python3)"
  fi
  COLAB_BIN="$colab" "$colab_py" "$(dirname "$0")/colab-proxy.py" \
    "$session" "$port" "$scratch/remote.sh" "$model" "${tokenizer:--}" "$max_model_len" &
  ssh_pid=$!
}

if [[ "${COLAB_HF_TRANSPORT:-auto}" == "jupyter" ]]; then
  echo "使用 Jupyter 代理通道（无需 SSH）启动并转发本地端口 $port…"
  start_jupyter_proxy
  if wait_for_api "$ssh_pid"; then
    exit 0
  fi
  wait "$ssh_pid" 2>/dev/null || true
  echo "Jupyter 代理通道已结束，API 未就绪。" >&2
  exit 1
fi

run_ssh_attempt() {
  : > "$scratch/ssh.err"
  ssh -F /dev/null -T -i "$scratch/key" \
    -o IdentitiesOnly=yes \
    -o "ProxyCommand=$proxy" \
    -o "UserKnownHostsFile=$scratch/known_hosts" \
    -o StrictHostKeyChecking=accept-new \
    -o ExitOnForwardFailure=yes \
    -o ServerAliveInterval=30 -o ServerAliveCountMax=3 \
    -L "127.0.0.1:$port:127.0.0.1:8000" \
    root@colab-runtime bash -s -- "$model" "${tokenizer:--}" "$max_model_len" \
    < "$scratch/remote.sh" 2> >(tee "$scratch/ssh.err" >&2) &
  ssh_pid=$!
  if wait_for_api "$ssh_pid"; then
    return 0
  fi
  wait "$ssh_pid" 2>/dev/null || true
  return 1
}

if run_ssh_attempt; then
  exit 0
fi

if grep -Eiq 'Endpoint not found \(HTTP 404\)|/colab/ssh' "$scratch/ssh.err" 2>/dev/null; then
  printf '\nColab 运行时网关可能仍在预热，等待 8 秒后重试一次 SSH…\n' >&2
  sleep 8
  if run_ssh_attempt; then
    exit 0
  fi
fi

if grep -Eiq 'Endpoint not found \(HTTP 404\)|/colab/ssh' "$scratch/ssh.err" 2>/dev/null; then
  printf '\n检测到 Colab 运行时未开放 /colab/ssh（HTTP 404），自动切换到 Jupyter 代理通道（无需 SSH）…\n' >&2
  start_jupyter_proxy
  if wait_for_api "$ssh_pid"; then
    exit 0
  fi
  wait "$ssh_pid" 2>/dev/null || true
  echo "Jupyter 代理通道已结束，API 未就绪。" >&2
  exit 1
fi

echo "SSH 已结束，API 未就绪。" >&2
exit 1
