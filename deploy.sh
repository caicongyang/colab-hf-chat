#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COLAB="${COLAB_BIN:-colab}"
verify_space() {
  local repo="$1" base_url health prediction
  hf spaces wait "$repo" --timeout 10m >&2
  base_url="$(hf spaces info "$repo" --json | python3 -c '
import json
import re
import sys

info = json.load(sys.stdin)
host = info.get("host") or ""
if info.get("private") is not False or not re.fullmatch(r"https://[a-z0-9-]+[.]hf[.]space/?", host):
    sys.exit("Space metadata does not contain a public hf.space URL")
print(host.rstrip("/"))
')"
  health="$(curl -fsS --retry 4 --max-time 20 "$base_url/health")"
  prediction="$(curl -fsS --max-time 30 "$base_url/predict" \
    -H 'Content-Type: application/json' \
    -d '{"text":"I really loved this movie."}')"
  python3 - "$health" "$prediction" <<'PYVERIFY'
import json
import sys

health, prediction = map(json.loads, sys.argv[1:])
if (
    health.get("status") != "ready"
    or not health.get("model")
    or health["model"] != prediction.get("model")
    or not prediction.get("label")
    or not isinstance(prediction.get("score"), (float, int))
    or not 0 <= prediction["score"] <= 1
):
    sys.exit("Unexpected response from the public model API")
print(json.dumps(prediction))
PYVERIFY
  printf '公网 API %s/predict\n在线试用 %s/docs\n' "$base_url" "$base_url"
}

case "${1:-}" in
  usage)
    exec "$COLAB" usage
    ;;
  colab)
    session="${2:-hf-model-check-$(date +%s)-$$}"
    "$COLAB" new -s "$session"
    trap '"$COLAB" stop -s "$session" || echo "请手动停止 Colab 会话 $session" >&2' EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM
    "$COLAB" install -s "$session" -r "$ROOT/space/requirements.txt"
    "$COLAB" upload -s "$session" "$ROOT/space/model.py" /content/hf_deploy_model.py
    model_env=()
    for name in MODEL_ID MODEL_REVISION MODEL_FILE; do
      if [[ -n "${!name:-}" ]]; then
        model_env+=(--env "$name=${!name}")
      fi
    done
    "$COLAB" exec -s "$session" --timeout 300 ${model_env[@]+"${model_env[@]}"} <<'PY'
import json
import sys
sys.path.insert(0, "/content")
from hf_deploy_model import Classifier
model = Classifier()
print(json.dumps(model.predict("I really loved this movie.")))
PY
    ;;
  publish)
    repo="${2:?请提供 Hugging Face 目标 Space，格式为 owner/space-name}"
    hf auth whoami >/dev/null
    hf repos create --repo-type space --space-sdk docker --public --flavor cpu-basic --exist-ok "$repo"
    hf upload --repo-type space --exclude "__pycache__/*" "$repo" "$ROOT/space" .
    printf '\nSpace 页面 https://huggingface.co/spaces/%s\n' "$repo"
    verify_space "$repo"
    ;;
  verify)
    repo="${2:?请提供 Hugging Face 目标 Space，格式为 owner/space-name}"
    verify_space "$repo"
    ;;
  *)
    echo "用法: $0 {usage|colab [session-name]|publish owner/space-name|verify owner/space-name}" >&2
    exit 2
    ;;
esac
