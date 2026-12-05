#!/usr/bin/env bash
set -euo pipefail

context="$3"
kv=int8
if (( context >= 262144 )); then
  kv=q4_0
fi

nvidia-smi
cd /content
export STRATA_FEED=https://github.com/Niko1221/Strata/releases/download/v0.2.27
curl -fLsS --retry 2 "$STRATA_FEED/install.sh" -o strata-installer.sh
sh strata-installer.sh

strata="$HOME/.local/bin/strata"
"$strata" launch --family qwen4-35b-a3b --model ud-iq4_xs \
  --context "$context" --kv "$kv" --vision cpu --mtp on --parallel 1 --effort off \
  --tune skip --access local --port 8000 --no-tui --yes

# The launcher returns after starting a background service. Keep SSH open
# for port forwarding and let the local CLI release this Colab session.
while curl --noproxy '*' -fs --retry 2 --max-time 5 http://127.0.0.1:8000/v1/models >/dev/null; do
  sleep 10
done
echo "Strata API 已停止响应。" >&2
exit 1
