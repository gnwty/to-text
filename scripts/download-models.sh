#!/bin/bash
# 下載模型到 models/。repo 已附全部模型，只有重新下載（先刪除舊檔）時才需要。用法：
#   scripts/download-models.sh                 中文與英文
#   scripts/download-models.sh yue ja ko       指定模型檔（名稱見 README 的語言表）
#   scripts/download-models.sh all             全部，約 1.4 GB
set -euo pipefail
cd "$(dirname "$0")/.."
base=https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models
all="am ar be bg-sr-hr-bs-sl-mk bn el en-es-it-pt en-fa en-km en-ru-uk fa fr-de gu-bn-pa-si-or-as he hi-mr-ur hu-fi-et id-ms ja ka-hy kk-ky ko ku lt-lv mn my nl-sv-no-da-is-af pl-cs-sk ro-sq ta-te-kn-ml tg th-lo tk tr-az tt-ba uz vi yue zh"
packs="${*:-zh en-ru-uk}"
[ "$packs" = all ] && packs=$all
files="silero_vad.onnx.gz tinylid.bin.gz tinypar.tpar.gz"
for p in $packs; do files="$files $p.tzf.gz"; done
mkdir -p models
for f in $files; do
    if [ -s "models/$f" ]; then echo "已有 $f"; continue; fi
    echo "下載 $f"
    curl -fL --retry 3 --progress-bar -o "models/$f.part" "$base/$f"
    gzip -t "models/$f.part"
    mv "models/$f.part" "models/$f"
done
