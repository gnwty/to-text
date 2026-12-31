#!/bin/bash
# 比較同時辨識的段數與矩陣運算方式，找出這台電腦最快的設定。先執行 swift build -c release，或設定環境變數 TO_TEXT。用法：
#   scripts/bench.sh 音訊 語言 [次數]      每種設定跑幾次（預設 3），取最快的一次；音訊最好在 10 分鐘以上
set -euo pipefail
export HOME=/var/empty # 不受 ~/.to-text/config 影響
audio=$1 lang=$2 runs=${3:-3}
bin=${TO_TEXT:-$(dirname "$0")/../.build/release/to-text}
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
for _ in $(seq "$runs"); do # 各種設定輪流跑，避免溫度升高只影響後面的設定
    for jobs in 1 4 6 8; do
        for option in "" --no-accelerate; do
            "$bin" "$audio" "$out/text.txt" --lang "$lang" --compute cpu --jobs "$jobs" $option 2>"$out/log" || { cat "$out/log"; exit 1; }
            printf '%s\t--jobs %s %s\n' "$(sed -n 's/.*耗時 \([0-9.]*\) 秒.*/\1/p' "$out/log")" "$jobs" "$option" >>"$out/times"
        done
    done
done
echo "秒數（由快到慢）"
sort -n "$out/times" | awk -F '\t' '!seen[$2]++'
