#!/bin/bash
# 用公開樣本核對辨識結果。用法：scripts/verify.sh [cpu|gpu ...]（預設兩種都測）
# 預設測 .build/release/to-text（先執行 swift build -c release）；要測其他執行檔，設定環境變數 TO_TEXT，例如 bin/to-text
set -euo pipefail
export HOME=/var/empty # 不受 ~/.to-text/config 影響
cd "$(dirname "$0")/.."
work=.build/verify
bin=${TO_TEXT:-.build/release/to-text}
mkdir -p $work/audio
get() { [ -s "$work/audio/$1" ] || { curl -fsSL --retry 3 -o "$work/part" "$2" && mv "$work/part" "$work/audio/$1"; }; }
sense=https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/main/test_wavs
for l in zh yue ja ko en; do get $l.wav $sense/$l.wav; done
get mix.wav https://huggingface.co/csukuangfj/sherpa-onnx-paraformer-zh-2023-03-28/resolve/main/test_wavs/6-zh-en.wav
get jfk.wav https://raw.githubusercontent.com/ggml-org/whisper.cpp/master/samples/jfk.wav

# 其中的錯字（例如「日下午」、cold）是模型本身的錯誤
expect() {
    case $1 in
        zh) echo "開放時間早上9點日下午5點。" ;;
        yue) echo "呢幾個字都表達唔到我想講嘅意思。" ;;
        ja) echo "うちの中学は弁当性で持っていけない場合は50円の学校販売のパンを買う。" ;;
        ko) echo "조금만 생각을 하면서 살면 훨씬 편할 거야." ;;
        en) echo "The tribal chieftain called for the boy and presented him with fifty pieces of cold." ;;
        mix) echo "Yesterday was星期一。Today is Tuesday，明天是星期三。" ;;
        *) echo "And so my fellow Americans. Ask not what your country can do for you. Ask what you can do for your country." ;;
    esac
}

names="zh yue ja ko en mix jfk"
if [ "$(uname)" = Darwin ]; then
    # 由系統解碼的格式
    get jfk-mp3.mp3 https://raw.githubusercontent.com/ggml-org/whisper.cpp/master/samples/jfk.mp3
    convert() { [ -s "$work/audio/$1" ] || afconvert "${@:2}" $work/audio/jfk.wav "$work/audio/$1"; }
    convert jfk-aac.m4a -f m4af -d aac
    convert jfk-flac.flac -f flac -d flac
    convert jfk-aiff.aiff -f AIFF -d BEI16
    convert jfk-ulaw.wav -f WAVE -d ulaw@16000
    # 影片：jfk.wav 加上灰色畫面，只有 51.m4v 是 5.1 聲道且只有中央聲道有聲音
    cp Tests/samples/video-* $work/audio/
    for f in Tests/samples/video-*; do f=${f##*/}; names="$names ${f%.*}"; done
    names="$names jfk-mp3 jfk-aac jfk-flac jfk-aiff jfk-ulaw"
fi

status=0
for compute in ${*:-cpu gpu}; do
    echo "== $compute"
    log=$work/$compute.log
    rm -rf "$work/audio/text" # 確定核對的是這次的輸出
    "$bin" $work/audio --wrap 0 --compute "$compute" 2>&1 | tee "$log" || status=1 # 有檔案失敗時仍核對其他檔案
    if grep -q "GPU 曾執行失敗" "$log"; then status=1; fi
    for n in $names; do
        got=$(cat "$work/audio/text/$n.txt" || true)
        if [ "$got" = "$(expect $n)" ]; then echo "相同 $n"; else echo "不同 ${n}：$got"; status=1; fi
    done
done

# 長音訊分段（只用 CPU）：jfk 與 en 交替 8 次。各種段數的輸出要逐字相同，切點前後不能漏字、重複或調換順序
case " ${*:-cpu} " in *" cpu "*)
    echo "== 分段"
    python3 - $work <<'PY'
import sys, wave
folder = sys.argv[1]
parts = [wave.open(f"{folder}/audio/{n}.wav") for n in ("jfk", "en")]
data = b"".join(p.readframes(p.getnframes()) + bytes(16000) for p in parts) # 每句後面加 0.5 秒靜音
out = wave.open(f"{folder}/long.wav", "wb")
out.setparams((1, 2, 16000, 0, "NONE", ""))
out.writeframes(data * 8)
PY
    words() { tr -cd 'a-zA-Z' | tr '[:upper:]' '[:lower:]'; } # 只比文字，標點與大小寫會隨前後文改變
    want=$(for _ in 1 2 3 4 5 6 7 8; do expect jfk; expect en; done | words)
    for options in "--jobs 1" "--jobs 2" "--jobs 4" "--jobs 8" "--jobs 1 --no-accelerate" "--jobs 2 --no-accelerate" "--jobs 4 --no-accelerate"; do
        name="$work/long ${options// /}.txt"
        rm -f "$name"
        "$bin" $work/long.wav "$name" --lang en --compute cpu --wrap 0 $options 2>&1 | tail -1 || status=1
        if [ "$(words <"$name")" = "$want" ]; then echo "相同 long $options"; else echo "不同 long ${options}：$(cat "$name")"; status=1; fi
    done
    same() { if cmp "$work/long $1.txt" "$work/long $2.txt"; then echo "相同 $1 $2"; else status=1; fi; }
    same --jobs2 --jobs4
    same --jobs2 --jobs8
    same --jobs2--no-accelerate --jobs4--no-accelerate ;;
esac
exit $status
