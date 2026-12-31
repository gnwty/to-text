#!/bin/bash
# 建置 Vendor/FFmpeg.xcframework：只含讀取 mkv、webm、avi 音軌所需的部分，靜態連結進執行檔。
# repo 已附建置結果，只有更新版本或改變設定時才需要：刪除 Vendor/FFmpeg.xcframework 後推送，
# CI 會重建並上傳成 artifact「ffmpeg」，再把它提交。用法：
#   scripts/build-ffmpeg.sh            建置（macOS 產生 xcframework；其他平台只產生 .build/ffmpeg/out，供開發時測試）
#   scripts/build-ffmpeg.sh source     只下載並核對原始碼，印出檔案路徑
set -euo pipefail
cd "$(dirname "$0")/.."
root=$PWD
version=8.1.4
sha256=8155bdaf6640bfcec206d543a152832d1737a225eb64edf7d9e4f912f0f04bac # 已用 ffmpeg.org 的 PGP 簽章核對
work=$root/.build/ffmpeg
tar=$work/ffmpeg-$version.tar.xz
mkdir -p "$work"
[ -s "$tar" ] || { curl -fsSL --retry 3 -o "$tar.part" "https://ffmpeg.org/releases/ffmpeg-$version.tar.xz" && mv "$tar.part" "$tar"; }
echo "$sha256  $tar" | shasum -a 256 -c - >&2
if [ "${1:-}" = source ]; then echo "$tar"; exit; fi

# 只用 LGPL 2.1 的部分（不加 --enable-gpl、--enable-nonfree），不含網路與畫面解碼
options=(
    --disable-everything --disable-autodetect --disable-programs --disable-doc --disable-debug --disable-network
    --disable-avdevice --disable-avfilter --disable-swscale --enable-zlib
    --enable-static --disable-shared --enable-protocol=file --enable-demuxer=matroska,avi
    --enable-parser=aac,aac_latm,ac3,dca,flac,mlp,mpegaudio,opus,vorbis
    --enable-decoder=aac,aac_latm,ac3,eac3,alac,dca,flac,mlp,truehd,mp1,mp2,mp3,opus,vorbis,wmav1,wmav2,wmapro
    --enable-decoder=pcm_u8,pcm_s16le,pcm_s16be,pcm_s24le,pcm_s24be,pcm_s32le,pcm_s32be,pcm_f32le,pcm_f64le,pcm_alaw,pcm_mulaw,adpcm_ms,adpcm_ima_wav
)
libs="avformat avcodec swresample avutil"
if [ "$(uname)" = Darwin ]; then
    options+=(--arch=arm64 --cc=clang --extra-cflags=-mmacosx-version-min=14.0 --extra-ldflags=-mmacosx-version-min=14.0)
fi
rm -rf "$work/src" "$work/out"
mkdir -p "$work/src"
tar xf "$tar" -C "$work/src" --strip-components=1
cd "$work/src"
./configure --prefix="$work/out" "${options[@]}" >"$work/configure.log" || { tail -30 "$work/configure.log" ffbuild/config.log; exit 1; }
grep "^License:" "$work/configure.log"
make -j"$(getconf _NPROCESSORS_ONLN)" install >"$work/make.log" 2>&1 || { tail -30 "$work/make.log"; exit 1; }
[ "$(uname)" = Darwin ] || exit 0

# 合併成一個靜態函式庫。libavutil 的 time.h 等檔名與系統標頭相同，所以保留 libav*/ 這層目錄。
cd "$work/out"
libtool -static -no_warning_for_no_symbols -o libffmpeg.a $(for l in $libs; do echo "lib/lib$l.a"; done)
strip -S libffmpeg.a
out=$root/Vendor/FFmpeg.xcframework
mkdir -p "$root/Vendor"
rm -rf "$out"
xcodebuild -create-xcframework -library libffmpeg.a -headers include -output "$out"
cp "$work/src/COPYING.LGPLv2.1" "$(dirname "$out")/"
du -sh "$out"
