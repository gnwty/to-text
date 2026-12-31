#!/bin/bash
# 建置隨 repo 發佈的 bin/to-text（Apple silicon）。只能在 macOS 執行。
# CI 也會執行並上傳成 artifact「bin」；發佈時以 CI（Xcode 16.0）建置的為準。
set -euo pipefail
cd "$(dirname "$0")/.."
swift build -c release
mkdir -p bin
cp .build/release/to-text bin/to-text
strip -x bin/to-text
codesign --force --sign - bin/to-text # strip 後重新做本機（ad-hoc）簽章，否則 Apple silicon 不執行
codesign --verify --strict bin/to-text
