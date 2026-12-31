#!/bin/bash
# 安裝到這台 Mac：執行檔放 /opt/to-text/bin/，模型與設定檔放 ~/.to-text/。用法：scripts/install.sh
# 重複執行就是更新：會更新執行檔與模型，不會改動已有的設定檔。不要加 sudo，需要時會自己詢問密碼。
set -euo pipefail
cd "$(dirname "$0")/.."
bin=/opt/to-text/bin
home=$HOME/.to-text

fail() { echo "$1" >&2; exit 1; }
[ "$(uname)" = Darwin ] && [ "$(sysctl -n hw.optional.arm64 2>/dev/null)" = 1 ] || fail "只支援 Apple silicon 的 Mac"
[ "$(id -u)" != 0 ] || fail "請不要用 sudo 執行，否則 ~/.to-text 會屬於 root"
[ -f bin/to-text ] || fail "找不到 bin/to-text，請在完整的專案內執行"
[ -f models/silero_vad.onnx.gz ] || fail "找不到 models/silero_vad.onnx.gz，請在完整的專案內執行"

# 先複製成 .part 再改名，中斷時不會留下不完整的檔案
echo "安裝模型到 $home/models ..."
mkdir -p "$home/models"
for f in models/*.gz models/LICENSE*; do
    to=$home/$f
    if cmp -s "$f" "$to"; then continue; fi
    cp -c "$f" "$to.part" 2>/dev/null || cp "$f" "$to.part" # 同一個 APFS 磁碟時 -c 不多占空間
    mv -f "$to.part" "$to"
done

if [ ! -e "$home/config" ]; then
    cat >"$home/config" <<'CONFIG'
# to-text 的預設選項。一行一個，寫法與命令列相同；# 開頭的行不生效。
# 命令列指定的選項優先。全部選項見 to-text --help。

# --lang zh-Hant
# --wrap 80
# --compute auto
# --jobs 4
CONFIG
fi

echo "安裝執行檔到 ${bin}（需要管理者密碼）..."
sudo mkdir -p "$bin"
sudo cp bin/to-text "$bin/to-text.part"
sudo chmod 755 "$(dirname "$bin")" "$bin" "$bin/to-text.part"
sudo xattr -d com.apple.quarantine "$bin/to-text.part" 2>/dev/null || true # 用瀏覽器下載 ZIP 時才有
sudo mv -f "$bin/to-text.part" "$bin/to-text"

echo "安裝完成。設定檔：$home/config"
case ":$PATH:" in
    *":$bin:"*) ;;
    *) echo "要直接輸入 to-text 執行，請執行下面這行，再重新打開終端機："
       echo "  echo 'export PATH=\"$bin:\$PATH\"' >> ~/.zprofile" ;;
esac
