**繁體中文** | [English](README.en.md)

# to-text

在 Mac 上批次把音訊與影片中的語音轉成文字。全部在本機執行，轉換時不連網。

- 支援 70 多種語言，自動判斷每個檔案的語言
- 指定一個資料夾，就會轉換裡面（含子資料夾）的所有音訊與影片
- 一句一行，段落之間空一行
- 已附執行檔與全部模型，不必安裝 Xcode 或其他軟體

## 需求

- Apple silicon 的 Mac（M1 或更新）
- macOS 15 以上
- 約 3 GB 的磁碟空間（模型約 1.4 GB，git 另外保留一份）

## 使用步驟

### 1. 下載

打開「終端機」（Terminal），執行下面的指令。需要下載約 1.4 GB，請等它完成。

```bash
git clone --depth 1 https://github.com/gnwty/to-text.git
```

如果系統詢問是否安裝「命令列開發者工具」（內含 git），可以同意安裝後再執行一次，或改用[不使用 git 的方法](#不使用-git)。

只需要少數語言時，可以[從 Release 下載](#從-release-下載)執行檔，再下載需要的模型，中文加英文約 80 MB。

### 2. 進入資料夾

```bash
cd to-text
```

### 3. 準備音訊或影片

把要轉換的檔案放在同一個資料夾，位置不限，可以有子資料夾。以下以「音樂」裡的 `錄音` 資料夾為例。

### 4. 轉換

```bash
bin/to-text ~/Music/錄音
```

把 `~/Music/錄音` 換成你的資料夾。不想輸入路徑時，先輸入 `bin/to-text` 和一個空格，再把資料夾從 Finder 拖進終端機視窗，按 Return。

路徑含有空格時要加引號，例如 `"/Volumes/USB/會議 錄音"`；用拖曳的方式則會自動處理。

### 5. 查看結果

結果存在該資料夾內自動建立的 `text`，檔名與子資料夾結構和原檔相同：

```
錄音/
├── 會議.m4a
├── 訪談/第一集.mp3
└── text/
    ├── 會議.txt
    └── 訪談/第一集.txt
```

中途可以按 Control-C 停止。之後執行同一個指令，會略過已有 TXT 的檔案，接著轉換其餘的檔案；加入新檔案後也是這樣做。

## 安裝到系統

這一步可以省略。安裝後在任何資料夾都能執行，也可以刪除下載的專案資料夾。在專案資料夾內執行：

```bash
./install.sh
```

| 位置 | 內容 |
|---|---|
| `/opt/to-text-bin/to-text` | 執行檔，安裝時需要輸入管理者密碼 |
| `~/.to-text/models/` | 模型 |
| `~/.to-text/config` | 設定檔 |

要直接輸入 `to-text` 執行，先執行下面的指令，再重新打開終端機：

```bash
echo 'export PATH="/opt/to-text-bin:$PATH"' >> ~/.zprofile
```

設定檔存放預設選項，一行一個，寫法與命令列相同，路徑不必加引號；`#` 開頭的行不生效。命令列指定的選項優先。在專案內執行 `bin/to-text` 時也會讀取。例如：

```
--lang zh-Hant
--wrap 0
```

更新時，下載新版本後再執行一次 `./install.sh`，設定檔會保留，刪除過的模型會重新加入。要移除時，刪除 `/opt/to-text-bin` 與 `~/.to-text`。

## 常見用法

指定語言（自動判斷有誤時使用，代碼見[語言](#語言)）：

```bash
bin/to-text ~/Music/錄音 --lang zh-Hant
```

全部重新轉換，覆寫已有的 TXT：

```bash
bin/to-text ~/Music/錄音 --force
```

只轉一個檔案，並指定輸出位置；省略 `結果.txt` 時，存成原檔旁邊的同名 TXT：

```bash
bin/to-text 錄音.m4a 結果.txt
```

## 選項

| 選項 | 作用 |
|---|---|
| `--lang 代碼` | 全部以指定語言辨識；省略時每個檔案自動判斷 |
| `--force` | 重新轉換已有 TXT 的檔案，只用於資料夾 |
| `--wrap N` | 句子超過多寬才分成多行，預設 80 個半形字（漢字算 2）；`0` 為不分行 |
| `--compute 方式` | `auto`（預設）、`cpu` 或 `gpu` |
| `--gpu-files N` | `auto` 時，待轉換的檔案達到幾個才用 GPU，預設 4 |
| `--jobs N` | CPU：同時辨識幾段，預設 4，`1` 為不切段，見[長音訊](#長音訊)。GPU：同時轉換幾個檔案，預設 4 |
| `--no-accelerate` | CPU 改用內建的矩陣運算，不用 Apple 的 Accelerate |
| `--models 資料夾` | 使用其他位置的模型，預設為專案內的 `models`，沒有時用 `~/.to-text/models` |
| `--help` | 顯示說明 |

## 支援的格式

- 音訊：mp3、m4a、m4b、aac、aif、aiff、aifc、caf、flac、au、amr、ac3、wav
- 影片：mp4、mov、m4v、3gp、3g2、ts、mts、m2ts、mpg、mpeg、mkv、webm、avi

影片只辨識語音，不讀取畫面上的字幕；有多條音軌時，用播放器預設播放的那一條。

同一個資料夾內有只差副檔名的檔案（`a.wav`、`a.mp3`）時，輸出會保留副檔名：`a.wav.txt`、`a.mp3.txt`。

## 語言

每個檔案只用一種語言辨識。下表的模型檔名省略了 `.tzf.gz`。

| 模型 | `--lang` 代碼 |
|---|---|
| `zh` | `zh-Hant`（繁體中文）、`zh-Hans`（簡體中文） |
| `yue` | `yue`（粵語） |
| `en-ru-uk` | `en`（英文）、`ru`（俄文）、`uk`（烏克蘭文） |
| `ja` | `ja`（日文） |
| `ko` | `ko`（韓文） |
| `en-es-it-pt` | `es`（西班牙文）、`it`（義大利文）、`pt`（葡萄牙文）、`en` |
| `fr-de` | `fr`（法文）、`de`（德文） |
| `vi` | `vi`（越南文） |
| `id-ms` | `id`（印尼文）、`ms`（馬來文） |
| `th-lo` | `th`（泰文）、`lo`（寮文） |
| `hi-mr-ur` | `hi`（印地文）、`mr`（馬拉提文）、`ur`（烏都文） |
| `ar` | `ar`（阿拉伯文） |
| `tr-az` | `tr`（土耳其文）、`az`（亞塞拜然文） |
| `pl-cs-sk` | `pl`（波蘭文）、`cs`（捷克文）、`sk`（斯洛伐克文） |
| `nl-sv-no-da-is-af` | `nl`（荷蘭文）、`sv`（瑞典文）、`no`（挪威文）、`da`（丹麥文）、`is`（冰島文）、`af`（南非文） |

其他模型的檔名就是語言代碼：`am`、`be`、`bg-sr-hr-bs-sl-mk`、`bn`、`el`、`en-fa`、`en-km`、`fa`、`gu-bn-pa-si-or-as`、`he`、`hu-fi-et`、`ka-hy`、`kk-ky`、`ku`、`lt-lv`、`mn`、`my`、`ro-sq`、`ta-te-kn-ml`、`tg`、`tk`、`tt-ba`、`uz`。

`models/` 內不需要的語言可以刪除，自動判斷時只會從留下的語言中選。以下三個檔案不屬於特定語言：

| 檔案 | 用途 |
|---|---|
| `silero_vad.onnx.gz` | 語音偵測，必要 |
| `tinylid.bin.gz` | 自動判斷語言；刪除後每次都要指定 `--lang` |
| `tinypar.tpar.gz` | 長文自動分段，選用 |

要重新下載刪除的模型，執行 `scripts/download-models.sh` 加上模型名稱：

```bash
scripts/download-models.sh yue ja
```

## 分行方式

- 句子由辨識出的標點決定；標點辨識錯了，分行也會跟著錯。
- 很短的句子（例如「好。」）與相鄰的句子同行。
- 句子超過 `--wrap` 的寬度時，在逗號、分號等標點後分成長短相近的幾行。沒有標點的長句不會分行。

## 長音訊

用 CPU 時，90 秒以上的音訊會切成多段，由多個核心同時辨識，再依順序合併：

- 約每 60 秒找一個切點，切在前後 15 秒內最長的靜音正中間。沒有 0.3 秒以上的靜音就不切。
- 切點只由音訊決定，所以 `--jobs` 設為 2 以上的任何數字，結果都相同。
- 任何一段失敗，整個檔案就算失敗，不會輸出缺少內容的 TXT。

`--jobs 1` 不切段，從頭到尾依序辨識。辨識會參考前後文，所以它與分段的結果可能有少數用字、標點和大小寫不同。

要找出自己的電腦最快的設定，先[自行建置](#自行建置)，再用一個 10 分鐘以上的音訊執行：

```bash
scripts/bench.sh ~/Music/錄音/會議.m4a zh-Hant
```

## CPU 還是 GPU

預設在待轉換的檔案達到 4 個時用 GPU，否則用 CPU；指定 2 以上的 `--jobs` 或 `--no-accelerate` 時一律用 CPU。4 是依同時處理的檔案數訂的，不是實測的分界點。想知道自己的電腦用哪個比較快，可以用同一批檔案各跑一次，比較最後一行的倍速。這會覆寫已有的 TXT。

```bash
bin/to-text ~/Music/錄音 --compute cpu --force
```

```bash
bin/to-text ~/Music/錄音 --compute gpu --force
```

## 不使用 git

1. 下載 [ZIP](https://github.com/gnwty/to-text/archive/refs/heads/main.zip) 並解壓縮，得到 `to-text-main` 資料夾。
2. 在終端機輸入 `cd` 和一個空格，把 `to-text-main` 拖進視窗，按 Return。
3. 執行檔沒有經過 Apple 公證（notarization），用瀏覽器下載時會被 macOS 擋下。執行一次下面的指令解除：

   ```bash
   xattr -d com.apple.quarantine bin/to-text
   ```

4. 從[步驟 3](#3-準備音訊或影片) 繼續。

## 從 Release 下載

[Release](https://github.com/gnwty/to-text/releases/latest) 的 `to-text-macos-arm64.zip` 只有執行檔，不含模型，模型要另外下載。同一頁的 `ffmpeg-*.tar.xz` 是 FFmpeg 的原始碼，不需要下載。

1. 在終端機下載執行檔並解壓縮，得到 `to-text` 資料夾：

   ```bash
   curl -fLO https://github.com/gnwty/to-text/releases/latest/download/to-text-macos-arm64.zip
   unzip -o to-text-macos-arm64.zip
   cd to-text
   ```

2. 下載模型。下面的指令包含中文與英文：

   ```bash
   curl -fL --create-dirs --output-dir models --remote-name-all "https://github.com/gnwty/to-text/raw/main/models/{silero_vad.onnx,tinylid.bin,tinypar.tpar,zh.tzf,en-ru-uk.tzf}.gz"
   ```

   其他語言把 `zh.tzf,en-ru-uk.tzf` 換成[語言](#語言)表中的模型名稱，每個都要加上 `.tzf`，用逗號分隔，不加空格。自動判斷時只會從已下載的語言中選。

3. 開始轉換。執行檔就在這個資料夾，所以本頁其他指令中的 `bin/to-text` 都要改成 `./to-text`：

   ```bash
   ./to-text ~/Music/錄音
   ```

改用瀏覽器下載 ZIP 時，執行檔會被 macOS 擋下，在 `to-text` 資料夾內執行一次 `xattr -d com.apple.quarantine to-text` 解除。

更新時，回到上一層資料夾，再執行一次第 1 步，已下載的模型會保留。這個方式不含 `install.sh`，要[安裝到系統](#安裝到系統)請下載完整專案。

## 常見問題

| 情況 | 處理方法 |
|---|---|
| 顯示無法打開或無法驗證開發者 | 執行上面「不使用 git」第 3 步的指令；從 Release 下載的，見[該節](#從-release-下載) |
| `no such file or directory: bin/to-text` | 目前不在專案資料夾，先用 `cd` 進入 |
| 顯示「找不到模型資料夾」 | 執行檔要留在專案內，或執行 `./install.sh` 安裝，或用 `--models` 指定模型的位置；從 Release 下載的，要另外[下載模型](#從-release-下載) |
| 辨識成別的語言 | 加上 `--lang` 指定語言 |
| 檔案被略過 | 已有 TXT；要重新轉換請加 `--force` |
| 懷疑 GPU 的結果有誤 | 加上 `--compute cpu --force` 重跑一次比較 |

## 目錄結構

```
to-text/
├── install.sh 安裝到系統
├── bin/       執行檔
├── models/    模型
├── Sources/   原始碼
├── Tests/     測試與樣本
├── Vendor/    FFmpeg 函式庫
└── scripts/   建置、下載模型、驗證與測速
```

## 自行建置

一般使用不需要這一步。需要 Swift 6.0 以上（Xcode 16，或同版本的命令列工具）與 macOS 14 以上。

```bash
swift build -c release
```

執行檔在 `.build/release/to-text`。

## 授權

沿用的代碼與模型，授權全文放在各自的目錄：

| 來源 | 用途 | 授權 |
|---|---|---|
| [dkaraush/tinyasr](https://github.com/dkaraush/tinyasr) commit `c2e03f2` | 推論程式，已修改並改寫為 Swift | [Apache-2.0](Sources/TinyASR/LICENSE) |
| [TelegramMessenger/TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) revision `0b8ad96` | `models/` 內的模型，未經修改 | [Apache-2.0](models/LICENSE) |
| [Silero VAD](https://github.com/snakers4/silero-vad) | 上述模型中的語音偵測模型 | [MIT](models/LICENSE.silero-vad) |
| [FFmpeg](https://ffmpeg.org) 8.1.4 | 讀取 mkv、webm、avi，靜態連結在執行檔內 | [LGPL 2.1 以上](Vendor/COPYING.LGPLv2.1) |

FFmpeg 的原始碼未經修改，可以用 `scripts/build-ffmpeg.sh source` 下載並核對。要改用自己建置的版本時，修改該腳本內的設定並執行，再重新建置。
