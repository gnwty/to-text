# to-text 專案總結

批次把音訊與影片中的語音轉成文字。用法見 README.md（繁體中文）與 README.en.md（美國英文），改其中一份時另一份也要改；本檔記錄 README 沒有的背景、設計決定與驗證方法。

## 需求與限制

- Swift 6.0（Swift 6 語言模式）與 Objective-C。除了 Apple 官方框架，只依使用者要求加入 FFmpeg，用來讀 macOS 打不開的 mkv、webm、avi；不加入其他第三方套件。
- 目標是 Apple silicon。依檔案數選擇 GPU（Metal）或 CPU（Accelerate）。
- 模型放專案內的 `models/`。音訊資料夾由使用者在命令列指定，文字存到該資料夾內自動建立的 `text/`；專案內不設 `audio/`、`text/`，也沒有另外指定輸出資料夾的選項。全部模型與執行檔 `bin/to-text` 依使用者要求放進版本控制，clone 後即可使用。
- 程式本身不連網；重新下載模型由 `scripts/download-models.sh` 負責。
- `scripts/install.sh` 依使用者指定的位置安裝：執行檔 `/opt/to-text/bin/`，模型與設定檔 `~/.to-text/models`、`~/.to-text/config`。設定檔的內容就是命令列選項，一行一個，先於命令列解析；`verify.sh` 與 `bench.sh` 改掉 `HOME`，避免受它影響。
- 模型直接存在 git，不用 Git LFS：每個檔案小於 GitHub 的 100 MB 上限，而 LFS 有流量配額，clone 的人也要另外安裝。每次更新模型都會讓 repo 永久變大，非必要不更新。
- 程式訊息與文件用繁體中文，README 另有美國英文版。
- 目錄結構以簡約為主。沿用的代碼與模型，授權檔放在各自的目錄（`Sources/TinyASR/`、`models/`、`Vendor/`），不放根目錄。

## 架構

處理順序：`AudioSource`（轉 16 kHz 單聲道）→ `VAD`（找語音與停頓）→ `Transcriber`（切成最長 20 秒的片段）→ `FrontEnd`（log-mel 特徵與卷積）→ `Zipformer` 或 `Zapformer`（編碼器）→ `Recognizer`（束搜尋解碼）→ `Words`（詞、標點、時間）→ `Paragraphs`（換行與分段）→ `Lines`（一句一行，長句在標點後分行）。

| 模組 | 內容 |
|---|---|
| `Sources/AppleBackend/`（Objective-C） | `Metal.m` 指令與暫存記憶體、`Multiply.m` Accelerate、`AudioFile.m` 音訊解碼（AudioToolbox）、`MovieFile.m` 影片的音軌（AVFoundation） |
| `Sources/FFmpegBackend/`（C） | `MediaFile.c` 用 FFmpeg 解碼 mkv、webm、avi 的音軌 |
| `Sources/TinyASR/`（Swift） | 模型讀取與推論。`GPU.swift` 是 GPU 共用運算，`Kernels.swift` 是 Metal 著色器，`Gemm.swift` 是 CPU 矩陣乘法（Accelerate 或純 Swift），`Segments.swift` 是長音訊分段 |
| `Sources/to-text/`（Swift） | 命令列工具。`main.swift` 參數與 CPU／GPU 選擇，`Batch.swift` 批次，`Progress.swift` 進度條 |

設計決定：
- 只有編碼器在 GPU 執行，整段一次送出。束搜尋每一步都很小又互相依賴，留在 CPU。
- GPU 的矩陣乘法用 MPS，其餘運算是自己的著色器，與 CPU 版逐一對應；改一邊就要改另一邊。
- 著色器放在 Swift 字串裡、執行時編譯，因為 `swift build` 不會編譯 `.metal`。不要改放 Objective-C：舊版 Xcode 16 的 clang 不接受原始字串 `R"..."`。
- 權重只有一份，CPU 與 GPU 共用同一塊記憶體。GPU 執行失敗時，該片段改用 CPU 重算，結束時顯示警告。
- 長音訊分段（`Segments.swift`，只用 CPU、`--jobs` 2 以上）：`Cutter` 邊讀邊用 VAD 找切點，`SegmentQueue` 是動態佇列，`mergeSegments` 依段號合併後才對全文執行 tinypar。切點不可以依賴核心數或每次讀取的長度。目標點固定在 60 秒的倍數；靜音的正中間要落在目標點前後 15 秒內，一樣長時取較早的。
- 分段時每段只用一個核心（`CPU.singleCore`）：自己的 `parallelFor` 看 task-local 變數，Accelerate 用 `BLASSetThreading`（只影響目前的執行緒，macOS 15 起），macOS 14 靠環境變數。
- 切點可能在句子中間：不是最後一段時不補刪節號，下一段開頭要不要大寫在合併時決定。模型本身在開頭輸出的大寫不會改回小寫。
- `--jobs 1` 是原流程，輸出要與加入分段之前逐字相同；分段的輸出與它不必相同，因為模型看到的前後文不同。
- 批次先判斷所有檔案的語言，再依模型分組，每個模型只載入一次。
- int4 / int8 權重在載入時還原成 Float32。
- `AppleBackend` 只在 macOS 建置。Linux 仍可編譯，改用純 Swift 矩陣核心並且只讀 WAV（`FFmpegBackend` 也不建置），只供開發時快速檢查。
- 影片格式以 CI 實測為準：avi（-11829）、mkv 與 webm（-11828）在 macOS 15 的 AVFoundation 打不開，所以改用 FFmpeg（`AudioFile.containers`）；其他格式仍由系統解碼。加格式時要在 `Tests/samples/` 放 `video-*` 樣本，`verify.sh` 會自動核對；樣本是 `jfk.wav` 用 ffmpeg 加上灰色畫面。
- FFmpeg 靜態連結，使用者不必安裝，也不受 Homebrew 版本影響。`Vendor/FFmpeg.xcframework` 由 `scripts/build-ffmpeg.sh` 建置，只含這三種容器與常見聲音編碼；只能用 LGPL 的部分，不要加 `--enable-gpl` 或 `--enable-nonfree`。發佈時 `release.yml` 會附上同版本的原始碼與授權全文，這是 LGPL 的要求。
- 更新 FFmpeg：改腳本內的版本與 SHA-256（先核對 PGP 簽章），刪除 `Vendor/FFmpeg.xcframework` 後推送，CI 會重建並上傳 artifact「ffmpeg」，與 artifact「bin」一起提交。兩份 README 的版本號也要改。
- 中、英等模型是 Zipformer，日、韓、粵語等是 Zapformer，改編碼器時兩種都要測。
- `Lines` 只依標點分行，不限制每行的最大字數，也不斷詞；無法確定是不是句尾時不分行。固定字數的硬換行會切斷句子，妨礙搜尋與複製，已棄用。分段模型的單一換行與空行都輸出成空行。`verify.sh` 用 `--wrap 0`，核對的是分行前的文字。
- 只有部分模型帶句尾判斷（`eou_head`，例如 `en-ru-uk`），改 `Transcriber` 時中文和英文都要測。

## 驗證

```
swift build -c release
swift test -c release -Xswiftc -enable-testing
scripts/verify.sh
TO_TEXT=bin/to-text scripts/verify.sh
```

- `swift test` 比對 GPU 與 CPU 的編碼器輸出；沒有模型或 GPU 時略過這一項。
- `scripts/verify.sh` 用公開樣本核對文字，CPU 與 GPU 都要逐字相同；測 CPU 時也核對長音訊分段。預期輸出中的錯字是模型本身的錯誤。
- `scripts/bench.sh` 比較 `--jobs` 與 `--no-accelerate` 的速度。預設的 4 段加 Accelerate 是暫定值，還沒有在實機上測速。CI 的虛擬 M1（3 核心）轉 334 秒英文的結果：4 段加 `--no-accelerate` 11.4 秒，4 段 16.1 秒，1 段加 `--no-accelerate` 20.5 秒，1 段 30.5 秒；6、8 段與 4 段相近。實機結果相同時，應改以純 Swift 為預設。
- `bin/to-text` 不會自動更新。改了 `Sources/` 之後，下載 CI 的 artifact「bin」（由 `scripts/build-bin.sh` 建置），以可執行權限提交，並等 CI 通過。
- 使用者允許自動建立與合併 PR：最新提交的 CI 全部通過、沒有衝突、沒有未處理的留言時，用 squash 合併。
- 發佈 release：在 GitHub 的 Actions 手動執行「發佈」（`.github/workflows/release.yml`）並輸入版本，例如 `v1.0.0`。兩份 README 的下載指令用到 `to-text-macos-arm64.zip` 這個檔名與其中的 `to-text/` 資料夾，也從 `main` 的 `models/` 下載模型，改動時要一起改。
- CI 只在 GitHub 的 macOS 15 runner（Apple silicon、Xcode 16.0）執行以上全部。它的 GPU 是虛擬的，速度不能代表實機。
- 多個執行緒同時編碼 MPS 矩陣乘法會偶爾算錯（誤差可達 1 以上），所以 `Metal.m` 的 `multiply` 用鎖限制一次編碼一個，不要移除。依據：同一台 macOS 15 runner 上，不加鎖 5 次測試失敗 4 次，加鎖、測試不並行、不用 MPS 都全部通過；每次用全新的暫存記憶體仍會失敗。MPS 內部的確切原因不明，實機與 macOS 26 未測。檢查方法：`swift test -c release -Xswiftc -enable-testing --filter Agree`，要多跑幾次。CI 依使用者要求不測 macOS 26。

要逐步核對數值時，以上游 Rust 版為準：<https://github.com/dkaraush/tinyasr>，commit `c2e03f2`。x86 上要設 `TINYASR_INT8=0` 才是精確浮點模式。
