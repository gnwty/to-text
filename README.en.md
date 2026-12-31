[繁體中文](README.md) | **English**

# to-text

Batch-convert speech in audio and video files to text on your Mac. Everything runs locally, with no network access during conversion.

- Supports more than 70 languages and detects the language of each file
- Point it at a folder to convert all the audio and video inside, including subfolders
- Writes one sentence per line, with a blank line between paragraphs
- Includes the executable and all models, so there is no need to install Xcode or anything else

The program's own messages and `--help` text are in Traditional Chinese. This page explains every option in English.

## Requirements

- A Mac with Apple silicon (M1 or later)
- macOS 15 or later
- About 3 GB of disk space (the models take up about 1.4 GB, and git keeps a second copy)

## Getting started

### 1. Download

Open Terminal and run the command below. It downloads about 1.4 GB, so let it finish.

```bash
git clone --depth 1 https://github.com/gnwty/to-text.git
```

If macOS asks to install the command line developer tools (which include git), you can accept and then run the command again, or [download without git](#download-without-git) instead.

If you only need a few languages, you can [download the executable from Releases](#download-from-releases) and then just the models you need. Chinese plus English is about 80 MB.

### 2. Go to the folder

```bash
cd to-text
```

### 3. Gather your audio or video

Put the files you want to convert in one folder. It can be anywhere and can contain subfolders. The examples below use a folder named `Recordings` inside Music.

### 4. Convert

```bash
bin/to-text ~/Music/Recordings
```

Replace `~/Music/Recordings` with your own folder. To avoid typing the path, type `bin/to-text` and a space, drag the folder from Finder into the Terminal window, and press Return.

Put quotation marks around a path that contains spaces, such as `"/Volumes/USB/Team Meetings"`. Dragging the folder takes care of this for you.

### 5. Find the results

Results go into a `text` folder created inside your folder, with the same file names and subfolders as the originals:

```
Recordings/
├── meeting.m4a
├── interviews/episode1.mp3
└── text/
    ├── meeting.txt
    └── interviews/episode1.txt
```

Press Control-C to stop at any time. Run the same command again to pick up where you left off: files that already have a TXT are skipped. Do the same after adding new files.

## Install system-wide

This step is optional. Once installed, the program runs from any folder, and you can delete the downloaded project folder. Run this in the project folder:

```bash
./install.sh
```

| Location | Contents |
|---|---|
| `/opt/to-text-bin/to-text` | The executable. Installing it asks for an administrator password |
| `~/.to-text/models/` | Models |
| `~/.to-text/config` | Settings file |

To run it by typing just `to-text`, run this command and then reopen Terminal:

```bash
echo 'export PATH="/opt/to-text-bin:$PATH"' >> ~/.zprofile
```

The settings file holds default options, one per line, written as on the command line but with no quotation marks around paths. Lines starting with `#` are ignored. Options on the command line take priority. The file is also read when you run `bin/to-text` inside the project. For example:

```
--lang en
--wrap 0
```

To update, download the new version and run `./install.sh` again. Your settings file is kept, and any models you deleted are added back. To uninstall, delete `/opt/to-text-bin` and `~/.to-text`.

## Common tasks

Set the language, for example when detection gets it wrong (see [Languages](#languages) for codes):

```bash
bin/to-text ~/Music/Recordings --lang en
```

Convert everything again, overwriting existing TXT files:

```bash
bin/to-text ~/Music/Recordings --force
```

Convert a single file and choose where to save it. If you leave out `result.txt`, the TXT is saved next to the original under the same name:

```bash
bin/to-text recording.m4a result.txt
```

## Options

| Option | What it does |
|---|---|
| `--lang CODE` | Uses this language for every file. If omitted, the language of each file is detected |
| `--force` | Converts files that already have a TXT again. Folders only |
| `--wrap N` | Splits sentences wider than N columns into several lines. The default is 80 (a Chinese character counts as 2); `0` turns line breaking off |
| `--compute MODE` | `auto` (default), `cpu`, or `gpu` |
| `--gpu-files N` | In `auto` mode, uses the GPU when at least this many files are waiting. The default is 4 |
| `--jobs N` | On the CPU: number of segments to recognize at once. The default is 4; `1` turns splitting off. See [Long recordings](#long-recordings). On the GPU: number of files to convert at once. The default is 4 |
| `--no-accelerate` | Uses the built-in matrix code on the CPU instead of Apple's Accelerate |
| `--models FOLDER` | Uses models from another location. The default is `models` in this project, or `~/.to-text/models` if there is none |
| `--help` | Shows help |

## Supported formats

- Audio: mp3, m4a, m4b, aac, aif, aiff, aifc, caf, flac, au, amr, ac3, wav
- Video: mp4, mov, m4v, 3gp, 3g2, ts, mts, m2ts, mpg, mpeg, mkv, webm, avi

For video, only speech is recognized; on-screen subtitles are not read. If there are several audio tracks, the one a player would play by default is used.

If files in the same folder differ only by extension (`a.wav`, `a.mp3`), the output keeps the extension: `a.wav.txt`, `a.mp3.txt`.

## Languages

Each file is recognized in one language only. Model names below omit `.tzf.gz`.

| Model | `--lang` codes |
|---|---|
| `zh` | `zh-Hant` (Traditional Chinese), `zh-Hans` (Simplified Chinese) |
| `yue` | `yue` (Cantonese) |
| `en-ru-uk` | `en` (English), `ru` (Russian), `uk` (Ukrainian) |
| `ja` | `ja` (Japanese) |
| `ko` | `ko` (Korean) |
| `en-es-it-pt` | `es` (Spanish), `it` (Italian), `pt` (Portuguese), `en` |
| `fr-de` | `fr` (French), `de` (German) |
| `vi` | `vi` (Vietnamese) |
| `id-ms` | `id` (Indonesian), `ms` (Malay) |
| `th-lo` | `th` (Thai), `lo` (Lao) |
| `hi-mr-ur` | `hi` (Hindi), `mr` (Marathi), `ur` (Urdu) |
| `ar` | `ar` (Arabic) |
| `tr-az` | `tr` (Turkish), `az` (Azerbaijani) |
| `pl-cs-sk` | `pl` (Polish), `cs` (Czech), `sk` (Slovak) |
| `nl-sv-no-da-is-af` | `nl` (Dutch), `sv` (Swedish), `no` (Norwegian), `da` (Danish), `is` (Icelandic), `af` (Afrikaans) |

The other models are named after their language codes: `am`, `be`, `bg-sr-hr-bs-sl-mk`, `bn`, `el`, `en-fa`, `en-km`, `fa`, `gu-bn-pa-si-or-as`, `he`, `hu-fi-et`, `ka-hy`, `kk-ky`, `ku`, `lt-lv`, `mn`, `my`, `ro-sq`, `ta-te-kn-ml`, `tg`, `tk`, `tt-ba`, `uz`.

You can delete languages you don't need from `models/`. Detection then chooses only among the ones that remain. Three files are not tied to a language:

| File | Purpose |
|---|---|
| `silero_vad.onnx.gz` | Voice activity detection. Required |
| `tinylid.bin.gz` | Language detection. Without it, you must always pass `--lang` |
| `tinypar.tpar.gz` | Splits long text into paragraphs. Optional |

To download deleted models again, run `scripts/download-models.sh` with their names:

```bash
scripts/download-models.sh yue ja
```

## Line breaks

- Sentences are determined by the recognized punctuation, so a punctuation error also affects the line breaks.
- Very short sentences (such as "OK.") share a line with their neighbors.
- A sentence wider than the `--wrap` setting is split after commas, semicolons, and similar marks into lines of similar length. Long sentences without punctuation are not split.

## Long recordings

On the CPU, audio of 90 seconds or longer is split into segments that several cores recognize at the same time. The results are then joined in order:

- There is one cut about every 60 seconds, in the exact middle of the longest silence within 15 seconds of that point. If no silence there lasts at least 0.3 seconds, no cut is made.
- Cuts depend only on the audio, so every `--jobs` value of 2 or more gives the same result.
- If any segment fails, the whole file fails. You never get a TXT with parts missing.

`--jobs 1` doesn't split and works through the file from start to finish. Recognition takes the surrounding speech into account, so its result can differ from the split one in a few words, punctuation marks, and capital letters.

To find the fastest settings for your Mac, [build from source](#building-from-source) and run this with a recording of 10 minutes or longer:

```bash
scripts/bench.sh ~/Music/Recordings/meeting.m4a en
```

## CPU or GPU

By default, the GPU is used when at least 4 files are waiting, and the CPU otherwise. Passing `--no-accelerate` or a `--jobs` value of 2 or more always uses the CPU. That number is based on how many files are processed at once, not on a measured break-even point. To see which is faster on your Mac, run the same files both ways and compare the speed on the last line of output (倍速 means "times real time"). This overwrites existing TXT files.

```bash
bin/to-text ~/Music/Recordings --compute cpu --force
```

```bash
bin/to-text ~/Music/Recordings --compute gpu --force
```

## Download without git

1. Download the [ZIP](https://github.com/gnwty/to-text/archive/refs/heads/main.zip) and unzip it to get the `to-text-main` folder.
2. In Terminal, type `cd` and a space, drag `to-text-main` into the window, and press Return.
3. The executable is not notarized by Apple, so macOS blocks it when it is downloaded with a browser. Run this command once to unblock it:

   ```bash
   xattr -d com.apple.quarantine bin/to-text
   ```

4. Continue from [step 3](#3-gather-your-audio-or-video).

## Download from Releases

`to-text-macos-arm64.zip` on the [Releases](https://github.com/gnwty/to-text/releases/latest) page contains only the executable, so you download the models separately. You don't need `ffmpeg-*.tar.xz` on the same page, which is the FFmpeg source code.

1. In Terminal, download and unzip the executable to get the `to-text` folder:

   ```bash
   curl -fLO https://github.com/gnwty/to-text/releases/latest/download/to-text-macos-arm64.zip
   unzip -o to-text-macos-arm64.zip
   cd to-text
   ```

2. Download the models. This command gets English (with Russian and Ukrainian) and Chinese:

   ```bash
   curl -fL --create-dirs --output-dir models --remote-name-all "https://github.com/gnwty/to-text/raw/main/models/{silero_vad.onnx,tinylid.bin,tinypar.tpar,en-ru-uk.tzf,zh.tzf}.gz"
   ```

   For other languages, replace `en-ru-uk.tzf,zh.tzf` with model names from [Languages](#languages). Add `.tzf` to each one and separate them with commas, without spaces. Detection chooses only among the languages you have downloaded.

3. Start converting. The executable is directly in this folder, so use `./to-text` wherever this page says `bin/to-text`:

   ```bash
   ./to-text ~/Music/Recordings
   ```

If you download the ZIP with a browser instead, macOS blocks the executable. Run `xattr -d com.apple.quarantine to-text` once in the `to-text` folder to unblock it.

To update, go back to the parent folder and repeat step 1. The models you downloaded are kept. This download doesn't include `install.sh`; to [install system-wide](#install-system-wide), download the full project.

## Troubleshooting

| Problem | Solution |
|---|---|
| macOS says it can't open the program or verify the developer | Run the command in step 3 of "Download without git", or see [Download from Releases](#download-from-releases) if you got it there |
| `no such file or directory: bin/to-text` | You are not in the project folder. Go there with `cd` first |
| 找不到模型資料夾 (models folder not found) | Keep the executable inside the project, install it with `./install.sh`, or pass `--models`. If you downloaded from Releases, [download the models](#download-from-releases) too |
| The wrong language was detected | Set the language with `--lang` |
| A file was skipped | It already has a TXT. Add `--force` to convert it again |
| You suspect a GPU result is wrong | Run again with `--compute cpu --force` and compare |

## Project layout

```
to-text/
├── install.sh System-wide installer
├── bin/       Executable
├── models/    Models
├── Sources/   Source code
├── Tests/     Tests and samples
├── Vendor/    FFmpeg library
└── scripts/   Build, model download, verification, and benchmark
```

## Building from source

You don't need this for normal use. It requires Swift 6.0 or later (Xcode 16 or the matching command line tools) and macOS 14 or later.

```bash
swift build -c release
```

The executable is at `.build/release/to-text`.

## Licenses

The full license for each piece of reused code and each model is in its own directory:

| Source | Used for | License |
|---|---|---|
| [dkaraush/tinyasr](https://github.com/dkaraush/tinyasr) commit `c2e03f2` | Inference code, modified and rewritten in Swift | [Apache-2.0](Sources/TinyASR/LICENSE) |
| [TelegramMessenger/TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) revision `0b8ad96` | The models in `models/`, unmodified | [Apache-2.0](models/LICENSE) |
| [Silero VAD](https://github.com/snakers4/silero-vad) | The voice activity detection model among them | [MIT](models/LICENSE.silero-vad) |
| [FFmpeg](https://ffmpeg.org) 8.1.4 | Reading mkv, webm, and avi; statically linked into the executable | [LGPL 2.1 or later](Vendor/COPYING.LGPLv2.1) |

The FFmpeg source is unmodified. Run `scripts/build-ffmpeg.sh source` to download and verify it. To use your own build, change the settings in that script, run it, and build the project again.
