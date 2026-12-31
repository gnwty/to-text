import Foundation
import TinyASR

let usage = """
批次: to-text <資料夾> [選項]              轉換資料夾內所有音訊與影片（含子資料夾），存到該資料夾內的 text
單檔: to-text <音訊或影片> [輸出.txt] [選項]

  --lang 代碼     zh-Hant 繁中、zh-Hans 簡中、yue 粵語、en、ja、ko ...；省略時每個檔案各自判斷（需要 tinylid.bin.gz）
  --force         批次時重新轉換已有 TXT 的檔案（預設略過）
  --compute 方式  auto（預設）、cpu（Accelerate）、gpu（Metal）
                  auto 依待轉換的檔案數決定：達到 --gpu-files 用 GPU，否則用 CPU；
                  指定 2 以上的 --jobs 或 --no-accelerate 時一律用 CPU
  --gpu-files N   auto 改用 GPU 的最少檔案數，預設 \(Options.gpuFiles)
  --jobs N        CPU：同時辨識幾段，預設 \(Options.cpuJobs)。90 秒以上的音訊約每 60 秒在靜音處切開；1 為不切段
                  GPU：同時轉換幾個檔案，預設 \(Options.gpuJobs)
  --no-accelerate CPU 改用內建的矩陣運算，不用 Accelerate
  --wrap N        一句一行；句子超過 N 個半形字寬（漢字算 2）時在標點後分行，預設 \(Lines.width)。0 為不分行，只保留分段
  --models 資料夾  預設為專案內的 models，沒有時用 ~/.to-text/models；也可設定環境變數 TINYASR_MODELS

設定檔 ~/.to-text/config 可以存放預設選項，一行一個，例如 --lang zh-Hant；命令列的選項優先
"""

struct Failure: Error, CustomStringConvertible { let description: String }

func log(_ s: String) { FileHandle.standardError.write(Data((s + "\n").utf8)) }

func fileURL(_ s: String) -> URL { URL(fileURLWithPath: NSString(string: s).expandingTildeInPath) }

func exists(_ u: URL) -> Bool { FileManager.default.fileExists(atPath: u.path) }

func isFolder(_ u: URL) -> Bool {
    var dir: ObjCBool = false
    return FileManager.default.fileExists(atPath: u.path, isDirectory: &dir) && dir.boolValue
}

struct Options {
    /// GPU 模式同時轉換的檔案數：一個檔案在 GPU 編碼時，其他檔案可以在 CPU 做語音偵測與解碼。
    static let gpuJobs = 4
    /// CPU 模式同時辨識的段數
    static let cpuJobs = 4
    /// 檔案數足以排滿上面的工作時才用 GPU
    static let gpuFiles = gpuJobs

    var files: [String] = [], language: String?, force = false
    var models: URL
    var compute: Compute?, gpuFiles = Options.gpuFiles, jobs: Int?, accelerate = true
    /// 句子超過這個寬度才分成多行，0 為不分行
    var wrap = Lines.width

    /// install.sh 安裝模型與設定檔的位置
    private static let home = fileURL(ProcessInfo.processInfo.environment["HOME"] ?? "~").appendingPathComponent(".to-text")

    /// 有 models 的資料夾：依序是目前目錄、執行檔的上層、~/.to-text；都沒有時取有 Package.swift 的，最後才是目前目錄。
    private static func project() -> URL {
        let here = fileURL(FileManager.default.currentDirectoryPath)
        var places = [here]
        if var u = Bundle.main.executableURL?.resolvingSymlinksInPath() {
            while u.path != "/", places.count < 8 {
                u.deleteLastPathComponent()
                places.append(u)
            }
        }
        func first(_ places: [URL], _ names: [String]) -> URL? { places.first { p in names.contains { exists(p.appendingPathComponent($0)) } } }
        return first(places + [home], ["models/silero_vad.onnx.gz", "models/silero_vad.onnx"]) ?? first(places, ["Package.swift"]) ?? here
    }

    /// 設定檔的選項，一行一個，選項與內容以空白分隔；沒有設定檔時是空的
    private static func config(_ file: URL) throws -> [String] {
        guard exists(file) else { return [] }
        guard let text = try? String(contentsOf: file, encoding: .utf8) else { throw Failure(description: "無法讀取") }
        var arguments: [String] = []
        for line in text.split(whereSeparator: \.isNewline).map({ $0.trimmingCharacters(in: .whitespaces) }) where !line.isEmpty && !line.hasPrefix("#") {
            guard line.hasPrefix("--") else { throw Failure(description: "每行要以 -- 開頭：\(line)") }
            let parts = line.split(maxSplits: 1, whereSeparator: \.isWhitespace)
            arguments += parts.map { $0.trimmingCharacters(in: .whitespaces) }
        }
        return arguments
    }

    init(_ arguments: [String]) throws {
        models = ProcessInfo.processInfo.environment["TINYASR_MODELS"].map(fileURL) ?? Options.project().appendingPathComponent("models")
        let file = Options.home.appendingPathComponent("config")
        do { try parse(Options.config(file)) } catch { throw Failure(description: "設定檔 \(file.path)：\(error)") }
        guard files.isEmpty else { throw Failure(description: "設定檔 \(file.path) 有多餘的內容：\(files.joined(separator: " "))") }
        try parse(arguments) // 後讀的優先
    }

    private mutating func parse(_ arguments: [String]) throws {
        var args = arguments[...]
        func value(_ a: String) throws -> String {
            guard let v = args.popFirst() else { throw Failure(description: "\(a) 缺少內容") }
            return v
        }
        func number(_ a: String, from low: Int = 1) throws -> Int {
            guard let n = Int(try value(a)), (low...1_000_000).contains(n) else { throw Failure(description: "\(a) 需要 \(low) 以上的整數") }
            return n
        }
        while let a = args.popFirst() {
            switch a {
            case "--force": force = true
            case "--no-accelerate": accelerate = false
            case "--lang": language = try value(a)
            case "--models": models = fileURL(try value(a))
            case "--gpu-files": gpuFiles = try number(a)
            case "--jobs": jobs = try number(a)
            case "--wrap": wrap = try number(a, from: 0)
            case "--compute":
                switch try value(a) {
                case "auto": compute = nil
                case "cpu": compute = .cpu
                case "gpu": compute = .gpu
                default: throw Failure(description: "--compute 只能是 auto、cpu 或 gpu")
                }
            case _ where a.hasPrefix("--"): throw Failure(description: "不認得的選項 \(a)\n\n\(usage)")
            default: files.append(a)
            }
        }
    }
}

/// 資料夾內要轉換的檔案，輸出到其中的 text 資料夾
func findJobs(_ folder: URL, force: Bool) throws -> [Job] {
    let text = folder.appendingPathComponent("text")
    guard let all = FileManager.default.enumerator(atPath: folder.resolvingSymlinksInPath().path) else { throw Failure(description: "無法讀取 \(folder.path)") }
    var names: [String] = [], others: [String] = []
    while let p = all.nextObject() as? String {
        if p.split(separator: "/").contains(where: { $0.hasPrefix(".") }) || isFolder(folder.appendingPathComponent(p)) { continue }
        if AudioFile.extensions.contains((p as NSString).pathExtension.lowercased()) {
            names.append(p)
        } else if !p.lowercased().hasPrefix("text/") { // 先前的輸出不算不支援的檔案
            others.append(p)
        }
    }
    names.sort { $0.localizedStandardCompare($1) == .orderedAscending }
    if !others.isEmpty { log("略過 \(others.count) 個不支援的檔案：\(others.sorted().prefix(5).joined(separator: "、"))\(others.count > 5 ? " ..." : "")") }
    if names.isEmpty { throw Failure(description: "\(folder.path) 內沒有可轉換的音訊或影片") }

    // 只有副檔名不同的檔案（a.wav、a.mp3）保留副檔名，避免寫到同一個 TXT
    func stem(_ p: String) -> String { (p as NSString).deletingPathExtension }
    let same = Dictionary(grouping: names) { stem($0).lowercased() }
    let jobs = names.enumerated().map { i, p in
        let out = same[stem(p).lowercased()]!.count > 1 ? p : stem(p)
        return Job(id: i, name: p, input: folder.appendingPathComponent(p), output: text.appendingPathComponent(out + ".txt"))
    }
    let todo = force ? jobs : jobs.filter { !exists($0.output) }
    if todo.count < jobs.count { log("略過 \(jobs.count - todo.count) 個已有 TXT 的檔案（要重新轉換請加 --force）") }
    if !todo.isEmpty { // 先確認能寫入，不要轉換完才失敗
        do { try FileManager.default.createDirectory(at: text, withIntermediateDirectories: true) } catch {
            throw Failure(description: "無法建立 \(text.path)，請確認資料夾可以寫入")
        }
    }
    return todo
}

func singleJob(_ o: Options) throws -> Job {
    guard o.files.count <= 2, !o.force else { throw Failure(description: usage) }
    let input = fileURL(o.files[0])
    let output = o.files.count == 2 ? fileURL(o.files[1]) : input.deletingPathExtension().appendingPathExtension("txt")
    guard output.standardizedFileURL != input.standardizedFileURL else { throw Failure(description: "輸出檔不能與輸入檔相同") }
    _ = try AudioFile.open(input) // 先確認輸入可讀，再載入模型
    return Job(id: 0, name: input.lastPathComponent, input: input, output: output)
}

/// 回傳是否全部成功。
func run() throws -> Bool {
    let arguments = Array(CommandLine.arguments.dropFirst())
    if arguments.contains("-h") || arguments.contains("--help") { print(usage); return true }
    let o = try Options(arguments)
    guard let first = o.files.first.map(fileURL) else { throw Failure(description: "請指定存放音訊或影片的資料夾\n\n\(usage)") }
    let batch = isFolder(first)
    if batch, o.files.count > 1 { throw Failure(description: "一次只能指定一個資料夾，結果固定存到其中的 text") }
    if !batch, !exists(first) { throw Failure(description: "找不到 \(first.path)") }
    let jobs = try batch ? findJobs(first, force: o.force) : [singleJob(o)]
    if jobs.isEmpty { return true }

    let wantsCPU = o.jobs ?? 1 > 1 || !o.accelerate // 分段平行辨識只用 CPU
    let compute = o.compute ?? (!wantsCPU && jobs.count >= o.gpuFiles && Compute.gpuName != nil ? .gpu : .cpu)
    let workers = o.jobs ?? (compute == .gpu ? Options.gpuJobs : Options.cpuJobs)
    #if canImport(Accelerate)
    CPU.usesAccelerate = o.accelerate
    // macOS 14 只能這樣讓 Accelerate 用單一核心，而且要在第一次使用之前
    if compute == .cpu, workers > 1 { setenv("VECLIB_MAXIMUM_THREADS", "1", 1) }
    #endif
    let engine: String
    switch compute {
    case .gpu: engine = "GPU Metal（\(Compute.gpuName ?? "無")）"
    #if canImport(Accelerate)
    case .cpu: engine = o.accelerate ? "CPU Accelerate" : "CPU 純 Swift"
    #else
    case .cpu: engine = "CPU 純 Swift"
    #endif
    }
    log("待轉換 \(jobs.count) 個檔案，使用 \(engine)，" + (compute == .cpu && workers > 1 ? "同時辨識 \(workers) 段" : "同時處理 \(min(workers, jobs.count)) 個"))

    let start = Date()
    let r = try Batch(o.models, language: o.language, compute: compute, workers: workers, wrap: o.wrap).run(jobs)
    let spent = Date().timeIntervalSince(start)
    if compute == .gpu, let e = Compute.gpuError { log("注意：GPU 曾執行失敗，失敗的片段已改用 CPU 重算（\(e)）") }
    log("完成 \(jobs.count - r.failed) 個，失敗 \(r.failed) 個。輸出位置：\((batch ? first.appendingPathComponent("text") : jobs[0].output).path)")
    log(String(format: "長度 %.0f 秒，耗時 %.1f 秒（%.1f 倍速，含載入模型）", r.converted, spent, r.converted / max(spent, 0.001)))
    return r.failed == 0
}

do { exit(try run() ? 0 : 1) } catch { log("\(error)"); exit(1) }
