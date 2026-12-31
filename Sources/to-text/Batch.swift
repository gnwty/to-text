import Foundation
import TinyASR

struct Job: Sendable {
    let id: Int, name: String, input: URL, output: URL
}

/// 轉換一批檔案：先判斷各檔語言，再依模型分組，每個模型只載入一次。
final class Batch: Sendable {
    private let folder: ModelFolder, vad: VoiceActivity, language: String?, lid: LanguageID?
    private let compute: Compute, workers: Int, wrap: Int

    init(_ models: URL, language: String?, compute: Compute, workers: Int, wrap: Int) throws {
        folder = try ModelFolder(models)
        vad = try folder.loadVAD()
        // 設定有問題就在開始前停下，不要每個檔案各報一次錯
        if let language {
            guard let code = folder.resolve(language) else {
                throw Failure(description: "資料夾內沒有語言 \(language) 的模型。可用：\(folder.languages.joined(separator: " "))")
            }
            (self.language, lid) = (code, nil)
        } else {
            (self.language, lid) = (nil, try folder.loadLanguageID(vad))
        }
        (self.compute, self.workers, self.wrap) = (compute, workers, wrap)
    }

    struct Result: Sendable {
        var converted = 0.0 // 成功的音訊秒數
        var failed = 0
    }

    func run(_ jobs: [Job]) throws -> Result {
        let result = Locked(Result())
        let seconds = jobs.map { (try? AudioFile.open($0.input).duration) ?? 0 }
        let bar = Progress(seconds: seconds.reduce(0, +), count: jobs.count)

        // 執行一個步驟；出錯只影響這個檔案
        @Sendable func attempt(_ k: Int, _ body: () throws -> String) {
            let job = jobs[k], start = Date()
            bar.begin(job.id, job.name, seconds: seconds[k])
            do {
                let note = try body()
                result.with { $0.converted += seconds[k] }
                bar.end(job.id, "\(job.name)：\(note)，\(String(format: "%.1f", Date().timeIntervalSince(start))) 秒")
            } catch {
                result.with { $0.failed += 1 }
                bar.end(job.id, "\(job.name)：失敗，\(error)")
            }
        }

        // 1. 語言
        let codes = Locked([String?](repeating: language, count: jobs.count))
        if let lid {
            if jobs.count > 1 { log("判斷 \(jobs.count) 個檔案的語言 ...") }
            each(jobs.count) { k in
                do {
                    let audio = try AudioFile.open(jobs[k].input)
                    while let pcm = try audio.next() {
                        guard let code = lid.detect(pcm, candidates: self.folder.languages)?.code else { continue }
                        codes.with { $0[k] = code }
                        return
                    }
                    attempt(k) {
                        try self.write("", jobs[k].output)
                        return "沒有偵測到語音，輸出為空檔"
                    }
                } catch {
                    attempt(k) { throw error }
                }
            }
        }

        // 2. 依模型分組，維持檔案原本的順序
        var groups: [(pack: String, items: [(job: Int, code: String)])] = []
        for (k, code) in codes.value.enumerated() {
            guard let code, let pack = folder.pack(for: code) else { continue }
            if let g = groups.firstIndex(where: { $0.pack == pack }) { groups[g].items.append((k, code)) } else { groups.append((pack, [(k, code)])) }
        }
        for g in groups {
            let models = try folder.loadModels(g.items[0].code, vad, compute: compute)
            each(g.items.count) { i in
                let (k, code) = g.items[i]
                attempt(k) {
                    let text = try self.transcribe(jobs[k].input, models, code) { bar.update(jobs[k].id, $0) }
                    try self.write(text, jobs[k].output)
                    return text.isEmpty ? "\(code)，沒有辨識出文字，輸出為空檔" : code
                }
            }
        }
        return result.value
    }

    /// 由 workers 個執行緒依序領取工作
    private func each(_ count: Int, _ body: @escaping @Sendable (Int) -> Void) {
        let next = Locked(0)
        DispatchQueue.concurrentPerform(iterations: min(workers, count)) { _ in
            while true {
                let k = next.with { n in defer { n += 1 }; return n }
                if k >= count { return }
                #if canImport(ObjectiveC)
                autoreleasepool { body(k) }
                #else
                body(k)
                #endif
            }
        }
    }

    private func transcribe(_ input: URL, _ models: Models, _ code: String, _ progress: @escaping (Double) -> Void) throws -> String {
        let audio = try AudioFile.open(input), t = try Transcriber(models, language: code)
        t.onProgress = progress
        var text = ""
        func drain() {
            while let ws = t.next() {
                for w in ws {
                    if !w.join, !text.isEmpty, !text.hasSuffix("\n") { text += " " }
                    text += w.text
                }
            }
        }
        while let pcm = try audio.next() { t.push(pcm); drain() }
        t.finish()
        drain()
        text = text.trimmingCharacters(in: .whitespacesAndNewlines)
        return wrap == 0 ? text : Lines.format(text, width: wrap)
    }

    private func write(_ text: String, _ output: URL) throws {
        do {
            try FileManager.default.createDirectory(at: output.deletingLastPathComponent(), withIntermediateDirectories: true)
            try (text.isEmpty ? "" : text + "\n").write(to: output, atomically: true, encoding: .utf8)
        } catch { throw Failure(description: "無法寫入 \(output.path)") }
    }
}

/// 以鎖保護的值
final class Locked<T: Sendable>: @unchecked Sendable {
    private let lock = NSLock()
    private var stored: T
    init(_ v: T) { stored = v }
    var value: T { lock.withLock { stored } }
    func with<R>(_ body: (inout T) -> R) -> R { lock.withLock { body(&stored) } }
}
