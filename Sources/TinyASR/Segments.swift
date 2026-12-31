import Foundation

// 長音訊分段平行辨識：Cutter 找切點 -> 各段各用一個 Transcriber -> 依段號合併 -> 對全文分段（tinypar）。
// 切點只由音訊決定，所以不論同時辨識幾段，結果都相同。

/// 在靜音正中間切開長音訊。各段首尾相接，不重疊也不遺漏。
struct Cutter {
    static let rate = 16000
    /// 短於這個長度不切
    static let shortest = 90 * rate
    /// 目標點的間隔，以及在目標點前後多遠內找靜音
    static let spacing = 60 * rate, reach = 15 * rate
    /// 最短可以切開的靜音
    static let silence = 3 * rate / 10

    struct Segment {
        /// 在整個檔案中的起點（樣本）
        let start: Int
        let audio: [Float]
    }

    private let voiced: (ArraySlice<Float>) -> Bool
    private var audio: [Float] = [], base = 0 // audio 從 base 開始，也就是上一個切點
    private var heard = 0 // 語音偵測的進度
    private var quiet: Int? // 目前這段靜音的起點
    private var target = Cutter.spacing
    private var best: (cut: Int, length: Int)?

    /// voiced：依序傳入每 512 個樣本，回傳是不是語音
    init(voiced: @escaping (ArraySlice<Float>) -> Bool) { self.voiced = voiced }

    /// 與 Transcriber 相同的語音判斷
    init(_ m: Models) {
        var state = VADState(), on = false
        self.init { x in
            let p = m.vad(&state, x)
            on = p > m.asr.vadOn || on && p > m.asr.vadOff
            return on
        }
    }

    /// 送入聲音，回傳已經確定的段落。
    mutating func push(_ pcm: [Float]) -> [Segment] {
        audio += pcm
        if base + audio.count < Cutter.shortest { return [] } // 可能不必切，先不做語音偵測
        var out: [Segment] = []
        while heard + VAD.chunk <= base + audio.count {
            let o = heard - base
            if voiced(audio[o..<(o + VAD.chunk)]) {
                if let q = quiet { consider(q, heard) }
                quiet = nil
            } else if quiet == nil {
                quiet = heard
            }
            heard += VAD.chunk
            settle(&out)
        }
        return out
    }

    /// 聲音已全部送入，回傳剩下的段落。
    mutating func finish() -> [Segment] {
        var out: [Segment] = []
        if base + audio.count >= Cutter.shortest {
            if let q = quiet { consider(q, base + audio.count) }
            quiet = nil
            cut(&out)
        }
        out.append(Segment(start: base, audio: audio))
        audio = []
        return out
    }

    /// 一段完整的靜音 a..<b：正中間落在目標點附近，而且是其中最長的，就是切點；一樣長時取較早的。
    private mutating func consider(_ a: Int, _ b: Int) {
        let middle = (a + b) / 2
        while middle >= target + Cutter.reach { target += Cutter.spacing; best = nil } // 長靜音可能跨過好幾個目標點
        if b - a >= Cutter.silence, middle >= target - Cutter.reach, b - a > best?.length ?? 0 { best = (middle, b - a) }
    }

    /// 之後的靜音都不可能落在這個目標點附近時，才決定切點。
    private mutating func settle(_ out: inout [Segment]) {
        while ((quiet ?? heard) + heard) / 2 >= target + Cutter.reach {
            cut(&out)
            target += Cutter.spacing
        }
    }

    private mutating func cut(_ out: inout [Segment]) {
        guard let b = best else { return } // 沒有夠長的靜音：不切，與下一段合併
        out.append(Segment(start: base, audio: Array(audio[..<(b.cut - base)])))
        audio.removeFirst(b.cut - base)
        base = b.cut
        best = nil
    }
}

/// 一段的辨識結果，時間從該段起點算起。
struct SegmentText {
    /// 該段起點（秒）
    var start: Double
    /// Transcriber 依序輸出的片段
    var pieces: [[Word]]
    /// 最後一句是否已經結束；切點可能在句子中間
    var ended: Bool
}

/// 依序合併各段，再對全文分段。
func mergeSegments(_ parts: [SegmentText], _ paragraphs: ParagraphModel?, _ code: String) -> [Word] {
    var pieces: [[Word]] = [], ended = true
    for p in parts {
        let spoken = p.pieces.filter { !$0.isEmpty }
        if spoken.isEmpty { continue }
        for (i, piece) in spoken.enumerated() {
            var ws = piece
            for k in ws.indices { ws[k].start += p.start; ws[k].end += p.start }
            if i == 0, ended { ws[0].text = String(String.UnicodeScalarView(capitalized(Text(ws[0].text.unicodeScalars)))) }
            pieces.append(ws)
        }
        ended = p.ended
    }
    guard let paragraphs else { return pieces.flatMap { $0 } }
    var state = ParagraphState()
    return pieces.indices.flatMap { i in
        let after = pieces[(i + 1)..<min(i + 5, pieces.count)].flatMap { $0 } // 與 Transcriber 相同，最多看 4 個後續片段
        return state.format(paragraphs, pieces[i], lookahead: ParagraphState.sentences(after), code)
    }
}

/// 以動態佇列同時辨識多個檔案的各個段落：每個執行緒做完一段就領下一段。只用 CPU。
/// 任何一段失敗，整個檔案就算失敗。
public final class SegmentQueue: @unchecked Sendable {
    /// 一個檔案的回報；可能從任何執行緒呼叫。
    public struct Events: Sendable {
        public var begin: @Sendable (Int) -> Void
        /// 已辨識的秒數
        public var progress: @Sendable (Int, Double) -> Void
        public var end: @Sendable (Int, Result<[Word], any Error>) -> Void

        public init(begin: @escaping @Sendable (Int) -> Void, progress: @escaping @Sendable (Int, Double) -> Void,
                    end: @escaping @Sendable (Int, Result<[Word], any Error>) -> Void) {
            (self.begin, self.progress, self.end) = (begin, progress, end)
        }
    }

    typealias Recognize = @Sendable (_ file: Int, _ s: Cutter.Segment, _ last: Bool, _ progress: @escaping (Double) -> Void) throws -> SegmentText

    private struct Task { let file: Int, index: Int, segment: Cutter.Segment, last: Bool }
    private final class File {
        var texts: [Int: SegmentText] = [:], seconds: [Int: Double] = [:]
        var count = 0, running = 0, read = false, error: (any Error)?
    }

    private let files: Int, workers: Int, events: Events
    private let open: @Sendable (Int) throws -> any AudioSource, cutter: @Sendable () -> Cutter
    private let recognize: Recognize, merge: @Sendable (Int, [SegmentText]) -> [Word]

    private let lock = NSCondition()
    // 以下由 lock 保護
    private var ready: [Task] = [], active: [Int: File] = [:]
    private var reading = false, nextFile = 0
    // 只由正在讀取的那個執行緒使用
    private var source: (file: Int, audio: any AudioSource, cutter: Cutter, held: Cutter.Segment?)?

    init(files: Int, workers: Int, events: Events, open: @escaping @Sendable (Int) throws -> any AudioSource, cutter: @escaping @Sendable () -> Cutter,
         recognize: @escaping Recognize, merge: @escaping @Sendable (Int, [SegmentText]) -> [Word]) {
        (self.files, self.workers, self.events, self.open) = (files, workers, events, open)
        (self.cutter, self.recognize, self.merge) = (cutter, recognize, merge)
    }

    /// inputs：檔案與它的語言。模型由所有段落共用。
    public convenience init(_ inputs: [(url: URL, language: String)], _ models: Models, workers: Int, events: Events) {
        self.init(files: inputs.count, workers: workers, events: events, open: { try AudioFile.open(inputs[$0].url) }, cutter: { Cutter(models) },
                  recognize: { file, s, last, progress in
                      let t = try Transcriber(models, language: inputs[file].language, segment: (first: s.start == 0, last: last))
                      t.onProgress = progress
                      t.push(s.audio)
                      t.finish()
                      var pieces: [[Word]] = []
                      while let ws = t.next() { pieces.append(ws) }
                      return SegmentText(start: Double(s.start) / Double(Cutter.rate), pieces: pieces, ended: t.sentenceEnded)
                  },
                  merge: { mergeSegments($1, models.paragraphs, inputs[$0].language) })
    }

    /// 執行到所有檔案都完成。段落之間已經平行，所以每一段只用一個核心。
    public func run() {
        DispatchQueue.concurrentPerform(iterations: workers) { _ in
            CPU.singleCore {
                while true {
                    #if canImport(ObjectiveC)
                    if !autoreleasepool(invoking: step) { return }
                    #else
                    if !step() { return }
                    #endif
                }
            }
        }
    }

    /// 領取並完成一項工作；全部做完時回傳 false。
    private func step() -> Bool {
        lock.lock()
        while true {
            let more = nextFile < files || source != nil
            // 備妥的段落不夠時先讀取，夠了就先辨識，長檔案才不會整個留在記憶體
            if !reading, more, ready.count < workers {
                reading = true
                lock.unlock()
                read()
                return true
            }
            if !ready.isEmpty {
                let t = ready.removeFirst()
                active[t.file]!.running += 1
                lock.unlock()
                transcribe(t)
                return true
            }
            if !reading, !more {
                lock.unlock()
                return false
            }
            lock.wait()
        }
    }

    /// 讀取一小段聲音，切好的段落放進佇列。
    private func read() {
        var file = source?.file ?? 0
        do {
            if source == nil {
                file = lock.withLock { defer { nextFile += 1 }; active[nextFile] = File(); return nextFile }
                events.begin(file)
                source = (file, try open(file), cutter(), nil)
            }
            let failed = lock.withLock { active[file]!.error != nil }
            let pcm = failed ? nil : try source!.audio.next()
            // 多留一段，才知道哪一段是最後一段
            var found = (source!.held.map { [$0] } ?? []) + (pcm.map { source!.cutter.push($0) } ?? source!.cutter.finish())
            source!.held = pcm == nil ? nil : found.popLast()
            if pcm == nil { source = nil }
            finish(file) { f in
                for (i, s) in found.enumerated() {
                    ready.append(Task(file: file, index: f.count, segment: s, last: pcm == nil && i == found.count - 1))
                    f.count += 1
                }
                f.read = pcm == nil
                reading = false
            }
        } catch {
            source = nil
            finish(file) { f in
                (f.error, f.read) = (f.error ?? error, true)
                reading = false
            }
        }
    }

    private func transcribe(_ t: Task) {
        do {
            let text = try recognize(t.file, t.segment, t.last) { s in
                let total = self.lock.withLock {
                    let f = self.active[t.file]!
                    f.seconds[t.index] = s
                    return f.seconds.values.reduce(0, +)
                }
                self.events.progress(t.file, total)
            }
            finish(t.file) { f in
                f.running -= 1
                f.texts[t.index] = text
            }
        } catch {
            finish(t.file) { f in
                f.running -= 1
                f.error = f.error ?? error
            }
        }
    }

    /// 更新狀態；這個檔案的工作都結束時，合併並回報。
    private func finish(_ file: Int, _ update: (File) -> Void) {
        lock.lock()
        let f = active[file]!
        update(f)
        if f.error != nil { ready.removeAll { $0.file == file } } // 不必再辨識其餘段落
        let done = f.read && f.running == 0 && !ready.contains { $0.file == file }
        if done { active[file] = nil }
        lock.broadcast()
        lock.unlock()
        if !done { return }
        if let e = f.error { events.end(file, .failure(e)); return }
        events.end(file, .success(merge(file, (0..<f.count).map { f.texts[$0]! })))
    }
}
