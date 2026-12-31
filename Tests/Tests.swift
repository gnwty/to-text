#if canImport(AppleBackend)
import AppleBackend
#endif
import Foundation
import Testing
@testable import TinyASR

/// 固定種子的雜訊
private struct Noise {
    var s: UInt64 = 1
    mutating func next() -> Float {
        s = s &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        return Float(s >> 40) / Float(1 << 23) - 1
    }
    mutating func array(_ n: Int) -> [Float] { (0..<n).map { _ in next() } }
    /// 忽大忽小的滑音加雜訊
    mutating func sound(_ n: Int) -> [Float] {
        var level: Float = 0
        return array(n).enumerated().map { i, v in
            if i % 4000 == 0 { level = abs(v) * 0.3 }
            let phase = Float(i) * (0.05 + level)
            return level * (v * 0.3 + sin(phase))
        }
    }
}

private func difference(_ a: [Float], _ b: [Float]) -> Float { zip(a, b).map { abs($0 - $1) }.max() ?? 0 }

/// 專案內（或 TINYASR_MODELS）的模型；沒有下載時略過需要模型的測試
private let models: ModelFolder? = {
    let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
    let u = ProcessInfo.processInfo.environment["TINYASR_MODELS"].map { URL(fileURLWithPath: $0) } ?? root.appendingPathComponent("models")
    guard let f = try? ModelFolder(u), (try? f.loadVAD()) != nil else { return nil }
    return f
}()

@Test(arguments: [(1, 1, 1), (3, 17, 5), (4, 16, 33), (37, 50, 600), (130, 129, 64)])
func matrixProduct(_ m: Int, _ n: Int, _ k: Int) {
    var r = Noise()
    let a = r.array(m * k), w = r.array(n * k), b = r.array(n)
    var want = zeros(m * n)
    for i in 0..<m { for j in 0..<n {
        var v = b[j]
        for c in 0..<k { v += a[i * k + c] * w[j * k + c] }
        want[i * n + j] = v
    } }
    #expect(difference(Packed(rows: w, n, k).multiply(a, m, bias: b), want) < 1e-3)
    #expect(difference(Packed(cols: transpose(w, n, k), k, n, stride: n).multiply(a, m, bias: b), want) < 1e-3)
}

private func wav(rate: Int, channels: Int, seconds: Int, _ sample: (Int) -> Float) throws -> URL {
    var d = Data()
    func le(_ v: Int, _ n: Int) { for i in 0..<n { d.append(UInt8(truncatingIfNeeded: v >> (8 * i))) } }
    let bytes = rate * seconds * channels * 2
    d += Data("RIFF".utf8); le(36 + bytes, 4); d += Data("WAVEfmt ".utf8); le(16, 4)
    le(1, 2); le(channels, 2); le(rate, 4); le(rate * channels * 2, 4); le(channels * 2, 2); le(16, 2)
    d += Data("data".utf8); le(bytes, 4)
    for i in 0..<rate * seconds { for c in 0..<channels { le(Int((c == 0 ? sample(i) : 0) * 32767), 2) } }
    let u = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".wav")
    try d.write(to: u)
    return u
}

/// 兩種讀取方式都要重取樣到 16 kHz，並把立體聲平均成單聲道。
@Test func readsAudio() throws {
    let u = try wav(rate: 48000, channels: 2, seconds: 2) { 0.5 * sin(2 * .pi * 440 * Float($0) / 48000) }
    defer { try? FileManager.default.removeItem(at: u) }
    var readers: [any AudioSource] = [try WAVReader(u)]
    #if canImport(AppleBackend)
    readers.append(try SystemReader(audio: u))
    #endif
    for r in readers {
        #expect(abs(r.duration - 2) < 0.001)
        let x = try #require(try r.next())
        #expect(abs(x.count - 32000) < 100)
        let level = x[1000..<31000].map(abs).max()!
        #expect(abs(level - 0.25) < 0.005)
        #expect(try r.next() == nil)
        try r.rewind()
        let again = try r.next()
        #expect(abs((again?.count ?? 0) - 32000) < 100)
    }
}

#if canImport(AppleBackend)
private let samples = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("samples")

/// 影片讀到的長度要與音軌相近，從頭重讀也要得到同樣的樣本；內容由 scripts/verify.sh 核對。
@Test(arguments: ["video-mov.mov", "video-mp4.mp4", "video-51.m4v", "video-mkv.mkv", "video-webm.webm", "video-avi.avi"])
func readsMovies(_ name: String) throws {
    let r = try AudioFile.open(samples.appendingPathComponent(name))
    #expect(abs(r.duration - 11) < 0.5) // avi 記錄的長度比實際多 0.4 秒
    let x = try #require(try r.next())
    #expect(abs(Double(x.count) / 16000 - r.duration) < 0.5)
    #expect(try r.next() == nil)
    try r.rewind()
    #expect(try r.next() == x)
}

@Test(arguments: ["silent.mp4", "silent.mkv"])
func rejectsSilentMovies(_ name: String) throws {
    #expect(throws: ASRError.self) { try AudioFile.open(samples.appendingPathComponent(name)) }
}
#endif

@Test func rejectsBrokenFiles() throws {
    let u = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".wav")
    try Data("not audio".utf8).write(to: u)
    defer { try? FileManager.default.removeItem(at: u) }
    #expect(throws: ASRError.self) { try AudioFile.open(u) }
    #expect(throws: ASRError.self) { try gunzip([0x1f, 0x8b, 8] + [UInt8](repeating: 0, count: 30)) }
}

/// GPU 與 CPU 的編碼器輸出必須一致。長度涵蓋短於卷積核、一般與接近上限的片段。
@Test(.enabled(if: models != nil && Compute.gpuName != nil), arguments: ["zh", "en", "ja", "yue"])
func encodersAgree(_ language: String) throws {
    let folder = models!
    guard folder.resolve(language) != nil else { return }
    let m = try folder.loadModels(language, folder.loadVAD(), compute: .gpu), asr = m.asr
    var r = Noise()
    for samples in [3000, 16000, 100_000, 390_000] {
        let (f, t) = Fbank.features(r.sound(samples)), lang = asr.langVec[0]
        let cpu = asr.encoder.encode(f, t, lang)
        #if canImport(AppleBackend)
        let gpu = try #require(asr.encoder.encode(f, t, lang, on: GPU.shared!.beginPass()), "\(Compute.gpuError ?? "")")
        #expect(cpu.1 == gpu.1 && cpu.0.count == gpu.0.count)
        let scale = (cpu.0.reduce(0) { $0 + $1 * $1 } / Float(cpu.0.count)).squareRoot(), e = difference(cpu.0, gpu.0)
        print("\(language) \(samples) 個樣本：最大誤差 \(e)，均方根 \(scale)")
        #expect(e < 0.02 * scale)
        #endif
    }
}

#if canImport(AppleBackend)
/// 同樣的輸入不論重複幾次、是否同時執行，結果都要相同；用來抓出指令順序或記憶體重複使用的錯誤。
@Test(.enabled(if: models != nil && Compute.gpuName != nil), arguments: ["zh", "ja"], [1, 4])
func repeatedRunsAgree(_ language: String, _ workers: Int) throws {
    let folder = models!
    guard folder.resolve(language) != nil else { return }
    let asr = try folder.loadModels(language, folder.loadVAD(), compute: .gpu).asr, lang = asr.langVec[0]
    var r = Noise()
    let inputs = [3000, 16000, 50000].map { n in Fbank.features(r.sound(n)) }
    let want = inputs.map { asr.encoder.encode($0.v, $0.t, lang).0 }
    let limit = want.map { 0.02 * ($0.reduce(0) { $0 + $1 * $1 } / Float($0.count)).squareRoot() }
    let runs = 60, lock = NSLock()
    nonisolated(unsafe) var bad: [String] = []
    DispatchQueue.concurrentPerform(iterations: workers) { w in
        for k in stride(from: w, to: runs, by: workers) {
            autoreleasepool {
                let c = k % inputs.count
                let got = asr.encoder.encode(inputs[c].v, inputs[c].t, lang, on: GPU.shared!.beginPass())?.0
                let e = got.map { difference($0, want[c]) } ?? .infinity
                if !(e < limit[c]) { lock.withLock { bad.append("第 \(k) 次，輸入 \(c)，誤差 \(e)") } }
            }
        }
    }
    print("重複 \(language)，\(workers) 個同時：\(runs) 次中 \(bad.count) 次不符 \(bad.prefix(8))")
    #expect(bad.isEmpty)
}
#endif

/// 分行只能改變空白，不能增減或調換文字。
@Test(arguments: [
    ("今天的會議主要討論三件事，第一是下一季的預算，第二是新產品的上市時間，第三是各部門明年的人員調整。大家如果有問題，可以在會後直接找我，或者寄信到公司的信箱。",
     ["今天的會議主要討論三件事，第一是下一季的預算，", "第二是新產品的上市時間，第三是各部門明年的人員調整。", "大家如果有問題，可以在會後直接找我，或者寄信到公司的信箱。"]),
    ("うちの中学は弁当制で持っていけない場合は、50円の学校販売のパンを買う。それでも足りないときは、近くの店でジュースを買う。",
     ["うちの中学は弁当制で持っていけない場合は、50円の学校販売のパンを買う。", "それでも足りないときは、近くの店でジュースを買う。"]),
    ("And so my fellow Americans. Ask not what your country can do for you. Ask what you can do for your country.",
     ["And so my fellow Americans.", "Ask not what your country can do for you.", "Ask what you can do for your country."]),
    // 沒有標點的長句不切開
    (String(repeating: "字", count: 60) + "。", [String(repeating: "字", count: 60) + "。"]),
    // 短句與相鄰的句子同行，全形標點後的空格去掉
    ("好。 我們現在開始吧。", ["好。我們現在開始吧。"]),
    ("我們明天早上在公司門口集合。好。", ["我們明天早上在公司門口集合。好。"]),
    ("Yes. I will be there tomorrow. Thank you.", ["Yes. I will be there tomorrow. Thank you."]),
    // 不是句尾的句點與刪節號
    ("Mr. Smith paid 1,000.50 to the U.S. Treasury on May 3. Nobody at the bank knew.", ["Mr. Smith paid 1,000.50 to the U.S. Treasury on May 3. Nobody at the bank knew."]),
    ("I had not read the whole book... So then I went home.", ["I had not read the whole book... So then I went home."]),
    // 閉引號留在句尾
    ("他站起來大聲說：「你們都不要再吵了！」所有人都安靜了下來。", ["他站起來大聲說：「你們都不要再吵了！」", "所有人都安靜了下來。"]),
    ("", []),
])
func oneSentencePerLine(_ text: String, _ lines: [String]) {
    let got = Lines.format(text)
    #expect(got == lines.joined(separator: "\n"))
    #expect(got.filter { !$0.isWhitespace } == text.filter { !$0.isWhitespace })
}

@Test func splitsLongSentences() {
    // 各行長短平均；頓號並列的詞語不分開，日文的「、」則是逗號
    #expect(Lines.format("一二三四五六，一二三四五六，一二三四五六，一二三四五六。", width: 32) == "一二三四五六，一二三四五六，\n一二三四五六，一二三四五六。")
    #expect(Lines.format("一二三四，甲乙、丙丁、戊己、庚辛。", width: 12) == "一二三四，\n甲乙、丙丁、戊己、庚辛。")
    #expect(Lines.format("あいうえお、かきくけこ。", width: 14) == "あいうえお、\nかきくけこ。")
    // 很短的子句不單獨成行，寧可略微超出
    let long = "I mean, a lot of these guys had pivotal roles in these events in the development of the league."
    #expect(Lines.format(long) == long)
    // 段落之間空一行
    #expect(Lines.format("第一段。\n第二段。\n\n第三段。") == "第一段。\n\n第二段。\n\n第三段。")
    // 泰文以空格分隔子句
    #expect(Lines.format("ภาษาไทย เป็นภาษา", width: 9) == "ภาษาไทย\nเป็นภาษา")
}

// MARK: 長音訊分段

/// 以樣本值代表語音（1）與靜音（0）。quiet：各段靜音的起訖（以 512 個樣本為單位）
private func speech(_ chunks: Int, quiet: [Range<Int>]) -> [Float] {
    var x = [Float](repeating: 1, count: chunks * VAD.chunk + 100) // 結尾不足一個單位
    for q in quiet { for i in (q.lowerBound * VAD.chunk)..<(q.upperBound * VAD.chunk) { x[i] = 0 } }
    return x
}

private func cut(_ x: [Float], by size: Int = 960_000) -> [Cutter.Segment] {
    var c = Cutter { $0.first! > 0 }, out: [Cutter.Segment] = []
    for i in stride(from: 0, to: x.count, by: size) { out += c.push(Array(x[i..<min(i + size, x.count)])) }
    return out + c.finish()
}

/// 1 秒是 31.25 個單位；目標點 60 秒是第 1875 個，前後 15 秒是第 1406 到 2344 個。
@Test(arguments: [
    // 短於 90 秒不切
    (2812, [1870..<1900], []),
    // 取最長的靜音，切在正中間；範圍外更長的靜音不算
    (2900, [1000..<1300, 1500..<1520, 1800..<1840, 2000..<2012, 2500..<2700], [1820 * 512]),
    // 9 個單位是 0.288 秒，不足 0.3 秒，不切；10 個單位可以
    (2900, [1870..<1879], []),
    (2900, [1870..<1880], [1875 * 512]),
    // 第一個目標點沒有靜音，與下一段合併
    (6000, [1870..<1875, 3700..<3721], [(3700 + 3721) * 256]),
    // 長靜音跨過好幾個目標點，只切一次
    (9400, [1500..<6100], [3800 * 512]),
    // 到結尾都是靜音
    (2900, [1900..<2900], []),
] as [(Int, [Range<Int>], [Int])])
func cutsAtLongestSilence(_ chunks: Int, _ quiet: [Range<Int>], _ cuts: [Int]) {
    let x = speech(chunks, quiet: quiet)
    // 切點與每次送入多少聲音無關
    for size in [960_000, 12_345, 5_000_000] {
        let s = cut(x, by: size)
        #expect(s.dropFirst().map(\.start) == cuts)
        #expect(s.flatMap(\.audio) == x) // 首尾相接，不重疊也不遺漏
        var at = 0
        for p in s { #expect(p.start == at); at += p.audio.count }
    }
}

private final class FakeSource: AudioSource {
    private var left: [[Float]], broken: Bool
    let duration = 0.0
    init(_ x: [Float], broken: Bool = false) {
        left = stride(from: 0, to: x.count, by: 960_000).map { Array(x[$0..<min($0 + 960_000, x.count)]) }
        self.broken = broken
    }
    func rewind() {}
    func next() throws -> [Float]? {
        if left.isEmpty, broken { throw ASRError("讀取中斷") }
        return left.isEmpty ? nil : left.removeFirst()
    }
}

/// 不論完成順序，都依段號合併並加上起點；一段失敗則整個檔案失敗，但不影響其他檔案。
@Test(arguments: [1, 2, 4, 8])
func mergesSegmentsInOrder(_ workers: Int) throws {
    let x = speech(11000, quiet: [1870..<1890, 3740..<3760, 5620..<5640, 7490..<7510, 9370..<9390]), cuts = cut(x).map(\.start)
    #expect(cuts.count == 6)
    let lock = NSLock()
    nonisolated(unsafe) var results: [Int: Result<[Word], any Error>] = [:]
    nonisolated(unsafe) var ends = 0
    let events = SegmentQueue.Events(begin: { _ in }, progress: { _, _ in }, end: { f, r in lock.withLock { results[f] = r; ends += 1 } })
    SegmentQueue(files: 5, workers: workers, events: events, open: { f in
        if f == 3 { throw ASRError("打不開") }
        return FakeSource(f == 1 ? Array(x.prefix(16000)) : x, broken: f == 4)
    }, cutter: { Cutter { $0.first! > 0 } }, recognize: { f, s, last, _ in
        let k = cuts.firstIndex(of: s.start)!
        usleep(UInt32((6 - k) * 3000)) // 前面的段落較晚完成
        if f == 2, k == 3 { throw ASRError("第 3 段失敗") }
        #expect(last == (f == 1 || k == 5))
        return SegmentText(start: Double(s.start) / 16000, pieces: [[Word(text: "w\(k)", start: 1, end: 2, join: false)]], ended: k != 1)
    }, merge: { mergeSegments($1, nil, "en") }).run()
    #expect(ends == 5)
    let all = try #require(try results[0]?.get())
    #expect(all.map(\.text) == ["W0", "W1", "w2", "W3", "W4", "W5"]) // 前一段在句中結束時不大寫
    #expect(all.map(\.start) == cuts.map { Double($0) / 16000 + 1 })
    #expect(try results[1]?.get().map(\.text) == ["W0"])
    for f in 2...4 { #expect(throws: ASRError.self) { try results[f]!.get() } }
}
