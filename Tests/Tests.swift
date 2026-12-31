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
