import Foundation

/// tinylid：聽最多 30 秒語音，判斷是哪一種語言（Whisper-tiny 編碼器）。
public final class LanguageID: Sendable {
    private struct Layer {
        let ln1: ([Float], [Float]), qkv: Linear, o: Linear, ln2: ([Float], [Float]), fc1: Linear, fc2: Linear
    }

    private static let nfft = 400, hop = 160, bins = 201, maxSamples = 480_000
    private static let dft: Packed = {
        var m = zeros(2 * bins * nfft)
        for n in 0..<nfft {
            let w = 0.5 - 0.5 * cos(2 * Double.pi * Double(n) / Double(nfft))
            for k in 0..<bins {
                let a = 2 * Double.pi * Double(k * n % nfft) / Double(nfft)
                m[k * nfft + n] = Float(cos(a) * w)
                m[(bins + k) * nfft + n] = Float(sin(a) * w)
            }
        }
        return Packed(rows: m, 2 * bins, nfft)
    }()

    private let mels: Int, d: Int, heads: Int
    private let langs: [String], close: [[Int]] // 相近語言
    private let filters: Packed, conv1: Linear, conv2: Linear, layers: [Layer]
    private let lnOut: ([Float], [Float]), pool: [Float], poolB: Float, norm: ([Float], [Float]), head: Linear
    private let vad: VAD

    init(_ bytes: [UInt8], vad: VAD) throws {
        self.vad = vad
        var r = ByteReader(bytes, "tinylid.bin")
        guard try r.string(4) == "TLID", try r.u32() == 1 else { throw ASRError("不是 tinylid 模型檔") }
        let mels = try r.u32(), d = try r.u32(), heads = try r.u32(), nl = try r.u32(), n = try r.u32()
        guard heads > 0, d > 2, d % heads == 0, d % 2 == 0, d <= 8192, nl <= 64, (1...1024).contains(mels), (1...4096).contains(n) else {
            throw ASRError("tinylid.bin 檔頭不符")
        }
        (self.mels, self.d, self.heads) = (mels, d, heads)
        var ffn: [Int] = []
        for _ in 0..<nl { ffn.append(try r.u32()) }
        guard ffn.allSatisfy({ (1...65536).contains($0) }) else { throw ASRError("tinylid.bin 檔頭不符") }
        func rename(_ s: String) -> String { s == "ckb" ? "ku-Sorani" : s == "kmr" ? "ku-Kurmanji" : s }
        var names: [String] = [], near: [[String]] = []
        for _ in 0..<n {
            let c = Int(try r.u8()), p = try r.skip(c)
            let f = bytes[p..<(p + c)].split(separator: 0, maxSplits: 1, omittingEmptySubsequences: false).map { String(decoding: $0, as: UTF8.self) }
            names.append(rename(f[0]))
            near.append(f.count > 1 ? f[1].split(separator: ",").map { rename(String($0)) } : [])
        }
        langs = names
        close = near.map { $0.compactMap { names.firstIndex(of: $0) } }

        func mat(_ rows: Int, _ cols: Int) throws -> [Float] {
            let kind = try r.u8()
            guard try r.u32() == rows, try r.u32() == cols else { throw ASRError("tinylid.bin 張量大小不符") }
            let n = rows * cols
            if kind == 0 { return try r.floats(n) }
            let g = try r.u32()
            guard kind == 1, g > 0, n % g == 0, n % 2 == 0 else { throw ASRError("tinylid.bin 檔案損壞") }
            let s = try r.halves(n / g)
            return bytes.nibbles(try r.skip(n / 2), n, group: g, scale: s)
        }
        func lin(_ rows: Int, _ cols: Int) throws -> Linear { Linear(w: Packed(rows: try mat(rows, cols), rows, cols), b: try mat(rows, 1)) }
        func pair() throws -> ([Float], [Float]) { (try mat(d, 1), try mat(d, 1)) }

        filters = Packed(rows: try r.floats(mels * LanguageID.bins), mels, LanguageID.bins)
        conv1 = try lin(d, mels * 3)
        conv2 = try lin(d, d * 3)
        let qs = 1 / Float(d / heads).squareRoot()
        layers = try ffn.map { f in
            let ln1 = try pair()
            let q = try mat(d, d).map { $0 * qs }, qb = try mat(d, 1).map { $0 * qs }
            let k = try mat(d, d), v = try mat(d, d), vb = try mat(d, 1)
            let qkv = Linear(w: Packed(rows: q + k + v, 3 * d, d), b: qb + zeros(d) + vb)
            return Layer(ln1: ln1, qkv: qkv, o: try lin(d, d), ln2: try pair(), fc1: try lin(f, d), fc2: try lin(d, f))
        }
        lnOut = try pair()
        pool = try mat(1, d)
        poolB = try mat(1, 1)[0]
        norm = try pair()
        head = try lin(n, d)
    }

    /// 只留下語音（去掉音樂、雜音與靜音），前後各保留 0.2 秒。
    private func speech(_ x: [Float]) -> [Float] {
        let c = VAD.chunk
        var st = VADState(), found: [(Int, Int)] = [], start: Int?, quiet: Int?
        let n = x.count / c * c
        for at in stride(from: 0, to: n, by: c) {
            let p = vad(&st, x[at..<(at + c)])
            guard let s = start else {
                if p > 0.5 { (start, quiet) = (at, nil) }
                continue
            }
            if p > 0.35 { quiet = nil; continue }
            let q = quiet ?? at
            quiet = q
            if at + c - q >= 1600 {
                if q - s >= 4000 { found.append((s, q)) }
                (start, quiet) = (nil, nil)
            }
        }
        if let s = start, (quiet ?? n) - s >= 4000 { found.append((s, quiet ?? n)) }
        var out: [Float] = [], done = 0
        for (s, e) in found {
            let a = max(s - 3200, done), b = min(e + 3200, x.count)
            if a < b { out += x[a..<b]; done = b }
        }
        return out
    }

    private func normalize(_ x: inout [Float], _ w: ([Float], [Float])) {
        let t = x.count / d
        x.withUnsafeMutableBufferPointer { p in for i in 0..<t { layerNorm(p.baseAddress! + i * d, d, w.0, w.1) } }
    }

    private func probabilities(_ speech: [Float]) -> [Float] {
        let (nfft, hop, bins, d) = (LanguageID.nfft, LanguageID.hop, LanguageID.bins, d)
        let n = min(speech.count, LanguageID.maxSamples), t = max((n + 319) / 320, 1), frames = 2 * t
        let x = Array(speech[..<n]) + zeros(t * 320 - n), last = x.count - 1
        var power = zeros(frames * bins)
        power.withUnsafeMutableBufferPointer { o in
            let o = o.baseAddress!
            parallelRows(frames, block: 64, work: frames * nfft * bins) { t0, c in
                var w = zeros(c * nfft)
                for i in 0..<c { for j in 0..<nfft {
                    var s = abs((t0 + i) * hop - nfft / 2 + j)
                    if s > last { s = 2 * last - s }
                    w[i * nfft + j] = x[min(max(s, 0), last)]
                } }
                let s = LanguageID.dft.multiply(w, c)
                for i in 0..<c { for k in 0..<bins {
                    let re = s[i * 2 * bins + k], im = s[(i * 2 + 1) * bins + k]
                    o[(t0 + i) * bins + k] = re * re + im * im
                } }
            }
        }
        var mel = filters.multiply(power, frames).map { log10f(max($0, 1e-10)) }
        let top = (mel.max() ?? 0) - 8
        for i in mel.indices { mel[i] = (max(mel[i], top) + 4) / 4 }

        var h = conv1(conv3Columns(mel, frames, mels, frames, 1), frames)
        mapInPlace(&h, gelu)
        var y = conv2(conv3Columns(h, frames, d, t, 2), t)
        mapInPlace(&y, gelu)
        let half = d / 2, inc = log(10000) / Double(half - 1)
        for i in 0..<t { for c in 0..<half {
            let a = Double(i) * exp(-inc * Double(c))
            y[i * d + c] += Float(sin(a))
            y[i * d + half + c] += Float(cos(a))
        } }
        let dh = d / heads
        for l in layers {
            var a = y
            normalize(&a, l.ln1)
            let qkv = l.qkv(a, t)
            var w = zeros(heads * t * t), v = zeros(t * d)
            for i in 0..<t { for c in 0..<d { v[i * d + c] = qkv[(i * 3 + 2) * d + c] } }
            w.withUnsafeMutableBufferPointer { w in qkv.withUnsafeBufferPointer { q in
                let (w, q) = (w.baseAddress!, q.baseAddress!)
                parallelFor(heads, work: heads * t * t * dh) { h in
                    var qh = zeros(t * dh)
                    for i in 0..<t { for c in 0..<dh { qh[i * dh + c] = q[i * 3 * d + h * dh + c] } }
                    let o = w + h * t * t
                    Packed(rows: q + d + h * dh, t, dh, stride: 3 * d).multiply(qh, t, into: o)
                    for i in 0..<t { softmax(o + i * t, t) }
                }
            } }
            addTo(&y, l.o(attend(w, heads, t, v, dh), t))
            a = y
            normalize(&a, l.ln2)
            var f = l.fc1(a, t)
            mapInPlace(&f, gelu)
            addTo(&y, l.fc2(f, t))
        }
        normalize(&y, lnOut)
        let valid = min(max(n / 320, 1), t)
        var s = zeros(valid), p = zeros(d)
        y.withUnsafeBufferPointer { y in for i in 0..<valid { s[i] = dot(y.baseAddress! + i * d, pool, d) + poolB } }
        s.withUnsafeMutableBufferPointer { softmax($0.baseAddress!, valid) }
        for i in 0..<valid { for c in 0..<d { p[c] += s[i] * y[i * d + c] } }
        normalize(&p, norm)
        var o = head(p, 1)
        o.withUnsafeMutableBufferPointer { softmax($0.baseAddress!, $0.count) }
        return o
    }

    /// `candidates` 中最可能的語言與機率；沒有語音時為 nil。
    public func detect(_ audio: [Float], candidates: [String]) -> (code: String, p: Float)? {
        let x = speech(audio)
        if x.isEmpty { return nil }
        let p = probabilities(x)
        func base(_ s: String) -> String { String(s.split(whereSeparator: { $0 == "-" || $0 == "_" }).first ?? "") }
        // 同一語言有多種寫法時，取清單中的第一個
        let listed = langs.map { l in candidates.first { c in
            c.lowercased() == l.lowercased() || base(c).lowercased() == l.lowercased() || (base(c) == c && c.lowercased() == base(l).lowercased())
        } }
        // 不在清單內的語言，把機率讓給最可能的相近語言
        var q = zeros(p.count), other: Float = 0
        for i in p.indices {
            if listed[i] != nil { q[i] += p[i]; continue }
            if let j = close[i].filter({ listed[$0] != nil }).max(by: { p[$0] < p[$1] }) { q[j] += p[i] } else { other += p[i] }
        }
        guard let k = p.indices.filter({ listed[$0] != nil }).max(by: { q[$0] < q[$1] }) else { return nil }
        let c = listed[k]!
        return (c.count >= langs[k].count ? c : langs[k], q[k] / (q.reduce(0, +) + other))
    }
}
