import Foundation

/// 逐段讀 WAV，輸出 16 kHz 單聲道。支援 PCM 8 / 16 / 24 / 32 位元與浮點 32 / 64 位元。
public final class WAVReader: AudioSource {
    private let data: Data
    private let start: Int, frames: Int, frameBytes: Int, channels: Int, bytes: Int, float: Bool
    public let rate: Int
    private var pos = 0
    /// 長度（秒）
    public var duration: Double { Double(frames) / Double(rate) }

    public init(_ url: URL) throws {
        do { data = try Data(contentsOf: url, options: .mappedIfSafe) } catch { throw ASRError("無法開啟 \(url.path)") }
        let d = data
        func u(_ p: Int, _ n: Int) -> Int { (0..<n).reduce(0) { $0 | Int(d[p + $1]) << (8 * $1) } }
        func tag(_ p: Int) -> String { String(decoding: d[p..<(p + 4)], as: UTF8.self) }
        let hint = "。可先轉檔：afconvert -f WAVE -d LEI16@16000 -c 1 輸入檔 新檔.wav"
        guard d.count >= 12, tag(0) == "RIFF", tag(8) == "WAVE" else { throw ASRError("不是 WAV 檔" + hint) }
        var p = 12, fmt: (tag: Int, ch: Int, rate: Int, align: Int, bits: Int)?, body: (Int, Int)?
        while p + 8 <= d.count, body == nil {
            let id = tag(p), n = u(p + 4, 4), q = p + 8
            if id == "fmt ", n >= 16, q + n <= d.count {
                var t = u(q, 2)
                if t == 0xfffe, n >= 26 { t = u(q + 24, 2) } // WAVE_FORMAT_EXTENSIBLE
                fmt = (t, u(q + 2, 2), u(q + 4, 4), u(q + 12, 2), u(q + 14, 2))
            }
            if id == "data" { body = (q, min(n, d.count - q)) } // 錄音中斷或串流寫出的檔案，長度欄可能過大
            p = q + n + n % 2
        }
        guard let f = fmt, let b = body else { throw ASRError("WAV 檔缺少格式或聲音資料") }
        let size = f.bits / 8
        guard f.bits % 8 == 0, f.ch > 0, f.align == size * f.ch, (1000...768_000).contains(f.rate),
              f.tag == 1 && (1...4).contains(size) || f.tag == 3 && (size == 4 || size == 8) else {
            throw ASRError("不支援的 WAV 編碼（格式 \(f.tag)、\(f.bits) 位元）" + hint)
        }
        (start, frames, frameBytes, channels, bytes, float, rate) = (b.0, b.1 / f.align, f.align, f.ch, size, f.tag == 3, f.rate)
    }

    private func mono(_ a: Int, _ b: Int) -> [Float] {
        data.withUnsafeBytes { raw in
            (a..<b).map { i in
                var s: Float = 0
                for c in 0..<channels {
                    let p = start + i * frameBytes + c * bytes
                    switch (float, bytes) {
                    case (true, 4): s += raw.loadUnaligned(fromByteOffset: p, as: Float.self)
                    case (true, _): s += Float(raw.loadUnaligned(fromByteOffset: p, as: Double.self))
                    case (_, 1): s += (Float(raw[p]) - 128) / 128
                    case (_, 2): s += Float(raw.loadUnaligned(fromByteOffset: p, as: Int16.self)) / 32768
                    case (_, 3): 
                        let lo = Int32(raw[p]), mid = Int32(raw[p + 1]), hi = Int32(Int8(bitPattern: raw[p + 2]))
                        s += Float(lo + mid * 256 + hi * 65536) / 8_388_608
                    default: s += Float(raw.loadUnaligned(fromByteOffset: p, as: Int32.self)) / 2_147_483_648
                    }
                }
                return s / Float(channels)
            }
        }
    }

    /// 從頭讀起
    public func rewind() { pos = 0 }

    /// 下一段（最多 60 秒）；讀完回傳 nil。
    public func next() -> [Float]? {
        if pos >= frames { return nil }
        let end = min(pos + 60 * rate, frames)
        defer { pos = end }
        if rate == 16000 { return mono(pos, end) }
        // 前後各多讀 1 秒供濾波器使用；每段從整秒開始，樣本數恰好對齊
        let a = max(pos - rate, 0), x = mono(a, min(end + rate, frames))
        return resample(x, from: rate, skip: pos - a, count: end - pos)
    }
}

/// 加窗 sinc 重取樣到 16 kHz；`skip`、`count` 以輸入樣本計。
private func resample(_ x: [Float], from: Int, skip: Int, count: Int) -> [Float] {
    var g = from, r = 16000
    while r != 0 { (g, r) = (r, g % r) }
    let up = 16000 / g, down = from / g
    let cut = min(16000 / Double(from), 1), half = Int((16 / cut).rounded(.up)), taps = 2 * half
    var table = zeros(up * taps)
    for ph in 0..<up {
        var w = [Double](repeating: 0, count: taps)
        for j in 0..<taps {
            let dist = Double(j - half + 1) - Double(ph) / Double(up), v = dist * cut
            w[j] = (abs(v) < 1e-9 ? 1 : sin(.pi * v) / (.pi * v)) * max(0.5 + 0.5 * cos(.pi * dist / Double(half)), 0)
        }
        let s = w.reduce(0, +)
        for j in 0..<taps { table[ph * taps + j] = Float(w[j] / s) }
    }
    let first = skip * 16000 / from, n = (count * 16000 + from - 1) / from
    let pad = zeros(half) + x + zeros(half + 1)
    var out = zeros(n)
    out.withUnsafeMutableBufferPointer { o in table.withUnsafeBufferPointer { t in pad.withUnsafeBufferPointer { p in
        let (o, t, p) = (o.baseAddress!, t.baseAddress!, p.baseAddress!)
        parallelRows(n, block: 16000, work: n * taps) { i0, c in
            for i in i0..<i0 + c {
                let q = (first + i) * down
                o[i] = dot(p + min(q / up + 1, x.count), t + q % up * taps, taps)
            }
        }
    } } }
    return out
}
