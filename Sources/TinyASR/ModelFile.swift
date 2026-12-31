import Foundation

/// 逐欄讀取二進位檔；超出範圍就丟出錯誤，不會當掉。
struct ByteReader {
    let b: [UInt8]
    var pos = 0
    let what: String

    init(_ b: [UInt8], _ what: String) { self.b = b; self.what = what }

    mutating func skip(_ n: Int) throws -> Int {
        guard n >= 0, n <= b.count - pos else { throw ASRError("\(what) 檔案不完整") }
        defer { pos += n }
        return pos
    }
    mutating func u8() throws -> Int { Int(b[try skip(1)]) }
    mutating func u16() throws -> Int { let p = try skip(2); return Int(b[p]) | Int(b[p + 1]) << 8 }
    mutating func u32() throws -> Int { let p = try skip(4); return Int(b.le32(p)) }
    mutating func string(_ n: Int) throws -> String {
        let p = try skip(n)
        let s = String(decoding: b[p..<p + n], as: UTF8.self)
        guard s.utf8.elementsEqual(b[p..<p + n]) else { throw ASRError("\(what) 檔案損壞") }
        return s
    }
    mutating func align4() throws { _ = try skip((4 - pos % 4) % 4) }
    mutating func floats(_ n: Int) throws -> [Float] { b.floats(try skip(try times(n, 4)), n) }
    mutating func halves(_ n: Int) throws -> [Float] { b.halves(try skip(try times(n, 2)), n) }

    func times(_ a: Int, _ c: Int) throws -> Int {
        let (v, over) = a.multipliedReportingOverflow(by: c)
        if over || v < 0 { throw ASRError("\(what) 檔案損壞") }
        return v
    }
}

extension Array where Element == UInt8 {
    func le32(_ p: Int) -> UInt32 { UInt32(self[p]) | UInt32(self[p + 1]) << 8 | UInt32(self[p + 2]) << 16 | UInt32(self[p + 3]) << 24 }

    /// 從 offset 起的 n 個 little-endian Float32（arm64 與 x86-64 皆為 little-endian）。
    func floats(_ offset: Int, _ n: Int) -> [Float] {
        withUnsafeBytes { raw in (0..<n).map { raw.loadUnaligned(fromByteOffset: offset + 4 * $0, as: Float.self) } }
    }

    func halves(_ offset: Int, _ n: Int) -> [Float] {
        withUnsafeBytes { raw in (0..<n).map { halfToFloat(raw.loadUnaligned(fromByteOffset: offset + 2 * $0, as: UInt16.self)) } }
    }

    /// n 個 4 位元權重（低位在前，偏移 8），每 group 個共用一個比例。
    func nibbles(_ offset: Int, _ n: Int, group: Int, scale: [Float]) -> [Float] {
        withUnsafeBufferPointer { b in
            (0..<n).map { i in
                let v = b[offset + i / 2]
                return Float(Int(i % 2 == 0 ? v & 15 : v >> 4) - 8) * scale[i / group]
            }
        }
    }
}

/// .tzf 模型檔（TZF2 - TZF7）：設定、文字規則、張量、詞片。
final class TensorFile {
    private struct Meta {
        var dims: [Int]
        var offset: Int
        var bits = 32
        var group = 1
        var row = 0
        var scaleOffset = 0
        var halfScale = false
    }

    let cfg: [String: Int]
    let text: [String: String]
    let pieces: [String]
    private let b: [UInt8]
    private var tensors: [String: Meta] = [:]

    private let gpu: GPU?

    init(_ bytes: [UInt8], gpu: GPU? = nil) throws {
        self.gpu = gpu
        b = bytes
        var r = ByteReader(bytes, "模型")
        let magic = try r.string(4)
        guard ["TZF2", "TZF3", "TZF4", "TZF5", "TZF6", "TZF7"].contains(magic) else { throw ASRError("不是 TinyASR 模型檔") }
        var cfg: [String: Int] = [:], text: [String: String] = [:]
        for _ in 0..<(try r.u32()) { let k = try r.string(r.u16()); cfg[k] = Int(Int32(truncatingIfNeeded: try r.u32())) }
        if magic != "TZF2" { for _ in 0..<(try r.u32()) { let k = try r.string(r.u16()); text[k] = try r.string(r.u16()) } }
        for _ in 0..<(try r.u32()) {
            let k = try r.string(r.u16())
            let integer = try r.u8() == 1
            var dims: [Int] = []
            for _ in 0..<(try r.u8()) { dims.append(try r.u32()) }
            let n = try dims.reduce(1) { try r.times($0, $1) }
            if !integer {
                try r.align4()
                tensors[k] = Meta(dims: dims, offset: try r.skip(r.times(n, 4)))
                continue
            }
            let bits = try r.u8(), group = try r.u32(), st = try r.u8()
            guard !dims.isEmpty, n > 0, group > 0, group <= 1 << 24, bits == 4 || bits == 8 else { throw ASRError("模型檔案損壞") }
            try r.align4()
            let row = (n / dims[0] + group - 1) / group * group
            let total = try r.times(dims[0], row)
            let off = try r.skip(bits == 8 ? total : (total + 1) / 2)
            try r.align4()
            let soff = try r.skip(total / group * (st == 1 ? 2 : 4))
            tensors[k] = Meta(dims: dims, offset: off, bits: bits, group: group, row: row, scaleOffset: soff, halfScale: st == 1)
        }
        var pieces: [String] = []
        for _ in 0..<(try r.u32()) { pieces.append(try r.string(r.u16())) }
        self.cfg = cfg
        self.text = text
        self.pieces = pieces
    }

    func has(_ k: String) -> Bool { tensors[k] != nil }

    func setting(_ k: String, _ range: ClosedRange<Int>) throws -> Int {
        guard let v = cfg[k], range.contains(v) else { throw ASRError("模型設定 \(k) 缺少或超出範圍") }
        return v
    }

    /// 還原成 Float32；整數權重乘回比例，列尾補齊部分去掉。
    func take(_ k: String) throws -> (dims: [Int], v: [Float]) {
        guard let m = tensors[k] else { throw ASRError("模型缺少張量 \(k)") }
        let n = m.dims.reduce(1, *)
        if m.bits == 32 { return (m.dims, b.floats(m.offset, n)) }
        let rows = m.dims[0], cols = n / rows, ng = m.row / m.group
        let scale = m.halfScale ? b.halves(m.scaleOffset, rows * ng) : b.floats(m.scaleOffset, rows * ng)
        let v = [Float](unsafeUninitializedCapacity: n) { out, count in
            b.withUnsafeBufferPointer { b in
                scale.withUnsafeBufferPointer { scale in
                    for r in 0..<rows {
                        for c in 0..<cols {
                            let i = r * m.row + c
                            let q: Int
                            if m.bits == 8 {
                                q = Int(Int8(bitPattern: b[m.offset + i]))
                            } else {
                                let x = b[m.offset + i >> 1]
                                q = Int(i & 1 == 0 ? x & 15 : x >> 4) - 8
                            }
                            out[r * cols + c] = Float(q) * scale[r * ng + c / m.group]
                        }
                    }
                }
            }
            count = n
        }
        return (m.dims, v)
    }

    func vec(_ k: String, _ n: Int) throws -> [Float] {
        let v = try take(k).v
        guard v.count == n else { throw ASRError("模型張量 \(k) 大小不符") }
        return v
    }

    /// 需要時同時放一份到 GPU
    func share(_ v: [Float]) throws -> Vec { try gpu?.vec(v) ?? Vec(v: v) }
    func shared(_ k: String, _ n: Int) throws -> Vec { try share(vec(k, n)) }
    func matrix(rows v: [Float], _ n: Int, _ k: Int) throws -> Packed { try Packed(rows: v, n, k, gpu: gpu) }
    func matrix(cols v: [Float], _ k: Int, _ n: Int) throws -> Packed { try Packed(cols: v, k, n, stride: n, gpu: gpu) }

    func scalar(_ k: String) throws -> Float { try vec(k, 1)[0] }

    func linear(_ k: String, _ cols: Int, rows: Int? = nil, bias: Bool = true) throws -> Linear {
        try linear(weight: k + ".weight", bias: bias ? k + ".bias" : nil, cols, rows: rows)
    }

    func linear(weight: String, bias: String?, _ cols: Int, rows: Int? = nil) throws -> Linear {
        let (d, v) = try take(weight)
        guard let n = d.first, n > 0, v.count == n * cols, rows == nil || rows == n else { throw ASRError("模型張量 \(weight) 大小不符") }
        return Linear(w: try matrix(rows: v, n, cols), b: try bias.map { try shared($0, n) })
    }

    /// 欄位重排後的線性層：新的第 p 欄 = 原本的 perm(p) 欄。
    func permuted(_ k: String, _ rows: Int, _ cols: Int, _ perm: (Int) -> Int) throws -> Linear {
        let v = try vec(k + ".weight", rows * cols)
        var y = zeros(rows * cols)
        let map = (0..<cols).map(perm)
        for r in 0..<rows { for p in 0..<cols { y[r * cols + p] = v[r * cols + map[p]] } }
        return Linear(w: try matrix(rows: y, rows, cols), b: try shared(k + ".bias", rows))
    }
}
