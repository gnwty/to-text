/// gzip 解壓縮（RFC 1951 / 1952）。

private struct Huffman {
    static let bits = 15
    /// 查表：低 15 位元 -> 符號 << 4 | 碼長（0 = 無效）
    var table = [UInt16](repeating: 0, count: 1 << bits)

    init(_ lengths: ArraySlice<UInt8>) throws {
        var count = [Int](repeating: 0, count: 16)
        for l in lengths { count[Int(l)] += 1 }
        count[0] = 0
        var next = [Int](repeating: 0, count: 17)
        var code = 0
        for l in 1...15 { code = (code + count[l - 1]) << 1; next[l] = code }
        for (s, l8) in lengths.enumerated() where l8 > 0 {
            let l = Int(l8)
            let c = next[l]
            next[l] += 1
            guard c < 1 << l else { throw ASRError("gzip 資料損壞") }
            var r = 0
            for i in 0..<l where c >> i & 1 == 1 { r |= 1 << (l - 1 - i) }
            let v = UInt16(s << 4 | l)
            table.withUnsafeMutableBufferPointer { t in
                var i = r
                while i < 1 << Huffman.bits { t[i] = v; i += 1 << l }
            }
        }
    }
}

private let crcTable: [UInt32] = (0..<256).map { i in
    (0..<8).reduce(UInt32(i)) { c, _ in c & 1 == 1 ? 0xedb8_8320 ^ (c >> 1) : c >> 1 }
}

func gunzip(_ input: [UInt8]) throws -> [UInt8] {
    let bad = ASRError("gzip 資料損壞或不完整，請重新下載")
    guard input.count >= 18, input[0] == 0x1f, input[1] == 0x8b, input[2] == 8 else { throw bad }
    var start = 10
    let flags = input[3]
    if flags & 4 != 0 { start += 2 + Int(input[10]) + Int(input[11]) << 8 }
    for f in [UInt8(8), 16] where flags & f != 0 {
        while start < input.count, input[start] != 0 { start += 1 }
        start += 1
    }
    if flags & 2 != 0 { start += 2 }
    let end = input.count - 8
    guard start < end else { throw bad }
    func le32(_ i: Int) -> UInt32 { (0..<4).reduce(0) { $0 | UInt32(input[i + $1]) << UInt32(8 * $1) } }
    let size = Int(le32(end + 4))
    // deflate 最多約 1032 倍，超過就是尾端損壞
    guard size <= (end - start) * 1040 else { throw bad }

    let lenBase = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258]
    let lenExtra = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0]
    let distBase = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577]
    let distExtra = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13]
    let order = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15]

    return try input.withUnsafeBufferPointer { inp in
        try [UInt8](unsafeUninitializedCapacity: max(size, 1)) { out, written in
            var pos = start, hold: UInt64 = 0, have = 0, o = 0

            @inline(__always) func refill() {
                while have <= 56 {
                    // 尾端以 0 補足；實際讀過頭由最後的長度與 CRC 檢查抓出
                    if pos < end { hold |= UInt64(inp[pos]) << UInt64(have) }
                    pos += 1
                    have += 8
                }
            }
            @inline(__always) func take(_ n: Int) -> Int {
                let v = Int(hold & ((1 << UInt64(n)) - 1))
                hold >>= UInt64(n)
                have -= n
                return v
            }
            @inline(__always) func symbol(_ t: UnsafeBufferPointer<UInt16>) throws -> Int {
                let e = Int(t[Int(hold & 0x7fff)])
                if e == 0 { throw bad }
                _ = take(e & 15)
                return e >> 4
            }

            var last = false
            while !last {
                guard pos <= end + 8 else { throw bad }
                refill()
                last = take(1) == 1
                let type = take(2)
                if type == 0 {
                    _ = take(have % 8)
                    refill()
                    let n = take(16), inv = take(16)
                    guard n ^ inv == 0xffff else { throw bad }
                    pos -= have / 8 // 退回已預讀的位元組
                    hold = 0
                    have = 0
                    guard pos + n <= end, o + n <= size else { throw bad }
                    for i in 0..<n { out[o + i] = inp[pos + i] }
                    o += n
                    pos += n
                    continue
                }
                var lengths: [UInt8]
                var nl = 288
                if type == 1 {
                    lengths = (0..<288).map { $0 < 144 ? 8 : $0 < 256 ? 9 : $0 < 280 ? 7 : 8 } + [UInt8](repeating: 5, count: 32)
                } else if type == 2 {
                    nl = take(5) + 257
                    let nd = take(5) + 1, nc = take(4) + 4
                    var cl = [UInt8](repeating: 0, count: 19)
                    for i in 0..<nc { refill(); cl[order[i]] = UInt8(take(3)) }
                    let ct = try Huffman(cl[...])
                    lengths = []
                    while lengths.count < nl + nd {
                        refill()
                        let s = try ct.table.withUnsafeBufferPointer { try symbol($0) }
                        switch s {
                        case 0..<16: lengths.append(UInt8(s))
                        case 16:
                            guard let p = lengths.last else { throw bad }
                            lengths += [UInt8](repeating: p, count: 3 + take(2))
                        case 17: lengths += [UInt8](repeating: 0, count: 3 + take(3))
                        default: lengths += [UInt8](repeating: 0, count: 11 + take(7))
                        }
                    }
                    guard lengths.count == nl + nd else { throw bad }
                } else {
                    throw bad
                }
                let lt = try Huffman(lengths[..<nl]), dt = try Huffman(lengths[nl...])
                try lt.table.withUnsafeBufferPointer { lt in
                    try dt.table.withUnsafeBufferPointer { dt in
                        while true {
                            guard pos <= end + 8 else { throw bad }
                            refill()
                            let s = try symbol(lt)
                            if s < 256 {
                                guard o < size else { throw bad }
                                out[o] = UInt8(s)
                                o += 1
                                continue
                            }
                            if s == 256 { break }
                            guard s < 286 else { throw bad }
                            let n = lenBase[s - 257] + take(lenExtra[s - 257])
                            let ds = try symbol(dt)
                            guard ds < 30 else { throw bad }
                            let d = distBase[ds] + take(distExtra[ds])
                            guard d <= o, o + n <= size else { throw bad }
                            for i in 0..<n { out[o + i] = out[o + i - d] }
                            o += n
                        }
                    }
                }
            }
            guard o == size else { throw bad }
            var crc: UInt32 = ~0
            crcTable.withUnsafeBufferPointer { t in
                for i in 0..<size { crc = t[Int((crc ^ UInt32(out[i])) & 255)] ^ (crc >> 8) }
            }
            guard ~crc == le32(end) else { throw bad }
            written = size
        }
    }
}
