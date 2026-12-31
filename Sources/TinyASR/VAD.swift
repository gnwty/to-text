/// Silero VAD（v5 / v6，16 kHz）：每 512 個樣本是語音的機率。

/// 從 ONNX（protobuf）取出浮點張量，依名稱索引。
private struct ONNX {
    var tensors: [String: [Float]] = [:]
    private static let bad = ASRError("silero_vad.onnx 損壞或不完整")

    private enum Value { case int(UInt64), bytes(ArraySlice<UInt8>), other }

    private static func varint(_ b: inout ArraySlice<UInt8>) throws -> UInt64 {
        var v: UInt64 = 0
        for s in stride(from: UInt64(0), to: 64, by: 7) {
            guard let c = b.popFirst() else { throw bad }
            v |= UInt64(c & 0x7f) << s
            if c & 0x80 == 0 { return v }
        }
        throw bad
    }

    private static func fields(_ bytes: ArraySlice<UInt8>, _ body: (UInt64, Value) throws -> Void) throws {
        var b = bytes
        while !b.isEmpty {
            let key = try varint(&b)
            switch key & 7 {
            case 0: try body(key >> 3, .int(try varint(&b)))
            case 2:
                let n = try varint(&b)
                guard n <= UInt64(b.count) else { throw bad }
                try body(key >> 3, .bytes(b.prefix(Int(n))))
                b = b.dropFirst(Int(n))
            case 1, 5:
                let n = key & 7 == 1 ? 8 : 4
                guard b.count >= n else { throw bad }
                b = b.dropFirst(n)
                try body(key >> 3, .other)
            default: throw bad
            }
        }
    }

    init(_ b: [UInt8]) throws {
        try ONNX.fields(b[...]) { n, v in if n == 7, case .bytes(let g) = v { try graph(g, 0) } }
    }

    private mutating func graph(_ b: ArraySlice<UInt8>, _ depth: Int) throws {
        guard depth < 8 else { throw ONNX.bad }
        try ONNX.fields(b) { n, v in
            guard case .bytes(let s) = v else { return }
            if n == 1 { try node(s, depth) }
            if n == 5 { let (k, t) = try ONNX.tensor(s); tensors[k] = t }
        }
    }

    private mutating func node(_ b: ArraySlice<UInt8>, _ depth: Int) throws {
        var output: String?, value: [Float]?
        try ONNX.fields(b) { n, v in
            guard case .bytes(let s) = v else { return }
            if n == 2, output == nil { output = String(decoding: s, as: UTF8.self) }
            if n == 5 {
                try ONNX.fields(s) { an, av in
                    guard case .bytes(let a) = av else { return }
                    if an == 5 { value = try ONNX.tensor(a).1 }
                    if an == 6 { try graph(a, depth + 1) }
                }
            }
        }
        if let output, let value { tensors[output] = value }
    }

    private static func tensor(_ b: ArraySlice<UInt8>) throws -> (String, [Float]) {
        var name = "", type: UInt64 = 0, raw: ArraySlice<UInt8> = []
        try fields(b) { n, v in
            switch (n, v) {
            case (2, .int(let t)): type = t
            case (8, .bytes(let s)): name = String(decoding: s, as: UTF8.self)
            case (4, .bytes(let s)), (9, .bytes(let s)): raw = s
            default: break
            }
        }
        return (name, type == 1 ? Array(raw).floats(0, raw.count / 4) : [])
    }
}

struct VADState {
    var h = zeros(128), c = zeros(128), ctx = zeros(64)
}

final class VAD: Sendable {
    static let chunk = 512
    private struct Conv { let w: Linear, stride: Int }
    private let basis: Packed, convs: [Conv], ih: Linear, hh: Linear, outW: [Float], outB: Float

    init(_ bytes: [UInt8]) throws {
        let g = try ONNX(bytes)
        let pfx = g.tensors["16k/stft.forward_basis_buffer"] != nil ? "16k/" : "If_0_then_branch__Inline_0__"
        func w(_ k: String, _ n: Int) throws -> [Float] {
            guard let v = g.tensors[pfx + k], v.count == n else { throw ASRError("silero_vad.onnx 版本不符（需要 v5 或 v6）") }
            return v
        }
        basis = Packed(rows: try w("stft.forward_basis_buffer", 258 * 256), 258, 256)
        convs = try [(129, 128, 1), (128, 64, 2), (64, 64, 2), (64, 128, 1)].enumerated().map { i, s in
            let (cin, cout, st) = s
            return Conv(w: Linear(w: Packed(rows: try w("encoder.\(i).reparam_conv.weight", cout * cin * 3), cout, cin * 3),
                                  b: try w("encoder.\(i).reparam_conv.bias", cout)), stride: st)
        }
        ih = Linear(w: Packed(rows: try w("decoder.rnn.weight_ih", 512 * 128), 512, 128), b: try w("decoder.rnn.bias_ih", 512))
        hh = Linear(w: Packed(rows: try w("decoder.rnn.weight_hh", 512 * 128), 512, 128), b: try w("decoder.rnn.bias_hh", 512))
        outW = try w("decoder.decoder.2.weight", 128)
        outB = try w("decoder.decoder.2.bias", 1)[0]
    }

    func callAsFunction(_ st: inout VADState, _ x: ArraySlice<Float>) -> Float {
        var a = st.ctx + x
        for i in 0..<64 { a.append(a[574 - i]) } // 右側鏡射
        st.ctx = Array(x.suffix(64))
        var frames = zeros(4 * 256)
        for i in 0..<4 { for j in 0..<256 { frames[i * 256 + j] = a[i * 128 + j] } }
        let s = basis.multiply(frames, 4)
        var h = zeros(4 * 129)
        for i in 0..<4 { for k in 0..<129 {
            let re = s[i * 258 + k], im = s[i * 258 + 129 + k]
            h[i * 129 + k] = (re * re + im * im).squareRoot()
        } }
        var (t, ch) = (4, 129)
        for c in convs {
            let to = (t - 1) / c.stride + 1
            h = c.w(conv3Columns(h, t, ch, to, c.stride), to)
            mapInPlace(&h) { $0 > 0 ? $0 : 0 }
            (t, ch) = (to, c.w.n)
        }
        var g = ih(h, 1)
        addTo(&g, hh(st.h, 1))
        var z = outB
        for j in 0..<128 {
            st.c[j] = sigmoid(g[128 + j]) * st.c[j] + sigmoid(g[j]) * ftanh(g[256 + j])
            st.h[j] = sigmoid(g[384 + j]) * ftanh(st.c[j])
            z += max(st.h[j], 0) * outW[j]
        }
        return sigmoid(z)
    }
}

/// 核寬 3、補 1 的一維卷積展開成矩陣乘法的輸入：每列 [通道][3 個時間點]。
func conv3Columns(_ x: [Float], _ t: Int, _ ch: Int, _ to: Int, _ stride: Int) -> [Float] {
    var y = zeros(to * ch * 3)
    for i in 0..<to { for j in 0..<3 {
        let s = i * stride + j - 1
        if s < 0 || s >= t { continue }
        for c in 0..<ch { y[(i * ch + c) * 3 + j] = x[s * ch + c] }
    } }
    return y
}
