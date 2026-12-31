import Foundation
#if canImport(AppleBackend)
import AppleBackend
#endif

/// 兩種編碼器共用的前端：Kaldi log-mel 特徵，以及卷積 + ConvNeXt。

/// 每 10 ms 一格、80 個 mel 頻帶（25 ms povey 窗、預加重 0.97、512 點頻譜、20 - 7600 Hz）。
enum Fbank {
    static let bins = 80
    private static let len = 400, shift = 160, half = 256

    /// 加窗後的 DFT 基底：前 256 列實部、後 256 列虛部。
    private static let dft: Packed = {
        var m = zeros(2 * half * len)
        for n in 0..<len {
            let w = pow(0.5 - 0.5 * cos(2 * Double.pi * Double(n) / Double(len - 1)), 0.85)
            for k in 0..<half {
                let a = 2 * Double.pi * Double(k * n % 512) / 512
                m[k * len + n] = Float(cos(a) * w)
                m[(half + k) * len + n] = Float(sin(a) * w)
            }
        }
        return Packed(rows: m, 2 * half, len)
    }()

    private static let mel: [(first: Int, w: [Float])] = {
        func scale(_ f: Double) -> Double { 1127 * log(1 + f / 700) }
        let lo = scale(20), hi = scale(7600), delta = (hi - lo) / Double(bins + 1)
        return (0..<bins).map { b in
            let l = lo + Double(b) * delta, c = l + delta, r = c + delta
            var first = -1, w: [Float] = []
            for i in 0..<half {
                let m = scale(Double(i) * 16000 / 512)
                if m > l, m < r {
                    if first < 0 { first = i }
                    let v: Double = m <= c ? (m - l) / (c - l) : (r - m) / (r - c)
                    w.append(Float(v))
                }
            }
            return (first, w)
        }
    }()

    static func frameCount(_ samples: Int) -> Int { (samples + shift / 2) / shift }

    static func features(_ x: [Float]) -> (v: [Float], t: Int) {
        let t = frameCount(x.count), n = x.count
        var out = zeros(t * bins)
        let (dft, mel) = (Fbank.dft, Fbank.mel)
        out.withUnsafeMutableBufferPointer { o in
            let o = o.baseAddress!
            parallelRows(t, block: 64, work: t * 200_000) { t0, c in
                var win = zeros(c * len)
                for i in 0..<c {
                    let start = (t0 + i) * shift + shift / 2 - len / 2
                    for j in 0..<len {
                        var s = start + j
                        while s < 0 || s >= n { // 兩端鏡射
                            if s < 0 { s = -s - 1 } else { s = 2 * n - 1 - s }
                        }
                        win[i * len + j] = x[s]
                    }
                    win.withUnsafeMutableBufferPointer { w in
                        let w = w.baseAddress! + i * len
                        let mean = sum(w, len) / Float(len)
                        for j in 0..<len { w[j] -= mean }
                        for j in stride(from: len - 1, to: 0, by: -1) { w[j] -= 0.97 * w[j - 1] }
                        w[0] -= 0.97 * w[0]
                    }
                }
                let s = dft.multiply(win, c)
                var p = zeros(half)
                for i in 0..<c {
                    for k in 0..<half {
                        let re = s[i * 2 * half + k], im = s[(i * 2 + 1) * half + k]
                        p[k] = re * re + im * im
                    }
                    for (b, f) in mel.enumerated() {
                        var e: Float = 0
                        for (j, w) in f.w.enumerated() { e += w * p[f.first + j] }
                        o[(t0 + i) * bins + b] = logf(max(e, Float.ulpOfOne))
                    }
                }
            }
        }
        return (out, t)
    }
}

/// 三層 3x3 卷積 + ConvNeXt + 投影。影像排列為 時間 x 頻率 x 通道。
struct Embed: Sendable {
    private static let fw = 19, ch = 128
    private let convs: [Linear]
    private let dw: Vec // 49 x 128
    private let dwBias: Vec
    private let pw1: Linear, pw2: Linear, out: Linear

    /// `layers`：三層卷積在檔案內的編號；`channels`：各層通道數。
    init(_ f: TensorFile, dim: Int, layers: [Int], channels: [Int]) throws {
        var cin = 1
        convs = try zip(layers, channels).map { l, c in
            defer { cin = c }
            let ci = cin
            return try f.permuted("encoder_embed.conv.\(l)", c, 9 * ci) { ($0 % ci) * 9 + $0 / ci }
        }
        let ch = Embed.ch, fw = Embed.fw
        dw = try f.share(transpose(try f.vec("encoder_embed.convnext.depthwise_conv.weight", ch * 49), ch, 49))
        dwBias = try f.shared("encoder_embed.convnext.depthwise_conv.bias", ch)
        pw1 = try f.linear("encoder_embed.convnext.pointwise_conv1", ch)
        pw2 = try f.linear("encoder_embed.convnext.pointwise_conv2", pw1.n, rows: ch)
        out = try f.permuted("encoder_embed.out", dim, fw * ch) { ($0 % ch) * fw + $0 / ch }
    }

    private func conv(_ x: [Float], _ t: Int, _ f: Int, _ cin: Int, _ lin: Linear, st: Int, sf: Int, pf: Int,
                      act: (inout [Float]) -> Void) -> ([Float], Int, Int) {
        let to = (t - 3) / st + 1, fo = (f + 2 * pf - 3) / sf + 1, n = lin.n
        var y = zeros(to * fo * n)
        y.withUnsafeMutableBufferPointer { y in
            let y = y.baseAddress!
            parallelRows(to, block: 8, work: to * fo * 9 * cin * n) { i0, c in
                var col = zeros(c * fo * 9 * cin)
                for i in 0..<c { for j in 0..<fo { for a in 0..<3 { for b in 0..<3 {
                    let ff = j * sf + b - pf
                    if ff < 0 || ff >= f { continue }
                    let s = (((i0 + i) * st + a) * f + ff) * cin
                    let d = ((i * fo + j) * 9 + a * 3 + b) * cin
                    for k in 0..<cin { col[d + k] = x[s + k] }
                } } } }
                var r = lin(col, c * fo)
                act(&r)
                (y + i0 * fo * n).update(from: r, count: r.count)
            }
        }
        return (y, to, fo)
    }

    /// 特徵（t x 80）-> （t' x dim），t' = (t - 7) / 2 + 1
    func callAsFunction(_ feats: [Float], _ t: Int, act: (inout [Float]) -> Void, actPw: (inout [Float]) -> Void) -> ([Float], Int) {
        let (fw, ch) = (Embed.fw, Embed.ch)
        let (x0, t0, f0) = conv(feats, t, 80, 1, convs[0], st: 1, sf: 1, pf: 1, act: act)
        let (x1, t1, f1) = conv(x0, t0, f0, convs[0].n, convs[1], st: 2, sf: 2, pf: 0, act: act)
        let (x, tc, _) = conv(x1, t1, f1, convs[1].n, convs[2], st: 1, sf: 2, pf: 0, act: act)
        let row = fw * ch
        var z = zeros(tc * row)
        z.withUnsafeMutableBufferPointer { z in
            let z = z.baseAddress!
            parallelRows(tc, block: 4, work: tc * fw * (2 * ch * pw1.n + 49 * ch)) { i0, c in
                var y = zeros(c * row)
                y.withUnsafeMutableBufferPointer { y in x.withUnsafeBufferPointer { x in dw.v.withUnsafeBufferPointer { dw in
                    let (y, x, dw) = (y.baseAddress!, x.baseAddress!, dw.baseAddress!)
                    for i in 0..<c { for f in 0..<fw {
                        let a = y + i * row + f * ch
                        for k in 0..<ch { a[k] = dwBias.v[k] }
                        for dt in 0..<7 {
                            let tt = i0 + i + dt - 3
                            if tt < 0 || tt >= tc { continue }
                            for df in max(0, 3 - f)..<min(7, fw + 3 - f) {
                                let w = dw + (dt * 7 + df) * ch, s = x + tt * row + (f + df - 3) * ch
                                for k in 0..<ch { a[k] += w[k] * s[k] }
                            }
                        }
                    } }
                } } }
                var h = pw1(y, c * fw)
                actPw(&h)
                let r = pw2(h, c * fw)
                for i in 0..<c * row { z[i0 * row + i] = r[i] + x[i0 * row + i] }
            }
        }
        return (out(z, tc), tc)
    }

    #if canImport(AppleBackend)
    /// GPU 版，步驟與上面相同
    func encode(_ feats: [Float], _ t: Int, act: Activation, actPw: Activation, on g: TTXPass) -> (GPUTensor, Int) {
        let (fw, ch) = (Embed.fw, Embed.ch)
        var x = g.upload(feats), t = t, f = 80, cin = 1
        for (l, s) in zip(convs, [(st: 1, sf: 1, pf: 1), (st: 2, sf: 2, pf: 0), (st: 1, sf: 2, pf: 0)]) {
            let to = (t - 3) / s.st + 1, fo = (f + 2 * s.pf - 3) / s.sf + 1
            let col = g.scratch(to * fo * 9 * cin)
            g.run("conv_columns", 9 * cin, to * fo, [x, col], [cin, f, fo, s.st, s.sf, s.pf])
            x = g.linear(col, to * fo, l, act)
            (t, f, cin) = (to, fo, l.n)
        }
        let y = g.scratch(t * fw * ch)
        g.run("depthwise7", ch, t * fw, [x, dw.gpu!, dwBias.gpu!, y], [t, fw, ch])
        g.addLinear(x, g.linear(y, t * fw, pw1, actPw), t * fw, pw2)
        return (g.linear(x, t, out), t)
    }
    #endif
}
