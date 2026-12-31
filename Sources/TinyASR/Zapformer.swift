import Foundation
#if canImport(AppleBackend)
import AppleBackend
#endif

/// Zapformer 編碼器（整段前後文）。

private func swash(_ x: inout [Float]) { mapInPlace(&x) { 0.25 * softplus(4 * $0 - 1) - 0.08 * $0 - 0.078_315_42 } }
private func silu(_ x: inout [Float]) { mapInPlace(&x) { $0 * sigmoid($0) } }

private struct RMSNorm {
    let scale: Float, eps2: Float
    init(_ f: TensorFile, _ k: String) throws {
        scale = try f.scalar(k + ".scale")
        let e = try f.scalar(k + ".eps")
        eps2 = max(e * e, 1e-12)
    }
    func apply(_ x: inout [Float], _ d: Int) {
        let t = x.count / d
        x.withUnsafeMutableBufferPointer { x in
            for i in 0..<t {
                let r = x.baseAddress! + i * d
                let m = scale / (sumSquares(r, d) / Float(d) + eps2).squareRoot()
                for c in 0..<d { r[c] *= m }
            }
        }
    }
}

private struct FeedForward {
    let inp: Linear, out: Linear
    init(_ f: TensorFile, _ k: String, _ d: Int) throws {
        inp = try f.linear(k + ".in_proj", d)
        out = try f.linear(k + ".out_proj", inp.n, rows: d)
    }
    func add(to x: inout [Float], _ t: Int) {
        var h = inp(x, t)
        silu(&h)
        addTo(&x, out(h, t))
    }
}

/// 到目前為止的平均（t x d），逐通道乘上 w。
private func runningMean(_ x: [Float], _ t: Int, _ w: [Float]) -> [Float] {
    let d = w.count
    var sum = zeros(d), y = zeros(t * d)
    for i in 0..<t {
        let inv = 1 / Float(i + 1)
        for c in 0..<d {
            sum[c] += x[i * d + c]
            y[i * d + c] = sum[c] * inv * w[c]
        }
    }
    return y
}

private struct ConvModule {
    let inp: Linear, out: Linear, dw: Vec, mean: Vec, dim: Int, kernel: Int

    init(_ f: TensorFile, _ k: String, _ d: Int, _ kernel: Int) throws {
        (dim, self.kernel) = (d, kernel)
        inp = try f.linear(k + ".in_proj", d, rows: 2 * d)
        out = try f.linear(k + ".out_proj", d, rows: d)
        dw = try f.share(transpose(try f.vec(k + ".depthwise_conv.weight", d * kernel), d, kernel))
        mean = try f.shared(k + ".weighted_mean.weights", d)
    }

    func add(to x: inout [Float], _ t: Int) {
        let (d, k) = (dim, kernel)
        var xs = x
        mapInPlace(&xs) { $0 * 3 }
        let xy = inp(xs, t)
        var a = zeros(t * d)
        for i in 0..<t { for c in 0..<d { a[i * d + c] = xy[i * 2 * d + c] } }
        var h = runningMean(a, t, mean.v)
        h.withUnsafeMutableBufferPointer { h in a.withUnsafeBufferPointer { a in dw.v.withUnsafeBufferPointer { dw in xy.withUnsafeBufferPointer { xy in
            let (h, a, dw, xy) = (h.baseAddress!, a.baseAddress!, dw.baseAddress!, xy.baseAddress!)
            parallelRows(t, work: t * d * k) { i0, n in
                for i in i0..<i0 + n {
                    let o = h + i * d, gate = xy + (2 * i + 1) * d
                    for j in max(0, k - 1 - i)..<k {
                        let w = dw + j * d, s = a + (i + j - (k - 1)) * d
                        for c in 0..<d { o[c] += w[c] * s[c] }
                    }
                    for c in 0..<d { o[c] *= sigmoid(gate[c]) }
                }
            }
        } } } }
        silu(&h)
        addTo(&x, out(h, t))
    }
}

private let freqCount = 64

private struct Attention {
    let norm: RMSNorm, qkp: Linear, rel: Packed, vg: Linear, mean: Vec, out: Linear
    let heads: Int, qd: Int, pd: Int, vd: Int

    init(_ f: TensorFile, _ k: String, _ d: Int, heads: Int, qd: Int, pd: Int, vd: Int) throws {
        (self.heads, self.qd, self.pd, self.vd) = (heads, qd, pd, vd)
        norm = try RMSNorm(f, k + ".in_norm")
        qkp = try f.linear(k + ".qkp_in_proj", d, rows: heads * (2 * qd + pd))
        rel = try f.matrix(rows: try f.vec(k + ".rel_pos.weight", heads * pd * 2 * freqCount), heads * pd, 2 * freqCount)
        vg = try f.linear(k + ".vg_in_proj", d, rows: 3 * heads * vd)
        mean = try f.shared(k + ".weighted_mean.weights", heads * vd)
        out = try f.linear(k + ".out_proj", heads * vd, rows: d)
    }

    func callAsFunction(_ xq: [Float], _ xv: [Float], _ t: Int, _ d: Int, _ basis: [Float]) -> [Float] {
        let (h, qd, pd) = (heads, qd, pd)
        let vdim = h * vd, w = h * (2 * qd + pd), lags = 2 * t - 1
        var xn = xq
        norm.apply(&xn, d)
        let y = qkp(xn, t)
        let rb = transpose(rel.multiply(basis, lags), lags, h * pd) // 各頭各位置維度 x 相對距離
        let g = vg(xv, t)
        var v = zeros(t * vdim)
        for i in 0..<t {
            let src = i * 3 * vdim
            for c in 0..<vdim { v[i * vdim + c] = g[src + c] * sigmoid(g[src + vdim + c]) }
        }
        let wm = runningMean(v, t, mean.v)

        var scores = zeros(h * t * t)
        let ks = 1 / Float(qd).squareRoot()
        scores.withUnsafeMutableBufferPointer { sc in y.withUnsafeBufferPointer { y in rb.withUnsafeBufferPointer { rb in
            let (sc, y, rb) = (sc.baseAddress!, y.baseAddress!, rb.baseAddress!)
            parallelFor(h, work: h * t * t * (qd + pd)) { hi in
                let o = sc + hi * t * t
                var q = zeros(t * qd)
                for i in 0..<t { for c in 0..<qd { q[i * qd + c] = y[i * w + hi * qd + c] * ks } }
                Packed(rows: y + (h + hi) * qd, t, qd, stride: w).multiply(q, t, into: o)
                for i in 0..<t {
                    for c in 0..<pd {
                        addScaled(o + i * t, rb + (hi * pd + c) * lags + t - 1 - i, y[i * w + 2 * h * qd + hi * pd + c], t)
                    }
                    softmax(o + i * t, t)
                }
            }
        } } }
        var o = attend(scores, h, t, v, vd)
        for i in 0..<t {
            let row = i * vdim, gate = (i * 3 + 2) * vdim
            for c in 0..<vdim {
                let v: Float = o[row + c] + wm[row + c]
                o[row + c] = v * sigmoid(g[gate + c])
            }
        }
        return out(o, t)
    }
}

private struct Layer {
    let ff1: FeedForward, attn: Attention, conv: ConvModule?, ff2: FeedForward?
    let scale: Float, offset: Float, ballastFrames: Float, ballastSum: Float

    init(_ f: TensorFile, _ p: String, _ d: Int, heads: Int, qd: Int, pd: Int, vd: Int, kernel: Int) throws {
        ff1 = try FeedForward(f, p + ".feed_forward1", d)
        attn = try Attention(f, p + ".self_attn", d, heads: heads, qd: qd, pd: pd, vd: vd)
        conv = kernel > 0 ? try ConvModule(f, p + ".conv_module", d, kernel) : nil
        ff2 = kernel > 0 ? try FeedForward(f, p + ".feed_forward2", d) : nil
        scale = try f.scalar(p + ".norm.scale")
        offset = try f.scalar(p + ".norm.offset")
        let rms = try f.scalar(p + ".norm.ballast_rms")
        ballastFrames = 100 * abs(try f.scalar(p + ".norm.ballast_frames"))
        ballastSum = ballastFrames * rms * rms
    }

    func forward(_ x: inout [Float], _ t: Int, _ d: Int, _ basis: [Float]) {
        let orig = x
        ff1.add(to: &x, t)
        addTo(&x, attn(orig, x, t, d, basis))
        conv?.add(to: &x, t)
        ff2?.add(to: &x, t)
        x.withUnsafeMutableBufferPointer { x in orig.withUnsafeBufferPointer { o in
            var run = ballastSum
            for i in 0..<t {
                let r = x.baseAddress! + i * d, o = o.baseAddress! + i * d
                for c in 0..<d { r[c] = o[c] + 0.25 * (r[c] - o[c]) }
                run += sumSquares(r, d) / Float(d)
                let m = scale * ((ballastFrames + Float(i + 1)) / max(run, 1e-12)).squareRoot() + offset
                for c in 0..<d {
                    var v = r[c] * m
                    v = v < -5 ? -5 : v
                    r[c] = v > 5 ? 5 : v
                }
            }
        } }
    }
}

/// 相對距離 -(t-1) ... t-1 的三角窗頻率基底，每列 [實部 64 | 虛部 64]。
private func frequencyBasis(_ t: Int) -> [Float] {
    let n = freqCount, low = 0.001
    let lo = log(low), hi = log(1 + low)
    var f = [Double](repeating: 0, count: n)
    for k in 1..<n {
        let a = lo + (hi - lo) * Double(k) / Double(n - 1)
        f[k] = Double.pi * (exp(a) - low)
    }
    // 與左、右相鄰頻率的間距；兩端沿用最近的一個
    var wl = f, wr = f
    for k in 0..<n {
        wl[k] = f[max(k, 1)] - f[max(k, 1) - 1]
        wr[k] = f[min(k + 1, n - 1)] - f[min(k + 1, n - 1) - 1]
    }
    var b = zeros((2 * t - 1) * 2 * n)
    for k in 0..<n { b[(t - 1) * 2 * n + k] = 1 }
    b.withUnsafeMutableBufferPointer { b in
        let b = b.baseAddress!
        parallelFor(t - 1, work: t * n * 100) { i in
            let dt = Double(i + 1), pos = b + (t + i) * 2 * n, neg = b + (t - 2 - i) * 2 * n
            for k in 0..<n {
                let a = f[k] * dt, r = (f[k] - wr[k]) * dt, l = (f[k] + wl[k]) * dt
                let s = 1 / (0.5 * (wl[k] + wr[k]) * dt * dt)
                let rr: Double = (cos(a) - cos(r)) / wr[k], rl: Double = (cos(a) - cos(l)) / wl[k]
                let ir: Double = (sin(a) - sin(r)) / wr[k], il: Double = (sin(a) - sin(l)) / wl[k]
                let re = Float((rr + rl) * s), im = Float((ir + il) * s)
                pos[k] = re; pos[n + k] = im
                neg[k] = re; neg[n + k] = -im
            }
        }
    }
    return b
}

private struct Stack {
    let ds: Int, dim: Int, proj: Linear, projT: Linear, inputScale: Float, residual: [Float], layers: [Layer]

    init(_ f: TensorFile, _ s: Int, d0: Int) throws {
        func g(_ k: String, _ r: ClosedRange<Int>) throws -> Int { try f.setting("\(k).\(s)", r) }
        dim = try g("encoder_dim", 4...4096)
        ds = try g("downsampling_factor", 1...64)
        let nl = try g("num_encoder_layers", 1...64), base = "encoder.encoders.\(s)", full = d0 * ds, d = dim
        let w = try f.vec(base + ".proj.weight", dim * full)
        proj = Linear(w: try f.matrix(rows: w, dim, full), b: nil)
        projT = Linear(w: try f.matrix(cols: w, dim, full), b: nil)
        inputScale = try f.scalar(base + ".input_scale")
        residual = try f.vec(base + ".residual_scales", nl + 1)
        layers = try (0..<nl).map {
            try Layer(f, base + ".layers.\($0)", d, heads: g("num_heads", 1...64), qd: g("query_head_dim", 1...1024),
                      pd: g("pos_head_dim", 1...1024), vd: g("value_head_dim", 1...1024), kernel: g("cnn_module_kernel", 0...255))
        }
    }

    func forward(_ x: inout [Float], _ tFull: Int) {
        let t = tFull / ds
        var src = proj(x, t)
        var acc = src
        mapInPlace(&acc) { $0 * residual[0] }
        mapInPlace(&src) { $0 * inputScale }
        let basis = frequencyBasis(t)
        for (l, layer) in layers.enumerated() {
            layer.forward(&src, t, dim, basis)
            acc.withUnsafeMutableBufferPointer { addScaled($0.baseAddress!, src, residual[l + 1], src.count) }
        }
        addTo(&x, projT(acc, t))
    }
}

struct Zapformer: Encoder {
    private let embed: Embed, stacks: [Stack], outNorm: RMSNorm, dsMax: Int, outDs: Int
    let inputDim: Int
    var outputDim: Int { inputDim * outDs }

    init(_ f: TensorFile) throws {
        let d0 = try f.setting("encoder_dim.0", 4...4096)
        inputDim = d0
        outDs = f.cfg["output_downsampling_factor"] == nil ? 2 : try f.setting("output_downsampling_factor", 1...16)
        stacks = try (0..<(try f.setting("n_stacks", 1...16))).map { try Stack(f, $0, d0: d0) }
        dsMax = stacks.map(\.ds).max()!
        let (m, o) = (dsMax, outDs)
        guard m % o == 0, stacks.allSatisfy({ m % $0.ds == 0 }) else { throw ASRError("模型降取樣設定不符") }
        outNorm = try RMSNorm(f, "encoder.out_norm")
        embed = try Embed(f, dim: d0, layers: [0, 3, 5], channels: [16, 64, 128])
    }

    func encode(_ feats: [Float], _ t0: Int, _ lang: [Float]) -> ([Float], Int) {
        var (x, t) = embed(feats, t0, act: swash, actPw: swash)
        let d = inputDim
        for i in 0..<t { for c in 0..<d { x[i * d + c] = x[i * d + c] * 0.15 + lang[c] } }
        // 重複最後一格，補到最大降取樣倍率的整數倍
        let tp = (t + dsMax - 1) / dsMax * dsMax
        let last = Array(x[((t - 1) * d)...])
        for _ in t..<tp { x += last }
        for s in stacks { s.forward(&x, tp) }
        let to = (t + outDs - 1) / outDs
        x.removeLast(x.count - to * outputDim)
        outNorm.apply(&x, outputDim)
        return (x, to)
    }
}

// MARK: - GPU

#if canImport(AppleBackend)

extension ConvModule {
    fileprivate func add(to x: GPUTensor, _ t: Int, on g: TTXPass) {
        let k = g.mark(), z = g.product(x, t, inp.w, scale: 3), h = g.scratch(t * dim)
        g.run("bias_activate", 2 * dim, t, [z, inp.b!.gpu!], [2 * dim, 0])
        g.run("running_mean", dim, 1, [z, mean.gpu!, h], [dim, 2 * dim, t])
        g.run("gated_conv", dim, t, [h, z, dw.gpu!], [dim, kernel])
        g.addLinear(x, h, t, out)
        g.reset(k)
    }
}

extension Attention {
    /// 查詢與鍵來自 xq，值來自 x，結果加到 x
    fileprivate func add(to x: GPUTensor, _ xq: GPUTensor, _ t: Int, _ d: Int, _ basis: GPUTensor, on g: TTXPass) {
        let k = g.mark(), vdim = heads * vd
        let xn = g.scratch(t * d), v = g.scratch(t * vdim), m = g.scratch(t * vdim)
        g.run("rms_norm", 1, t, [xq, xn], [d], [norm.scale, norm.eps2])
        let s = g.attention(g.linear(xn, t, qkp), t, heads: heads, qd: qd, pd: pd,
                            pos: g.product(basis, 2 * t - 1, rel), scale: 1 / Double(qd).squareRoot())
        let z = g.linear(x, t, vg)
        g.run("glu", vdim, t, [z, v], [vdim, 3 * vdim])
        g.run("running_mean", vdim, 1, [v, mean.gpu!, m], [vdim, vdim, t])
        let o = g.attend(s, heads: heads, t, v, vd)
        g.run("gate_values", vdim, t, [o, m, z], [vdim])
        g.addLinear(x, o, t, out)
        g.reset(k)
    }
}

extension Layer {
    fileprivate func forward(_ x: GPUTensor, _ t: Int, _ d: Int, _ basis: GPUTensor, on g: TTXPass) {
        let k = g.mark(), orig = g.scratch(t * d), e = g.scratch(t)
        g.run("scaled", d, t, [x, orig], [d], [1])
        g.addFeedForward(x, t, ff1.inp, .silu, ff1.out)
        attn.add(to: x, orig, t, d, basis, on: g)
        conv?.add(to: x, t, on: g)
        if let ff2 { g.addFeedForward(x, t, ff2.inp, .silu, ff2.out) }
        g.run("blend_energy", 1, t, [orig, x, e], [d])
        g.run("running_scale", 1, 1, [e], [t], [scale, offset, ballastFrames, ballastSum])
        g.run("scale_rows", d, t, [x, e], [d])
        g.reset(k)
    }
}

extension Stack {
    fileprivate func forward(_ x: GPUTensor, _ tFull: Int, on g: TTXPass) {
        let k = g.mark(), t = tFull / ds, src = g.linear(x, t, proj), acc = g.scratch(t * dim), y = g.scratch(t * dim)
        g.run("scaled", dim, t, [src, acc], [dim], [residual[0]])
        g.run("scaled", dim, t, [src, y], [dim], [inputScale])
        let basis = g.upload(frequencyBasis(t))
        for (l, layer) in layers.enumerated() {
            layer.forward(y, t, dim, basis, on: g)
            g.run("add_scaled", dim, t, [y, acc], [dim], [residual[l + 1]])
        }
        let full = projT.n
        g.run("add_scaled", full, t, [g.product(acc, t, projT.w), x], [full], [1])
        g.reset(k)
    }
}

extension Zapformer {
    func encode(_ feats: [Float], _ t0: Int, _ lang: [Float], on g: TTXPass) -> ([Float], Int)? {
        let (e, t) = embed.encode(feats, t0, act: .swash, actPw: .swash, on: g)
        let d = inputDim, tp = (t + dsMax - 1) / dsMax * dsMax, x = g.scratch(tp * d)
        g.run("scale_language", d, tp, [e, g.upload(lang), x], [d, t], [0.15])
        for s in stacks { s.forward(x, tp, on: g) }
        let to = (t + outDs - 1) / outDs, y = g.scratch(to * outputDim)
        g.run("rms_norm", 1, to, [x, y], [outputDim], [outNorm.scale, outNorm.eps2])
        return g.read(y, to * outputDim).map { ($0, to) }
    }
}

#endif
