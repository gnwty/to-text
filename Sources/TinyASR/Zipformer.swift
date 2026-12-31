import Foundation
#if canImport(AppleBackend)
import AppleBackend
#endif

/// Zipformer2 編碼器（整段前後文）。啟動值排列為 時間 x 通道。

private func swooshL(_ x: inout [Float]) { mapInPlace(&x) { softplus($0 - 4) - 0.08 * $0 - 0.035 } }
private func swooshR(_ x: inout [Float]) { mapInPlace(&x) { softplus($0 - 1) - 0.08 * $0 - 0.313_261_7 } }

private struct BiasNorm {
    let bias: Vec, scale: Float
    init(_ f: TensorFile, _ k: String, _ d: Int) throws {
        bias = try f.shared(k + ".bias", d)
        scale = exp(try f.scalar(k + ".log_scale"))
    }
    func apply(_ x: inout [Float]) {
        let d = bias.count, t = x.count / d
        x.withUnsafeMutableBufferPointer { x in
            for i in 0..<t {
                let r = x.baseAddress! + i * d
                let s = scale / (sumSquaredDiff(r, bias.v, d) / Float(d)).squareRoot()
                for c in 0..<d { r[c] *= s }
            }
        }
    }
}

/// x = orig + (x - orig) * scale（逐通道）
private func bypass(_ orig: [Float], _ x: inout [Float], _ scale: [Float]) {
    let d = scale.count, t = x.count / d
    x.withUnsafeMutableBufferPointer { x in orig.withUnsafeBufferPointer { o in scale.withUnsafeBufferPointer { s in
        for i in 0..<t {
            let a = x.baseAddress! + i * d, b = o.baseAddress! + i * d
            for c in 0..<d { a[c] = b[c] + (a[c] - b[c]) * s[c] }
        }
    } } }
}

/// 每個頭：權重（t x t）乘上值（t x heads*d 的對應欄），接回 t x heads*d。
func attend(_ wts: [Float], _ heads: Int, _ t: Int, _ v: [Float], _ d: Int) -> [Float] {
    let vd = heads * d
    var out = zeros(t * vd)
    out.withUnsafeMutableBufferPointer { out in wts.withUnsafeBufferPointer { wts in v.withUnsafeBufferPointer { v in
        let (out, wts, v) = (out.baseAddress!, wts.baseAddress!, v.baseAddress!)
        parallelFor(heads, work: heads * t * t * d) { h in
            let r = Packed(cols: v + h * d, t, d, stride: vd).multiply(wts + h * t * t, t)
            for i in 0..<t { for c in 0..<d { out[i * vd + h * d + c] = r[i * d + c] } }
        }
    } } }
    return out
}

private struct FeedForward {
    let inp: Linear, out: Linear
    init(_ f: TensorFile, _ k: String, _ d: Int) throws {
        inp = try f.linear(k + ".in_proj", d)
        out = try f.linear(k + ".out_proj", inp.n, rows: d)
    }
    func add(to x: inout [Float], _ t: Int) {
        var h = inp(x, t)
        swooshL(&h)
        addTo(&x, out(h, t))
    }
}

private struct ConvModule {
    let inp: Linear, out: Linear, dim: Int, kernel: Int
    let causalW: Vec, causalB: Vec, chunkW: Vec, chunkB: Vec, scale: Vec

    init(_ f: TensorFile, _ k: String, _ d: Int, _ kernel: Int) throws {
        (dim, self.kernel) = (d, kernel)
        inp = try f.linear(k + ".in_proj", d, rows: 2 * d)
        out = try f.linear(k + ".out_proj", d, rows: d)
        let half = kernel / 2 + 1, p = k + ".depthwise_conv."
        causalW = try f.share(transpose(try f.vec(p + "causal_conv.weight", d * half), d, half))
        causalB = try f.shared(p + "causal_conv.bias", d)
        chunkW = try f.share(transpose(try f.vec(p + "chunkwise_conv.weight", d * kernel), d, kernel))
        chunkB = try f.shared(p + "chunkwise_conv.bias", d)
        let s = try f.vec(p + "chunkwise_conv_scale", 2 * d * kernel)
        scale = try f.share(transpose(Array(s[..<(d * kernel)]), d, kernel) + transpose(Array(s[(d * kernel)...]), d, kernel))
    }

    func add(to x: inout [Float], _ t: Int) {
        let (d, k) = (dim, kernel)
        let lp = k / 2
        let z = inp(x, t)
        var g = zeros(t * d)
        g.withUnsafeMutableBufferPointer { g in z.withUnsafeBufferPointer { z in
            let (g, z) = (g.baseAddress!, z.baseAddress!)
            parallelRows(t, work: t * d * 20) { i0, n in
                for i in i0..<i0 + n {
                    let o = g + i * d, a = z + i * 2 * d, b = a + d
                    for c in 0..<d { o[c] = a[c] * sigmoid(b[c]) }
                }
            }
        } }
        var y = zeros(t * d)
        y.withUnsafeMutableBufferPointer { y in g.withUnsafeBufferPointer { g in
            causalW.v.withUnsafeBufferPointer { cw in chunkW.v.withUnsafeBufferPointer { kw in scale.v.withUnsafeBufferPointer { sc in
                let (y, g, cw, kw, sc) = (y.baseAddress!, g.baseAddress!, cw.baseAddress!, kw.baseAddress!, sc.baseAddress!)
                parallelRows(t, work: t * d * (lp + 1 + k)) { i0, n in
                    var b = zeros(d)
                    b.withUnsafeMutableBufferPointer { b in
                        let b = b.baseAddress!
                        for i in i0..<i0 + n {
                            let a = y + i * d
                            for c in 0..<d { a[c] = causalB.v[c]; b[c] = chunkB.v[c] }
                            // 因果部分：只看目前與之前的格子
                            for u in max(0, lp - i)..<lp + 1 {
                                let w = cw + u * d, s = g + (i + u - lp) * d
                                for c in 0..<d { a[c] += w[c] * s[c] }
                            }
                            // 置中部分：整段範圍內，靠近兩端時調整比例
                            for u in max(0, lp - i)..<min(k, t + lp - i) {
                                let w = kw + u * d, s = g + (i + u - lp) * d
                                for c in 0..<d { b[c] += w[c] * s[c] }
                            }
                            let l = t < k || i < k ? sc + i * d : nil
                            let r = t < k || i >= t - k ? sc + (k + i - (t - k)) * d : nil
                            if let l, let r {
                                for c in 0..<d { a[c] += b[c] * (1 + l[c] + r[c]) }
                            } else if let e = l ?? r {
                                for c in 0..<d { a[c] += b[c] * (1 + e[c]) }
                            } else {
                                for c in 0..<d { a[c] += b[c] }
                            }
                        }
                    }
                }
            } } }
        } }
        swooshR(&y)
        addTo(&x, out(y, t))
    }
}

private struct Layer {
    let attnIn: Linear, attnPos: Linear, heads: Int, qd: Int, pd: Int
    let ff: [FeedForward], conv: [ConvModule]
    let nlIn: Linear, nlOut: Linear, saIn: [Linear], saOut: [Linear]
    let norm: BiasNorm, bypassEnd: Vec, bypassMid: Vec

    init(_ f: TensorFile, _ p: String, dim: Int, heads: Int, qd: Int, pd: Int, kernel: Int, posDim: Int) throws {
        (self.heads, self.qd, self.pd) = (heads, qd, pd)
        attnIn = try f.linear(p + ".self_attn_weights.in_proj", dim, rows: heads * (2 * qd + pd))
        attnPos = try f.linear(p + ".self_attn_weights.linear_pos", posDim, rows: heads * pd, bias: false)
        ff = try (1...3).map { try FeedForward(f, p + ".feed_forward\($0)", dim) }
        conv = try (1...2).map { try ConvModule(f, p + ".conv_module\($0)", dim, kernel) }
        let hid = 3 * dim / 4
        nlIn = try f.linear(p + ".nonlin_attention.in_proj", dim, rows: 3 * hid)
        nlOut = try f.linear(p + ".nonlin_attention.out_proj", hid, rows: dim)
        saIn = try (1...2).map { try f.linear(p + ".self_attn\($0).in_proj", dim) }
        saOut = try zip(1...2, saIn).map { try f.linear(p + ".self_attn\($0).out_proj", $1.n, rows: dim) }
        guard saIn.allSatisfy({ $0.n % heads == 0 }) else { throw ASRError("模型注意力層大小不符") }
        norm = try BiasNorm(f, p + ".norm", dim)
        bypassEnd = try f.shared(p + ".bypass.bypass_scale", dim)
        bypassMid = try f.shared(p + ".bypass_mid.bypass_scale", dim)
    }

    /// heads x t x t
    private func weights(_ x: [Float], _ t: Int, _ pe: [Float]) -> [Float] {
        let y = attnIn(x, t), w = attnIn.n, np = 2 * t - 1, h = heads
        let p = attnPos(pe, np)
        var out = zeros(h * t * t)
        out.withUnsafeMutableBufferPointer { out in y.withUnsafeBufferPointer { y in p.withUnsafeBufferPointer { p in
            let (out, y, p) = (out.baseAddress!, y.baseAddress!, p.baseAddress!)
            parallelFor(h, work: h * t * t * (qd + pd)) { hh in
                let o = out + hh * t * t
                var q = zeros(t * qd)
                for i in 0..<t { for c in 0..<qd { q[i * qd + c] = y[i * w + hh * qd + c] } }
                Packed(rows: y + h * qd + hh * qd, t, qd, stride: w).multiply(q, t, into: o)
                var pt = zeros(pd * np)
                for n in 0..<np { for c in 0..<pd { pt[c * np + n] = p[n * h * pd + hh * pd + c] } }
                pt.withUnsafeBufferPointer { pt in
                    for i in 0..<t {
                        let row = o + i * t
                        for c in 0..<pd {
                            addScaled(row, pt.baseAddress! + c * np + t - 1 - i, y[i * w + 2 * h * qd + hh * pd + c], t)
                        }
                        softmax(row, t)
                    }
                }
            }
        } } }
        return out
    }

    private func nonlinAttention(_ x: inout [Float], _ t: Int, _ wts: [Float]) {
        let z = nlIn(x, t), hid = nlOut.w.k
        var s = zeros(t * hid)
        for i in 0..<t { for c in 0..<hid { s[i * hid + c] = z[i * 3 * hid + hid + c] * ftanh(z[i * 3 * hid + c]) } }
        var o = attend(wts, 1, t, s, hid)
        for i in 0..<t { for c in 0..<hid { o[i * hid + c] *= z[i * 3 * hid + 2 * hid + c] } }
        addTo(&x, nlOut(o, t))
    }

    private func selfAttention(_ k: Int, _ x: inout [Float], _ t: Int, _ wts: [Float]) {
        addTo(&x, saOut[k](attend(wts, heads, t, saIn[k](x, t), saIn[k].n / heads), t))
    }

    func forward(_ x: inout [Float], _ t: Int, _ pe: [Float]) {
        let orig = x
        let w = weights(x, t, pe)
        ff[0].add(to: &x, t)
        nonlinAttention(&x, t, w)
        selfAttention(0, &x, t, w)
        conv[0].add(to: &x, t)
        ff[1].add(to: &x, t)
        bypass(orig, &x, bypassMid.v)
        selfAttention(1, &x, t, w)
        conv[1].add(to: &x, t)
        ff[2].add(to: &x, t)
        norm.apply(&x)
        bypass(orig, &x, bypassEnd.v)
    }
}

/// 每 w.count 列加權合併成一列；不足時重複最後一列。
private func downsample(_ x: [Float], _ t: Int, _ d: Int, _ w: [Float]) -> ([Float], Int) {
    let ds = w.count, dt = (t + ds - 1) / ds
    var out = zeros(dt * d)
    for i in 0..<dt { for (k, wk) in w.enumerated() {
        let s = min(i * ds + k, t - 1)
        for c in 0..<d { out[i * d + c] += wk * x[s * d + c] }
    } }
    return (out, dt)
}

private struct Stack {
    let layers: [Layer], dim: Int, ds: Int, posDim: Int, down: Vec, combine: Vec

    /// 相對位置編碼：-(t-1) ... t-1
    private func positions(_ t: Int) -> [Float] {
        let np = 2 * t - 1
        var pe = zeros(np * posDim)
        let cl = Float(posDim).squareRoot(), ls = Float(posDim) / (2 * Float.pi)
        for n in 0..<np {
            let v = Float(n - (t - 1))
            let xc = cl * (v < 0 ? -1 : 1) * (logf(abs(v) + cl) - logf(cl))
            let a = atanf(xc / ls)
            for f in 0..<posDim / 2 {
                pe[n * posDim + 2 * f] = cosf(a * Float(f + 1))
                pe[n * posDim + 2 * f + 1] = sinf(a * Float(f + 1))
            }
            pe[n * posDim + posDim - 1] = 1
        }
        return pe
    }

    private func run(_ x: inout [Float], _ t: Int) {
        let pe = positions(t)
        for l in layers { l.forward(&x, t, pe) }
    }

    func forward(_ x: inout [Float], _ t: Int) {
        if ds == 1 { return run(&x, t) }
        var (y, dt) = downsample(x, t, dim, down.v)
        run(&y, dt)
        var up = zeros(t * dim)
        for i in 0..<t { for c in 0..<dim { up[i * dim + c] = y[i / ds * dim + c] } }
        bypass(x, &up, combine.v)
        x = up
    }
}

protocol Encoder: Sendable {
    /// 語言向量寬度
    var inputDim: Int { get }
    var outputDim: Int { get }
    /// fbank 特徵（t x 80）-> 每 40 ms 一格的編碼
    func encode(_ feats: [Float], _ t: Int, _ lang: [Float]) -> ([Float], Int)
    #if canImport(AppleBackend)
    /// 同上，在 GPU 執行；失敗時為 nil
    func encode(_ feats: [Float], _ t: Int, _ lang: [Float], on g: TTXPass) -> ([Float], Int)?
    #endif
}

struct Zipformer: Encoder {
    private let embed: Embed, embedNorm: BiasNorm, stacks: [Stack], outDown: Vec
    var inputDim: Int { stacks[0].dim }
    let outputDim: Int

    init(_ f: TensorFile) throws {
        let posDim = try f.setting("pos_dim", 2...1024)
        stacks = try (0..<(try f.setting("n_stacks", 1...16))).map { s in
            func g(_ k: String, _ hi: Int) throws -> Int { try f.setting("\(k).\(s)", 1...hi) }
            let dim = try g("encoder_dim", 4096), ds = try g("downsampling_factor", 64)
            let base = "encoder.encoders.\(s)"
            let layers = try (0..<(try g("num_encoder_layers", 64))).map {
                try Layer(f, base + (ds == 1 ? "" : ".encoder") + ".layers.\($0)", dim: dim, heads: g("num_heads", 64),
                          qd: g("query_head_dim", 1024), pd: g("pos_head_dim", 1024), kernel: g("cnn_module_kernel", 255), posDim: posDim)
            }
            var down: [Float] = [], combine: [Float] = []
            if ds > 1 {
                down = try f.vec(base + ".downsample.bias", ds)
                down.withUnsafeMutableBufferPointer { softmax($0.baseAddress!, ds) }
                combine = try f.vec(base + ".out_combiner.bypass_scale", dim)
            }
            return Stack(layers: layers, dim: dim, ds: ds, posDim: posDim, down: try f.share(down), combine: try f.share(combine))
        }
        outputDim = stacks.map(\.dim).max()!
        var od = try f.take("encoder.downsample_output.bias").v
        guard !od.isEmpty else { throw ASRError("模型張量大小不符") }
        od.withUnsafeMutableBufferPointer { softmax($0.baseAddress!, $0.count) }
        outDown = try f.share(od)
        embed = try Embed(f, dim: stacks[0].dim, layers: [0, 4, 7], channels: [8, 32, 128])
        embedNorm = try BiasNorm(f, "encoder_embed.out_norm", stacks[0].dim)
    }

    func encode(_ feats: [Float], _ t0: Int, _ lang: [Float]) -> ([Float], Int) {
        var (x, t) = embed(feats, t0, act: swooshR, actPw: swooshL)
        embedNorm.apply(&x)
        var cd = inputDim
        for i in 0..<t { for c in 0..<cd { x[i * cd + c] += lang[c] } }
        var outs: [[Float]] = []
        for st in stacks {
            if st.dim != cd { // 截斷或補零到這一組的寬度
                var y = zeros(t * st.dim)
                for i in 0..<t { for c in 0..<min(cd, st.dim) { y[i * st.dim + c] = x[i * cd + c] } }
                x = y
                cd = st.dim
            }
            st.forward(&x, t)
            outs.append(x)
        }
        // 最後一組的輸出，加上前面較寬各組多出來的通道
        var full = zeros(t * outputDim), done = 0
        for s in stacks.indices.reversed() where stacks[s].dim > done {
            let d = stacks[s].dim
            for i in 0..<t { for c in done..<d { full[i * outputDim + c] = outs[s][i * d + c] } }
            done = d
        }
        return downsample(full, t, outputDim, outDown.v)
    }
}

// MARK: - GPU

#if canImport(AppleBackend)

extension ConvModule {
    fileprivate func add(to x: GPUTensor, _ t: Int, on g: TTXPass) {
        let k = g.mark(), z = g.linear(x, t, inp), s = g.scratch(t * dim), y = g.scratch(t * dim)
        g.run("glu", dim, t, [z, s], [dim, 2 * dim])
        g.run("chunk_conv", dim, t, [s, causalW.gpu!, causalB.gpu!, chunkW.gpu!, chunkB.gpu!, scale.gpu!, y], [dim, kernel, t])
        g.run("activate", dim, t, [y], [dim, Activation.swooshR.rawValue])
        g.addLinear(x, y, t, out)
        g.reset(k)
    }
}

extension Layer {
    fileprivate func forward(_ x: GPUTensor, _ t: Int, _ pe: GPUTensor, on g: TTXPass) {
        let d = norm.bias.count, begin = g.mark()
        let orig = g.scratch(t * d)
        g.run("resize", d, t, [x, orig], [d, d])
        let w = g.attention(g.linear(x, t, attnIn), t, heads: heads, qd: qd, pd: pd, pos: g.product(pe, 2 * t - 1, attnPos.w), scale: 1)

        func feedForward(_ f: FeedForward) { g.addFeedForward(x, t, f.inp, .swooshL, f.out) }
        func selfAttention(_ i: Int) {
            let k = g.mark()
            g.addLinear(x, g.attend(w, heads: heads, t, g.linear(x, t, saIn[i]), saIn[i].n / heads), t, saOut[i])
            g.reset(k)
        }

        feedForward(ff[0])
        let k = g.mark(), hid = nlOut.w.k, z = g.linear(x, t, nlIn), s = g.scratch(t * hid)
        g.run("nonlin_in", hid, t, [z, s], [hid])
        let o = g.attend(w, heads: 1, t, s, hid) // 只用第一個頭的權重
        g.run("nonlin_out", hid, t, [o, z], [hid])
        g.addLinear(x, o, t, nlOut)
        g.reset(k)
        selfAttention(0)
        conv[0].add(to: x, t, on: g)
        feedForward(ff[1])
        g.run("bypass", d, t, [orig, x, bypassMid.gpu!], [d])
        selfAttention(1)
        conv[1].add(to: x, t, on: g)
        feedForward(ff[2])
        g.run("bias_norm", 1, t, [x, norm.bias.gpu!], [d], [norm.scale])
        g.run("bypass", d, t, [orig, x, bypassEnd.gpu!], [d])
        g.reset(begin)
    }
}

extension Stack {
    fileprivate func forward(_ x: GPUTensor, _ t: Int, on g: TTXPass) {
        let k = g.mark(), dt = (t + ds - 1) / ds
        var y = x
        if ds > 1 {
            y = g.scratch(dt * dim)
            g.run("downsample", dim, dt, [x, down.gpu!, y], [dim, ds, t])
        }
        let pe = g.upload(positions(dt))
        for l in layers { l.forward(y, dt, pe, on: g) }
        if ds > 1 { g.run("upsample_bypass", dim, t, [x, y, combine.gpu!], [dim, ds]) }
        g.reset(k)
    }
}

extension Zipformer {
    func encode(_ feats: [Float], _ t0: Int, _ lang: [Float], on g: TTXPass) -> ([Float], Int)? {
        let (e, t) = embed.encode(feats, t0, act: .swooshR, actPw: .swooshL, on: g)
        var cd = inputDim, x = g.scratch(t * cd)
        g.run("bias_norm", 1, t, [e, embedNorm.bias.gpu!], [cd], [embedNorm.scale])
        g.run("scale_language", cd, t, [e, g.upload(lang), x], [cd, t], [1])
        var outs: [GPUTensor] = []
        for st in stacks {
            // 每組的輸出最後還要用，所以各自一份
            let y = g.scratch(t * st.dim)
            g.run("resize", st.dim, t, [x, y], [cd, st.dim])
            st.forward(y, t, on: g)
            outs.append(y)
            (x, cd) = (y, st.dim)
        }
        let full = g.scratch(t * outputDim)
        var done = 0
        for s in stacks.indices.reversed() where stacks[s].dim > done {
            g.run("copy_channels", stacks[s].dim - done, t, [outs[s], full], [stacks[s].dim, outputDim, done])
            done = stacks[s].dim
        }
        let ds = outDown.count, dt = (t + ds - 1) / ds, y = g.scratch(dt * outputDim)
        g.run("downsample", outputDim, dt, [full, outDown.gpu!, y], [outputDim, ds, t])
        return g.read(y, dt * outputDim).map { ($0, dt) }
    }
}

#endif
