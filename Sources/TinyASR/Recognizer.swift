import Foundation

typealias Text = [Unicode.Scalar]

struct Token {
    var id: Int
    var frame: Int // 40 ms 一格
}

/// 語言代碼與書寫規則，全部來自模型檔。
struct LangInfo: Sendable {
    enum Units { case word, char, khmer }
    var code: String
    var fullStop: Unicode.Scalar = "."
    var quotes: (Unicode.Scalar, Unicode.Scalar)?
    var own = Set<Unicode.Scalar>() // 只有這個語言能寫的字
    var units = Units.word
    var ends = Set<Unicode.Scalar>()
    var trim = Set<Unicode.Scalar>()

    init(_ f: TensorFile, _ k: Int) throws {
        guard let c = f.text["lang.\(k)"], !c.isEmpty else { throw ASRError("模型沒有語言代碼") }
        code = c
        func t(_ s: String) -> Text { Text((f.text["lang.\(k).\(s)"] ?? "").unicodeScalars) }
        if let s = t("full_stop").first { fullStop = s }
        let q = t("quotes")
        if q.count >= 2 { quotes = (q[0], q[1]) }
        own = Set(t("own"))
        ends = Set(t("ends"))
        trim = Set(t("trim"))
        if f.cfg["lang.\(k).syllables", default: 0] != 0 { units = .khmer }
        switch f.text["lang.\(k).units"] {
        case "char": units = .char
        case "khmer": units = .khmer
        case "word": units = .word
        case nil: break
        default: throw ASRError("模型的斷詞規則無法辨識")
        }
    }
}

/// 編碼器 + 解碼器 + 聯合網路：一段聲音 -> 詞片。
final class Recognizer: Sendable {
    private struct Conv2 { let k: Int, w: [Float], b: [Float], inp: Linear, out: Linear, gate: Float }
    private struct LSTM { let ih: Linear, hh: Linear, proj: Linear, gate: Float, hidden: Int }
    private struct Head { let e: Linear, pos: [Float], att: Linear, d: Linear, out0: Linear, out2: Linear }

    /// 解碼狀態
    private struct State {
        var ctx: [Int]
        var out: [Float] = []
        var h: [Float]
        var c: [Float]
    }

    private struct Hyp {
        var s: State
        var logp: Float = 0
        var toks: [Token] = []
        var pending = false // 最後一個詞片還沒送進解碼器
    }

    let langs: [LangInfo]
    let pieces: [Text]
    let vadOn: Float, vadOff: Float
    var hasHead: Bool { head != nil }

    let encoder: any Encoder
    private let gpu: GPU?
    let langVec: [[Float]]
    private let langDec: [[Float]]
    private let emb: [Float], decDim: Int, context: Int
    private let conv: [Float], k1: Int, conv2: Conv2?
    private let lstm: LSTM?, head: Head?
    private let jEnc: Linear, jDec: Linear, dur: Linear?
    private let jOut: [(lin: Linear, ids: [Int])]
    private static let headFrames = 50, maxSym = 5, eouToken = 12

    init(_ bytes: [UInt8], gpu: GPU?) throws {
        let f = try TensorFile(bytes, gpu: gpu)
        self.gpu = gpu
        encoder = f.text["arch"] == "zapformer" || f.cfg["arch"] == 1 ? try Zapformer(f) : try Zipformer(f)
        let n = try f.setting("n_langs", 1...256)
        let langs = try (0..<n).map { try LangInfo(f, $0) }
        self.langs = langs
        pieces = f.pieces.map { Text($0.unicodeScalars) }
        context = try f.setting("context", 1...16)

        func rows(_ k: String, _ d: Int) throws -> [[Float]] {
            let v = try f.take(k).v
            guard v.count >= n * d else { throw ASRError("模型張量 \(k) 大小不符") }
            return (0..<n).map { Array(v[($0 * d)..<(($0 + 1) * d)]) }
        }
        langVec = try rows("lang_embed.weight", encoder.inputDim)
        let (ed, ev) = try f.take("decoder.embedding.weight")
        guard ed.count >= 2, ed[0] > 0 else { throw ASRError("模型詞向量大小不符") }
        let d = ev.count / ed[0]
        guard d > 0, d % 4 == 0 else { throw ASRError("模型詞向量大小不符") }
        (emb, decDim) = (ev, d)
        langDec = f.has("lang_dec.weight") ? try rows("lang_dec.weight", d) : []

        let k2 = f.cfg["dec_conv2_k"] == nil ? 0 : try f.setting("dec_conv2_k", 0...16)
        k1 = k2 > 1 ? context - k2 + 1 : context
        guard k1 > 0 else { throw ASRError("模型解碼器設定不符") }
        // 每 4 個通道一組的卷積，重排成 [組][時間][輸入 4][輸出 4]
        let raw = try f.vec("decoder.conv.weight", d * 4 * k1)
        var packed = zeros(raw.count)
        for o in 0..<d { for i in 0..<4 { for k in 0..<k1 { packed[((o / 4) * k1 + k) * 16 + i * 4 + o % 4] = raw[(o * 4 + i) * k1 + k] } } }
        conv = packed
        conv2 = k2 > 1 ? Conv2(k: k2, w: try f.vec("decoder.conv2_dw.weight", d * k2), b: try f.vec("decoder.conv2_dw.bias", d),
                               inp: try f.linear("decoder.conv2_in", d, rows: d), out: try f.linear("decoder.conv2_out", d / 2, rows: d, bias: false),
                               gate: try f.scalar("decoder.conv2_gate.g")) : nil
        if f.has("decoder.lstm.weight_ih_l0") {
            var ih = try f.linear(weight: "decoder.lstm.weight_ih_l0", bias: "decoder.lstm.bias_ih_l0", d)
            let hd = ih.n / 4
            guard hd > 0 else { throw ASRError("模型 LSTM 大小不符") }
            addTo(&ih.b!.v, try f.vec("decoder.lstm.bias_hh_l0", 4 * hd))
            lstm = LSTM(ih: ih, hh: try f.linear(weight: "decoder.lstm.weight_hh_l0", bias: nil, hd, rows: 4 * hd),
                        proj: try f.linear(weight: "decoder.lstm_proj.weight", bias: nil, hd, rows: d),
                        gate: try f.scalar("decoder.lstm_gate_m.g"), hidden: hd)
        } else {
            lstm = nil
        }

        let ec = encoder.outputDim
        jEnc = try f.linear("joiner.encoder_proj", ec)
        let jd = jEnc.n
        jDec = try f.linear("joiner.decoder_proj", d, rows: jd)
        dur = f.has("joiner.duration_linear.weight") ? try f.linear("joiner.duration_linear", jd) : nil
        guard dur == nil || dur!.n >= 2 else { throw ASRError("模型時長層大小不符") }
        let (od, ow) = try f.take("joiner.output_linear.weight")
        let vocab = od.first ?? 0
        let shared = try f.setting("shared", 0...65536), size = try f.setting("lang_size", 0...65536)
        guard vocab > 0, ow.count == vocab * jd, shared + size > 0, shared + n * size <= vocab, vocab <= ed[0] else { throw ASRError("模型輸出層大小不符") }
        let ob = try f.vec("joiner.output_linear.bias", vocab)
        let firstAll = f.cfg["first_block_all", default: 1] != 0
        let pcs = pieces
        // 每個語言只能輸出：共用區 + 英文區 + 自己的區；含有其他語言專用字的詞片排除（簡繁體即由此區分）
        jOut = try (0..<n).map { k in
            let theirs = langs.reduce(into: Set<Unicode.Scalar>()) { $0.formUnion($1.own) }.subtracting(langs[k].own)
            var ids = Array(0..<(firstAll || k == 0 ? shared + size : shared))
            if k > 0 { ids += (shared + k * size)..<(shared + (k + 1) * size) }
            if !theirs.isEmpty { ids.removeAll { $0 < pcs.count && pcs[$0].contains(where: theirs.contains) } }
            guard ids.first == 0 else { throw ASRError("模型輸出層不符") }
            var w: [Float] = []
            w.reserveCapacity(ids.count * jd)
            for i in ids { w += ow[(i * jd)..<((i + 1) * jd)] }
            return (Linear(w: Packed(rows: w, ids.count, jd), b: ids.map { ob[$0] } as [Float]), ids)
        }
        if f.has("eou_head.e.0.weight") {
            let e = try f.linear("eou_head.e.0", ec), dd = try f.linear("eou_head.d.0", d)
            let o0 = try f.linear("eou_head.out.0", 2 * e.n + dd.n)
            head = Head(e: e, pos: try f.vec("eou_head.pos", Recognizer.headFrames * e.n), att: try f.linear("eou_head.att", e.n, rows: 1),
                        d: dd, out0: o0, out2: try f.linear("eou_head.out.2", o0.n))
        } else {
            head = nil
        }
        func threshold(_ k: String) throws -> Float? {
            guard let s = f.text[k] else { return nil }
            guard let v = Float(s), (0...1).contains(v) else { throw ASRError("模型語音門檻不符") }
            return v
        }
        let on = try threshold("vad_on")
        vadOn = on ?? 0.5
        vadOff = try threshold("vad_off") ?? on.map { $0 * 0.7 } ?? 0.35
    }

    // MARK: 編碼

    func encode(_ audio: [Float], _ lang: Int) -> (enc: [Float], t: Int)? {
        guard Fbank.frameCount(audio.count) >= 16 else { return nil }
        let (f, t) = Fbank.features(audio)
        #if canImport(AppleBackend)
        // 權重是同一塊記憶體，GPU 失敗時可以直接改用 CPU
        if let gpu, let r = autoreleasepool(invoking: { encoder.encode(f, t, langVec[lang], on: gpu.beginPass()) }) { return (r.0, r.1) }
        #endif
        let r = encoder.encode(f, t, langVec[lang])
        return (r.0, r.1)
    }

    // MARK: 解碼器

    /// 最近 `context` 個詞片的解碼器輸出（投影前），多個狀態一次算。
    private func decoderY(_ ctxs: [[Int]]) -> [Float] {
        let d = decDim, c = context, n = ctxs.count, k2 = conv2?.k ?? 1
        var y = zeros(n * d), dw = zeros(n * d), h1 = zeros(k2 * d)
        for (b, ctx) in ctxs.enumerated() {
            let ids = ctx.suffix(c).map { $0 * d }
            h1.withUnsafeMutableBufferPointer { h1 in emb.withUnsafeBufferPointer { emb in conv.withUnsafeBufferPointer { conv in
                for t in 0..<k2 { for g in 0..<d / 4 {
                    var a = SIMD4<Float>()
                    for k in 0..<k1 { for i in 0..<4 {
                        let w = conv.baseAddress! + (g * k1 + k) * 16 + i * 4
                        a += UnsafeRawPointer(w).loadUnaligned(as: SIMD4<Float>.self) * emb[ids[t + k] + g * 4 + i]
                    } }
                    for l in 0..<4 { h1[t * d + g * 4 + l] = max(a[l], 0) }
                } }
            } } }
            for o in 0..<d { y[b * d + o] = h1[(k2 - 1) * d + o] }
            guard let c2 = conv2 else { continue }
            for o in 0..<d {
                var a = c2.b[o]
                for t in 0..<k2 { a += c2.w[o * k2 + t] * h1[t * d + o] }
                dw[b * d + o] = a
            }
        }
        guard let c2 = conv2 else { return y }
        let vg = c2.inp(dw, n), half = d / 2
        var mid = zeros(n * half)
        for b in 0..<n { for j in 0..<half {
            let g = vg[b * d + half + j]
            mid[b * half + j] = vg[b * d + j] * g * sigmoid(g)
        } }
        let r = c2.out(mid, n)
        for i in 0..<n * d { y[i] += c2.gate * r[i] }
        return y
    }

    /// LSTM 前進一步（多個狀態一次算）。
    private func lstmStep(_ l: LSTM, _ s: inout [State], _ which: [Int], _ ids: [Int]) {
        let hn = l.hidden, d = decDim, n = which.count
        var x: [Float] = [], h: [Float] = []
        for id in ids { x += emb[(id * d)..<((id + 1) * d)] }
        for i in which { h += s[i].h }
        var g = l.ih(x, n)
        addTo(&g, l.hh(h, n))
        for (b, i) in which.enumerated() { for j in 0..<hn {
            let p = b * 4 * hn + j
            let c = sigmoid(g[p + hn]) * s[i].c[j] + sigmoid(g[p]) * ftanh(g[p + 2 * hn])
            s[i].c[j] = c
            s[i].h[j] = sigmoid(g[p + 3 * hn]) * ftanh(c)
        } }
    }

    private func refresh(_ s: inout [State], _ which: [Int], _ lang: Int) {
        let n = which.count, d = decDim
        var y = decoderY(which.map { s[$0].ctx })
        if let l = lstm {
            var h: [Float] = []
            for i in which { h += s[i].h }
            let p = l.proj(h, n)
            for i in 0..<n * d { y[i] += l.gate * p[i] }
        }
        if !langDec.isEmpty { for b in 0..<n { for c in 0..<d { y[b * d + c] += langDec[lang][c] } } }
        let o = jDec(y, n), jd = jDec.n
        for (b, i) in which.enumerated() { s[i].out = Array(o[(b * jd)..<((b + 1) * jd)]) }
    }

    /// 把新詞片送進解碼器。
    private func advance(_ s: inout [State], _ which: [Int], _ ids: [Int], _ lang: Int) {
        if which.isEmpty { return }
        for (i, id) in zip(which, ids) {
            s[i].ctx.removeFirst()
            s[i].ctx.append(id)
        }
        if let l = lstm { lstmStep(l, &s, which, ids) }
        refresh(&s, which, lang)
    }

    private func flush(_ hyps: inout [Hyp], _ lang: Int) {
        let which = hyps.indices.filter { hyps[$0].pending }
        if which.isEmpty { return }
        var s = which.map { hyps[$0].s }
        advance(&s, Array(s.indices), which.map { hyps[$0].toks.last!.id }, lang)
        for (j, i) in which.enumerated() { hyps[i].s = s[j]; hyps[i].pending = false }
    }

    private func start(_ lang: Int) -> State {
        let n = lstm?.hidden ?? 0
        var s = [State(ctx: [Int](repeating: 0, count: context), h: zeros(n), c: zeros(n))]
        if let l = lstm { lstmStep(l, &s, [0], [0]) } // 訓練時序列以空白開頭
        refresh(&s, [0], lang)
        return s[0]
    }

    private func joint(_ ep: [Float], _ i: Int, _ s: [State]) -> [Float] {
        let jd = jEnc.n
        var h = zeros(s.count * jd)
        for (b, st) in s.enumerated() { for c in 0..<jd { h[b * jd + c] = ftanh(ep[i * jd + c] + st.out[c]) } }
        return h
    }

    private func argmax(_ v: [Float], from: Int = 0) -> Int {
        var a = from
        for j in from..<v.count where v[j] > v[a] { a = j }
        return a
    }

    private func greedy(_ enc: [Float], _ t: Int, _ lang: Int) -> [Token] {
        let ep = jEnc(enc, t), (out, ids) = jOut[lang]
        var s = [start(lang)], toks: [Token] = []
        var i = 0, run = 0
        while i < t {
            let h = joint(ep, i, s)
            let id = ids[argmax(out(h, 1))]
            if id != 0 {
                toks.append(Token(id: id, frame: i))
                advance(&s, [0], [id], lang)
            }
            if let dur {
                var step = argmax(dur(h, 1), from: id == 0 ? 1 : 0)
                run = id != 0 && step == 0 ? run + 1 : 0
                if run >= Recognizer.maxSym { step = 1; run = 0 }
                i += step
            } else {
                run += 1
                if id == 0 || run >= 3 { i += 1; run = 0 }
            }
        }
        return toks
    }

    /// 相同文字的假設合併（機率相加）。
    private func push(_ list: inout [Hyp], _ h: Hyp) {
        if let i = list.firstIndex(where: { $0.toks.count == h.toks.count && zip($0.toks, h.toks).allSatisfy { $0.id == $1.id } }) {
            let a = max(list[i].logp, h.logp), b = min(list[i].logp, h.logp)
            list[i].logp = a + logf(1 + fexp(b - a))
        } else {
            list.append(h)
        }
    }

    /// 前 k 大的（分數, 編號），由大到小；同分時先出現者在前。
    private func top(_ k: Int, _ n: Int, _ score: (Int) -> Float) -> [(Float, Int)] {
        var best: [(Float, Int)] = []
        best.reserveCapacity(k + 1)
        var floor = -Float.infinity
        for i in 0..<n {
            let s = score(i)
            if best.count == k, s <= floor { continue }
            best.insert((s, i), at: best.firstIndex { s > $0.0 } ?? best.count)
            if best.count > k { best.removeLast() }
            if best.count == k { floor = best[k - 1].0 }
        }
        return best
    }

    private func logProbs(_ l: Linear, _ h: [Float], _ m: Int) -> [Float] {
        var v = l(h, m)
        v.withUnsafeMutableBufferPointer { p in for i in 0..<m { logSoftmax(p.baseAddress! + i * l.n, l.n) } }
        return v
    }

    /// 束搜尋。
    func search(_ enc: [Float], _ t: Int, _ lang: Int, beam: Int) -> [Token] {
        if t == 0 { return [] }
        if beam <= 1 { return greedy(enc, t, lang) }
        let ep = jEnc(enc, t), (out, ids) = jOut[lang], vn = ids.count
        let first = Hyp(s: start(lang))
        let best: ([Hyp]) -> [Token] = { h in h.max { $0.logp <= $1.logp }?.toks ?? [] } // 同分取後者

        guard let dur else { // RNN-T：每格最多一個詞片
            var hyps = [first]
            for i in 0..<t {
                let lp = logProbs(out, joint(ep, i, hyps.map(\.s)), hyps.count)
                var next: [Hyp] = []
                for (score, j) in top(beam, lp.count, { hyps[$0 / vn].logp + lp[$0] }) {
                    var h = hyps[j / vn]
                    h.logp = score
                    if ids[j % vn] != 0 {
                        h.toks.append(Token(id: ids[j % vn], frame: i))
                        h.pending = true
                    }
                    push(&next, h)
                }
                flush(&next, lang)
                hyps = next
            }
            return best(hyps)
        }

        // TDT：同時搜尋詞片與它跨過的格數
        let dn = dur.n
        var buckets = [[Hyp]](repeating: [], count: t), done: [Hyp] = []
        buckets[0] = [first]
        for i in 0..<t {
            var cur = buckets[i]
            buckets[i] = []
            for _ in 0...Recognizer.maxSym where !cur.isEmpty {
                cur = top(beam, cur.count) { cur[$0].logp }.map { cur[$0.1] }
                flush(&cur, lang)
                let h = joint(ep, i, cur.map(\.s))
                let lt = logProbs(out, h, cur.count), ld = logProbs(dur, h, cur.count)
                var stay: [Hyp] = [] // 時長 0：留在同一格繼續
                for (hi, hy) in cur.enumerated() {
                    let tk = top(min(beam, vn), vn) { lt[hi * vn + $0] }
                    let cand = top(beam, tk.count * dn) { c in
                        let (p, k) = tk[c / dn], d = c % dn
                        return ids[k] == 0 && d == 0 ? -Float.infinity : hy.logp + p + ld[hi * dn + d]
                    }
                    for (score, c) in cand where score > -Float.infinity {
                        let id = ids[tk[c / dn].1], d = c % dn
                        var nh = hy
                        nh.logp = score
                        if id != 0 {
                            nh.toks.append(Token(id: id, frame: i))
                            nh.pending = true
                        }
                        if d == 0 { push(&stay, nh) } else if i + d >= t { push(&done, nh) } else { push(&buckets[i + d], nh) }
                    }
                }
                cur = stay
            }
            flush(&cur, lang)
            for h in cur { if i + 1 >= t { push(&done, h) } else { push(&buckets[i + 1], h) } } // 停留太久，強制前進
        }
        return best(done)
    }

    // MARK: 句尾判斷

    /// 說話者已經說完的機率；模型沒有這個部分時為 nil。
    func endOfTurn(_ enc: [Float], _ te: Int, _ lang: Int) -> Float? {
        guard let hd = head, te > 0 else { return nil }
        let d = encoder.outputDim, k = Recognizer.headFrames, n = min(te, k), w = hd.e.n
        let ids = greedy(enc, te, lang).map(\.id).filter { $0 != Recognizer.eouToken }
        var y = decoderY([[Int](repeating: 0, count: context) + ids])
        if let l = lstm {
            var s = [State(ctx: [], h: zeros(l.hidden), c: zeros(l.hidden))]
            for i in [0] + ids { lstmStep(l, &s, [0], [i]) }
            let p = l.proj(s[0].h, 1)
            for i in y.indices { y[i] += l.gate * p[i] }
        }
        var h = hd.e(Array(enc[((te - n) * d)..<(te * d)]), n)
        for i in h.indices { h[i] = gelu(h[i]) + hd.pos[(k - n) * w + i] }
        var a = hd.att(h, n)
        a.withUnsafeMutableBufferPointer { softmax($0.baseAddress!, n) }
        var x = zeros(2 * w)
        for i in 0..<n { for c in 0..<w { x[c] += a[i] * h[i * w + c] } }
        for c in 0..<w { x[w + c] = h[(n - 1) * w + c] }
        var dd = hd.d(y, 1)
        mapInPlace(&dd, gelu)
        var o = hd.out0(x + dd, 1)
        mapInPlace(&o, gelu)
        return sigmoid(hd.out2(o, 1)[0])
    }

    func endOfTurn(audio: [Float], _ lang: Int) -> Float? {
        guard hasHead, let (e, t) = encode(audio, lang) else { return nil }
        return endOfTurn(e, t, lang)
    }
}
