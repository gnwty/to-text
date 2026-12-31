import Foundation

/// tinypar：判斷每句話之前要不要換行或另起段落。

private let dModel = 160, embDim = 64, inDim = 223, buckets = 8192, maxPos = 64

final class ParagraphModel: Sendable {
    private struct Layer {
        let qkv: Linear, out: Linear, ff1: Linear, ff2: Linear
        let n1: ([Float], [Float]), n2: ([Float], [Float])
    }
    private struct Header: Decodable {
        struct Tensor: Decodable { let name: String, dtype: String, shape: [Int]; let n_packed: Int?, n_scales: Int?, n_bytes: Int? }
        struct Meta: Decodable { let lang_list: [String]; let tau_pp: Float?, tau_nl: Float? }
        let meta: Meta, tensors: [Tensor]
    }

    let tauPara: Float, tauLine: Float
    private let langs: [String], emb: [Float], langEmb: [Float], pos: [Float]
    private let inp: Linear, inNorm: ([Float], [Float]), layers: [Layer]
    private let headNorm: ([Float], [Float]), h1: Linear, h3: Linear

    init(_ b: [UInt8]) throws {
        var r = ByteReader(b, "tinypar.tpar")
        guard try r.string(5) == "TPAR4" else { throw ASRError("不是 tinypar 模型檔") }
        _ = try r.skip(3)
        let hn = try r.u32(), hp = try r.skip(hn)
        guard let h = try? JSONDecoder().decode(Header.self, from: Data(b[hp..<(hp + hn)])) else { throw ASRError("tinypar.tpar 檔頭無法解讀") }
        langs = h.meta.lang_list
        tauPara = max(min(max(h.meta.tau_pp ?? 0.34, 0.05), 0.95), 0.5)
        tauLine = min(max(h.meta.tau_nl ?? 0.45, 0.05), 0.95)
        var t: [String: [Float]] = [:]
        for s in h.tensors {
            let n = try s.shape.reduce(1) { try r.times($0, $1) }
            if s.dtype == "q4g64" {
                let np = s.n_packed ?? 0, ns = s.n_scales ?? 0
                guard np >= (n + 1) / 2, ns / 2 >= (n + 63) / 64 else { throw ASRError("tinypar.tpar 檔案損壞") }
                let off = try r.skip(np)
                t[s.name] = b.nibbles(off, n, group: 64, scale: try r.halves(ns / 2))
            } else {
                t[s.name] = try r.halves(n)
            }
        }
        func v(_ k: String, _ n: Int) throws -> [Float] {
            guard let x = t[k], x.count == n else { throw ASRError("tinypar.tpar 張量 \(k) 不符") }
            return x
        }
        func lin(_ w: String, _ bias: String, _ n: Int, _ k: Int) throws -> Linear {
            Linear(w: Packed(rows: try v(w, n * k), n, k), b: try v(bias, n))
        }
        let d = dModel
        func pair(_ k: String, _ n: Int) throws -> ([Float], [Float]) { (try v(k + ".weight", n), try v(k + ".bias", n)) }
        emb = try v("emb.weight", buckets * embDim)
        langEmb = try v("lang_emb.weight", langs.count * 16)
        pos = try v("pos_emb.weight", maxPos * d)
        inp = try lin("in_proj.0.weight", "in_proj.0.bias", d, inDim)
        inNorm = try pair("in_proj.1", d)
        layers = try (0..<4).map { l in
            let p = "encoder.layers.\(l)."
            return Layer(qkv: try lin(p + "self_attn.in_proj_weight", p + "self_attn.in_proj_bias", 3 * d, d),
                         out: try lin(p + "self_attn.out_proj.weight", p + "self_attn.out_proj.bias", d, d),
                         ff1: try lin(p + "linear1.weight", p + "linear1.bias", 2 * d, d),
                         ff2: try lin(p + "linear2.weight", p + "linear2.bias", d, 2 * d),
                         n1: try pair(p + "norm1", d), n2: try pair(p + "norm2", d))
        }
        headNorm = try pair("head.0", 2 * d)
        h1 = try lin("head.1.weight", "head.1.bias", d, 2 * d)
        h3 = try lin("head.3.weight", "head.3.bias", 3, d)
    }

    private func embed(_ s: ArraySlice<Unicode.Scalar>) -> [Float] {
        let c: Text = [" "] + lowercased(trim(s)) + [" "]
        let n = min(c.contains(where: isCJK) ? 2 : 3, c.count)
        var out = zeros(embDim)
        let count = c.count - n + 1
        for i in 0..<count {
            var h: UInt32 = 2_166_136_261
            for s in c[i..<(i + n)] { for u in UTF8.encode(s)! { h = (h ^ UInt32(u)) &* 16_777_619 } }
            let row = Int(h) % buckets * embDim
            for j in 0..<embDim { out[j] += emb[row + j] }
        }
        for j in 0..<embDim { out[j] /= Float(count) }
        return out
    }

    private func norm(_ x: inout [Float], _ d: Int, _ w: ([Float], [Float])) {
        let n = x.count / d
        x.withUnsafeMutableBufferPointer { p in for i in 0..<n { layerNorm(p.baseAddress! + i * d, d, w.0, w.1) } }
    }

    private func gelu(_ x: inout [Float]) {
        mapInPlace(&x) { 0.5 * $0 * (1 + ftanh(0.797_884_56 * ($0 + 0.044_715 * $0 * $0 * $0))) }
    }

    /// 每句之前：[不換行, 換行, 另起段落] 的機率。
    func predict(_ sents: [Text], _ code: String) -> [[Float]] {
        let n = sents.count, d = dModel
        let base = code.split(whereSeparator: { $0 == "-" || $0 == "_" }).first?.lowercased() ?? ""
        let lid = langs.firstIndex { $0.lowercased() == base } ?? 0
        let grams = sents.map(gramSet), words = sents.map(wordSet)
        var x: [Float] = []
        x.reserveCapacity(n * inDim)
        for (i, s) in sents.enumerated() {
            x += embed(s.prefix(24)) + embed(s.prefix(220)) + embed(s.suffix(20))
            func past(_ k: Int) -> Float { // 與前 k 句的用字重疊
                i == 0 ? 0 : jaccard(grams[max(0, i - k)..<i].reduce(into: Set<Text>()) { $0.formUnion($1) }, grams[i])
            }
            let last = s.last ?? " ", first = s.first ?? " "
            x += [
                log(1 + Float(s.count)) / 5,
                log(1 + Float(s.split(whereSeparator: \.properties.isWhitespace).count)) / 4,
                scalars("?؟？").contains(last) ? 1 : 0,
                scalars("!！").contains(last) ? 1 : 0,
                last == ":" ? 1 : 0,
                hasEllipsis(s) || last == "…" ? 1 : 0,
                s.contains { $0.within(48, 57) } ? 1 : 0,
                scalars("\"'«“—-").contains(first) ? 1 : 0,
                past(1), past(2), past(3),
                i + 1 < n ? jaccard(grams[i], grams[i + 1]) : 0,
                i > 0 ? jaccard(words[i - 1], words[i]) : 0,
                0, 0,
            ]
            x += langEmb[(lid * 16)..<(lid * 16 + 16)]
        }
        var h = inp(x, n)
        norm(&h, d, inNorm)
        gelu(&h)
        for i in 0..<n { for c in 0..<d { h[i * d + c] += pos[min(i, maxPos - 1) * d + c] } }
        for l in layers {
            var y = h
            norm(&y, d, l.n1)
            let q = l.qkv(y, n), dh = d / 4
            var a = zeros(n * d)
            for hd in 0..<4 { for i in 0..<n {
                var s = zeros(n)
                for j in 0..<n {
                    for c in 0..<dh { s[j] += q[i * 3 * d + hd * dh + c] * q[(j * 3 + 1) * d + hd * dh + c] }
                    s[j] /= Float(dh).squareRoot()
                }
                s.withUnsafeMutableBufferPointer { softmax($0.baseAddress!, n) }
                for j in 0..<n { for c in 0..<dh { a[i * d + hd * dh + c] += s[j] * q[(j * 3 + 2) * d + hd * dh + c] } }
            } }
            addTo(&h, l.out(a, n))
            y = h
            norm(&y, d, l.n2)
            var f = l.ff1(y, n)
            gelu(&f)
            addTo(&h, l.ff2(f, n))
        }
        var p: [Float] = []
        p.reserveCapacity(n * 2 * d)
        for i in 0..<n {
            let before = max(i - 1, 0) * d, own = i * d
            p += h[before..<(before + d)]
            p += h[own..<(own + d)]
        }
        norm(&p, 2 * d, headNorm)
        var g = h1(p, n)
        gelu(&g)
        var o = h3(g, n)
        o.withUnsafeMutableBufferPointer { b in for i in 0..<n { softmax(b.baseAddress! + 3 * i, 3) } }
        return (0..<n).map { Array(o[($0 * 3)..<($0 * 3 + 3)]) }
    }
}

private func isCJK(_ c: Unicode.Scalar) -> Bool { c.within(0x3040, 0x30FF) || c.within(0x3400, 0x4DBF) || c.within(0x4E00, 0x9FFF) || c.within(0xAC00, 0xD7AF) }
private func lowercased(_ s: ArraySlice<Unicode.Scalar>) -> Text { s.flatMap { $0.properties.lowercaseMapping.unicodeScalars } }
private func trim(_ s: ArraySlice<Unicode.Scalar>) -> ArraySlice<Unicode.Scalar> {
    var s = s.drop(while: \.properties.isWhitespace)
    while let c = s.last, c.properties.isWhitespace { s = s.dropLast() }
    return s
}

private func gramSet(_ s: Text) -> Set<Text> {
    let c = Array(lowercased(trim(s[...])).prefix(220))
    if c.isEmpty { return [] }
    let n = min(c.contains(where: isCJK) ? 2 : 4, c.count)
    return Set((0...(c.count - n)).map { Array(c[$0..<($0 + n)]) })
}

private func wordSet(_ s: Text) -> Set<Text> {
    Set(lowercased(s[...]).split { !($0.isAlnum || $0 == "_") }.filter { $0.count >= 3 }.map(Array.init))
}

private func jaccard(_ a: Set<Text>, _ b: Set<Text>) -> Float {
    if a.isEmpty || b.isEmpty { return 0 }
    let i = a.intersection(b).count
    return Float(i) / Float(a.count + b.count - i)
}

private let closers = scalars("\"'»”)]"), stops = scalars(".!?。？！؟।॥។៕။።։۔།")

private func endsSentence(_ s: String) -> Bool {
    var t = Text(s.unicodeScalars)
    while let c = t.last, closers.contains(c) { t.removeLast() }
    return !hasEllipsis(t) && t.last.map(stops.contains) ?? false
}

private func startsLowercase(_ s: Text) -> Bool { s.first(where: \.isLetter)?.properties.isLowercase ?? false }

private func joined(_ ws: [Word]) -> Text {
    var out: Text = []
    for w in ws {
        if !w.join, !out.isEmpty { out.append(" ") }
        out += w.text.unicodeScalars
    }
    return out
}

struct ParagraphState {
    private static let minChars = 300
    private var history: [Text] = []
    private var sentences = 0, chars = 0, total = 0, prevEnded = true

    private static func split(_ ws: [Word]) -> [[Word]] {
        var out: [[Word]] = [], cur: [Word] = []
        for (i, w) in ws.enumerated() {
            cur.append(w)
            let nextLower = i + 1 < ws.count && startsLowercase(Text(ws[i + 1].text.unicodeScalars))
            if endsSentence(w.text), !nextLower { out.append(cur); cur = [] }
        }
        return cur.isEmpty ? out : out + [cur]
    }

    static func sentences(_ ws: [Word]) -> [Text] { split(ws).map(joined).filter { !$0.isEmpty } }

    /// 這一段是否會用到後文（開頭約 300 字以內不會）。
    func readsLookahead(_ ws: [Word]) -> Bool {
        var first = history.isEmpty, prev = prevEnded, n = total
        for s in ParagraphState.split(ws) {
            let t = joined(s)
            n += t.count
            let merged = !first && (!prev || startsLowercase(t))
            first = false
            prev = endsSentence(s.last!.text)
            if !merged, n >= ParagraphState.minChars { return true }
        }
        return false
    }

    mutating func format(_ m: ParagraphModel, _ ws: [Word], lookahead: [Text], _ code: String) -> [Word] {
        let parts = ParagraphState.split(ws), texts = parts.map(joined)
        var out: [Word] = []
        for (i, var s) in parts.enumerated() {
            let t = texts[i], ends = endsSentence(s.last!.text)
            total += t.count
            defer { prevEnded = ends; out += s }
            if history.isEmpty {
                history = [t]
                (sentences, chars) = (1, t.count)
                continue
            }
            if !prevEnded || startsLowercase(t) { // 句子還沒完，不能斷開
                history[history.count - 1] += (s[0].join ? [] : [" "]) + t
                chars += t.count
                continue
            }
            if history.count >= 44 { history.removeFirst(history.count - 43) }
            history.append(t)
            var brk = 0
            if total >= ParagraphState.minChars {
                let all = Array((history + texts[(i + 1)...] + lookahead).prefix(maxPos))
                let p = m.predict(all, code)[history.count - 1]
                if p[1] >= m.tauLine, p[1] >= p[2] { brk = 1 } else if p[2] >= m.tauPara { brk = 2 }
                if brk == 2, sentences < 2 || chars < 180 { brk = 0 }
                if brk == 0, sentences >= 8, p[2] >= 0.22 { brk = 2 }
            }
            if brk == 0 {
                sentences += 1
                chars += t.count
            } else {
                (sentences, chars) = (1, t.count)
                out.append(Word(text: brk == 2 ? "\n\n" : "\n", start: s[0].start, end: s[0].start, join: true))
                s[0].join = true
            }
        }
        return out
    }
}
