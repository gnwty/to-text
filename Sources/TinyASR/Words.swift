/// 詞片 -> 詞，以及標點、大小寫、引號的處理。

public struct Word {
    public var text: String
    /// 秒
    public var start: Double, end: Double
    /// 與前一個詞之間沒有空格
    public var join: Bool
}

extension Unicode.Scalar {
    var isLetter: Bool { properties.isAlphabetic }
    var isAlnum: Bool {
        if properties.isAlphabetic { return true }
        switch properties.generalCategory {
        case .decimalNumber, .letterNumber, .otherNumber: return true
        default: return false
        }
    }
    /// 書寫時不加空格的文字（漢字、假名等），一字一個單位
    var isWide: Bool { value >= 0x2E80 && isLetter }
    func within(_ a: UInt32, _ b: UInt32) -> Bool { value >= a && value <= b }
}

func scalars(_ s: String) -> Set<Unicode.Scalar> { Set(s.unicodeScalars) }

/// 時間單位為秒；ts：每個詞片在 w 內的起點與時間。
struct W {
    var w: Text
    var t: Double // 第一個詞片
    var te: Double // 最後一個詞片
    var tw: Double // 最後一個含文字或數字的詞片
    var ts: [(Int, Double)]
    var join = false
}

func makeWords(_ pieces: [Text], _ tk: [Token]) -> [W] {
    var out: [W] = []
    for k in tk where k.id != 12 { // 12：句尾記號，不是文字
        let p = k.id < pieces.count ? pieces[k.id] : []
        let t = Double(k.frame) * 0.04
        if p.first != "▁", !out.isEmpty {
            let i = out.count - 1
            out[i].ts.append((out[i].w.count, t))
            out[i].w += p
            out[i].te = t
            if p.contains(where: \.isAlnum) { out[i].tw = t }
        } else {
            out.append(W(w: p.filter { $0 != "▁" }, t: t, te: t, tw: t, ts: [(0, t)]))
        }
    }
    return out.filter { !$0.w.isEmpty }
}

/// 依語言規則把詞切成有時間的單位。
func makeUnits(_ ws: [W], _ mode: LangInfo.Units) -> [W] {
    switch mode {
    case .word: return ws
    case .char: return ws.flatMap { $0.w.contains(where: \.isWide) ? charUnits($0) : [$0] }
    case .khmer: return ws.flatMap { $0.w.contains(where: isKhmer) ? khmerUnits($0) : [$0] }
    }
}

private func split(_ w: W, _ clusters: [(Int, Int)]) -> [W] {
    func time(_ i: Int) -> Double { w.ts.last { $0.0 <= i }?.1 ?? w.t }
    return clusters.enumerated().map { k, c in
        let t = time(c.0), te = time(c.1 - 1)
        return W(w: Array(w.w[c.0..<c.1]), t: t, te: te, tw: te, ts: [(0, t)], join: k > 0 || w.join)
    }
}

private func clusters(_ ch: Text, _ startsNew: (Unicode.Scalar, Unicode.Scalar) -> Bool) -> [(Int, Int)] {
    var out: [(Int, Int)] = [], a = 0
    for i in 1...ch.count where i == ch.count || startsNew(ch[i], ch[i - 1]) {
        out.append((a, i))
        a = i
    }
    return out
}

private let opening = scalars("«“「『《(（\"")
private let runGlue = scalars(".,:'-%")

private func charUnits(_ w: W) -> [W] {
    func run(_ c: Unicode.Scalar) -> Bool { c.isAlnum && !c.isWide }
    return split(w, clusters(w.w) { c, p in
        !opening.contains(p) && (c.isWide || opening.contains(c) || run(c) && !(run(p) || runGlue.contains(p)))
    })
}

private func isKhmer(_ c: Unicode.Scalar) -> Bool { c.within(0x1780, 0x17FF) }
private let khmerGlue = scalars(".,:'-"), khmerOpening = scalars("«(\"“")

private func khmerUnits(_ w: W) -> [W] {
    let ch = w.w
    func latin(_ c: Unicode.Scalar) -> Bool { c.isASCII && c.isAlnum || c.isLetter && !isKhmer(c) }
    var cl = clusters(ch) { c, p in
        if p.value == 0x17D2 { return false }
        if c.within(0x1780, 0x17B3) { return true }
        if latin(c) { return !(latin(p) || khmerGlue.contains(p)) }
        return khmerOpening.contains(c)
    }
    func bare(_ r: (Int, Int)) -> Bool {
        ch[r.0].within(0x1780, 0x17A2) && ch[(r.0 + 1)..<r.1].allSatisfy { $0.within(0x17C9, 0x17D1) || $0.value == 0x17D3 || $0.value == 0x17DD }
    }
    func has(_ r: (Int, Int), _ v: UInt32) -> Bool { ch[r.0..<r.1].contains { $0.value == v } }
    // 單獨的子音併入前一個音節當尾音
    var fin = cl.map { has($0, 0x17CB) }, keep = [Bool](repeating: true, count: cl.count)
    for i in stride(from: cl.count - 1, to: 0, by: -1) {
        let beforeSub = i + 1 < cl.count && keep[i + 1] && has(cl[i + 1], 0x17D2)
        let own = beforeSub && bare(cl[i - 1]) && !has(cl[i], 0x17CB)
        let prev = ch[cl[i - 1].1 - 1]
        if bare(cl[i]), !own, !fin[i - 1], isKhmer(prev), !prev.within(0x17D4, 0x17DC) {
            cl[i - 1].1 = cl[i].1
            fin[i - 1] = true
            keep[i] = false
        }
    }
    return split(w, zip(cl, keep).filter(\.1).map(\.0))
}

/// 詞的起訖時間（40 ms 格）：模型約晚 0.32 秒才寫出一個詞，往回修正後再去掉兩端靜音。
func wordSpans(_ ws: [W], from start: Double, voiced: (Int) -> Bool?) -> [(Double, Double)] {
    let lag = 0.32
    var from = start, out: [(Int, Int)] = []
    for w in ws {
        var a = max(Int(((w.t - lag) / 0.04).rounded()), Int((from / 0.04).rounded()))
        var b = max(Int(((max(w.tw, w.t) + 0.04 - lag) / 0.04).rounded()), a + 1)
        while b - a > 1, voiced(a) == false { a += 1 }
        while b - a > 1, voiced(b - 1) == false { b -= 1 }
        out.append((a, b))
        from = Double(b) * 0.04
    }
    for i in out.indices.dropFirst() where out[i].0 - out[i - 1].1 <= 3 { out[i - 1].1 = out[i].0 }
    return out.map { (Double($0.0) * 0.04, Double($0.1) * 0.04) }
}

private let sentenceEnds = scalars(".?!…។؟"), trailing = scalars(",;:—–-،؛")

func isEnd(_ w: Text, _ l: LangInfo) -> Bool {
    var w = w[...]
    if let c = w.last, c == "\"" || c == "»" { w = w.dropLast() }
    guard let c = w.last else { return false }
    return sentenceEnds.contains(c) || l.ends.contains(c)
}

func hasEllipsis(_ w: Text) -> Bool { w.suffix(3).elementsEqual("...".unicodeScalars) }

func trimTrailing(_ w: Text, _ l: LangInfo) -> Text {
    var w = w
    while let c = w.last, trailing.contains(c) || l.trim.contains(c) { w.removeLast() }
    return w
}

/// 第一個字母大寫（數字開頭不改）。
func capitalized(_ w: Text) -> Text {
    guard let i = w.firstIndex(where: \.isAlnum), w[i].isLetter else { return w }
    return w[..<i] + Text(w[i].properties.uppercaseMapping.unicodeScalars) + w[(i + 1)...]
}

/// 只保留成對的引號；方向以位置為準（詞前為開、詞後為閉）。
func balanceQuotes(_ ws: [W]) -> [W] {
    var out = ws
    for i in out.indices {
        let n = out[i].w.count
        let head = out[i].w.firstIndex(where: \.isAlnum) ?? n
        for j in 0..<head where out[i].w[j] == "»" { out[i].w[j] = "«" }
        let tail = (out[i].w.lastIndex(where: \.isAlnum) ?? -1) + 1
        for j in tail..<n where out[i].w[j] == "«" { out[i].w[j] = "»" }
    }
    var open: [Int] = []
    for i in out.indices {
        out[i].w = out[i].w.filter { c in
            if c == "«" { open.append(i) }
            return c != "»" || open.popLast() != nil
        }
    }
    for i in open { if let k = out[i].w.lastIndex(of: "«") { out[i].w.remove(at: k) } }
    return out.filter { !$0.w.isEmpty }
}
