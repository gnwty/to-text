import Foundation

/// 載入後可重複使用的模型。
public final class Models: Sendable {
    let asr: Recognizer
    let vad: VAD
    let paragraphs: ParagraphModel?

    init(asr: Recognizer, vad: VAD, paragraphs: ParagraphModel?) {
        (self.asr, self.vad, self.paragraphs) = (asr, vad, paragraphs)
    }

    public var languages: [String] { asr.langs.map(\.code) }
}

/// 錄音檔辨識：依停頓切成句子大小的片段，逐段用完整前後文解碼。
/// 用 `push` 分批送入 16 kHz 單聲道樣本，結束時呼叫 `finish`，隨時以 `next` 取出已完成的片段。
public final class Transcriber {
    private static let sr = 16000, fr = 640 // 40 ms 一格
    private static let cap = 500 // 單段最長 20 秒
    private static let long = 75 // 3 秒靜音視為句尾
    private static let tail = 12800, tailPad = 25, maxCtx = 100

    private let m: Models, asr: Recognizer, lang: Int, info: LangInfo, beam: Int
    private var audio: [Float] = [], voice: [Bool] = [] // 都從 base 格開始
    private var base = 0, ended = false
    private var vadState = VADState(), vadIn = false, vadDone = 0
    private var open = 0, ctx = 0, eouTried = 0, lastEnd = 0.0
    private let formats: Bool, continues: Bool
    private var para = ParagraphState(), pending: [[Word]] = [], eof = false

    /// 目前輸出的最後一句是否已經結束
    private(set) var sentenceEnded = true

    /// 每處理完一段就回報目前位置（秒）
    public var onProgress: ((Double) -> Void)?

    public convenience init(_ m: Models, language: String, beam: Int = 4) throws {
        try self.init(m, language: language, beam: beam, segment: nil)
    }

    /// segment：只辨識長音訊的其中一段時，它是不是第一段、最後一段。這時不分段，由 mergeSegments 處理；
    /// 不是最後一段時，句子可能在下一段繼續，所以不補刪節號。
    init(_ m: Models, language: String, beam: Int = 4, segment: (first: Bool, last: Bool)?) throws {
        func norm(_ s: String) -> String { s.lowercased().replacingOccurrences(of: "_", with: "-") }
        let codes = m.languages.map(norm), want = norm(language)
        guard let k = codes.firstIndex(of: want) ?? codes.firstIndex(where: { $0.split(separator: "-").first.map(String.init) == want }) else {
            throw ASRError("這個模型沒有語言 \(language)，可用：\(m.languages.joined(separator: " "))")
        }
        (self.m, asr, lang, info, self.beam) = (m, m.asr, k, m.asr.langs[k], max(beam, 1))
        (formats, continues) = (segment == nil, segment?.last == false)
        if segment?.first == false { sentenceEnded = false } // 要不要大寫，合併時才知道
    }

    public func push(_ pcm: [Float]) { if !ended { audio += pcm } }

    public func finish() {
        if ended { return }
        ended = true
        let r = audio.count % Transcriber.fr
        if r != 0 { audio += zeros(Transcriber.fr - r) }
    }

    /// 下一個完成的片段；nil 表示需要更多聲音（或已全部完成）。
    public func next() -> [Word]? {
        guard formats, let pm = m.paragraphs else { return decodeNext() }
        // 分段模型需要後文：先備妥最多 4 個後續片段
        while !eof, pending.count < 5, pending.isEmpty || para.readsLookahead(pending[0]) {
            if let w = decodeNext() { pending.append(w) } else if ended { eof = true } else { return nil }
        }
        if pending.isEmpty { return nil }
        let cur = pending.removeFirst()
        return para.format(pm, cur, lookahead: ParagraphState.sentences(pending.flatMap { $0 }), info.code)
    }

    // MARK: -

    private var frames: Int { base + audio.count / Transcriber.fr }
    private func slice(_ a: Int, _ b: Int) -> [Float] {
        let e = min(max(b - base, 0) * Transcriber.fr, audio.count), s = min(max(a - base, 0) * Transcriber.fr, e)
        return Array(audio[s..<e])
    }
    private func isVoiced(_ f: Int) -> Bool? { voice.indices.contains(f - base) ? voice[f - base] : nil }

    /// 語音偵測推進到第 to 格。
    private func hear(_ to: Int) {
        let to = min(to, frames)
        while base + voice.count < to {
            let end = (base + voice.count + 1) * Transcriber.fr
            while vadDone + VAD.chunk <= end {
                let o = vadDone - base * Transcriber.fr
                guard o >= 0, o + VAD.chunk <= audio.count else { break }
                let p = m.vad(&vadState, audio[o..<(o + VAD.chunk)])
                vadIn = p > asr.vadOn || vadIn && p > asr.vadOff
                vadDone += VAD.chunk
            }
            voice.append(vadIn)
        }
    }

    private func speech(from: Int) -> Int? {
        var i = from
        while i < frames {
            hear(i + 250)
            let e = base + voice.count
            for f in i..<max(i, e) where isVoiced(f) == true { return f }
            if e <= i { break }
            i = e
        }
        return nil
    }

    /// 丟掉已解碼的聲音，只留 4 秒前文。
    private func advance(to next: Int, ctx c: Int) {
        (open, ctx, eouTried) = (next, c, 0)
        onProgress?(Double(next * Transcriber.fr) / Double(Transcriber.sr))
        let keep = min(max(open - max(ctx, Transcriber.maxCtx), 0), vadDone / Transcriber.fr)
        let n = min(keep - base, voice.count, audio.count / Transcriber.fr)
        if n > 0 {
            audio.removeFirst(n * Transcriber.fr)
            voice.removeFirst(n)
            base += n
        }
    }

    /// 縮短長靜音，並回傳每一格對應的原始位置；結尾補 0.8 秒靜音。
    private func compress(_ a: Int, _ b: Int) -> ([Float], [Int]) {
        let x = slice(a, b), n = x.count / Transcriber.fr
        let v = (0..<n).map { isVoiced(a + $0) ?? false }
        let first = v.firstIndex(of: true) ?? n
        var keep: [Int] = [], i = 0
        while i < n {
            if v[i] { keep.append(i); i += 1; continue }
            var j = i
            while j < n, !v[j] { j += 1 }
            for k in i..<j {
                if (i < first ? j - k <= 25 : j - i <= 40 || k - i < 20 || j - k <= 20) || (j == n && k - i < 20) { keep.append(k) }
            }
            i = j
        }
        var y: [Float] = []
        y.reserveCapacity(keep.count * Transcriber.fr + Transcriber.tail)
        for k in keep { y += x[(k * Transcriber.fr)..<((k + 1) * Transcriber.fr)] }
        return (y + zeros(Transcriber.tail), keep.map { a + $0 })
    }

    private func decodeNext() -> [Word]? {
        let n = frames, pad = Transcriber.tailPad
        while true {
            guard let first = speech(from: open) else {
                if !ended, ctx == 0 { advance(to: n, ctx: 0) } // 純靜音不必保留
                return nil
            }
            let capEnd = first + Transcriber.cap
            hear(capEnd + 6 + pad)
            var b = first, quiet = 0, eou = false
            var pre: (map: [Int], enc: [Float], t: Int)?, heard: Double?
            while b < n, b < capEnd, quiet < Transcriber.long {
                quiet = isVoiced(b) == true ? 0 : quiet + 1
                b += 1
                guard quiet == 6, asr.hasHead else { continue }
                // 停頓 0.24 秒：說話者說完了嗎？
                if !ended, b + 6 + pad > n { return nil }
                guard b > eouTried, (b..<min(b + 6, n)).allSatisfy({ isVoiced($0) != true }) else { continue }
                eouTried = b
                var p: Float?
                if ctx == 0 {
                    let (x, map) = compress(open, b)
                    if let e = asr.encode(Array(x[..<(map.count * Transcriber.fr)]), lang) {
                        p = asr.endOfTurn(e.enc, e.t, lang)
                        if let p, p > 0.5 { pre = (map, e.enc, e.t); heard = Double(b * Transcriber.fr) / Double(Transcriber.sr) }
                    }
                } else {
                    p = asr.endOfTurn(audio: slice(max(open, b - 750), b), lang)
                }
                if let p, p > 0.5 {
                    b = min(b + 6, n)
                    eou = true
                    break
                }
            }
            let end = eou || quiet >= Transcriber.long
            if !ended, (!end && b < capEnd) || b + pad > n { return nil }
            let full = !end && b >= capEnd && (b < n || !ended) // 到長度上限被切斷
            let last = !end && ended && b >= n

            let map: [Int], raw: [Token]
            if let pre {
                map = pre.map
                raw = asr.search(pre.enc, pre.t, lang, beam: beam)
            } else {
                let (x, mp) = compress(max(open - ctx, base), b)
                map = mp
                raw = asr.encode(x, lang).map { asr.search($0.enc, $0.t, lang, beam: beam) } ?? []
            }
            let tk = map.isEmpty ? [] : raw.map { Token(id: $0.id, frame: map[min($0.frame, map.count - 1)]) }
            let o0 = Double(open) * 0.04 - 0.02
            var ws = makeWords(asr.pieces, tk).filter { $0.t >= o0 } // 前文的詞已經輸出過
            if let heard, !ws.isEmpty { ws[ws.count - 1].tw = max(ws[ws.count - 1].tw, heard + 0.32 - 0.04) }

            var keep = ws.count, next = b, c = 0
            if !full || ws.count < 2 {
                if let l = ws.last?.w {
                    let i = ws.count - 1
                    if end {
                        if !isEnd(l, info) { ws[i].w = trimTrailing(l, info) + [info.fullStop] }
                    } else if last, info.code != "km", !isEnd(l, info) || (l.last == info.fullStop && !hasEllipsis(l)) {
                        // 錄音在句中結束：由句尾判斷決定補句號或刪節號
                        let turn = slice(max(open, b - 750), b) + zeros((6 - min(quiet, 6)) * Transcriber.fr)
                        if let p = asr.endOfTurn(audio: turn, lang) {
                            var w = l
                            while w.last == info.fullStop { w.removeLast() }
                            ws[i].w = p > 0.5 ? trimTrailing(w, info) + [info.fullStop] : continues ? w : trimTrailing(w, info) + [".", ".", "."]
                        }
                    }
                }
            } else {
                func cut(_ j: Int) -> Int { Int((ws[j].te + ws[j + 1].t) / 2 / 0.04 + 0.5) }
                var j = ws[..<(ws.count - 1)].lastIndex { isEnd($0.w, info) }
                c = pad
                if j == nil { // 沒有句尾就切在最長的停頓
                    var gap = 0.0
                    for i in 0..<ws.count - 1 where ws[i + 1].t - ws[i].te > gap { gap = ws[i + 1].t - ws[i].te; j = i }
                    c = Transcriber.maxCtx
                }
                let k = j ?? ws.count - 2
                (keep, next) = (k + 1, cut(k))
            }
            next = max(next, open + 1)
            ws.removeLast(ws.count - keep)
            guard let lastWord = ws.last else {
                advance(to: next, ctx: c)
                continue
            }
            let wasEnded = sentenceEnded
            sentenceEnded = isEnd(lastWord.w, info)
            if wasEnded { ws[0].w = capitalized(ws[0].w) }
            let out = output(balanceQuotes(ws))
            advance(to: next, ctx: c)
            return out
        }
    }

    private func output(_ ws: [W]) -> [Word] {
        let us = makeUnits(ws, info.units)
        let sp = wordSpans(us, from: lastEnd, voiced: isVoiced)
        if let e = sp.last { lastEnd = e.1 }
        return zip(us, sp).map { u, s in
            var t = u.w
            if let q = info.quotes { t = t.map { $0 == "«" ? q.0 : $0 == "»" ? q.1 : $0 } }
            var str = String.UnicodeScalarView()
            str.append(contentsOf: t)
            return Word(text: String(str), start: s.0, end: s.1, join: u.join)
        }
    }
}
