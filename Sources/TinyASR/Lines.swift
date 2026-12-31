/// 依語意分行：一句一行，段落之間空一行。
/// 很短的句子與相鄰的句子同行；太長的句子在逗號等標點後分行。沒有標點的地方不分行，由顯示文字的軟體折行。
/// 寬度以半形為單位：漢字、假名、諺文佔 2，其他每個字佔 1（母音符號等組合字元不另計）。
public enum Lines {
    /// 80 個半形字，也就是 40 個漢字。依據見 README「分行」。
    public static let width = 80

    /// width：句子超過這個寬度才分成多行；是目標而非硬性上限
    public static func format(_ text: String, width: Int = Lines.width) -> String {
        text.split(separator: "\n").map { paragraph(Array($0), max(1, width)).joined(separator: "\n") }.filter { !$0.isEmpty }.joined(separator: "\n\n")
    }

    private static func paragraph(_ c: [Character], _ width: Int) -> [String] {
        var lines: [[Character]] = [], spaced = false
        // 短於四分之一行的句子不單獨成行
        func short(_ s: [Character]) -> Bool { columns(s) * 4 < width }
        let sentences = split(c)
        for (i, pieces) in sentences.enumerated() {
            let s = trim(pieces.joined())
            if s.isEmpty { continue }
            if let last = lines.last, short(last) || i == sentences.count - 1 && short(s) {
                // 全形標點後不需要空格
                let both = last + (spaced && !isWide(last.last!) ? [" "] : []) + s
                if columns(both) <= width {
                    lines[lines.count - 1] = both
                    spaced = pieces.last?.last == " "
                    continue
                }
            }
            lines += columns(s) <= width ? [s] : balance(pieces, width)
            spaced = pieces.last?.last == " "
        }
        return lines.map { String($0) }
    }

    /// 把一句的各個子句排成幾行，讓各行盡量接近 width 又長短平均。
    private static func balance(_ pieces: [[Character]], _ width: Int) -> [[Character]] {
        let n = pieces.count
        var best = [0] + [Int](repeating: .max, count: n), from = [Int](repeating: 0, count: n + 1)
        for end in 1...n {
            var used = 0
            for start in stride(from: end - 1, through: 0, by: -1) {
                used += columns(pieces[start])
                let last = pieces[end - 1].last == " " ? 1 : 0, rest = width - (used - last)
                // 超出寬度與很短的行代價都高，但不禁止：略微超出（預設寬度下約 14 格）比多切一行好，也比留下很短的一行好
                var cost = best[start] + rest * rest * (rest < 0 ? 16 : 1)
                if rest * 4 > width * 3 { cost += 4 * width * width }
                if cost < best[end] { (best[end], from[end]) = (cost, start) }
                if rest < -width { break } // 再往前只會更長
            }
        }
        var out: [[Character]] = [], end = n
        while end > 0 {
            out.append(trim(pieces[from[end]..<end].joined()))
            end = from[end]
        }
        return out.reversed().filter { !$0.isEmpty }
    }

    /// 段落 -> 句子 -> 子句。後面的空格留在子句內，全部接起來就是原文。
    private static func split(_ c: [Character]) -> [[[Character]]] {
        // 中文的頓號用來並列詞語，日文的「、」則是逗號
        let clause = c.contains("，") ? clauseEnds.subtracting("、") : clauseEnds
        var out: [[[Character]]] = [[]], start = 0, i = 0
        while i < c.count {
            let first = i
            var stop = stops.contains(c[i]), found = stop || clause.contains(c[i])
            i += 1
            if found {
                // 連續的標點與閉引號、閉括號屬於前面
                while i < c.count, stops.contains(c[i]) || clauseEnds.contains(c[i]) || closers.contains(c[i]) {
                    if stops.contains(c[i]) { stop = true }
                    i += 1
                }
                if c[first] == "…" || i - first > 1 && c[first] == "." && c[first + 1] == "." { stop = false } // 刪節號
                if i < c.count {
                    let next = c[i]
                    // 半形標點後要有空格或漢字，否則是 1,000、3.5、網址等
                    if c[first].isASCII, next != " ", !isWide(next) { found = false }
                    if isDigit(next), first > 0, isDigit(c[first - 1]), i - first == 1 { found = false }
                    if c[first] == ".", i - first == 1, isAbbreviation(c[start..<first]) { found = false }
                    if c[i...].first(where: \.isLetter)?.isLowercase ?? false { stop = false }
                }
            } else if c[first] == " ", first > start, i < c.count, isUnspaced(c[first - 1]), isUnspaced(c[i]), c[i] != "ๆ", c[i] != "ໆ" {
                found = true // 泰文等以空格分隔子句
            }
            guard found else { continue }
            while i < c.count, c[i] == " " { i += 1 }
            out[out.count - 1].append(Array(c[start..<i]))
            if stop { out.append([]) }
            start = i
        }
        if start < c.count { out[out.count - 1].append(Array(c[start...])) }
        return out.filter { !$0.isEmpty }
    }

    /// 句點前是縮寫（Mr.、U.S.、น.）或一、兩位數字（德文的 3. Oktober）；無法確定時不分行
    private static func isAbbreviation(_ before: ArraySlice<Character>) -> Bool {
        let word = before.reversed().prefix { ($0.isLetter || isDigit($0)) && !isWide($0) }.reversed()
        if word.isEmpty { return false }
        return word.count == 1 || word.count == 2 && word.allSatisfy(isDigit) || titles.contains(String(word).lowercased())
    }

    private static func trim(_ s: some Sequence<Character>) -> [Character] {
        var s = Array(s.drop { $0 == " " })
        while s.last == " " { s.removeLast() }
        return s
    }

    private static func columns(_ s: [Character]) -> Int { s.reduce(0) { $0 + (isWide($1) ? 2 : 1) } }

    private static func isWide(_ c: Character) -> Bool {
        let u = c.unicodeScalars.first!
        return u.within(0x1100, 0x115F) || u.within(0x2E80, 0x303E) || u.within(0x3041, 0xA4CF) || u.within(0xAC00, 0xD7A3)
            || u.within(0xF900, 0xFAFF) || u.within(0xFE30, 0xFE6F) || u.within(0xFF01, 0xFF60) || u.within(0xFFE0, 0xFFE6)
            || u.within(0x1F300, 0x1FAFF) || u.within(0x20000, 0x3FFFF)
    }

    /// isNumber 也包含「一」「六」等漢字，要排除
    private static func isDigit(_ c: Character) -> Bool { c.isNumber && !isWide(c) }

    /// 泰文、寮文、緬甸文、高棉文
    private static func isUnspaced(_ c: Character) -> Bool {
        let u = c.unicodeScalars.first!
        return u.within(0x0E00, 0x0EFF) || u.within(0x1000, 0x109F) || u.within(0x1780, 0x17FF)
    }

    private static let stops = Set(".!?。！？｡؟۔।॥။។៕።։།")
    private static let clauseEnds = Set(",;:，、；：､…،؛၊፣")
    private static let closers = Set("\"'”’»›)]」』）】》〉")
    private static let titles: Set<String> = ["mr", "mrs", "ms", "dr", "prof", "st", "jr", "sr", "vs", "nr", "sra", "mme"]
}
