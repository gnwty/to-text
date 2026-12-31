import Foundation

/// 終端機最下方的一行進度條；輸出不是終端機（導向檔案、排程執行）時不顯示。
/// 多個檔案同時轉換時，各執行緒都可以呼叫。
final class Progress: @unchecked Sendable {
    private let enabled = isatty(2) == 1
    private let total: Double, count: Int, start = Date()
    private let lock = NSLock()
    // 以下由 lock 保護
    private var done = 0.0, finished = 0
    private var active: [(id: Int, name: String, length: Double, position: Double)] = []
    private var lastDraw = Date.distantPast

    /// `seconds`：全部音訊的總長度
    init(seconds: Double, count: Int) { (total, self.count) = (seconds, count) }

    private func write(_ s: String) { FileHandle.standardError.write(Data(s.utf8)) }

    func begin(_ id: Int, _ name: String, seconds: Double) {
        lock.withLock {
            active.append((id, name, seconds, 0))
            draw()
        }
    }

    /// 檔案已處理到第幾秒
    func update(_ id: Int, _ seconds: Double) {
        lock.withLock {
            guard let i = active.firstIndex(where: { $0.id == id }) else { return }
            active[i].position = min(max(seconds, active[i].position), active[i].length)
            if Date().timeIntervalSince(lastDraw) > 0.1 { draw() }
        }
    }

    /// 檔案結束（不論成敗），並印出結果
    func end(_ id: Int, _ message: String) {
        lock.withLock {
            guard let i = active.firstIndex(where: { $0.id == id }) else { return }
            done += active.remove(at: i).length
            finished += 1
            // 先清掉進度條再印訊息，兩者才不會混在一起
            clear()
            log("[\(finished)/\(count)] \(message)")
            if !active.isEmpty { draw() }
        }
    }

    private func clear() { if enabled { write("\r\u{1B}[K") } }

    private func draw() {
        guard enabled, let first = active.first else { return }
        lastDraw = Date()
        let heard = done + active.reduce(0) { $0 + $1.position }, f = total > 0 ? min(heard / total, 1) : 0
        let spent = lastDraw.timeIntervalSince(start)
        let left = heard > 0 && spent > 1 ? clock(spent / heard * (total - heard)) : "--:--"
        let width = 24, full = Int(f * Double(width))
        let bar = String(repeating: "█", count: full) + String(repeating: "░", count: width - full)
        let head = "\(bar) \(Int(f * 100))%  剩餘 \(left)  [\(finished)/\(count)] "
        let tail = active.count > 1 ? "  等 \(active.count) 個" : "  \(first.length > 0 ? Int(first.position / first.length * 100) : 0)%"
        let room = columns() - 1 - cells(head) - cells(tail)
        write("\r\u{1B}[K" + (room >= 4 ? head + fit(first.name, room) + tail : fit(head, columns() - 1)))
    }

    private func clock(_ s: Double) -> String {
        let s = Int(s.rounded(.up))
        return s >= 3600 ? String(format: "%d:%02d:%02d", s / 3600, s / 60 % 60, s % 60) : String(format: "%d:%02d", s / 60, s % 60)
    }

    private func columns() -> Int {
        var w = winsize()
        return ioctl(2, UInt(TIOCGWINSZ), &w) == 0 && w.ws_col > 0 ? Int(w.ws_col) : 80
    }

    /// 終端機上佔幾格：中日韓文字 2 格，組合符號 0 格
    private func cells(_ s: String) -> Int {
        s.unicodeScalars.reduce(0) { n, c in
            switch c.properties.generalCategory {
            case .nonspacingMark, .enclosingMark, .format, .control: return n
            default: break
            }
            let wide: [ClosedRange<UInt32>] = [0x1100...0x115F, 0x2E80...0xA4CF, 0xAC00...0xD7A3, 0xF900...0xFAFF, 0xFE30...0xFE6F, 0xFF00...0xFF60, 0x1F300...0x1FAFF, 0x20000...0x3FFFD]
            return n + (wide.contains { $0.contains(c.value) } ? 2 : 1)
        }
    }

    /// 太長就截斷，避免折行
    private func fit(_ s: String, _ width: Int) -> String {
        if cells(s) <= width { return s }
        var out = ""
        for c in s {
            if cells(out + String(c)) > width - 1 { break }
            out.append(c)
        }
        return out + "…"
    }
}
