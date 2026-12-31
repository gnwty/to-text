import Foundation

/// 已下載的模型資料夾：直接讀 .gz，解壓縮過的檔案也可以。
public struct ModelFolder: Sendable {
    /// 模型檔 -> 語言。同一語言在多個模型時，取資料夾內排在最前面的。
    private static let packs: [(String, [String])] = [
        ("zh", ["zh-Hant", "zh-Hans"]), ("yue", ["yue"]), ("en-ru-uk", ["en", "ru", "uk"]), ("ja", ["ja", "ja-Hira", "ja-Kana"]), ("ko", ["ko"]),
        ("en-es-it-pt", ["en", "es", "it", "pt"]), ("fr-de", ["fr", "de"]), ("vi", ["vi"]), ("id-ms", ["id", "ms"]), ("th-lo", ["th", "lo"]),
        ("hi-mr-ur", ["hi", "mr", "ur"]), ("ar", ["ar"]), ("tr-az", ["tr", "az"]), ("pl-cs-sk", ["pl", "cs", "sk"]),
        ("nl-sv-no-da-is-af", ["nl", "sv", "no", "da", "is", "af"]), ("bg-sr-hr-bs-sl-mk", ["bg", "sr", "sr_latn", "hr", "bs", "sl", "mk"]),
        ("hu-fi-et", ["hu", "fi", "et"]), ("ro-sq", ["ro", "sq"]), ("lt-lv", ["lt", "lv"]), ("ka-hy", ["ka", "hy"]), ("kk-ky", ["kk", "ky"]),
        ("tt-ba", ["tt", "ba"]), ("ku", ["ku-Kurmanji", "ku-Sorani"]), ("uz", ["uz-Latn", "uz-Cyrl", "en"]), ("ta-te-kn-ml", ["ta", "te", "kn", "ml"]),
        ("bn", ["bn"]), ("gu-bn-pa-si-or-as", ["gu", "bn", "pa", "si", "or", "as"]), ("en-km", ["km", "en"]), ("fa", ["fa"]), ("en-fa", ["fa", "en"]),
        ("he", ["he"]), ("el", ["el"]), ("be", ["be"]), ("mn", ["mn"]), ("my", ["my"]), ("tg", ["tg"]), ("tk", ["tk"]), ("am", ["am"]),
    ]

    private let url: URL

    public init(_ url: URL) throws {
        var dir: ObjCBool = false
        guard FileManager.default.fileExists(atPath: url.path, isDirectory: &dir), dir.boolValue else { throw ASRError("找不到模型資料夾 \(url.path)") }
        // 整個 tinyasr 專案的資料夾也可以
        let sub = url.appendingPathComponent("models")
        self.url = ModelFolder.find(url, "silero_vad.onnx") == nil && ModelFolder.find(sub, "silero_vad.onnx") != nil ? sub : url
    }

    private static func find(_ dir: URL, _ name: String) -> URL? {
        [name, name + ".gz"].map(dir.appendingPathComponent).first { FileManager.default.fileExists(atPath: $0.path) }
    }

    private func read(_ name: String) throws -> [UInt8] {
        guard let f = ModelFolder.find(url, name) else { throw ASRError("模型資料夾 \(url.path) 內沒有 \(name).gz") }
        guard let d = try? Data(contentsOf: f) else { throw ASRError("無法讀取 \(f.path)") }
        do { return d.starts(with: [0x1f, 0x8b]) ? try gunzip([UInt8](d)) : [UInt8](d) } catch { throw ASRError("\(f.lastPathComponent)：\(error)") }
    }

    /// 資料夾內的模型能辨識的語言
    public var languages: [String] {
        var seen = Set<String>()
        return ModelFolder.packs.filter { ModelFolder.find(url, $0.0 + ".tzf") != nil }.flatMap(\.1).filter { seen.insert($0).inserted }
    }

    /// 清單內的代碼；接受 zh-TW、zh-CN 等常見寫法。
    public func resolve(_ language: String) -> String? {
        func norm(_ s: String) -> String { s.lowercased().replacingOccurrences(of: "_", with: "-") }
        let alias = ["zh-tw": "zh-hant", "zh-hk": "zh-hant", "zh-cn": "zh-hans"]
        let want = alias[norm(language)] ?? norm(language)
        return languages.first { norm($0) == want } ?? languages.first { norm($0).hasPrefix(want + "-") }
    }

    public func loadVAD() throws -> VoiceActivity { VoiceActivity(vad: try VAD(read("silero_vad.onnx"))) }

    public func loadLanguageID(_ v: VoiceActivity) throws -> LanguageID {
        guard ModelFolder.find(url, "tinylid.bin") != nil else { throw ASRError("資料夾內沒有 tinylid.bin.gz，無法自動判斷語言，請用 --lang 指定") }
        return try LanguageID(read("tinylid.bin"), vad: v.vad)
    }

    /// 辨識這個語言要用的模型檔；同一個模型檔的語言可以共用一次載入。
    public func pack(for language: String) -> String? {
        guard let code = resolve(language) else { return nil }
        return ModelFolder.packs.first { $0.1.contains(code) && ModelFolder.find(url, $0.0 + ".tzf") != nil }?.0
    }

    public func loadModels(_ language: String, _ v: VoiceActivity, compute: Compute = .cpu) throws -> Models {
        guard let pack = pack(for: language) else {
            throw ASRError("資料夾內沒有語言 \(language) 的模型。可用：\(languages.joined(separator: " "))")
        }
        let gpu = compute == .gpu ? GPU.shared : nil
        if compute == .gpu, gpu == nil { throw ASRError("這台電腦沒有可用的 Apple GPU（Metal）") }
        // 分段模型可有可無
        let para = ModelFolder.find(url, "tinypar.tpar") == nil ? nil : try ParagraphModel(read("tinypar.tpar"))
        return Models(asr: try Recognizer(read(pack + ".tzf"), gpu: gpu), vad: v.vad, paragraphs: para)
    }
}

public struct VoiceActivity: Sendable { let vad: VAD }
