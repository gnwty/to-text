import Foundation
#if canImport(AppleBackend)
import AppleBackend
#endif
#if canImport(FFmpegBackend)
import FFmpegBackend
#endif

/// 逐段讀取的聲音，輸出 16 kHz 單聲道樣本。
public protocol AudioSource: AnyObject {
    /// 長度（秒）
    var duration: Double { get }
    /// 從頭讀起
    func rewind() throws
    /// 下一段（最多 60 秒）；讀完回傳 nil。
    func next() throws -> [Float]?
}

public enum AudioFile {
    /// macOS 打不開、改用 FFmpeg 讀取的影片
    static let containers: Set<String> = ["mkv", "webm", "avi"]
    #if canImport(AppleBackend)
    /// 影片的副檔名，只讀其中的音軌
    static let movies: Set<String> = ["mov", "mp4", "m4v", "3gp", "3g2", "ts", "mts", "m2ts", "mpg", "mpeg"]
    /// 可以轉換的副檔名
    public static let extensions: Set<String> = movies.union(containers).union(["wav", "mp3", "m4a", "m4b", "aac", "aif", "aiff", "aifc", "caf", "flac", "au", "amr", "ac3"])
    #else
    public static let extensions: Set<String> = ["wav"]
    #endif

    public static func open(_ url: URL) throws -> any AudioSource {
        #if canImport(FFmpegBackend)
        if containers.contains(url.pathExtension.lowercased()) { return try FFmpegReader(url) }
        #endif
        #if canImport(AppleBackend)
        if url.pathExtension.lowercased() == "wav", let wav = try? WAVReader(url) { return wav }
        guard FileManager.default.isReadableFile(atPath: url.path) else { throw ASRError("無法開啟 \(url.path)") }
        if movies.contains(url.pathExtension.lowercased()) {
            do { return try SystemReader(movie: url) } catch {
                // 副檔名是 mp4 但內容只是音訊檔
                if let audio = try? SystemReader(audio: url) { return audio }
                throw error
            }
        }
        return try SystemReader(audio: url) // 包含 μ-law 等壓縮過的 WAV
        #else
        return try WAVReader(url)
        #endif
    }
}

#if canImport(AppleBackend)
/// 由 macOS 解碼與重取樣
final class SystemReader: AudioSource {
    private let file: any TTXReader
    var duration: Double { file.duration }

    init(audio url: URL) throws {
        do { file = try TTXAudioFile(url: url, sampleRate: 16000) } catch { throw ASRError("系統無法解碼這個音訊檔（\((error as NSError).code)）") }
    }

    init(movie url: URL) throws {
        do { file = try TTXMovieFile(url: url, sampleRate: 16000) } catch TTXMovieError.noAudio { throw ASRError("影片沒有聲音") } catch {
            throw ASRError("系統無法解碼這個影片檔（\((error as NSError).code)）")
        }
    }

    func rewind() throws {
        do { try file.rewind() } catch { throw ASRError("無法重新讀取音訊（\((error as NSError).code)）") }
    }

    func next() throws -> [Float]? {
        let size = 60 * 16000
        var error: NSError?
        let x = [Float](unsafeUninitializedCapacity: size) { b, c in c = max(file.read(b.baseAddress!, count: size, error: &error), 0) }
        if let error { throw ASRError("音訊解碼中斷（\(error.code)）") }
        return x.isEmpty ? nil : x
    }
}
#endif

#if canImport(FFmpegBackend)
/// 由 FFmpeg 解碼與重取樣
final class FFmpegReader: AudioSource {
    private let media: OpaquePointer
    let duration: Double

    init(_ url: URL) throws {
        guard FileManager.default.isReadableFile(atPath: url.path) else { throw ASRError("無法開啟 \(url.path)") }
        var error: Int32 = 0
        guard let m = TTXMediaOpen(url.path, 16000, &error) else {
            switch error {
            case TTXMediaNoAudio(): throw ASRError("影片沒有聲音")
            case TTXMediaNoDecoder(): throw ASRError("不支援這個影片的聲音編碼")
            default: throw ASRError("無法解碼這個影片檔（FFmpeg \(error)）")
            }
        }
        media = m
        duration = TTXMediaDuration(m)
    }

    deinit { TTXMediaClose(media) }

    func rewind() throws {
        let e = TTXMediaRewind(media)
        if e < 0 { throw ASRError("無法重新讀取影片（FFmpeg \(e)）") }
    }

    func next() throws -> [Float]? {
        let size = 60 * 16000
        var n: Int64 = 0
        let x = [Float](unsafeUninitializedCapacity: size) { b, c in
            n = TTXMediaRead(media, b.baseAddress!, Int64(size))
            c = max(Int(n), 0)
        }
        if n < 0 { throw ASRError("影片解碼中斷（FFmpeg \(n)）") }
        return x.isEmpty ? nil : x
    }
}
#endif
