#if canImport(AppleBackend)
import AppleBackend
#endif

/// 編碼器在哪裡執行。其餘步驟（特徵、語音偵測、解碼、分段）一律在 CPU。
public enum Compute: Sendable {
    /// Accelerate；非 Apple 平台為純 Swift 核心
    case cpu
    /// Metal
    case gpu

    /// 可用的 GPU 名稱；沒有時為 nil。
    public static var gpuName: String? { GPU.shared?.name }
    /// 最近一次 GPU 執行失敗的原因。失敗的片段會自動改用 CPU 重算。
    public static var gpuError: String? { GPU.shared?.lastError }
}

/// CPU 的運算方式
public enum CPU {
    #if canImport(AppleBackend)
    /// 用 Accelerate 做矩陣乘法，否則用純 Swift 核心。只能在載入模型之前設定。
    public nonisolated(unsafe) static var usesAccelerate = true
    #else
    static let usesAccelerate = false
    #endif

    /// 目前的執行緒是否不再把運算分到其他核心
    @TaskLocal static var isSingleCore = false

    /// body 之內的運算只用目前這個核心；用於外層已經平行的時候。
    public static func singleCore<R>(_ body: () throws -> R) rethrows -> R {
        #if canImport(AppleBackend)
        TTXSetSingleThreaded(true)
        defer { TTXSetSingleThreaded(false) }
        #endif
        return try $isSingleCore.withValue(true, operation: body)
    }
}

/// 不改動的向量；使用 GPU 時另存一份給著色器讀。
struct Vec: Sendable {
    var v: [Float]
    var gpu: GPUTensor?
    var count: Int { v.count }
}

#if canImport(AppleBackend)

typealias GPU = TTXMetal
typealias GPUTensor = TTXTensor

extension GPU {
    /// 第一次使用時才編譯著色器；沒有可用的 Apple GPU 時為 nil
    static let shared = TTXMetal(source: kernelSource)

    func vec(_ v: [Float]) throws -> Vec {
        guard let t = copy(v, count: v.count) else { throw ASRError("GPU 記憶體不足") }
        return Vec(v: v, gpu: t)
    }
}

/// 與 Kernels.swift 的 activation 編號相同
enum Activation: Int { case none, swooshL, swooshR, swash, silu }

extension TTXPass {
    func run(_ kernel: String, _ width: Int, _ height: Int, _ tensors: [GPUTensor], _ ints: [Int] = [], _ floats: [Float] = []) {
        run(kernel, width: width, height: height, tensors: tensors, ints: ints.map { NSNumber(value: $0) }, floats: floats.map { NSNumber(value: $0) })
    }

    /// x（m 列）x W^T，不加偏移
    func product(_ x: GPUTensor, _ m: Int, _ w: Packed, scale: Double = 1) -> GPUTensor {
        let y = scratch(m * w.n)
        multiply(x, stride: w.k, by: w.gpu!, stride: w.transposed ? w.n : w.k, transposed: !w.transposed,
                 rows: m, columns: w.n, inner: w.k, scale: scale, into: y, stride: w.n)
        return y
    }

    /// act(x W^T + b)
    func linear(_ x: GPUTensor, _ m: Int, _ l: Linear, _ act: Activation = .none) -> GPUTensor {
        let y = product(x, m, l.w)
        if let b = l.b { run("bias_activate", l.n, m, [y, b.gpu!], [l.n, act.rawValue]) } else if act != .none { run("activate", l.n, m, [y], [l.n, act.rawValue]) }
        return y
    }

    /// x += h W^T + b
    func addLinear(_ x: GPUTensor, _ h: GPUTensor, _ m: Int, _ l: Linear) {
        run("add_biased", l.n, m, [x, product(h, m, l.w), l.b!.gpu!], [l.n])
    }

    /// 兩層的前饋網路，結果加到 x
    func addFeedForward(_ x: GPUTensor, _ m: Int, _ inp: Linear, _ act: Activation, _ out: Linear) {
        let k = mark()
        addLinear(x, linear(x, m, inp, act), m, out)
        reset(k)
    }

    /// 注意力權重（heads x t x t）。y 每列為 [查詢 | 鍵 | 位置查詢]；pos 每列是一個相對距離。
    func attention(_ y: GPUTensor, _ t: Int, heads: Int, qd: Int, pd: Int, pos: GPUTensor, scale: Double) -> GPUTensor {
        let w = heads * (2 * qd + pd), s = scratch(heads * t * t)
        for h in 0..<heads {
            multiply(y.advanced(by: h * qd), stride: w, by: y.advanced(by: (heads + h) * qd), stride: w, transposed: true,
                     rows: t, columns: t, inner: qd, scale: scale, into: s.advanced(by: h * t * t), stride: t)
        }
        run("position_softmax", heads, t, [s, y, pos], [t, heads, pd, w, 2 * heads * qd])
        return s
    }

    /// 每個頭：權重乘上值（t x heads*d）
    func attend(_ s: GPUTensor, heads: Int, _ t: Int, _ v: GPUTensor, _ d: Int) -> GPUTensor {
        let o = scratch(t * heads * d)
        for h in 0..<heads {
            multiply(s.advanced(by: h * t * t), stride: t, by: v.advanced(by: h * d), stride: heads * d, transposed: false,
                     rows: t, columns: d, inner: t, scale: 1, into: o.advanced(by: h * d), stride: heads * d)
        }
        return o
    }

    func upload(_ v: [Float]) -> GPUTensor {
        upload(v, count: v.count)
    }

    func read(_ t: GPUTensor, _ n: Int) -> [Float]? {
        var ok = false
        let v = [Float](unsafeUninitializedCapacity: n) { b, c in
            ok = commitReading(t, into: b.baseAddress!, count: n)
            c = ok ? n : 0
        }
        return ok ? v : nil
    }
}

#else

/// 沒有 Metal 的平台：shared 永遠是 nil
final class GPU: Sendable {
    static let shared: GPU? = nil
    var name: String { "" }
    var lastError: String? { nil }
    func vec(_ v: [Float]) throws -> Vec { Vec(v: v) }
}

final class GPUTensor: Sendable {}

#endif
