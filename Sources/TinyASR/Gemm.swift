#if canImport(AppleBackend)
import AppleBackend
#endif

// Float32 矩陣乘法：
// - Apple 平台：Accelerate 的 cblas_sgemm，由系統決定使用 CPU 的哪些運算單元與核心數
// - 其他平台，或 CPU.usesAccelerate 為 false：純 Swift 核心，權重預先排成每 16 個輸出一組的長條（panel），一次算 4 列 x 16 行

private typealias V = SIMD16<Float>

@inline(__always) private func madd(_ a: V, _ b: V, _ s: Float) -> V {
    #if arch(arm64)
    return a.addingProduct(b, V(repeating: s)) // 單一 fmla 指令
    #else
    return a + b * s
    #endif
}

@inline(__always) private func load(_ p: CPtr) -> V { UnsafeRawPointer(p).loadUnaligned(as: V.self) }
@inline(__always) private func store(_ v: V, _ p: MPtr) { UnsafeMutableRawPointer(p).storeBytes(of: v, as: V.self) }

/// c（4 列，列距 ldc）+= a（4 列，列距 lda，kc 行）x panel
@inline(never) private func kernel4(_ a: CPtr, _ lda: Int, _ kc: Int, _ w: CPtr, _ c: MPtr, _ ldc: Int) {
    var r0 = load(c), r1 = load(c + ldc), r2 = load(c + 2 * ldc), r3 = load(c + 3 * ldc)
    let a1 = a + lda, a2 = a + 2 * lda, a3 = a + 3 * lda
    var q = w
    for p in 0..<kc {
        let v = load(q)
        r0 = madd(r0, v, a[p])
        r1 = madd(r1, v, a1[p])
        r2 = madd(r2, v, a2[p])
        r3 = madd(r3, v, a3[p])
        q += 16
    }
    store(r0, c); store(r1, c + ldc); store(r2, c + 2 * ldc); store(r3, c + 3 * ldc)
}

@inline(never) private func kernel1(_ a: CPtr, _ kc: Int, _ w: CPtr, _ c: MPtr) {
    var r = load(c)
    var q = w
    var p = 0
    // 兩條相依鏈，避免等待乘加延遲
    var s = V()
    while p + 2 <= kc {
        r = madd(r, load(q), a[p])
        s = madd(s, load(q + 16), a[p + 1])
        q += 32
        p += 2
    }
    if p < kc { r = madd(r, load(q), a[p]) }
    store(r + s, c)
}

/// 權重矩陣。建立後不再改動，可以跨執行緒共用。
final class Packed: @unchecked Sendable {
    let n: Int // 輸出數
    let k: Int // 輸入數
    let transposed: Bool // 只用於 blas 排列：p 存的是 k x n，否則為 n x k
    let gpu: GPUTensor? // 有值時，p 是它的內容，由它配置與釋放
    private let p: MPtr

    private let blas: Bool // 排列方式：原樣交給 Accelerate，或純 Swift 核心的長條

    private init(n: Int, k: Int, transposed: Bool, gpu: GPUTensor?) {
        self.n = n
        self.k = k
        self.transposed = transposed
        self.gpu = gpu
        blas = gpu != nil || CPU.usesAccelerate // GPU 只認得原本的排列
        #if canImport(AppleBackend)
        if let gpu { p = gpu.contents(); return }
        #endif
        let size = max(blas ? n * k : (n + 15) / 16 * k * 16, 1)
        let align = 64, bytes = (size * 4 + align - 1) / align * align
        p = UnsafeMutableRawPointer.allocate(byteCount: bytes, alignment: align).bindMemory(to: Float.self, capacity: bytes / 4)
        p.initialize(repeating: 0, count: bytes / 4)
    }

    deinit { if gpu == nil { UnsafeMutableRawPointer(p).deallocate() } }

    /// 與 GPU 共用的記憶體；沒有 GPU 時為 nil。
    /// 一定要由 GPU 緩衝區持有：若包裝自己配置的記憶體，釋放後緩衝區可能還在，下一個模型用到同一位址時會算錯。
    private static func memory(_ device: GPU?, _ count: Int) throws -> GPUTensor? {
        #if canImport(AppleBackend)
        guard let device else { return nil }
        guard let t = device.allocate(count) else { throw ASRError("GPU 記憶體不足") }
        return t
        #else
        return nil
        #endif
    }

    /// 與 GPU 共用的權重
    convenience init(rows src: CPtr, _ n: Int, _ k: Int, gpu: GPU?) throws {
        self.init(rows: src, n, k, memory: try Packed.memory(gpu, n * k))
    }

    convenience init(cols src: CPtr, _ k: Int, _ n: Int, stride: Int, gpu: GPU?) throws {
        self.init(cols: src, k, n, stride: stride, memory: try Packed.memory(gpu, n * k))
    }

    /// 權重 W（n x k）；第 j 列起點是 src + j * stride。
    convenience init(rows src: CPtr, _ n: Int, _ k: Int, stride: Int? = nil, memory: GPUTensor? = nil) {
        self.init(n: n, k: k, transposed: false, gpu: memory)
        let st = stride ?? k
        if blas {
            for j in 0..<n { (p + j * k).update(from: src + j * st, count: k) }
            return
        }
        for j in 0..<n {
            let s = src + j * st
            var d = p + (j / 16) * k * 16 + j % 16
            for i in 0..<k { d.pointee = s[i]; d += 16 }
        }
    }

    /// W 的轉置（k x n）；第 i 列起點是 src + i * stride。
    convenience init(cols src: CPtr, _ k: Int, _ n: Int, stride: Int, memory: GPUTensor? = nil) {
        self.init(n: n, k: k, transposed: true, gpu: memory)
        if blas {
            for i in 0..<k { (p + i * n).update(from: src + i * stride, count: n) }
            return
        }
        for j0 in Swift.stride(from: 0, to: n, by: 16) {
            let w = min(16, n - j0)
            var d = p + j0 * k
            var s = src + j0
            for _ in 0..<k {
                for l in 0..<w { d[l] = s[l] }
                d += 16
                s += stride
            }
        }
    }

    private func core(_ a: CPtr, _ m: Int, _ jp0: Int, _ jp1: Int, _ bias: CPtr?, _ out: MPtr) {
        for r in 0..<m {
            let o = out + r * n
            for j in jp0 * 16..<min(jp1 * 16, n) { o[j] = bias?[j] ?? 0 }
        }
        withUnsafeTemporaryAllocation(of: Float.self, capacity: 64) { tmp in
            let t = tmp.baseAddress!
            for jp in jp0..<jp1 {
                let w = p + jp * k * 16
                let full = jp * 16 + 16 <= n
                var kb = 0
                while kb < k {
                    let kc = min(512, k - kb)
                    var r = 0
                    while r < m {
                        let rr = m - r >= 4 ? 4 : 1
                        let src = a + r * k + kb
                        let dst = out + r * n + jp * 16
                        if full {
                            if rr == 4 { kernel4(src, k, kc, w + kb * 16, dst, n) } else { kernel1(src, kc, w + kb * 16, dst) }
                        } else {
                            t.initialize(repeating: 0, count: 64)
                            if rr == 4 { kernel4(src, k, kc, w + kb * 16, t, 16) } else { kernel1(src, kc, w + kb * 16, t) }
                            for i in 0..<rr { for l in 0..<n - jp * 16 { dst[i * n + l] += t[i * 16 + l] } }
                        }
                        r += rr
                    }
                    kb += kc
                }
            }
        }
    }

    /// out（m x n）= a（m x k）x W^T + bias
    func multiply(_ a: CPtr, _ m: Int, bias: CPtr? = nil, into out: MPtr) {
        if m == 0 { return }
        #if canImport(AppleBackend)
        if blas {
            for r in 0..<m {
                let o = out + r * n
                if let bias { o.update(from: bias, count: n) } else { o.update(repeating: 0, count: n) }
            }
            TTXMultiply(a, p, transposed, m, n, k, out)
            return
        }
        #endif
        let np = (n + 15) / 16
        let work = m * n * k
        if m >= 16 {
            parallelRows(m, block: 16, work: work) { r, c in self.core(a + r * self.k, c, 0, np, bias, out + r * self.n) }
        } else {
            let g = 32
            parallelFor((np + g - 1) / g, work: work) { b in self.core(a, m, b * g, min(b * g + g, np), bias, out) }
        }
    }

    func multiply(_ a: CPtr, _ m: Int, bias: CPtr? = nil) -> [Float] {
        [Float](unsafeUninitializedCapacity: max(m * n, 1)) { b, c in
            multiply(a, m, bias: bias, into: b.baseAddress!)
            c = m * n
        }
    }
}

/// y = x W^T + b
struct Linear: Sendable {
    let w: Packed
    var b: Vec?
    var n: Int { w.n }

    init(w: Packed, b: Vec?) { (self.w, self.b) = (w, b) }
    init(w: Packed, b: [Float]) { self.init(w: w, b: Vec(v: b)) }

    func callAsFunction(_ x: CPtr, _ m: Int) -> [Float] {
        guard let b else { return w.multiply(x, m) }
        return w.multiply(x, m, bias: b.v)
    }

    func apply(_ x: CPtr, _ m: Int, into out: MPtr) {
        if let b { w.multiply(x, m, bias: b.v, into: out) } else { w.multiply(x, m, into: out) }
    }
}
