import Dispatch
import Foundation

/// 錯誤一律帶可直接顯示的訊息。
public struct ASRError: Error, CustomStringConvertible {
    public let description: String
    init(_ s: String) { description = s }
}

typealias MPtr = UnsafeMutablePointer<Float>
typealias CPtr = UnsafePointer<Float>

@inline(__always) func zeros(_ n: Int) -> [Float] { [Float](repeating: 0, count: n) }

/// 工作量夠大才分到多個核心；各 i 必須互相獨立。
func parallelFor(_ n: Int, work: Int, _ body: (Int) -> Void) {
    if n <= 1 || work < 400_000 || CPU.isSingleCore {
        for i in 0..<n { body(i) }
    } else {
        struct Body: @unchecked Sendable { let run: (Int) -> Void }
        withoutActuallyEscaping(body) { f in
            let b = Body(run: f)
            DispatchQueue.concurrentPerform(iterations: n) { b.run($0) }
        }
    }
}

/// 把 t 列分段平行處理：body(起始列, 列數)。
func parallelRows(_ t: Int, block: Int = 32, work: Int, _ body: (Int, Int) -> Void) {
    parallelFor((t + block - 1) / block, work: work) { b in
        body(b * block, min(block, t - b * block))
    }
}

// MARK: - 純量函式（無分支，編譯器可向量化）

/// e^x（x <= 88）：2^x = 2^i * 2^f，五次多項式。
@inline(__always) func fexp(_ x: Float) -> Float {
    var t = x * 1.442_695_04
    t = t < -126 ? -126 : t
    t = t > 126 ? 126 : t
    let r = (t + 12_582_912) - 12_582_912
    let i = r > t ? r - 1 : r
    let f = t - i
    let p5 = 0.009_618_129 + f * 0.001_333_355
    let p4 = 0.055_504_11 + f * p5
    let p3 = 0.240_226_5 + f * p4
    let p2 = 0.693_147_2 + f * p3
    let p = 1 + f * p2
    return Float(bitPattern: ((i + 127 + 8_388_608).bitPattern &- 0x4b00_0000) << 23) * p
}

/// ln x（x > 0）。
@inline(__always) func fln(_ x: Float) -> Float {
    let b = x.bitPattern
    let e = Int32(bitPattern: b &- 0x3f35_04f3) >> 23
    let m = Float(bitPattern: b &- (UInt32(bitPattern: e) << 23))
    let s = (m - 1) / (m + 1)
    let z = s * s
    let q4 = 0.222_222_2 + z * 0.181_818_2
    let q3 = 0.285_714_3 + z * q4
    let q2 = 0.4 + z * q3
    let q1 = 0.666_666_7 + z * q2
    let p = 2 + z * q1
    return Float(e) * 0.693_147_18 + s * p
}

@inline(__always) func sigmoid(_ x: Float) -> Float { 1 / (1 + fexp(-x)) }
@inline(__always) func ftanh(_ x: Float) -> Float { 1 - 2 / (fexp(2 * x) + 1) }
@inline(__always) func softplus(_ x: Float) -> Float {
    let a = x < 0 ? -x : x
    return (x > 0 ? x : 0) + fln(1 + fexp(-a))
}
@inline(__always) func gelu(_ x: Float) -> Float {
    let z = x * 0.707_106_77
    let a = z < 0 ? -z : z
    let t = 1 / (1 + 0.327_591_1 * a)
    let p3 = -1.453_152 + t * 1.061_405_4
    let p2 = 1.421_413_7 + t * p3
    let p1 = -0.284_496_74 + t * p2
    let poly = t * (0.254_829_6 + t * p1)
    let erf = 1 - poly * fexp(-z * z)
    return 0.5 * x * (1 + (z < 0 ? -erf : erf))
}

// MARK: - 向量運算

@inline(__always) func mapInPlace(_ x: MPtr, _ n: Int, _ f: (Float) -> Float) {
    for i in 0..<n { x[i] = f(x[i]) }
}

@inline(__always) func mapInPlace(_ x: inout [Float], _ f: (Float) -> Float) {
    let n = x.count
    x.withUnsafeMutableBufferPointer { b in
        guard let p = b.baseAddress else { return }
        for i in 0..<n { p[i] = f(p[i]) }
    }
}

/// a += b * s
@inline(__always) func addScaled(_ a: MPtr, _ b: CPtr, _ s: Float, _ n: Int) {
    for i in 0..<n { a[i] += b[i] * s }
}

@inline(__always) func addTo(_ a: MPtr, _ b: CPtr, _ n: Int) {
    for i in 0..<n { a[i] += b[i] }
}

func addTo(_ a: inout [Float], _ b: [Float]) {
    precondition(a.count == b.count)
    let n = a.count
    a.withUnsafeMutableBufferPointer { p in addTo(p.baseAddress!, b, n) }
}

@inline(__always) func load8(_ p: CPtr) -> SIMD8<Float> {
    UnsafeRawPointer(p).loadUnaligned(as: SIMD8<Float>.self)
}

@inline(__always) func reduce8(_ n: Int, _ at: (Int) -> SIMD8<Float>, _ one: (Int) -> Float) -> Float {
    var a = SIMD8<Float>(), b = SIMD8<Float>()
    var i = 0
    while i + 16 <= n { a += at(i); b += at(i + 8); i += 16 }
    var s = (a + b).sum()
    while i < n { s += one(i); i += 1 }
    return s
}

func sumSquares(_ x: CPtr, _ n: Int) -> Float {
    reduce8(n, { let v = load8(x + $0); return v * v }, { x[$0] * x[$0] })
}

func sumSquaredDiff(_ x: CPtr, _ y: CPtr, _ n: Int) -> Float {
    reduce8(n, { let v = load8(x + $0) - load8(y + $0); return v * v }, { let v = x[$0] - y[$0]; return v * v })
}

func sum(_ x: CPtr, _ n: Int) -> Float { reduce8(n, { load8(x + $0) }, { x[$0] }) }

func dot(_ x: CPtr, _ y: CPtr, _ n: Int) -> Float {
    reduce8(n, { load8(x + $0) * load8(y + $0) }, { x[$0] * y[$0] })
}

func maxValue(_ x: CPtr, _ n: Int) -> Float {
    var m = -Float.greatestFiniteMagnitude
    var i = 0
    if n >= 8 {
        var v = load8(x)
        i = 8
        while i + 8 <= n { let w = load8(x + i); v.replace(with: w, where: w .> v); i += 8 }
        m = v.max()
    }
    while i < n { if x[i] > m { m = x[i] }; i += 1 }
    return m
}

func softmax(_ x: MPtr, _ n: Int) {
    let m = maxValue(x, n)
    for i in 0..<n { x[i] = fexp(x[i] - m) }
    let inv = 1 / sum(x, n)
    for i in 0..<n { x[i] *= inv }
}

/// x -= log(sum(e^x))，回傳各項 log 機率。
func logSoftmax(_ x: MPtr, _ n: Int) {
    let m = maxValue(x, n)
    let e = [Float](unsafeUninitializedCapacity: n) { b, c in
        let p = b.baseAddress!
        for i in 0..<n { p[i] = fexp(x[i] - m) }
        c = n
    }
    let l = m + logf(sum(e, n))
    for i in 0..<n { x[i] -= l }
}

func layerNorm(_ x: MPtr, _ d: Int, _ w: CPtr, _ b: CPtr) {
    let mean = sum(x, d) / Float(d)
    var v: Float = 0
    for i in 0..<d { x[i] -= mean }
    v = sumSquares(x, d) / Float(d)
    let inv = 1 / (v + 1e-5).squareRoot()
    for i in 0..<d { x[i] = x[i] * inv * w[i] + b[i] }
}

func transpose(_ x: [Float], _ rows: Int, _ cols: Int) -> [Float] {
    var y = zeros(rows * cols)
    for r in 0..<rows { for c in 0..<cols { y[c * rows + r] = x[r * cols + c] } }
    return y
}

func halfToFloat(_ h: UInt16) -> Float {
    let s = UInt32(h >> 15) << 31, e = UInt32(h >> 10) & 0x1f, m = UInt32(h) & 0x3ff
    if e == 0 {
        let v = Float(m) * 5.960_464_5e-8 // 2^-24
        return s == 0 ? v : -v
    }
    if e == 31 { return Float(bitPattern: s | 0x7f80_0000 | (m << 13)) }
    return Float(bitPattern: s | ((e + 112) << 23) | (m << 13))
}
