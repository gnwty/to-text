// swift-tools-version: 6.0
import PackageDescription

// Objective-C 後端只用 Apple 系統框架，FFmpeg 也只附 macOS 的函式庫，所以都只在 macOS 建置；
// 其他平台（只供開發測試）改用純 Swift 矩陣核心。
#if os(macOS)
let backend: [Target] = [
    .target(name: "AppleBackend",
            cSettings: [.define("ACCELERATE_NEW_LAPACK")], // 要從編譯參數傳入才對框架模組有效
            linkerSettings: ["Accelerate", "AVFoundation", "AudioToolbox", "CoreMedia", "Foundation", "Metal", "MetalPerformanceShaders"].map { .linkedFramework($0) }),
    .binaryTarget(name: "FFmpeg", path: "Vendor/FFmpeg.xcframework"), // 由 scripts/build-ffmpeg.sh 建置
    .target(name: "FFmpegBackend", dependencies: ["FFmpeg"], linkerSettings: [.linkedLibrary("z")]),
]
let backendDependency: [Target.Dependency] = ["AppleBackend", "FFmpegBackend"]
#else
let backend: [Target] = []
let backendDependency: [Target.Dependency] = []
#endif

let package = Package(
    name: "to-text",
    platforms: [.macOS(.v14)],
    products: [
        .library(name: "TinyASR", targets: ["TinyASR"]),
        .executable(name: "to-text", targets: ["to-text"]),
    ],
    targets: backend + [
        .target(name: "TinyASR", dependencies: backendDependency, exclude: ["LICENSE"]),
        .executableTarget(name: "to-text", dependencies: ["TinyASR"]),
        .testTarget(name: "TinyASRTests", dependencies: ["TinyASR"] + backendDependency, path: "Tests", exclude: ["samples"]),
    ],
    swiftLanguageModes: [.v6]
)
