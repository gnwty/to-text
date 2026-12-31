// 需要用 C / Objective-C 介面的 Apple 系統框架都集中在這個模組：
// Accelerate（CPU 矩陣乘法）、AudioToolbox（音訊解碼）、AVFoundation（影片的音軌）、Metal 與 MPS（GPU）。

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

NS_ASSUME_NONNULL_BEGIN

// MARK: Accelerate

/// 目前的執行緒呼叫 Accelerate 時是否只用一個核心。macOS 14 沒有這個功能，要改用環境變數 VECLIB_MAXIMUM_THREADS。
FOUNDATION_EXPORT void TTXSetSingleThreaded(BOOL single);

/// out（m x n）+= a（m x k）x W^T。transposed 為真時 w 存的是 W^T（k x n），否則是 W（n x k）。
FOUNDATION_EXPORT void TTXMultiply(const float *a, const float *w, BOOL transposed, NSInteger m, NSInteger n, NSInteger k, float *out);

// MARK: 音訊與影片

/// 逐段讀出指定取樣率的單聲道浮點樣本。
@protocol TTXReader <NSObject>
@property (readonly) double duration; ///< 秒
/// 讀取最多 count 個樣本，回傳實際數量；0 表示結尾，-1 表示錯誤。
- (NSInteger)read:(float *)samples count:(NSInteger)count error:(NSError **)error NS_SWIFT_NOTHROW;
- (BOOL)rewindWithError:(NSError **)error;
@end

/// 解碼 Core Audio 支援的音訊檔（mp3、m4a、flac、aiff、caf ...）。
@interface TTXAudioFile : NSObject <TTXReader>
- (nullable instancetype)initWithURL:(NSURL *)url sampleRate:(double)rate error:(NSError **)error;
- (instancetype)init NS_UNAVAILABLE;
@end

FOUNDATION_EXPORT NSErrorDomain const TTXMovieErrorDomain;
typedef NS_ERROR_ENUM(TTXMovieErrorDomain, TTXMovieError) {
    TTXMovieErrorNoAudio = 1,
    TTXMovieErrorDecode = 2,
};

/// 解碼 AVFoundation 支援的影片檔（mov、mp4 ...）的音軌，不解碼畫面。
@interface TTXMovieFile : NSObject <TTXReader>
- (nullable instancetype)initWithURL:(NSURL *)url sampleRate:(double)rate error:(NSError **)error;
- (instancetype)init NS_UNAVAILABLE;
@end

// MARK: Metal

/// MTLBuffer 內的一段 Float32。
NS_SWIFT_SENDABLE
@interface TTXTensor : NSObject
@property (readonly) id<MTLBuffer> buffer;
@property (readonly) NSInteger offset; ///< 位元組
/// 往後移 n 個 Float 的檢視
- (TTXTensor *)advancedBy:(NSInteger)n NS_SWIFT_NAME(advanced(by:));
- (float *)contents NS_RETURNS_INNER_POINTER;
@end

/// 一個指令緩衝區。同一個 pass 只能在一個執行緒使用；不同 pass 可以同時進行。
@interface TTXPass : NSObject
- (instancetype)init NS_UNAVAILABLE;
/// 暫存空間，內容未初始化；commit 之後失效。
- (TTXTensor *)scratch:(NSInteger)count;
/// 把 CPU 的資料交給之後的指令讀取；不佔暫存空間，reset 也不影響。
- (TTXTensor *)upload:(const float *)values count:(NSInteger)count;
/// 記下目前位置；之後 reset 會把該位置以後的暫存空間拿來重複使用。
- (NSInteger)mark;
- (void)reset:(NSInteger)mark;

/// 執行指定名稱的著色器，格點為 width x height。
- (void)run:(NSString *)kernel width:(NSInteger)width height:(NSInteger)height
    tensors:(NSArray<TTXTensor *> *)tensors ints:(NSArray<NSNumber *> *)ints floats:(NSArray<NSNumber *> *)floats;

/// out（rows x columns）= scale * a（rows x inner）x b；transposed 為真時 b 存的是轉置（columns x inner）。列距以 Float 計。
- (void)multiply:(TTXTensor *)a stride:(NSInteger)as by:(TTXTensor *)b stride:(NSInteger)bs transposed:(BOOL)transposed
            rows:(NSInteger)rows columns:(NSInteger)columns inner:(NSInteger)inner scale:(double)scale
            into:(TTXTensor *)out stride:(NSInteger)os;

/// 送出並等待完成，把結果複製到 result；失敗時回傳 NO，原因記在 TTXMetal.lastError。
- (BOOL)commitReading:(TTXTensor *)tensor into:(float *)result count:(NSInteger)count;
@end

NS_SWIFT_SENDABLE
@interface TTXMetal : NSObject
@property (readonly) NSString *name;
@property (atomic, readonly, nullable, copy) NSString *lastError;
- (instancetype)init NS_UNAVAILABLE;
/// source 是著色器原始碼。沒有可用的 Apple GPU 時為 nil。
- (nullable instancetype)initWithSource:(NSString *)source;
- (TTXPass *)beginPass;
/// 配置 CPU 與 GPU 共用的記憶體（統一記憶體），內容為 0；由 tensor 持有。
- (nullable TTXTensor *)allocate:(NSInteger)count;
- (nullable TTXTensor *)copy:(const float *)values count:(NSInteger)count;
@end

NS_ASSUME_NONNULL_END
