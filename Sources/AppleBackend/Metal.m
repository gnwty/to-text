#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import "AppleBackend.h"

typedef struct { int32_t i[8]; float f[4]; } Params; // 與 Kernels.swift 的 P 相同

static const NSInteger kChunk = 64 << 20;
static const NSInteger kSlack = 1 << 16; // 帶列距的檢視，最後一列會超出內容少許

@interface TTXMetal ()
@property (readonly) id<MTLDevice> device;
@property (readonly) id<MTLCommandQueue> queue;
@property (readonly) NSDictionary<NSString *, id<MTLComputePipelineState>> *pipelines;
@property (atomic, readwrite, nullable, copy) NSString *lastError;
- (NSMutableArray<id<MTLBuffer>> *)takeArena;
- (void)returnArena:(NSMutableArray<id<MTLBuffer>> *)arena;
@end

@implementation TTXTensor
- (instancetype)initWithBuffer:(id<MTLBuffer>)buffer offset:(NSInteger)offset {
    if ((self = [super init])) { _buffer = buffer; _offset = offset; }
    return self;
}
- (TTXTensor *)advancedBy:(NSInteger)n { return [[TTXTensor alloc] initWithBuffer:_buffer offset:_offset + n * 4]; }
- (float *)contents { return (float *)((char *)_buffer.contents + _offset); }
@end

@implementation TTXPass {
    TTXMetal *_metal;
    id<MTLCommandBuffer> _commands;
    id<MTLComputeCommandEncoder> _encoder; // MPS 會自行建立編碼器，所以輪到 MPS 前要先結束
    NSMutableArray<id<MTLBuffer>> *_arena;
    NSInteger _chunk, _used;
    NSString *_failure;
}

- (instancetype)initWithMetal:(TTXMetal *)metal {
    if ((self = [super init])) {
        _metal = metal;
        _arena = [metal takeArena];
        _commands = [metal.queue commandBuffer];
        if (!_commands) _failure = @"無法建立指令緩衝區";
    }
    return self;
}

- (TTXTensor *)scratch:(NSInteger)count {
    NSInteger bytes = (MAX(count, 1) * 4 + 255) / 256 * 256;
    while (_chunk < (NSInteger)_arena.count && _used + bytes + kSlack > (NSInteger)_arena[_chunk].length) { _chunk++; _used = 0; }
    if (_chunk == (NSInteger)_arena.count) {
        id<MTLBuffer> b = [_metal.device newBufferWithLength:MAX(kChunk, bytes + kSlack) options:MTLResourceStorageModeShared];
        if (!b) {
            // 之後的運算都會略過，commit 時回報失敗
            _failure = @"GPU 記憶體不足";
            return [[TTXTensor alloc] initWithBuffer:(id<MTLBuffer> _Nonnull)b offset:0];
        }
        [_arena addObject:b];
    }
    TTXTensor *t = [[TTXTensor alloc] initWithBuffer:_arena[_chunk] offset:_used];
    _used += bytes;
    return t;
}

- (TTXTensor *)upload:(const float *)values count:(NSInteger)count {
    // 現在就寫入，GPU 卻要到 commit 後才執行；放在暫存空間會被較早的指令覆蓋，所以另建緩衝區（由指令緩衝區保留到完成）
    TTXTensor *t = [_metal copy:values count:count];
    if (t) return t;
    _failure = @"GPU 記憶體不足";
    return [self scratch:count];
}

- (NSInteger)mark { return _chunk << 40 | _used; }
- (void)reset:(NSInteger)mark { _chunk = mark >> 40; _used = mark & (((NSInteger)1 << 40) - 1); }

- (void)run:(NSString *)kernel width:(NSInteger)width height:(NSInteger)height
    tensors:(NSArray<TTXTensor *> *)tensors ints:(NSArray<NSNumber *> *)ints floats:(NSArray<NSNumber *> *)floats {
    if (_failure || width <= 0 || height <= 0) return;
    id<MTLComputePipelineState> pipeline = _metal.pipelines[kernel];
    NSAssert(pipeline && ints.count <= 8 && floats.count <= 4, @"著色器 %@ 的呼叫方式不符", kernel);
    if (!_encoder) _encoder = [_commands computeCommandEncoder];
    Params p = {0};
    for (NSUInteger k = 0; k < ints.count; k++) p.i[k] = ints[k].intValue;
    for (NSUInteger k = 0; k < floats.count; k++) p.f[k] = floats[k].floatValue;
    [_encoder setComputePipelineState:pipeline];
    for (NSUInteger k = 0; k < tensors.count; k++) [_encoder setBuffer:tensors[k].buffer offset:tensors[k].offset atIndex:k];
    [_encoder setBytes:&p length:sizeof p atIndex:30];
    NSUInteger w = MIN((NSUInteger)width, pipeline.threadExecutionWidth);
    NSUInteger h = MIN((NSUInteger)height, MAX(pipeline.maxTotalThreadsPerThreadgroup / w, 1));
    [_encoder dispatchThreads:MTLSizeMake(width, height, 1) threadsPerThreadgroup:MTLSizeMake(w, h, 1)];
}

static MPSMatrix *matrix(TTXTensor *t, NSInteger rows, NSInteger columns, NSInteger stride) {
    MPSMatrixDescriptor *d = [MPSMatrixDescriptor matrixDescriptorWithRows:rows columns:columns rowBytes:stride * 4 dataType:MPSDataTypeFloat32];
    return [[MPSMatrix alloc] initWithBuffer:t.buffer offset:t.offset descriptor:d];
}

- (void)multiply:(TTXTensor *)a stride:(NSInteger)as by:(TTXTensor *)b stride:(NSInteger)bs transposed:(BOOL)transposed
            rows:(NSInteger)rows columns:(NSInteger)columns inner:(NSInteger)inner scale:(double)scale
            into:(TTXTensor *)out stride:(NSInteger)os {
    if (_failure) return;
    [self endEncoder];
    // 多個執行緒同時編碼 MPS 矩陣乘法時，結果偶爾會錯（即使物件與指令緩衝區各自獨立），所以整個程序一次只編碼一個；GPU 的執行不受限制
    @synchronized(MPSMatrixMultiplication.class) {
        MPSMatrixMultiplication *product = [[MPSMatrixMultiplication alloc] initWithDevice:_metal.device transposeLeft:NO transposeRight:transposed
                                                                                resultRows:rows resultColumns:columns interiorColumns:inner
                                                                                     alpha:scale beta:0];
        [product encodeToCommandBuffer:_commands
                            leftMatrix:matrix(a, rows, inner, as)
                           rightMatrix:transposed ? matrix(b, columns, inner, bs) : matrix(b, inner, columns, bs)
                          resultMatrix:matrix(out, rows, columns, os)];
    }
}

- (void)endEncoder {
    [_encoder endEncoding];
    _encoder = nil;
}

- (BOOL)commitReading:(TTXTensor *)tensor into:(float *)result count:(NSInteger)count {
    [self endEncoder];
    if (!_failure) {
        [_commands commit];
        [_commands waitUntilCompleted];
        if (_commands.status != MTLCommandBufferStatusCompleted) _failure = _commands.error.localizedDescription ?: @"GPU 指令未完成";
    }
    if (_failure) _metal.lastError = _failure; else memcpy(result, tensor.contents, count * 4);
    [_metal returnArena:_arena];
    _arena = [NSMutableArray array];
    return !_failure;
}

@end

@implementation TTXMetal {
    NSMutableArray<NSMutableArray<id<MTLBuffer>> *> *_arenas;
}

- (nullable instancetype)initWithSource:(NSString *)source {
    if (!(self = [super init])) return nil;
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    // 只支援 Apple silicon：CPU 與 GPU 共用記憶體，權重不必複製
    if (!device || !device.hasUnifiedMemory || ![device supportsFamily:MTLGPUFamilyApple4] || !MPSSupportsMTLDevice(device)) return nil;
    NSError *error;
    id<MTLLibrary> library = [device newLibraryWithSource:source options:nil error:&error];
    if (!library) {
        NSLog(@"Metal 著色器編譯失敗：%@", error);
        return nil;
    }
    NSMutableDictionary *pipelines = [NSMutableDictionary dictionary];
    for (NSString *name in library.functionNames) {
        id<MTLComputePipelineState> p = [device newComputePipelineStateWithFunction:[library newFunctionWithName:name] error:&error];
        if (!p) {
            NSLog(@"Metal 著色器 %@ 無法使用：%@", name, error);
            return nil;
        }
        pipelines[name] = p;
    }
    _device = device;
    _pipelines = pipelines;
    _queue = [device newCommandQueue];
    _arenas = [NSMutableArray array];
    return _queue ? self : nil;
}

- (NSString *)name { return _device.name; }
- (TTXPass *)beginPass { return [[TTXPass alloc] initWithMetal:self]; }

- (nullable TTXTensor *)allocate:(NSInteger)count {
    id<MTLBuffer> b = [_device newBufferWithLength:MAX(count, 1) * 4 options:MTLResourceStorageModeShared];
    return b ? [[TTXTensor alloc] initWithBuffer:b offset:0] : nil;
}

- (nullable TTXTensor *)copy:(const float *)values count:(NSInteger)count {
    id<MTLBuffer> b = [_device newBufferWithBytes:values length:MAX(count, 1) * 4 options:MTLResourceStorageModeShared];
    return b ? [[TTXTensor alloc] initWithBuffer:b offset:0] : nil;
}

- (NSMutableArray<id<MTLBuffer>> *)takeArena {
    @synchronized(_arenas) {
        NSMutableArray *a = _arenas.lastObject;
        if (!a) return [NSMutableArray array];
        [_arenas removeLastObject];
        return a;
    }
}

- (void)returnArena:(NSMutableArray<id<MTLBuffer>> *)arena {
    @synchronized(_arenas) { [_arenas addObject:arena]; }
}

@end
