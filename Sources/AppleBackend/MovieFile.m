#import <AVFoundation/AVFoundation.h>
#import "AppleBackend.h"

NSErrorDomain const TTXMovieErrorDomain = @"TTXMovie";

@implementation TTXMovieFile {
    AVURLAsset *_asset;
    AVAssetTrack *_track;
    double _rate;
    AVAssetReader *_reader; // 第一次讀取時才建立
    AVAssetReaderTrackOutput *_output;
    NSMutableData *_interleaved; // 解碼後還沒交出的樣本
    NSInteger _channels, _frames, _next;
}

@synthesize duration = _duration;

static NSError *failure(NSInteger code, NSString *text) {
    return [NSError errorWithDomain:TTXMovieErrorDomain code:code userInfo:@{NSLocalizedDescriptionKey: text}];
}

- (nullable instancetype)initWithURL:(NSURL *)url sampleRate:(double)rate error:(NSError **)error {
    if (!(self = [super init])) return nil;
    _asset = [AVURLAsset URLAssetWithURL:url options:nil];
    _rate = rate;

    __block NSArray<AVAssetTrack *> *tracks = nil;
    __block NSError *problem = nil;
    dispatch_semaphore_t loaded = dispatch_semaphore_create(0);
    [_asset loadTracksWithMediaType:AVMediaTypeAudio completionHandler:^(NSArray<AVAssetTrack *> *found, NSError *e) {
        tracks = found;
        problem = e;
        dispatch_semaphore_signal(loaded);
    }];
    dispatch_semaphore_wait(loaded, DISPATCH_TIME_FOREVER);
    if (tracks.count == 0) {
        if (error) *error = problem ?: failure(TTXMovieErrorNoAudio, @"影片沒有聲音");
        return nil;
    }
    // 有多條音軌（例如不同語言）時，用播放器預設播放的那一條
    _track = tracks.firstObject;
    for (AVAssetTrack *t in tracks) {
        if (t.enabled) {
            _track = t;
            break;
        }
    }
    double seconds = CMTimeGetSeconds(_track.timeRange.duration);
    _duration = isfinite(seconds) ? MAX(seconds, 0) : 0;
    _interleaved = [NSMutableData data];
    return self;
}

- (void)dealloc { [_reader cancelReading]; }

- (BOOL)rewindWithError:(NSError **)error {
    [_reader cancelReading];
    _reader = nil;
    _output = nil;
    _frames = _next = 0;
    return YES;
}

- (nullable NSError *)start {
    NSError *problem = nil;
    _reader = [AVAssetReader assetReaderWithAsset:_asset error:&problem];
    if (!_reader) return problem;
    // 不指定聲道數，保留原本的聲道，之後自行平均成單聲道，與 TTXAudioFile 相同
    _output = [AVAssetReaderTrackOutput assetReaderTrackOutputWithTrack:_track outputSettings:@{
        AVFormatIDKey: @(kAudioFormatLinearPCM),
        AVSampleRateKey: @(_rate),
        AVLinearPCMBitDepthKey: @32,
        AVLinearPCMIsFloatKey: @YES,
        AVLinearPCMIsBigEndianKey: @NO,
        AVLinearPCMIsNonInterleaved: @NO,
    }];
    _output.alwaysCopiesSampleData = NO;
    if (![_reader canAddOutput:_output]) return failure(TTXMovieErrorDecode, @"無法解碼這條音軌");
    [_reader addOutput:_output];
    return [_reader startReading] ? nil : _reader.error ?: failure(TTXMovieErrorDecode, @"無法開始解碼");
}

/// 解碼下一塊到 _interleaved；讀完時 _frames 為 0。
- (nullable NSError *)decode {
    _frames = _next = 0;
    if (!_reader) {
        NSError *problem = [self start];
        if (problem) return problem;
    }
    while (_frames == 0) {
        CMSampleBufferRef sample = [_output copyNextSampleBuffer];
        if (!sample) {
            if (_reader.status == AVAssetReaderStatusCompleted) return nil;
            return _reader.error ?: failure(TTXMovieErrorDecode, @"解碼中斷");
        }
        CMBlockBufferRef data = CMSampleBufferGetDataBuffer(sample);
        CMAudioFormatDescriptionRef format = CMSampleBufferGetFormatDescription(sample);
        const AudioStreamBasicDescription *f = format ? CMAudioFormatDescriptionGetStreamBasicDescription(format) : NULL;
        OSStatus status = noErr;
        if (data && f && f->mChannelsPerFrame > 0) {
            size_t bytes = CMBlockBufferGetDataLength(data);
            if (_interleaved.length < bytes) _interleaved.length = bytes;
            status = CMBlockBufferCopyDataBytes(data, 0, bytes, _interleaved.mutableBytes);
            _channels = f->mChannelsPerFrame;
            _frames = bytes / (sizeof(float) * _channels);
        }
        CFRelease(sample);
        if (status != noErr) return [NSError errorWithDomain:NSOSStatusErrorDomain code:status userInfo:nil];
    }
    return nil;
}

- (NSInteger)read:(float *)samples count:(NSInteger)count error:(NSError **)error {
    NSInteger done = 0;
    while (done < count) {
        if (_next == _frames) {
            NSError *problem = nil;
            @autoreleasepool { problem = [self decode]; }
            if (problem) {
                if (error) *error = problem;
                return -1;
            }
            if (_frames == 0) break;
        }
        const float *x = (const float *)_interleaved.bytes + _next * _channels;
        NSInteger n = MIN(count - done, _frames - _next);
        for (NSInteger i = 0; i < n; i++) {
            float sum = 0;
            for (NSInteger c = 0; c < _channels; c++) sum += x[i * _channels + c];
            samples[done + i] = sum / _channels;
        }
        _next += n;
        done += n;
    }
    return done;
}

@end
