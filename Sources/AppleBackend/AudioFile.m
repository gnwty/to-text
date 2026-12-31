#import <AudioToolbox/AudioToolbox.h>
#import "AppleBackend.h"

@implementation TTXAudioFile {
    ExtAudioFileRef _file;
    UInt32 _channels;
    NSMutableData *_interleaved;
}

@synthesize duration = _duration;

static BOOL check(OSStatus status, NSError **error) {
    if (status == noErr) return YES;
    if (error) *error = [NSError errorWithDomain:NSOSStatusErrorDomain code:status userInfo:nil];
    return NO;
}

- (nullable instancetype)initWithURL:(NSURL *)url sampleRate:(double)rate error:(NSError **)error {
    if (!(self = [super init])) return nil;
    if (!check(ExtAudioFileOpenURL((__bridge CFURLRef)url, &_file), error)) return nil;

    AudioStreamBasicDescription source = {0};
    UInt32 size = sizeof source;
    if (!check(ExtAudioFileGetProperty(_file, kExtAudioFileProperty_FileDataFormat, &size, &source), error)) return nil;
    if (source.mSampleRate <= 0 || source.mChannelsPerFrame == 0) {
        check(kAudioFileUnsupportedDataFormatError, error);
        return nil;
    }
    // 保留原本的聲道數，之後自行平均成單聲道；直接要求單聲道時系統可能只取第一聲道
    _channels = source.mChannelsPerFrame;
    AudioStreamBasicDescription client = {
        .mSampleRate = rate,
        .mFormatID = kAudioFormatLinearPCM,
        .mFormatFlags = kAudioFormatFlagsNativeFloatPacked,
        .mBytesPerPacket = 4 * _channels,
        .mFramesPerPacket = 1,
        .mBytesPerFrame = 4 * _channels,
        .mChannelsPerFrame = _channels,
        .mBitsPerChannel = 32,
    };
    if (!check(ExtAudioFileSetProperty(_file, kExtAudioFileProperty_ClientDataFormat, sizeof client, &client), error)) return nil;

    SInt64 frames = 0;
    size = sizeof frames;
    if (!check(ExtAudioFileGetProperty(_file, kExtAudioFileProperty_FileLengthFrames, &size, &frames), error)) return nil;
    _duration = MAX(frames, 0) / source.mSampleRate;
    _interleaved = [NSMutableData data];
    return self;
}

- (void)dealloc {
    if (_file) ExtAudioFileDispose(_file);
}

- (BOOL)rewindWithError:(NSError **)error { return check(ExtAudioFileSeek(_file, 0), error); }

- (NSInteger)read:(float *)samples count:(NSInteger)count error:(NSError **)error {
    const NSInteger block = 16384;
    if (_interleaved.length == 0) _interleaved.length = block * _channels * sizeof(float);
    float *x = _interleaved.mutableBytes;
    NSInteger done = 0;
    while (done < count) {
        UInt32 n = (UInt32)MIN(block, count - done);
        AudioBufferList list = {.mNumberBuffers = 1};
        list.mBuffers[0] = (AudioBuffer){.mNumberChannels = _channels, .mDataByteSize = n * _channels * 4, .mData = x};
        if (!check(ExtAudioFileRead(_file, &n, &list), error)) return -1;
        if (n == 0) break;
        for (UInt32 i = 0; i < n; i++) {
            float sum = 0;
            for (UInt32 c = 0; c < _channels; c++) sum += x[i * _channels + c];
            samples[done + i] = sum / _channels;
        }
        done += n;
    }
    return done;
}

@end
