#import <Accelerate/Accelerate.h>
#import "AppleBackend.h"

void TTXSetSingleThreaded(BOOL single) {
    // 這個設定只影響呼叫它的執行緒
    if (@available(macOS 15.0, *)) BLASSetThreading(single ? BLAS_THREADING_SINGLE_THREADED : BLAS_THREADING_MULTI_THREADED);
}

void TTXMultiply(const float *a, const float *w, BOOL transposed, NSInteger m, NSInteger n, NSInteger k, float *out) {
    cblas_sgemm(CblasRowMajor, CblasNoTrans, transposed ? CblasNoTrans : CblasTrans, (int)m, (int)n, (int)k,
                1, a, (int)k, w, (int)(transposed ? n : k), 1, out, (int)n);
}
