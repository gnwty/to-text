#import <Accelerate/Accelerate.h>
#import "AppleBackend.h"

void TTXMultiply(const float *a, const float *w, BOOL transposed, NSInteger m, NSInteger n, NSInteger k, float *out) {
    cblas_sgemm(CblasRowMajor, CblasNoTrans, transposed ? CblasNoTrans : CblasTrans, (int)m, (int)n, (int)k,
                1, a, (int)k, w, (int)(transposed ? n : k), 1, out, (int)n);
}
