#if canImport(AppleBackend)

/// Metal 著色器原始碼，執行時編譯：`swift build` 不會處理 .metal 檔，這樣只裝命令列工具也能建置。
///
/// 矩陣乘法由 MPS 負責，這裡是其餘的運算，公式與 Zipformer.swift、Zapformer.swift 的 CPU 版逐一對應。
/// 啟動值一律排列為 時間 x 通道；格點 g.x 是通道（或注意力頭），g.y 是時間。
let kernelSource = """
#include <metal_stdlib>
using namespace metal;

struct P { int i[8]; float f[4]; };

// 先限制範圍：快速數學模式不保證無限大的結果正確
static float expc(float x) { return exp(clamp(x, -80.0f, 80.0f)); }
static float sigm(float x) { return 1 / (1 + expc(-x)); }
static float tanhc(float x) { return tanh(clamp(x, -20.0f, 20.0f)); }
static float softplus(float x) { return max(x, 0.0f) + log(1 + expc(-abs(x))); }

static float activation(int kind, float x) {
    switch (kind) {
        case 1: return softplus(x - 4) - 0.08f * x - 0.035f;                        // swooshL
        case 2: return softplus(x - 1) - 0.08f * x - 0.3132617f;                    // swooshR
        case 3: return 0.25f * softplus(4 * x - 1) - 0.08f * x - 0.07831542f;       // swash
        case 4: return x * sigm(x);                                                 // silu
        default: return x;
    }
}

// ---- 共用 ----

// x = act(x + b)
kernel void bias_activate(device float *x [[buffer(0)]], const device float *b [[buffer(1)]],
                          constant P &p [[buffer(30)]], uint2 g [[thread_position_in_grid]]) {
    device float &v = x[g.y * p.i[0] + g.x];
    v = activation(p.i[1], v + b[g.x]);
}

kernel void activate(device float *x [[buffer(0)]], constant P &p [[buffer(30)]], uint2 g [[thread_position_in_grid]]) {
    device float &v = x[g.y * p.i[0] + g.x];
    v = activation(p.i[1], v);
}

// x += h + b
kernel void add_biased(device float *x [[buffer(0)]], const device float *h [[buffer(1)]], const device float *b [[buffer(2)]],
                       constant P &p [[buffer(30)]], uint2 g [[thread_position_in_grid]]) {
    uint k = g.y * p.i[0] + g.x;
    x[k] += h[k] + b[g.x];
}

// 3x3 卷積展開成矩陣乘法的輸入：每列 9 個位置 x cin 個通道。i = cin, f, fo, st, sf, pf
kernel void conv_columns(const device float *x [[buffer(0)]], device float *y [[buffer(1)]],
                         constant P &p [[buffer(30)]], uint2 g [[thread_position_in_grid]]) {
    int cin = p.i[0], f = p.i[1], fo = p.i[2];
    int i = int(g.y) / fo, j = int(g.y) % fo, q = int(g.x) / cin, k = int(g.x) % cin;
    int ff = j * p.i[4] + q % 3 - p.i[5];
    y[g.y * (9 * cin) + g.x] = ff < 0 || ff >= f ? 0.0f : x[((i * p.i[3] + q / 3) * f + ff) * cin + k];
}

// ConvNeXt 的 7x7 逐通道卷積。i = t, fw, ch
kernel void depthwise7(const device float *x [[buffer(0)]], const device float *w [[buffer(1)]], const device float *b [[buffer(2)]],
                       device float *y [[buffer(3)]], constant P &p [[buffer(30)]], uint2 g [[thread_position_in_grid]]) {
    int t = p.i[0], fw = p.i[1], ch = p.i[2];
    int i = int(g.y) / fw, f = int(g.y) % fw, k = int(g.x);
    float a = b[k];
    for (int dt = max(0, 3 - i); dt < min(7, t + 3 - i); dt++)
        for (int df = max(0, 3 - f); df < min(7, fw + 3 - f); df++)
            a += w[(dt * 7 + df) * ch + k] * x[((i + dt - 3) * fw + f + df - 3) * ch + k];
    y[g.y * ch + g.x] = a;
}

// y = x * f0 + lang；超過 t 的列重複最後一列。i = d, t
kernel void scale_language(const device float *x [[buffer(0)]], const device float *lang [[buffer(1)]], device float *y [[buffer(2)]],
                           constant P &p [[buffer(30)]], uint2 g [[thread_position_in_grid]]) {
    y[g.y * p.i[0] + g.x] = x[min(int(g.y), p.i[1] - 1) * p.i[0] + g.x] * p.f[0] + lang[g.x];
}

// 分數加上相對位置項，再做 softmax。g.x = 頭，g.y = 目標時間；i = t, heads, pd, w, 位置查詢的起點
kernel void position_softmax(device float *s [[buffer(0)]], const device float *y [[buffer(1)]], const device float *pos [[buffer(2)]],
                             constant P &p [[buffer(30)]], uint2 g [[thread_position_in_grid]]) {
    int t = p.i[0], heads = p.i[1], pd = p.i[2], h = int(g.x), i = int(g.y);
    device float *row = s + (h * t + i) * t;
    const device float *q = y + i * p.i[3] + p.i[4] + h * pd;
    float top = -INFINITY;
    for (int j = 0; j < t; j++) {
        const device float *r = pos + ((t - 1 - i + j) * heads + h) * pd;
        float v = row[j];
        for (int c = 0; c < pd; c++) v += q[c] * r[c];
        row[j] = v;
        top = j == 0 ? v : max(top, v);
    }
    float sum = 0;
    for (int j = 0; j < t; j++) { float v = expc(row[j] - top); row[j] = v; sum += v; }
    for (int j = 0; j < t; j++) row[j] /= sum;
}

// y = z[前段] * sigmoid(z[後段])。i = d, z 的列距
kernel void glu(const device float *z [[buffer(0)]], device float *y [[buffer(1)]],
                constant P &p [[buffer(30)]], uint2 g [[thread_position_in_grid]]) {
    const device float *r = z + g.y * p.i[1] + g.x;
    y[g.y * p.i[0] + g.x] = r[0] * sigm(r[p.i[0]]);
}

// ---- Zipformer ----

kernel void bias_norm(device float *x [[buffer(0)]], const device float *b [[buffer(1)]],
                      constant P &p [[buffer(30)]], uint2 g [[thread_position_in_grid]]) {
    int d = p.i[0];
    device float *r = x + g.y * d;
    float s = 0;
    for (int c = 0; c < d; c++) { float v = r[c] - b[c]; s += v * v; }
    s = p.f[0] / sqrt(s / d);
    for (int c = 0; c < d; c++) r[c] *= s;
}

// x = o + (x - o) * s
kernel void bypass(const device float *o [[buffer(0)]], device float *x [[buffer(1)]], const device float *s [[buffer(2)]],
                   constant P &p [[buffer(30)]], uint2 g [[thread_position_in_grid]]) {
    uint k = g.y * p.i[0] + g.x;
    x[k] = o[k] + (x[k] - o[k]) * s[g.x];
}

// 截斷或補零。i = 原寬度, 新寬度
kernel void resize(const device float *x [[buffer(0)]], device float *y [[buffer(1)]],
                   constant P &p [[buffer(30)]], uint2 g [[thread_position_in_grid]]) {
    y[g.y * p.i[1] + g.x] = int(g.x) < p.i[0] ? x[g.y * p.i[0] + g.x] : 0.0f;
}

// 只複製第 i2 欄以後的通道。i = 來源寬度, 目的寬度, 起始欄
kernel void copy_channels(const device float *x [[buffer(0)]], device float *y [[buffer(1)]],
                          constant P &p [[buffer(30)]], uint2 g [[thread_position_in_grid]]) {
    y[g.y * p.i[1] + p.i[2] + g.x] = x[g.y * p.i[0] + p.i[2] + g.x];
}

// i = d, ds, t
kernel void downsample(const device float *x [[buffer(0)]], const device float *w [[buffer(1)]], device float *y [[buffer(2)]],
                       constant P &p [[buffer(30)]], uint2 g [[thread_position_in_grid]]) {
    float a = 0;
    for (int k = 0; k < p.i[1]; k++) a += w[k] * x[min(int(g.y) * p.i[1] + k, p.i[2] - 1) * p.i[0] + g.x];
    y[g.y * p.i[0] + g.x] = a;
}

// x = x + (放大後的 y - x) * s。i = d, ds
kernel void upsample_bypass(device float *x [[buffer(0)]], const device float *y [[buffer(1)]], const device float *s [[buffer(2)]],
                            constant P &p [[buffer(30)]], uint2 g [[thread_position_in_grid]]) {
    device float &v = x[g.y * p.i[0] + g.x];
    v += (y[(int(g.y) / p.i[1]) * p.i[0] + g.x] - v) * s[g.x];
}

// i = hid
kernel void nonlin_in(const device float *z [[buffer(0)]], device float *y [[buffer(1)]],
                      constant P &p [[buffer(30)]], uint2 g [[thread_position_in_grid]]) {
    const device float *r = z + g.y * 3 * p.i[0] + g.x;
    y[g.y * p.i[0] + g.x] = r[p.i[0]] * tanhc(r[0]);
}

kernel void nonlin_out(device float *y [[buffer(0)]], const device float *z [[buffer(1)]],
                       constant P &p [[buffer(30)]], uint2 g [[thread_position_in_grid]]) {
    y[g.y * p.i[0] + g.x] *= z[(g.y * 3 + 2) * p.i[0] + g.x];
}

// 因果 + 置中的逐通道卷積。i = d, k, t
kernel void chunk_conv(const device float *x [[buffer(0)]], const device float *cw [[buffer(1)]], const device float *cb [[buffer(2)]],
                       const device float *kw [[buffer(3)]], const device float *kb [[buffer(4)]], const device float *sc [[buffer(5)]],
                       device float *y [[buffer(6)]], constant P &p [[buffer(30)]], uint2 g [[thread_position_in_grid]]) {
    int d = p.i[0], k = p.i[1], t = p.i[2], lp = k / 2, i = int(g.y), c = int(g.x);
    float a = cb[c], b = kb[c], scale = 1;
    for (int u = max(0, lp - i); u < lp + 1; u++) a += cw[u * d + c] * x[(i + u - lp) * d + c];
    for (int u = max(0, lp - i); u < min(k, t + lp - i); u++) b += kw[u * d + c] * x[(i + u - lp) * d + c];
    if (t < k || i < k) scale += sc[i * d + c];
    if (t < k || i >= t - k) scale += sc[(k + i - (t - k)) * d + c];
    y[g.y * d + g.x] = a + b * scale;
}

// ---- Zapformer ----

// y = x 逐列正規化。i = d；f = scale, eps^2
kernel void rms_norm(const device float *x [[buffer(0)]], device float *y [[buffer(1)]],
                     constant P &p [[buffer(30)]], uint2 g [[thread_position_in_grid]]) {
    int d = p.i[0];
    float s = 0;
    for (int c = 0; c < d; c++) { float v = x[g.y * d + c]; s += v * v; }
    s = p.f[0] / sqrt(s / d + p.f[1]);
    for (int c = 0; c < d; c++) y[g.y * d + c] = x[g.y * d + c] * s;
}

// 到目前為止的平均，每個通道一個執行緒。i = y 的寬度, x 的列距, t
kernel void running_mean(const device float *x [[buffer(0)]], const device float *w [[buffer(1)]], device float *y [[buffer(2)]],
                         constant P &p [[buffer(30)]], uint2 g [[thread_position_in_grid]]) {
    float sum = 0;
    for (int i = 0; i < p.i[2]; i++) {
        sum += x[i * p.i[1] + g.x];
        y[i * p.i[0] + g.x] = sum / (i + 1) * w[g.x];
    }
}

// y = x * f0
kernel void scaled(const device float *x [[buffer(0)]], device float *y [[buffer(1)]],
                   constant P &p [[buffer(30)]], uint2 g [[thread_position_in_grid]]) {
    y[g.y * p.i[0] + g.x] = x[g.y * p.i[0] + g.x] * p.f[0];
}

// y += x * f0
kernel void add_scaled(const device float *x [[buffer(0)]], device float *y [[buffer(1)]],
                       constant P &p [[buffer(30)]], uint2 g [[thread_position_in_grid]]) {
    y[g.y * p.i[0] + g.x] += x[g.y * p.i[0] + g.x] * p.f[0];
}

// h = silu((h + 因果卷積) * 閘門)；z 每列為 [訊號 | 閘門]。i = d, k
kernel void gated_conv(device float *h [[buffer(0)]], const device float *z [[buffer(1)]], const device float *w [[buffer(2)]],
                       constant P &p [[buffer(30)]], uint2 g [[thread_position_in_grid]]) {
    int d = p.i[0], k = p.i[1], i = int(g.y), c = int(g.x);
    float a = h[i * d + c];
    for (int j = max(0, k - 1 - i); j < k; j++) a += w[j * d + c] * z[(i + j - (k - 1)) * 2 * d + c];
    h[i * d + c] = activation(4, a * sigm(z[(2 * i + 1) * d + c]));
}

// o = (o + m) * sigmoid(閘門)。i = d
kernel void gate_values(device float *o [[buffer(0)]], const device float *m [[buffer(1)]], const device float *z [[buffer(2)]],
                        constant P &p [[buffer(30)]], uint2 g [[thread_position_in_grid]]) {
    uint k = g.y * p.i[0] + g.x;
    o[k] = (o[k] + m[k]) * sigm(z[(g.y * 3 + 2) * p.i[0] + g.x]);
}

// x = o + (x - o) / 4，並記下每列的平均平方。i = d
kernel void blend_energy(const device float *o [[buffer(0)]], device float *x [[buffer(1)]], device float *e [[buffer(2)]],
                         constant P &p [[buffer(30)]], uint2 g [[thread_position_in_grid]]) {
    int d = p.i[0];
    float s = 0;
    for (int c = 0; c < d; c++) {
        int k = int(g.y) * d + c;
        float v = o[k] + 0.25f * (x[k] - o[k]);
        x[k] = v;
        s += v * v;
    }
    e[g.y] = s / d;
}

// 每列的平均平方 -> 累計到該列的比例。i = t；f = scale, offset, ballast 格數, ballast 總和
kernel void running_scale(device float *e [[buffer(0)]], constant P &p [[buffer(30)]], uint2 g [[thread_position_in_grid]]) {
    float run = p.f[3];
    for (int i = 0; i < p.i[0]; i++) {
        run += e[i];
        e[i] = p.f[0] * sqrt((p.f[2] + i + 1) / max(run, 1e-12f)) + p.f[1];
    }
}

kernel void scale_rows(device float *x [[buffer(0)]], const device float *e [[buffer(1)]],
                       constant P &p [[buffer(30)]], uint2 g [[thread_position_in_grid]]) {
    device float &v = x[g.y * p.i[0] + g.x];
    v = clamp(v * e[g.y], -5.0f, 5.0f);
}
"""

#endif
