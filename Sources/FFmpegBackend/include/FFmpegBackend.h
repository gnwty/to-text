// 用 FFmpeg 讀取 macOS 打不開的影片容器（mkv、webm、avi）的音軌。
// 這個標頭不引用 FFmpeg 的標頭，Swift 只看得到下面幾個函式。

#include <stdint.h>

typedef struct TTXMedia TTXMedia;

/// 開啟檔案並選出音軌；失敗時回傳 NULL，*error 為 FFmpeg 的錯誤碼。
TTXMedia *_Nullable TTXMediaOpen(const char *_Nonnull path, int rate, int *_Nonnull error);
void TTXMediaClose(TTXMedia *_Nullable media);
/// 秒；檔案沒有記錄長度時為 0
double TTXMediaDuration(const TTXMedia *_Nonnull media);
/// 讀取最多 count 個單聲道樣本，回傳實際數量；0 表示結尾，負數為 FFmpeg 的錯誤碼。
int64_t TTXMediaRead(TTXMedia *_Nonnull media, float *_Nonnull samples, int64_t count);
/// 回到開頭；回傳 0 或錯誤碼。
int TTXMediaRewind(TTXMedia *_Nonnull media);

/// 錯誤碼：檔案內沒有音軌
int TTXMediaNoAudio(void);
/// 錯誤碼：有音軌，但不支援它的編碼
int TTXMediaNoDecoder(void);
