#include "FFmpegBackend.h"
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/channel_layout.h>
#include <libavutil/mem.h>
#include <libswresample/swresample.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct TTXMedia {
    char *path;
    int rate;
    double duration;

    AVFormatContext *file;
    AVCodecContext *codec;
    AVPacket *packet;
    AVFrame *frame;
    int stream;
    int64_t packets, frames; // 送進與解出的數量

    // 重取樣，聲道數不變；來源格式改變時重建
    SwrContext *swr;
    AVChannelLayout layout;
    int format, sourceRate;

    float *samples; // 已轉換、還沒交出的樣本，各聲道交錯
    unsigned capacity;
    int channels, ready, next;
};

int TTXMediaNoAudio(void) { return AVERROR_STREAM_NOT_FOUND; }
int TTXMediaNoDecoder(void) { return AVERROR_DECODER_NOT_FOUND; }

static void closeInput(TTXMedia *m) {
    avcodec_free_context(&m->codec);
    avformat_close_input(&m->file);
    av_packet_free(&m->packet);
    av_frame_free(&m->frame);
    swr_free(&m->swr);
    av_channel_layout_uninit(&m->layout);
    m->packets = m->frames = 0;
    m->ready = m->next = 0;
}

static int openInput(TTXMedia *m) {
    int e;
    if ((e = avformat_open_input(&m->file, m->path, NULL, NULL)) < 0) return e;
    if ((e = avformat_find_stream_info(m->file, NULL)) < 0) return e;
    // 有多條音軌時，優先選檔案標示為預設、而且能解碼的
    const AVCodec *decoder = NULL;
    if ((m->stream = av_find_best_stream(m->file, AVMEDIA_TYPE_AUDIO, -1, -1, &decoder, 0)) < 0) return m->stream;
    for (unsigned i = 0; i < m->file->nb_streams; i++) {
        if ((int)i != m->stream) m->file->streams[i]->discard = AVDISCARD_ALL;
    }
    AVStream *s = m->file->streams[m->stream];
    if (s->duration != AV_NOPTS_VALUE) m->duration = s->duration * av_q2d(s->time_base);
    else if (m->file->duration != AV_NOPTS_VALUE) m->duration = (double)m->file->duration / AV_TIME_BASE;
    if (!(m->duration > 0)) m->duration = 0;

    m->codec = avcodec_alloc_context3(decoder);
    m->packet = av_packet_alloc();
    m->frame = av_frame_alloc();
    if (!m->codec || !m->packet || !m->frame) return AVERROR(ENOMEM);
    if ((e = avcodec_parameters_to_context(m->codec, s->codecpar)) < 0) return e;
    m->codec->pkt_timebase = s->time_base;
    return avcodec_open2(m->codec, decoder, NULL);
}

TTXMedia *TTXMediaOpen(const char *path, int rate, int *error) {
    av_log_set_level(AV_LOG_QUIET); // 錯誤由回傳值表示，不讓 FFmpeg 直接寫到終端機
    TTXMedia *m = calloc(1, sizeof *m);
    // 加上 file:，檔名含冒號時才不會被當成通訊協定
    size_t size = strlen(path) + sizeof "file:";
    if (!m || !(m->path = malloc(size))) {
        free(m);
        *error = AVERROR(ENOMEM);
        return NULL;
    }
    snprintf(m->path, size, "file:%s", path);
    m->rate = rate;
    if ((*error = openInput(m)) < 0) {
        TTXMediaClose(m);
        return NULL;
    }
    return m;
}

void TTXMediaClose(TTXMedia *m) {
    if (!m) return;
    closeInput(m);
    av_free(m->samples);
    free(m->path);
    free(m);
}

double TTXMediaDuration(const TTXMedia *m) { return m->duration; }

int TTXMediaRewind(TTXMedia *m) { // 重新開啟，因為沒有索引的檔案不能跳轉
    closeInput(m);
    int e = openInput(m);
    return e < 0 ? e : 0;
}

/// 轉換一個 frame（NULL 表示取出重取樣器剩下的樣本），結果放在 samples。
static int convert(TTXMedia *m, const AVFrame *f) {
    m->ready = m->next = 0;
    if (f) {
        if (f->ch_layout.nb_channels <= 0 || f->sample_rate <= 0) return AVERROR_INVALIDDATA;
        if (!m->swr || f->format != m->format || f->sample_rate != m->sourceRate || av_channel_layout_compare(&f->ch_layout, &m->layout)) {
            int e;
            if ((e = av_channel_layout_copy(&m->layout, &f->ch_layout)) < 0) return e;
            m->format = f->format;
            m->sourceRate = f->sample_rate;
            swr_free(&m->swr);
            if ((e = swr_alloc_set_opts2(&m->swr, &m->layout, AV_SAMPLE_FMT_FLT, m->rate, &m->layout, f->format, f->sample_rate, 0, NULL)) < 0) return e;
            if ((e = swr_init(m->swr)) < 0) return e;
            m->channels = m->layout.nb_channels;
        }
    }
    if (!m->swr) return 0;
    int room = swr_get_out_samples(m->swr, f ? f->nb_samples : 0);
    if (room < 0) return room;
    if (room == 0) return 0;
    av_fast_malloc(&m->samples, &m->capacity, (size_t)room * m->channels * sizeof(float));
    if (!m->samples) return AVERROR(ENOMEM);
    uint8_t *out = (uint8_t *)m->samples;
    int n = swr_convert(m->swr, &out, room, f ? (const uint8_t **)f->extended_data : NULL, f ? f->nb_samples : 0);
    if (n < 0) return n;
    m->ready = n;
    return 0;
}

/// 解碼到有樣本可交出為止；讀完時 ready 為 0。損壞的封包略過，與播放器相同。
static int decode(TTXMedia *m) {
    m->ready = m->next = 0;
    for (;;) {
        int e = avcodec_receive_frame(m->codec, m->frame);
        if (e == 0) {
            m->frames++;
            e = convert(m, m->frame);
            av_frame_unref(m->frame);
            if (e < 0 || m->ready > 0) return e;
        } else if (e == AVERROR_EOF) {
            if (m->packets > 0 && m->frames == 0) return AVERROR_INVALIDDATA; // 整條音軌都解不出來
            e = convert(m, NULL);
            swr_free(&m->swr); // 剩下的樣本只取一次
            return e;
        } else if (e == AVERROR(EAGAIN)) {
            e = av_read_frame(m->file, m->packet);
            if (e == AVERROR_EOF) {
                if (m->file->pb && m->file->pb->error < 0) return m->file->pb->error;
                e = avcodec_send_packet(m->codec, NULL);
            } else if (e < 0) {
                return e;
            } else {
                if (m->packet->stream_index == m->stream) {
                    m->packets++;
                    e = avcodec_send_packet(m->codec, m->packet);
                }
                av_packet_unref(m->packet);
            }
            if (e < 0 && e != AVERROR_INVALIDDATA) return e;
        } else if (e != AVERROR_INVALIDDATA) {
            return e;
        }
    }
}

int64_t TTXMediaRead(TTXMedia *m, float *samples, int64_t count) {
    int64_t done = 0;
    if (!m->codec) return AVERROR(EINVAL); // rewind 失敗過
    while (done < count) {
        if (m->next == m->ready) {
            int e = decode(m);
            if (e < 0) return e;
            if (m->ready == 0) break;
        }
        const float *x = m->samples + (int64_t)m->next * m->channels;
        int64_t n = m->ready - m->next;
        if (n > count - done) n = count - done;
        for (int64_t i = 0; i < n; i++) { // 平均成單聲道，與 AudioFile.m、MovieFile.m 相同
            float sum = 0;
            for (int c = 0; c < m->channels; c++) sum += x[i * m->channels + c];
            samples[done + i] = sum / m->channels;
        }
        m->next += (int)n;
        done += n;
    }
    return done;
}
