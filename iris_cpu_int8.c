/* CPU projections with temporary, per-token INT8 activation groups.
 * The caller owns the workspace. No packed weights survive a call. */
#include "iris_kernels.h"

#if defined(USE_OPENBLAS) && defined(__x86_64__) && \
    ((defined(__clang__) && __clang_major__ >= 12) || __GNUC__ >= 9)
#include <immintrin.h>
#include <limits.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

extern int openblas_get_num_threads(void);

#define IRIS_VNNI __attribute__((target("avx2,fma,avx512f,avx512bw,avx512vnni")))

int iris_cpu_vnni_available(void) {
    const char *enabled = getenv("IRIS_CPU_VNNI");
    if (enabled && !strcmp(enabled, "0")) return 0;
    /* Compiler CPU detection also checks OS support for extended registers. */
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") &&
           __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
           __builtin_cpu_supports("avx512vnni");
}

enum { GROUP = 64, ROWS = 8, COLS = 32, MAX_THREADS = 32 };
/* One vector per 16 outputs for the offset, then two per four weights. */
enum { PANEL_VECTORS = 2 + 2 * (GROUP / 4) };

typedef struct {
    const float *x, *weight_scales;
    const int8_t *weights;
    float *out, *scales;
    uint8_t *acts;
    int rows, k, n;
} projection_t;

typedef struct {
    const projection_t *op;
    __m512i *panel;
    int first, end;
} worker_t;

static void *quantize_rows(void *arg) {
    const worker_t *job = arg;
    const projection_t *op = job->op;
    size_t end = (size_t)job->end * op->k;
    for (size_t a = (size_t)job->first * op->k; a < end; a += GROUP) {
        float peak = 0;
        for (int j = 0; j < GROUP; j++)
            peak = fmaxf(peak, fabsf(op->x[a+j]));
        op->scales[a / GROUP] = peak / 127.0f;
        float inv = peak > 0 ? 127.0f / peak : 0;
        for (int j = 0; j < GROUP; j++)
            op->acts[a+j] = (uint8_t)(128 + (int)nearbyintf(op->x[a+j] * inv));
    }
    return NULL;
}

/* Transpose 32 weight rows in four-byte units. The initial dot-product
 * accumulator removes the +128 bias required by unsigned x signed VNNI. */
static IRIS_VNNI void pack_panel(__m512i *p, const int8_t *w, int k) {
    __m512i stride = _mm512_mullo_epi32(_mm512_set1_epi32(k),
        _mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15));
    for (int a = 0; a < k; a += GROUP, p += PANEL_VECTORS) {
        __m512i lo = _mm512_setzero_si512(), hi = lo;
        for (int j = 0; j < GROUP; j += 4) {
            __m512i wl = _mm512_i32gather_epi32(stride, w+a+j, 1);
            __m512i wh = _mm512_i32gather_epi32(stride, w+a+j+16*k, 1);
            p[2+j/2] = wl;
            p[3+j/2] = wh;
            lo = _mm512_dpbusd_epi32(lo, _mm512_set1_epi8(1), wl);
            hi = _mm512_dpbusd_epi32(hi, _mm512_set1_epi8(1), wh);
        }
        p[0] = _mm512_sub_epi32(_mm512_setzero_si512(), _mm512_slli_epi32(lo, 7));
        p[1] = _mm512_sub_epi32(_mm512_setzero_si512(), _mm512_slli_epi32(hi, 7));
    }
}

static IRIS_VNNI void multiply_panel(const projection_t *op, int col, const __m512i *panel) {
    const int k = op->k;
    for (int row = 0; row < op->rows; row += ROWS) {
        __m512 sums[ROWS][2] = {0};
        const __m512i *p = panel;
        for (int a = 0; a < k; a += GROUP, p += PANEL_VECTORS) {
            __m512i dot[ROWS][2];
            #pragma GCC unroll 8
            for (int i = 0; i < ROWS; i++) {
                dot[i][0] = p[0];
                dot[i][1] = p[1];
            }
            for (int j = 0; j < GROUP; j += 4) {
                __m512i lo = p[2+j/2], hi = p[3+j/2];
                #pragma GCC unroll 8
                for (int i = 0; i < ROWS; i++) {
                    int bytes;
                    memcpy(&bytes, op->acts + (size_t)(row+i)*k + a+j, sizeof bytes);
                    __m512i v = _mm512_set1_epi32(bytes);
                    dot[i][0] = _mm512_dpbusd_epi32(dot[i][0], v, lo);
                    dot[i][1] = _mm512_dpbusd_epi32(dot[i][1], v, hi);
                }
            }
            #pragma GCC unroll 8
            for (int i = 0; i < ROWS; i++) {
                __m512 s = _mm512_set1_ps(op->scales[((size_t)(row+i)*k+a)/GROUP]);
                sums[i][0] = _mm512_fmadd_ps(s, _mm512_cvtepi32_ps(dot[i][0]), sums[i][0]);
                sums[i][1] = _mm512_fmadd_ps(s, _mm512_cvtepi32_ps(dot[i][1]), sums[i][1]);
            }
        }
        for (int i = 0; i < ROWS && row+i < op->rows; i++) {
            for (int j = 0; j < 2; j++) {
                __m512 sw = _mm512_loadu_ps(op->weight_scales + col + 16*j);
                _mm512_storeu_ps(op->out + (size_t)(row+i)*op->n + col + 16*j,
                                 _mm512_mul_ps(sums[i][j], sw));
            }
        }
    }
}

static void *project_columns(void *arg) {
    worker_t *job = arg;
    const projection_t *op = job->op;
    for (int i = job->first; i < job->end; i++) {
        int col = i * COLS;
        pack_panel(job->panel, op->weights + (size_t)col * op->k, op->k);
        multiply_panel(op, col, job->panel);
    }
    return NULL;
}

/* Join all activation writers before splitting the output by columns. */
static void run_workers(worker_t *jobs, int threads, int count, void *(*fn)(void *)) {
    pthread_t ids[MAX_THREADS];
    int started[MAX_THREADS];
    if (threads > count) threads = count;
    for (int i = 0; i < threads; i++) {
        jobs[i].first = (int)((size_t)count * i / threads);
        jobs[i].end = (int)((size_t)count * (i+1) / threads);
        started[i] = i+1 < threads && pthread_create(&ids[i], NULL, fn, &jobs[i]) == 0;
        if (!started[i]) fn(&jobs[i]);
    }
    for (int i = 0; i < threads; i++)
        if (started[i]) pthread_join(ids[i], NULL);
}

int iris_linear_int8_grouped_cpu(float *out, const float *x, const int8_t *weights,
                                 const float *scales, int rows, int k, int n,
                                 void *scratch, size_t bytes) {
    if (!scratch || rows <= 0 || k <= 0 || k > INT_MAX / COLS || k % GROUP ||
        n <= 0 || n % COLS || !iris_cpu_vnni_available()) return 0;

    /* Reuse the FP32 fallback tile. Each worker packs one panel, leaving
     * the remainder for as many complete eight-row tiles as will fit. */
    size_t skip = (-(uintptr_t)scratch) & 63;
    size_t panel_bytes = (size_t)(k / GROUP) * PANEL_VECTORS * sizeof(__m512i);
    size_t row_bytes = k + (size_t)(k / GROUP) * sizeof(float);
    int threads = openblas_get_num_threads();
    if (threads < 1) threads = 1;
    if (threads > MAX_THREADS) threads = MAX_THREADS;
    if (threads > n / COLS) threads = n / COLS;
    size_t offset = skip + panel_bytes * threads;
    if (bytes < offset + ROWS * row_bytes) return 0;
    size_t capacity = (bytes - offset) / row_bytes / ROWS * ROWS;
    if (capacity > INT_MAX - ROWS) capacity = INT_MAX - ROWS + 1;

    projection_t op = {.weight_scales = scales, .weights = weights, .k = k, .n = n};
    op.acts = (uint8_t *)scratch + offset;
    op.scales = (float *)(op.acts + capacity * k);
    worker_t jobs[MAX_THREADS];
    for (int i = 0; i < threads; i++) {
        jobs[i].op = &op;
        jobs[i].panel = (__m512i *)((uint8_t *)scratch + skip + panel_bytes * i);
    }
    for (size_t first = 0; first < (size_t)rows; first += capacity) {
        size_t left = rows - first;
        op.rows = (int)(left < capacity ? left : capacity);
        op.x = x + first * k;
        op.out = out + first * n;
        run_workers(jobs, threads, op.rows, quantize_rows);
        int pad = (ROWS - op.rows % ROWS) % ROWS;
        if (pad) {
            memset(op.acts + (size_t)op.rows*k, 128, (size_t)pad*k);
            memset(op.scales + (size_t)op.rows*k/GROUP, 0, (size_t)pad*k/GROUP*sizeof(float));
        }
        run_workers(jobs, threads, n / COLS, project_columns);
    }
    return 1;
}

#else
int iris_cpu_vnni_available(void) { return 0; }

int iris_linear_int8_grouped_cpu(float *out, const float *x, const int8_t *weights,
                                 const float *scales, int rows, int k, int n,
                                 void *scratch, size_t bytes) {
    (void)out; (void)x; (void)weights; (void)scales; (void)rows;
    (void)k; (void)n; (void)scratch; (void)bytes;
    return 0;
}
#endif
