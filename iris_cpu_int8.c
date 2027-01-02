/* CPU projections with temporary, per-token INT8 activation groups.
 * The caller owns the workspace. No packed weights survive a call. */
#include "iris_kernels.h"

#ifdef IRIS_CPU_AUTO_THREADS
int iris_cpu_auto_workers;
#endif

#if defined(USE_OPENBLAS) && defined(__x86_64__) && \
    ((defined(__clang__) && __clang_major__ >= 12) || __GNUC__ >= 9)
#include <immintrin.h>
#include <limits.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

extern int openblas_get_num_threads(void);

#define IRIS_VNNI __attribute__((target("avx2,fma,avx512f,avx512bw,avx512vnni")))
#define IRIS_AVX2 __attribute__((target("avx2,fma")))

enum { CPU_FP32, CPU_AVX2, CPU_VNNI };

static int cpu_backend(void) {
    const char *mode = getenv("IRIS_CPU_INT8");
    const char *legacy = getenv("IRIS_CPU_VNNI");
    if ((mode && !strcmp(mode, "0")) || (legacy && !strcmp(legacy, "0"))) return CPU_FP32;
    /* Compiler CPU detection also checks OS support for extended registers. */
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma")) return CPU_FP32;
    if (mode && !strcmp(mode, "avx2")) return CPU_AVX2;
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
        __builtin_cpu_supports("avx512vnni")) return CPU_VNNI;
    return CPU_AVX2;
}

const char *iris_cpu_int8_name(void) {
    switch (cpu_backend()) {
    case CPU_VNNI: return "AVX-512 VNNI";
    case CPU_AVX2: return "AVX2";
    default: return "FP32";
    }
}

enum { GROUP = 64, ROWS = 8, COLS = 32, AVX2_COLS = 8, MAX_THREADS = IRIS_CPU_INT8_MAX_THREADS };
/* One vector per 16 outputs for the offset, then two per four weights. */
enum { PANEL_VECTORS = 2 + 2 * (GROUP / 4) };

typedef struct {
    const float *x, *weight_scales;
    const int8_t *weights;
    float *out, *scales;
    uint8_t *acts;
    int rows, k, n, bias;
} projection_t;

typedef struct {
    const projection_t *op;
    void *panel;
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
            op->acts[a+j] = (uint8_t)(op->bias + (int)nearbyintf(op->x[a+j] * inv));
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
            #pragma GCC unroll 16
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

static void *project_vnni(void *arg) {
    worker_t *job = arg;
    const projection_t *op = job->op;
    for (int i = job->first; i < job->end; i++) {
        int col = i * COLS;
        pack_panel(job->panel, op->weights + (size_t)col * op->k, op->k);
        multiply_panel(op, col, job->panel);
    }
    return NULL;
}

/* Use unsigned weight magnitudes and move each sign onto the activation.
 * Even a weight of -128 is exact. Activations lie in [-127,127], so
 * maddubs' saturating pair sum never exceeds 2 * 128 * 127 = 32512. */
static IRIS_AVX2 void *project_avx2(void *arg) {
    worker_t *job = arg;
    const projection_t *op = job->op;
    const int k = op->k;
    __m256i *panel = job->panel;
    __m256i stride = _mm256_mullo_epi32(_mm256_set1_epi32(k),
                                        _mm256_setr_epi32(0,1,2,3,4,5,6,7));
    for (int block = job->first; block < job->end; block++) {
        int col = block * AVX2_COLS;
        const int8_t *w = op->weights + (size_t)col * k;
        for (int j = 0; j < k; j += 4)
            panel[j/4] = _mm256_i32gather_epi32((const int *)(w+j), stride, 1);

        for (int row = 0; row < op->rows; row += ROWS) {
            __m256 sums[ROWS] = {0};
            for (int a = 0; a < k; a += GROUP) {
                __m256i dot[ROWS] = {0};
                for (int j = a; j < a + GROUP; j += 4) {
                    __m256i weights = panel[j/4];
                    __m256i mag = _mm256_abs_epi8(weights);
                    #pragma GCC unroll 8
                    for (int i = 0; i < ROWS; i++) {
                        int bytes;
                        memcpy(&bytes, op->acts + (size_t)(row+i)*k + j, sizeof bytes);
                        __m256i x = _mm256_sign_epi8(_mm256_set1_epi32(bytes), weights);
                        __m256i pairs = _mm256_maddubs_epi16(mag, x);
                        __m256i prod = _mm256_madd_epi16(pairs, _mm256_set1_epi16(1));
                        dot[i] = _mm256_add_epi32(dot[i], prod);
                    }
                }
                #pragma GCC unroll 8
                for (int i = 0; i < ROWS; i++) {
                    __m256 s = _mm256_set1_ps(op->scales[((size_t)(row+i)*k+a)/GROUP]);
                    sums[i] = _mm256_fmadd_ps(s, _mm256_cvtepi32_ps(dot[i]), sums[i]);
                }
            }
            __m256 sw = _mm256_loadu_ps(op->weight_scales + col);
            for (int i = 0; i < ROWS && row+i < op->rows; i++)
                _mm256_storeu_ps(op->out + (size_t)(row+i)*op->n + col, _mm256_mul_ps(sums[i], sw));
        }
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
    int backend = cpu_backend();
    int cols = backend == CPU_VNNI ? COLS : AVX2_COLS;
    if (backend == CPU_FP32 || !scratch || rows <= 0 || k <= 0 || k > INT_MAX / COLS ||
        k % GROUP || n <= 0 || n % cols) return 0;

    /* Reuse the FP32 fallback tile. Each worker packs one panel, leaving
     * the remainder for as many complete eight-row tiles as will fit. */
    size_t skip = (-(uintptr_t)scratch) & 63;
    size_t panel_bytes = backend == CPU_VNNI
        ? (size_t)(k / GROUP) * PANEL_VECTORS * sizeof(__m512i)
        : (size_t)k * AVX2_COLS;
    size_t row_bytes = k + (size_t)(k / GROUP) * sizeof(float);
    int threads = openblas_get_num_threads();
#ifdef IRIS_CPU_AUTO_THREADS
    if (iris_cpu_auto_workers) {
        threads = iris_cpu_auto_workers;
        /* On many-core CPUs the panels alone can exceed the FP32 tile.
         * Keep room for at least one group of activation rows. */
        while (threads > 1 && skip + panel_bytes * threads + ROWS * row_bytes > bytes)
            threads--;
    }
#endif
    if (threads < 1) threads = 1;
    if (threads > MAX_THREADS) threads = MAX_THREADS;
    if (threads > n / cols) threads = n / cols;
    size_t offset = skip + panel_bytes * threads;
    if (bytes < offset + ROWS * row_bytes) return 0;
    size_t capacity = (bytes - offset) / row_bytes / ROWS * ROWS;
    if (capacity > INT_MAX - ROWS) capacity = INT_MAX - ROWS + 1;

    projection_t op = {.weight_scales = scales, .weights = weights, .k = k, .n = n};
    op.bias = backend == CPU_VNNI ? 128 : 0;
    op.acts = (uint8_t *)scratch + offset;
    op.scales = (float *)(op.acts + capacity * k);
    worker_t jobs[MAX_THREADS];
    for (int i = 0; i < threads; i++) {
        jobs[i].op = &op;
        jobs[i].panel = (uint8_t *)scratch + skip + panel_bytes * i;
    }
    for (size_t first = 0; first < (size_t)rows; first += capacity) {
        size_t left = rows - first;
        op.rows = (int)(left < capacity ? left : capacity);
        op.x = x + first * k;
        op.out = out + first * n;
        run_workers(jobs, threads, op.rows, quantize_rows);
        int pad = (ROWS - op.rows % ROWS) % ROWS;
        if (pad) {
            memset(op.acts + (size_t)op.rows*k, op.bias, (size_t)pad*k);
            memset(op.scales + (size_t)op.rows*k/GROUP, 0, (size_t)pad*k/GROUP*sizeof(float));
        }
        run_workers(jobs, threads, n / cols, backend == CPU_VNNI ? project_vnni : project_avx2);
    }
    return 1;
}

#else
const char *iris_cpu_int8_name(void) { return "FP32"; }

int iris_linear_int8_grouped_cpu(float *out, const float *x, const int8_t *weights,
                                 const float *scales, int rows, int k, int n,
                                 void *scratch, size_t bytes) {
    (void)out; (void)x; (void)weights; (void)scales; (void)rows;
    (void)k; (void)n; (void)scratch; (void)bytes;
    return 0;
}
#endif
