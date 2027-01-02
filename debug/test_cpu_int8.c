/* No model or BLAS needed. Supply only the thread-count query. */
#include "iris_kernels.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int threads;
int openblas_get_num_threads(void) { return threads; }

static void check(int m, int k, int n, int workers, size_t bytes) {
    threads = workers;
    float *x = malloc(m*k*sizeof(float));
    int8_t *w = malloc(n*k);
    float *s = malloc(n*sizeof(float));
    float *out = malloc(m*n*sizeof(float));
    unsigned char *scratch = malloc(bytes + 2);
    assert(x && w && s && out && scratch);
    scratch[0] = scratch[bytes+1] = 123;
    for (int i = 0; i < m*k; i++)
        x[i] = i < 64 ? 0 : (float)((i*37 % 251)-125) / (1 + i/64 % 7);
    for (int i = 0; i < n*k; i++) w[i] = (int8_t)((i*53 + i/7) % 256 - 128);
    for (int j = 0; j < n; j++) s[j] = (1 + j % 13) * 0.0001f;
    assert(iris_linear_int8_grouped_cpu(out, x, w, s, m, k, n, scratch+1, bytes));
    assert(scratch[0] == 123 && scratch[bytes+1] == 123);
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; j++) {
            double sum = 0, magnitude = 0;
            for (int a = 0; a < k; a += 64) {
                const float *row = x + i*k + a;
                float peak = 0;
                for (int b = 0; b < 64; b++) peak = fmaxf(peak, fabsf(row[b]));
                if (!peak) continue;
                int dot = 0;
                for (int b = 0; b < 64; b++)
                    dot += (int)nearbyintf(row[b] * (127.f/peak)) * w[j*k+a+b];
                double value = (double)dot * (peak/127.f) * s[j];
                sum += value;
                magnitude += fabs(value);
            }
            assert(fabs(out[i*n+j]-sum) <= 1e-5*(1+magnitude));
        }
    }
    free(scratch);
    free(out);
    free(s);
    free(w);
    free(x);
}

static void check_extremes(void) {
    float x[128], scales[32], out[64];
    int8_t w[32*64];
    unsigned char scratch[16384];
    for (int i = 0; i < 128; i++) x[i] = i < 64 ? 127 : -127;
    for (int i = 0; i < 32; i++) {
        scales[i] = 1;
        memset(w+i*64, i % 2 ? 127 : -128, 64);
    }
    threads = 2;
    assert(iris_linear_int8_grouped_cpu(out, x, w, scales, 2, 64, 32, scratch, sizeof scratch));
    for (int i = 0; i < 64; i++)
        assert(out[i] == 64 * (i < 32 ? 127 : -127) * (i % 2 ? 127 : -128));
}

static void check_backend(void) {
    float out = -1;
    unsigned char scratch[16384];
    threads = 4;
    assert(!iris_linear_int8_grouped_cpu(&out, NULL, NULL, NULL, 8, 64, 32, scratch, 512));
    assert(!iris_linear_int8_grouped_cpu(&out, NULL, NULL, NULL, 8, 63, 32, scratch, sizeof scratch));
    assert(!iris_linear_int8_grouped_cpu(&out, NULL, NULL, NULL, 8, 64, 33, scratch, sizeof scratch));
    assert(out == -1);
    if (!strcmp(iris_cpu_int8_name(), "FP32")) {
        assert(!iris_linear_int8_grouped_cpu(&out, NULL, NULL, NULL, 8, 64, 32, scratch, sizeof scratch));
        assert(out == -1);
        puts("CPU INT8 fallback passed");
        return;
    }
    check_extremes();
    check(1, 64, 32, 4, 4096);
    check(8, 128, 96, 1, 8192);
    check(37, 128, 160, 3, 16384); /* multiple row chunks, partial last tile */
#ifdef IRIS_CPU_AUTO_THREADS
    /* A separate projection budget must still respect the scratch limit. */
    iris_cpu_auto_workers = IRIS_CPU_INT8_MAX_THREADS;
    check(9, 64, 1024, 1, 64 * IRIS_INT8_TILE_ROWS * sizeof(float));
    check(9, 64, 128, 1, 3072);
    iris_cpu_auto_workers = 0;
#endif
    check(9, 3072, 64, 4, 3072*256*4);
    check(17, 12288, 96, 4, 12288*256*4);
    /* Double-block text streams, using the shared Klein 4B tile. */
    check(48, 9216, 96, 4, 12288*256*4);
    check(128, 3072, 128, 4, 12288*256*4);
    /* Qwen3 uses only real tokens for K/V and all context rows for down. */
    check(43, 2560, 64, 4, 9728*256*4);
    check(512, 9728, 32, 4, 9728*256*4);
    printf("CPU %s grouped projections passed\n", iris_cpu_int8_name());
}

int main(void) {
    unsetenv("IRIS_CPU_INT8");
    setenv("IRIS_CPU_VNNI", "0", 1);
    assert(!strcmp(iris_cpu_int8_name(), "FP32"));
    check_backend();
    unsetenv("IRIS_CPU_VNNI");
    setenv("IRIS_CPU_INT8", "0", 1);
    assert(!strcmp(iris_cpu_int8_name(), "FP32"));
    unsetenv("IRIS_CPU_INT8");
    check_backend();
    if (!strcmp(iris_cpu_int8_name(), "AVX-512 VNNI")) {
        setenv("IRIS_CPU_INT8", "avx2", 1);
        assert(!strcmp(iris_cpu_int8_name(), "AVX2"));
        check_backend();
    }
    return 0;
}
