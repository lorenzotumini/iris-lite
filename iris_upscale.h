/* Internal shared 2x Real-ESRGAN network. */
#ifndef IRIS_UPSCALE_H
#define IRIS_UPSCALE_H
#include "iris.h"

#ifdef __cplusplus
extern "C" {
#endif

/* 351 pairs of contiguous FP32 OIHW weights and biases, in execution order. */
#define IRIS_X2_WEIGHTS 16703171
/* Fit both the first expansion (512 planes) and the final output plus
 * two strips into the same allocation, even for very short inputs. */
static inline int iris_x2_strip_rows(int h) {
    int rows = (104*h/(64*4)) & ~1;
    return rows < 12 ? 12 : rows;
}

static inline size_t iris_x2_elements(int h, int w) {
    size_t area = (size_t)h*w;
    size_t tail = 304*area + (size_t)128*iris_x2_strip_rows(h)*4*w;
    return tail > 512*area ? tail : 512*area;
}
typedef struct {
    int (*conv)(float *dst, const float *src, const float *weight, int h, int w,
                int in, int out, int activate, float *columns);
    int (*copy)(float *dst, const float *src, int count);
    int (*add)(float *dst, const float *a, const float *b, float scale, int count);
    int (*expand)(float *dst, const float *src, int h, int w, int start, int rows);
} iris_x2_ops;

/* h,w are dimensions after 2x pixel unshuffle. Input and output start at buf. */
int iris_x2_run(const iris_x2_ops *ops, float *buf, const float *weights,
                int h, int w, float *columns);
int iris_cuda_x2_tile(float *io, const float *weights, int h, int w);
int iris_cuda_x2_limit(int h, int w);
int iris_x2_combine(iris_image *base, const iris_image *detail);
int iris_x2_path(char *path, size_t size);

#ifdef __cplusplus
}
#endif
#endif
