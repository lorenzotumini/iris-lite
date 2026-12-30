#ifndef IRIS_TAEF2_H
#define IRIS_TAEF2_H

#include "iris.h"

/* The CPU and CUDA paths execute the same validated network.
 * a, b and skip index three reusable activation buffers. Weights and
 * biases are float offsets in a single upload, with -1 for no bias. */
typedef enum { TAE_CONV, TAE_NORM, TAE_UP, TAE_DOWN } iris_tae_kind;
typedef struct {
    iris_tae_kind kind;
    int a, b, skip, in, out, kernel, relu;
    int weight, bias;
} iris_tae_op;

typedef struct {
    iris_tae_op ops[48];
    int count, nweights, encoder;
    float *weights;
} iris_taef2;

#ifdef __cplusplus
extern "C" {
#endif
iris_taef2 *iris_taef2_load(const char *path, int encoder);
int iris_taef2_has_encoder(const char *path);
void iris_taef2_free(iris_taef2 *net);
float *iris_taef2_encode(const iris_taef2 *net, const float *img, int h, int w,
                         int *out_h, int *out_w);
float *iris_taef2_encode_with_retry(const iris_taef2 *net, const float *img, int h, int w,
                                    int *out_h, int *out_w,
                                    int (*release_memory)(void *), void *opaque);
iris_image *iris_taef2_decode(const iris_taef2 *net, const float *latent, int h, int w);
iris_image *iris_taef2_decode_with_retry(const iris_taef2 *net, const float *latent, int h, int w,
                                         int (*release_memory)(void *), void *opaque);
int iris_cuda_device_taef2(const iris_taef2 *net, const float *input, float *output, int h, int w);
int iris_cuda_offload_taef2(const iris_taef2 *net, const float *input, float *output, int h, int w);
#ifdef __cplusplus
}
#endif
#endif
