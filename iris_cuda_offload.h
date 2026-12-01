#ifndef IRIS_CUDA_OFFLOAD_H
#define IRIS_CUDA_OFFLOAD_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

int iris_cuda_offload_available(void);
int iris_cuda_offload_linear_int8(float *y, const float *x, const int8_t *weights,
                                  const float *scales, int rows, int in, int out);
/* Return 1 after writing the result. Return 0 to use the CPU projection. */
int iris_cuda_offload_linear(float *y, const float *x, const uint16_t *weights,
                             int rows, int in, int out);
/* Full, noncausal attention on FP32 [seq, heads, head_dim] tensors.
 * Return 1 after writing the result, or 0 to use CPU attention. */
int iris_cuda_offload_attention(float *out, const float *q, const float *k,
                                const float *v, int seq, int heads, int head_dim,
                                float scale);

/* Noncausal attention for two query streams. K and V are concatenated
 * in the same order as the queries. Return 0 to use CPU attention. */
int iris_cuda_offload_joint_attention(float *first_out, float *second_out,
                                      const float *first_q, const float *second_q,
                                      const float *k, const float *v,
                                      int first_seq, int second_seq, int heads,
                                      int head_dim, float scale);

/* Batch-one NCHW 3x3 convolution with stride and padding of one.
 * Return 1 after writing the result, or 0 to use CPU convolution. */
int iris_cuda_offload_vae_conv(float *out, const float *in, const float *weight,
                               const float *bias, int in_ch, int out_ch, int h, int w);

#ifdef __cplusplus
}
#endif

#endif
