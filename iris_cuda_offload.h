#ifndef IRIS_CUDA_OFFLOAD_H
#define IRIS_CUDA_OFFLOAD_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

int iris_cuda_offload_available(void);
/* With qkv_cols > 0, return compact [Q, K, V, SwiGLU(gate, up)] rows.
 * Return 0 if the requested path is unavailable. */
int iris_cuda_offload_linear_int8(float *y, const float *x, const int8_t *weights,
                                  const float *scales, int rows, int in, int out, int qkv_cols);
/* Return 1 after writing the result. Return 0 to use the CPU projection. */
int iris_cuda_offload_linear(float *y, const float *x, const uint16_t *weights,
                             int rows, int in, int out);
/* Full, noncausal attention on FP32 [seq, heads, head_dim] tensors.
 * Return 1 after writing the result, or 0 to use CPU attention. */
int iris_cuda_offload_attention(float *out, const float *q, const float *k,
                                const float *v, int seq, int heads, int head_dim,
                                float scale);

typedef struct {
    const float *mod;
    int first, last;
} iris_cuda_single_chain_t;

int iris_cuda_offload_single_chain_available(void);

/* Run the two FP32 single-block projections and their intervening operations.
 * With a chain, pass raw state to the first block and read output from the
 * last. Calls in a chain must have the same shape and precision and use the
 * shared workspace consecutively. Without a chain, pass the normalized input
 * and read back the projection. Return 0 to retry from the original host state. */
int iris_cuda_offload_single_block(float *out, const float *norm,
                                   const uint16_t *input_weights, const uint16_t *output_weights,
                                   const float *norm_q, const float *norm_k,
                                   const float *text_cos, const float *text_sin,
                                   const float *image_cos, const float *image_sin,
                                   int seq, int text_seq, int heads, int dim, int mlp, float eps,
                                   const iris_cuda_single_chain_t *chain);

/* Run a resident single block with INT8 input and output projection weights.
 * The input, output, and chain follow the same contract as the FP32 block. */
int iris_cuda_offload_single_block_int8(float *out, const float *norm,
                                        const int8_t *input_weights, const float *input_scales,
                                        const int8_t *output_weights, const float *output_scales,
                                        const float *norm_q, const float *norm_k,
                                        const float *text_cos, const float *text_sin,
                                        const float *image_cos, const float *image_sin,
                                        int seq, int text_seq, int heads, int dim, int mlp, float eps,
                                        const iris_cuda_single_chain_t *chain);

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

/* Keep both double-block streams on CUDA. Result holds text followed by image
 * rows. Return 0 so the caller can retry with the separate operations. */
typedef struct {
    const float *state, *mod, *cosine, *sine;
    const float *norm_q, *norm_k;
    const uint16_t *q, *k, *v, *attention_out;
    const uint16_t *mlp_gate_bf16, *mlp_up_bf16, *mlp_down_bf16;
    const int8_t *mlp_input, *mlp_output;
    const float *mlp_input_scales, *mlp_output_scales;
    int rows;
} iris_cuda_double_stream_t;

int iris_cuda_offload_double_block(float *result, const iris_cuda_double_stream_t *text,
                                 const iris_cuda_double_stream_t *image,
                                 int heads, int dim, int mlp, float eps);

#ifdef __cplusplus
}
#endif

#endif
