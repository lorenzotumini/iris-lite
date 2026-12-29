#ifndef IRIS_CUDA_OFFLOAD_H
#define IRIS_CUDA_OFFLOAD_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

int iris_cuda_offload_available(void);
const char *iris_cuda_offload_device_name(void);
/* Release automatically enlarged scratch between generations. */
void iris_cuda_offload_trim(void);

typedef enum {
    IRIS_CUDA_INT8_DOUBLE_MLP,
    IRIS_CUDA_INT8_SINGLE_INPUT,
    IRIS_CUDA_INT8_SINGLE_OUTPUT
} iris_cuda_int8_projection_t;

/* With qkv_cols > 0, return compact [Q, K, V, SwiGLU(gate, up)] rows.
 * The projection role is independent of where SwiGLU runs.
 * Return 0 if the requested path is unavailable. */
int iris_cuda_offload_linear_int8(float *y, const float *x, const int8_t *weights,
                                  const float *scales, int rows, int in, int out, int qkv_cols,
                                  iris_cuda_int8_projection_t role);
/* Return 1 after writing the result. Return 0 to use the CPU projection. */
int iris_cuda_offload_linear(float *y, const float *x, const uint16_t *weights,
                             int rows, int in, int out);
/* Stream row-scaled INT8 weights and keep activations and GEMM in FP32. */
int iris_cuda_offload_linear_int8_weights(float *y, const float *x, const int8_t *weights,
                                          const float *scales, int rows, int in, int out, int short_text);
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

typedef struct {
    const float *input;
    const float *norm_q, *norm_k;
    const float *text_cos, *text_sin;
    const float *image_cos, *image_sin;
    const uint16_t *input_bf16, *output_bf16;
    const int8_t *input_int8, *output_int8;
    const float *input_scales, *output_scales;
    const iris_cuda_single_chain_t *chain;
    int seq, text_seq, heads, dim, mlp;
    float eps;
} iris_cuda_single_block_t;

/* Run the two single-block projections (BF16 or INT8) and their intervening
 * attention and SwiGLU stages on CUDA. With a chain, pass raw state to the
 * first block and read output from the last. Calls in a chain must have the
 * same shape and precision and use the shared workspace consecutively. Without
 * a chain, pass the normalized input and read back the projection. Return 0 to
 * retry from the original host state. */
int iris_cuda_offload_single_block(float *out, const iris_cuda_single_block_t *block);

/* Noncausal attention for two query streams. K and V are concatenated
 * in the same order as the queries. Return 0 to use CPU attention. */
int iris_cuda_offload_joint_attention(float *first_out, float *second_out,
                                      const float *first_q, const float *second_q,
                                      const float *k, const float *v,
                                      int first_seq, int second_seq, int heads,
                                      int head_dim, float scale);

/* Batch-one NCHW 3x3 convolution (stride 1/2, padding 0/1).
 * Return 1 after writing the result, or 0 to use CPU convolution. */
int iris_cuda_offload_vae_conv(float *out, const float *in, const float *weight,
                               const float *bias, int in_ch, int out_ch, int h, int w,
                               int stride, int pad);

typedef struct {
    const int8_t *weights;
    const float *scales;
} iris_int8_matrix_t;

typedef struct {
    iris_int8_matrix_t q, k, v, out;
} iris_int8_attention_t;

/* Keep both double-block streams on CUDA. Result holds text followed by image
 * rows. Return 0 so the caller can retry with the separate operations. */
typedef struct {
    const float *state, *mod, *cosine, *sine;
    const float *norm_q, *norm_k;
    const uint16_t *q, *k, *v, *attention_out;
    iris_int8_attention_t attention_int8;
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
