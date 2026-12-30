/*
 * Iris device (GPU) compute API
 *
 * A small set of operations for GPU-resident inference, implemented by
 * iris_cuda.cu for NVIDIA GPUs (CUDA) and AMD GPUs (ROCm/HIP, same source),
 * and by iris_dev_metal.m for Apple GPUs.
 *
 * - Tensors are plain device pointers from iris_dev_alloc(); bf16 values
 *   are stored as uint16_t, matrices are row-major.
 * - Compute operations are enqueued in order on a single stream. Results are
 *   visible to later operations, and to the host after iris_dev_download()
 *   or iris_dev_sync().
 * - Weights are uploaded explicitly into buffers owned by the model, so
 *   there is no host-pointer keyed cache that could go stale.
 */

#ifndef IRIS_DEV_H
#define IRIS_DEV_H

#include <stddef.h>
#include <stdint.h>
#ifdef IRIS_CUDA_UNIFIED
#include "iris_cuda_policy.h"
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Returns 1 when the device backend is ready. Hybrid CUDA initializes
 * independently and does not require the device backend. */
int iris_dev_init(void);
int iris_dev_available(void);
int iris_dev_uses_fp16(void);
const char *iris_dev_name(void);
const char *iris_dev_backend_name(void);
/* Available device memory; SIZE_MAX means no discrete memory budget. */
size_t iris_dev_memory_available(void);
/* Release cached scratch buffers. Returns 1 if any buffer was freed. */
int iris_dev_release_scratch(void);
int iris_dev_prepare_convolution(void);
/* Sticky compute/scratch error state for void compute operations. */
int iris_dev_ok(void);
void iris_dev_clear_error(void);

/* Leave space for activations and library scratch when choosing residency.
 * Recheck allocations at the actual sequence size. */
static inline size_t iris_dev_weight_budget(void) {
#ifdef IRIS_CUDA_UNIFIED
    return iris_cuda_weight_budget(iris_cuda_mode(), iris_dev_memory_available(), 0);
#else
    size_t available = iris_dev_memory_available();
    const size_t reserve = (size_t)2 << 30;
    return available > reserve ? available - reserve : 0;
#endif
}

static inline int iris_dev_weights_fit(size_t bytes) {
    return bytes <= iris_dev_weight_budget();
}
void iris_dev_cleanup(void);   /* Release the stream and BLAS handle */

/* Memory */
void *iris_dev_alloc(size_t bytes);       /* NULL on failure */
void iris_dev_free(void *p);
/* Both wait for the copy: the host buffer can be reused on return. */
void iris_dev_upload(void *dst, const void *src, size_t bytes);
void iris_dev_download(void *dst, const void *src, size_t bytes);

/* Upload rows of row_bytes bytes with independent strides (in bytes). */
void iris_dev_upload_2d(void *dst, size_t dst_stride, const void *src, size_t src_stride,
                        size_t row_bytes, size_t rows);
void iris_dev_sync(void);

/* Stream a layer into slot 0 or 1. Within begin/end, host data may be
 * released after each upload. End orders the copies before compute, and
 * used protects this slot until its last queued kernel has read it.
 * Always pair begin/end, including on a failed or partial load. */
#ifdef IRIS_CUDA_UNIFIED
void iris_dev_stage_begin(int slot);
int iris_dev_stage_end(void);
void iris_dev_stage_used(int slot);
#else
static inline void iris_dev_stage_begin(int slot) { (void)slot; }
static inline int iris_dev_stage_end(void) { return iris_dev_ok(); }
static inline void iris_dev_stage_used(int slot) { (void)slot; }
#endif

/* Compact projections concatenate row scales followed by signed weights.
 * The caller owns one BF16 workspace sized for its largest projection. */
typedef struct {
    const int8_t *weights;
    const float *scales;
    size_t rows;
} iris_dev_int8_rows;

#ifndef USE_METAL
int iris_dev_compact_available(void);
void iris_dev_release_attention(void);
/* Reuse must be NULL or an allocation with the same layout. Consumes
 * reuse even on failure. */
void *iris_dev_pack_int8(void *reuse, const iris_dev_int8_rows *parts, int count, size_t in);
/* Refresh an idle matrix from a new host mapping. */
int iris_dev_restage(void *dst, const void *src, size_t bytes);
int iris_dev_restage_int8(void *dst, const iris_dev_int8_rows *part, size_t in);
void iris_dev_expand_int8(uint16_t *dst, const void *packed, int in, int out);
#endif

static inline const uint16_t *iris_dev_projection(const void *weight, uint16_t *scratch,
                                                  int in, int out) {
#ifndef USE_METAL
    if (scratch) {
        iris_dev_expand_int8(scratch, weight, in, out);
        return scratch;
    }
#else
    (void)scratch;
    (void)in;
    (void)out;
#endif
    return (const uint16_t *)weight;
}

/* dst[i] = bf16(src[i]) (or fp16 on SM 7.x) */
void iris_dev_f32_to_bf16(uint16_t *dst, const float *src, size_t n);
/* Convert n uploaded bf16 weights in-place to the device's 16-bit format
 * (no-op on bf16 backends; converts to IEEE fp16 on SM 7.x). */
void iris_dev_convert_bf16(uint16_t *p, size_t n);

/* y[rows, out] = x[rows, in] @ W[out, in]^T: bf16 inputs, f32 accumulation,
 * f32 or bf16 output. All matrices contiguous. */
void iris_dev_linear_f32(float *y, const uint16_t *x, const uint16_t *W,
                         int rows, int in, int out);
void iris_dev_linear_bf16(uint16_t *y, const uint16_t *x, const uint16_t *W,
                          int rows, int in, int out);

static inline void iris_dev_project_bf16(uint16_t *y, const uint16_t *x, const void *weight,
                                         uint16_t *scratch, int rows, int in, int out) {
    iris_dev_linear_bf16(y, x, iris_dev_projection(weight, scratch, in, out), rows, in, out);
}

static inline void iris_dev_project_f32(float *y, const uint16_t *x, const void *weight,
                                        uint16_t *scratch, int rows, int in, int out) {
    iris_dev_linear_f32(y, x, iris_dev_projection(weight, scratch, in, out), rows, in, out);
}

/* out = LayerNorm(x) * (1 + scale) + shift, no affine parameters.
 * shift/scale: [dim], either may be NULL (zero). */
void iris_dev_layer_norm_mod(uint16_t *out, const float *x,
                             const float *shift, const float *scale,
                             int rows, int dim, float eps);

/* out = RMSNorm(x) * w, w: [dim] */
void iris_dev_rms_norm(uint16_t *out, const float *x, const float *w,
                       int rows, int dim, float eps);

/* RMSNorm(x) * w * (1 + scale), with optional scale [dim]. */
void iris_dev_rms_norm_mod(uint16_t *out, const float *x, const float *w,
                           const float *scale, int rows, int dim, float eps);

/* x += tanh(gate) * RMSNorm(a) * w, entirely in f32.
 * gate [dim] may be NULL for an ungated residual. */
void iris_dev_rms_norm_residual(float *x, const float *a, const float *w,
                                const float *gate, int rows, int dim, float eps);

/* In place on the bf16 heads x[s, h * head_dim + d] (row stride ld):
 * per-head RMSNorm with weight w [head_dim], then rotation by the angles of
 * row s (rope_cos/sin: [seq, head_dim / 2]). Pairs are consecutive
 * (2i, 2i + 1), or (i, i + head_dim / 2) when split_half is set. */
void iris_dev_head_norm_rope(uint16_t *x, int ld, const float *w,
                             const float *rope_cos, const float *rope_sin,
                             int seq, int heads, int head_dim, float eps,
                             int split_half);

/* Scaled dot-product attention over bf16 [seq, heads * head_dim] tensors.
 * q, k, v share the row stride ldi, out has row stride ldo. With fewer kv
 * heads (GQA), query head h uses kv head h / (heads / kv_heads).
 * causal: query i ignores keys j > i. key_mask: device int [seq_k],
 * 0 = ignored key, or NULL. */
void iris_dev_attention(uint16_t *out, int ldo,
                        const uint16_t *q, const uint16_t *k, const uint16_t *v,
                        int ldi, int seq_q, int seq_k, int heads, int kv_heads,
                        int head_dim, float scale, int causal,
                        const int *key_mask);

/* out[r, c] = silu(gate[r, c]) * up[r, c]; gate/up row stride ldi,
 * out row stride ldo. */
void iris_dev_swiglu(uint16_t *out, int ldo, const uint16_t *gate,
                     const uint16_t *up, int ldi, int rows, int cols);

/* x[r, c] += gate[c] * a[r, c], or x += a when gate is NULL. */
void iris_dev_residual(float *x, const float *a, const float *gate,
                       int rows, int dim);

/* Elementwise helpers on f32 vectors. */
void iris_dev_silu(float *x, size_t n);
void iris_dev_add(float *x, const float *a, size_t n);   /* x += a */
void iris_dev_add_bias(float *y, const float *bias, int rows, int cols);  /* y[r, c] += bias[c] */
void iris_dev_fill_rows(float *out, const float *row, int rows, int dim); /* out[r, c] = row[c] */

/* Convolution layers on channels-last f32 images [h * w, channels]. */

/* k x k convolution of [h * width, cin] into [oh * ow, cout], with zero
 * padding of pad_before / pad_after pixels on each axis:
 *   oh = (h + pad_before + pad_after - k) / stride + 1 (same for ow)
 *   out[(oy, ox), o] = bias[o] + sum_{ky, kx, c} w[o, (ky * k + kx) * cin + c] *
 *                      in[(oy * stride + ky - pad_before, ox * stride + kx - pad_before), c]
 * w: bf16 [cout, k * k * cin]. bias may be NULL. */
void iris_dev_conv2d(float *out, const float *in, const uint16_t *w, const float *bias,
                     int h, int width, int cin, int cout, int k, int stride,
                     int pad_before, int pad_after);

/* GroupNorm over [hw, c] (groups of c / groups channels) with affine
 * gamma/beta [c], optionally followed by SiLU. */
void iris_dev_group_norm(float *out, const float *in, const float *gamma, const float *beta,
                         int hw, int c, int groups, float eps, int silu);

/* Nearest-neighbor 2x upsampling of [h * w, c] into [2h * 2w, c]. */
void iris_dev_upsample2x(float *out, const float *in, int h, int width, int c);

#ifdef __cplusplus
}
#endif

#endif /* IRIS_DEV_H */
