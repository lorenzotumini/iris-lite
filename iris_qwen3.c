/*
 * Qwen3 Text Encoder Implementation
 *
 * Implements Qwen3-4B model for text encoding in Iris image generation.
 * - 36 transformer layers
 * - 2560 hidden dimension
 * - GQA with 32 query heads and 8 KV heads
 * - RoPE positional embeddings
 * - SwiGLU MLP
 */

#include "iris.h"
#include "iris_qwen3.h"
#include "iris_safetensors.h"
#include "iris_kernels.h"
#ifdef IRIS_CUDA_UNIFIED
#include "iris_cuda_offload.h"
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <unistd.h>

/* Use BLAS for matrix operations when enabled via Makefile */
#ifdef USE_BLAS
#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
#endif
#endif

/* Use Metal for GPU acceleration */
#ifdef USE_METAL
#include "iris_metal.h"
#endif

/* CUDA / ROCm device backend (Metal builds keep the native Metal Qwen3 encoder) */
#if defined(IRIS_DEV) && !defined(USE_METAL)
#define QWEN3_DEV
#include "iris_dev.h"
#endif

/* Minimum matrix size for GPU acceleration.
 * Using 10M threshold keeps text encoder on CPU (Accelerate BLAS), which is
 * faster and avoids GPU memory pressure on 16GB systems. Text encoder weights
 * are only used once per generation, so GPU caching provides no benefit.
 * Fixes issue #9: SIGKILL on 16GB Metal systems during text encoding. */
#define QWEN3_MIN_GPU_ELEMENTS (10 * 1024 * 1024)

/* Maximum number of safetensors shards (Qwen3-8B may have >2) */
#define QWEN3_MAX_SHARDS 16

/* ========================================================================
 * Data Structures
 * ======================================================================== */

/* One owned FP32 matrix or mapped BF16/INT8 weights. */
typedef struct {
    float *f32;
    uint16_t *bf16;
    const int8_t *int8;
    const float *scales;
} qwen3_projection_t;

typedef struct {
    qwen3_projection_t q_proj, k_proj, v_proj, o_proj;
    float *q_norm_weight, *k_norm_weight;
    uint16_t *q_norm_weight_bf16, *k_norm_weight_bf16;
} qwen3_attention_t;

typedef struct {
    qwen3_projection_t gate_proj, up_proj, down_proj;
} qwen3_mlp_t;

typedef struct {
    float *input_layernorm_weight;      /* [hidden] */
    float *post_attention_layernorm_weight;  /* [hidden] */
    qwen3_attention_t attn;
    qwen3_mlp_t mlp;
    /* BF16 layer norm weights (for GPU path) - unused currently, kept for future */
    uint16_t *input_layernorm_weight_bf16;
    uint16_t *post_attention_layernorm_weight_bf16;
} qwen3_layer_t;

struct qwen3_model {
    /* Architecture (from config.json) */
    int hidden_size;
    int intermediate_size;
    int num_heads;
    int num_kv_heads;
    int head_dim;
    int vocab_size;
    float rope_theta;
    int extraction_mode;      /* QWEN3_EXTRACT_* */
    int max_seq_len;          /* QWEN3_MAX_SEQ_LEN, QWEN3_VL_MAX_SEQ_LEN for Qwen3-VL */
    char prefix[32];          /* Tensor names: "model." or "model.language_model." */

    /* Embedding layer */
    const unsigned char *embed_tokens; /* mapped rows or an owned eager FP32 table */
    size_t embed_stride;
    safetensor_dtype_t embed_dtype;
    const float *embed_scales;  /* per-token scales for compact INT8 */
    float *int8_scratch;        /* one CPU projection tile */
    size_t int8_scratch_bytes;
    int grouped_calls;

    /* Transformer layers */
    qwen3_layer_t *layers;    /* [num_layers] */
    int num_layers;

    /* Final layer norm */
    float *norm_weight;       /* [hidden] */

    /* RoPE tables, filled for each forward pass */
    float *rope_cos;          /* [max_seq_len, head_dim/2] */
    float *rope_sin;          /* [max_seq_len, head_dim/2] */

    /* Working memory */
    float *hidden_state;      /* [seq_len, hidden] */
    float *residual;          /* [seq_len, hidden] */
    float *q_buf;             /* [seq_len, num_heads * head_dim] */
    float *k_buf;             /* [seq_len, num_kv_heads * head_dim] */
    float *v_buf;             /* [seq_len, num_kv_heads * head_dim] */
    float *attn_scores;       /* [num_heads, seq_len, seq_len] */
    float *attn_out;          /* [seq_len, num_heads * head_dim] */
    float *mlp_gate;          /* [seq_len, intermediate] */
    float *mlp_up;            /* [seq_len, intermediate] */
    float *mlp_out;           /* [seq_len, hidden] */
    float *norm_buf;          /* [seq_len, hidden] */

    /* Outputs of the extracted layers, see qwen3_output_layers() */
    float *layer_outputs[QWEN3_MAX_OUTPUT_LAYERS];  /* [seq_len, hidden] each */

    /* Pre-allocated attention work buffers (avoid per-call allocation) */
    float *attn_q_head;       /* [seq_len, head_dim] */
    float *attn_v_head;       /* [seq_len, head_dim] */
    float *attn_out_head;     /* [seq_len, head_dim] */

    /* Mmap mode: keep safetensors files open, load layer weights on-demand */
    int use_mmap;
    safetensors_file_t *sf_files[QWEN3_MAX_SHARDS];
    int num_sf_files;

    /* BF16 GPU acceleration */
    int use_bf16;

    /* Device copy of the layers (CUDA / ROCm), NULL until first used */
    struct qwen3_dev *dev;
#ifdef IRIS_CUDA_UNIFIED
    int stream_once;
#endif
};

/* Forward declarations for mmap streaming mode */
static int load_layer_weights(qwen3_model_t *model, int layer_idx, int map_bf16);
#ifdef USE_METAL
static int load_layer_weights_small_f32(qwen3_layer_t *layer, safetensors_file_t **files,
                                        int num_files, const char *prefix, int layer_idx);
static int load_layer_weights_bf16(qwen3_layer_t *layer, safetensors_file_t **files,
                                   int num_files, const char *prefix, int layer_idx);
#endif
static void free_layer_weights(qwen3_layer_t *layer);
#ifdef QWEN3_DEV
static int qwen3_forward_dev(qwen3_model_t *model, int seq_len, const int *attention_mask,
                             const int *out_layers, int num_out);
static void qwen3_dev_free(qwen3_model_t *model);
#endif

/* ========================================================================
 * Basic Operations
 * ======================================================================== */

static void qwen3_linear(float *y, const float *x, const float *W,
                         int seq_len, int in_dim, int out_dim) {
    /* y[seq, out] = x[seq, in] @ W[out, in]^T */
#ifdef USE_METAL
    /* Use GPU for large matrices */
    size_t matrix_elements = (size_t)seq_len * out_dim;
    if (iris_metal_available() && matrix_elements >= QWEN3_MIN_GPU_ELEMENTS) {
        iris_metal_sgemm_cached(0, 1,  /* no transpose A, transpose B */
                                seq_len, out_dim, in_dim,
                                1.0f,
                                x, in_dim,
                                W, in_dim,
                                0.0f,
                                y, out_dim);
        return;
    }
#endif

#ifdef USE_BLAS
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                seq_len, out_dim, in_dim,
                1.0f, x, in_dim, W, in_dim,
                0.0f, y, out_dim);
#else
    for (int s = 0; s < seq_len; s++) {
        for (int o = 0; o < out_dim; o++) {
            float sum = 0.0f;
            for (int i = 0; i < in_dim; i++) {
                sum += x[s * in_dim + i] * W[o * in_dim + i];
            }
            y[s * out_dim + o] = sum;
        }
    }
#endif
}

static void qwen3_project(qwen3_model_t *model, float *y, const float *x,
                           const qwen3_projection_t *weight, int rows, int in, int out) {
    if (weight->int8) {
#ifdef IRIS_CUDA_UNIFIED
        /* Row-wise activation quantization loses Qwen3 outliers. */
        int short_text = model->extraction_mode == QWEN3_EXTRACT_RDM ||
                         (model->extraction_mode == QWEN3_EXTRACT_QUALITY &&
                          rows == IRIS_QUALITY_MIN_ROWS);
        if (iris_cuda_offload_linear_int8_weights(y, x, weight->int8, weight->scales,
                                                  rows, in, out, short_text)) return;
#endif
        int mode = model->extraction_mode;
        int flux2 = mode == QWEN3_EXTRACT_FLUX || mode == QWEN3_EXTRACT_QUALITY ||
                    mode == QWEN3_EXTRACT_RDM;
        iris_linear_int8_cpu(y, x, weight->int8, weight->scales, rows, in, out,
                             model->int8_scratch, model->int8_scratch_bytes,
                             flux2 ? &model->grouped_calls : NULL);
    } else if (weight->bf16) {
        iris_linear_nobias_bf16(y, x, weight->bf16, rows, in, out);
    } else {
        qwen3_linear(y, x, weight->f32, rows, in, out);
    }
}


static void qwen3_rms_norm(float *out, const float *x, const float *weight,
                           int seq_len, int hidden, float eps) {
    for (int s = 0; s < seq_len; s++) {
        const float *x_row = x + s * hidden;
        float *out_row = out + s * hidden;

        /* Compute RMS */
        float sum_sq = 0.0f;
        for (int i = 0; i < hidden; i++) {
            sum_sq += x_row[i] * x_row[i];
        }
        float rms = sqrtf(sum_sq / hidden + eps);
        float rms_inv = 1.0f / rms;

        /* Normalize and scale */
        for (int i = 0; i < hidden; i++) {
            out_row[i] = x_row[i] * rms_inv * weight[i];
        }
    }
}

/* Per-head RMS norm for Q/K normalization */
static void qwen3_head_rms_norm(float *out, const float *x, const float *weight,
                                int seq_len, int num_heads, int head_dim, float eps) {
    for (int s = 0; s < seq_len; s++) {
        for (int h = 0; h < num_heads; h++) {
            const float *x_head = x + s * num_heads * head_dim + h * head_dim;
            float *out_head = out + s * num_heads * head_dim + h * head_dim;

            /* Compute RMS for this head */
            float sum_sq = 0.0f;
            for (int i = 0; i < head_dim; i++) {
                sum_sq += x_head[i] * x_head[i];
            }
            float rms = sqrtf(sum_sq / head_dim + eps);
            float rms_inv = 1.0f / rms;

            /* Normalize and scale */
            for (int i = 0; i < head_dim; i++) {
                out_head[i] = x_head[i] * rms_inv * weight[i];
            }
        }
    }
}

static void qwen3_softmax(float *x, int len) {
    float max_val = x[0];
    for (int i = 1; i < len; i++) {
        if (x[i] > max_val) max_val = x[i];
    }

    float sum = 0.0f;
    for (int i = 0; i < len; i++) {
        x[i] = fast_expf(x[i] - max_val);
        sum += x[i];
    }

    float inv_sum = 1.0f / sum;
    for (int i = 0; i < len; i++) {
        x[i] *= inv_sum;
    }
}

/* ========================================================================
 * RoPE (Rotary Position Embedding)
 * ======================================================================== */

/* Fill the RoPE tables for one forward pass. Token s sits at position s,
 * except in Flux3 mode, where padding tokens sit at position 1: that is
 * what the transformers version Flux3 was trained with assigns them, and
 * the Flux3 transformer attends to the padding embeddings. */
static void qwen3_set_rope_positions(qwen3_model_t *model,
                                     const int *attention_mask, int seq_len) {
    int half_dim = model->head_dim / 2;
    int pad_at_one = model->extraction_mode == QWEN3_EXTRACT_FLUX3 && attention_mask;

    for (int s = 0; s < seq_len; s++) {
        int pos = (pad_at_one && !attention_mask[s]) ? 1 : s;
        for (int i = 0; i < half_dim; i++) {
            float freq = 1.0f / powf(model->rope_theta, (float)(2 * i) / model->head_dim);
            float angle = pos * freq;
            model->rope_cos[s * half_dim + i] = cosf(angle);
            model->rope_sin[s * half_dim + i] = sinf(angle);
        }
    }
}

/* Fill layers[] with the 0-based indices of the layers whose outputs are
 * concatenated into the embeddings, and return how many there are.
 * Python hidden_states[i] is the output after layer i-1. */
static int qwen3_output_layers(const qwen3_model_t *model, int *layers) {
    switch (model->extraction_mode) {
    case QWEN3_EXTRACT_ZIMAGE:  /* hidden_states[-2] */
        layers[0] = model->num_layers - 2;
        return 1;
    case QWEN3_EXTRACT_FLUX3:   /* hidden_states[4, 8, ..., 32] */
        for (int i = 0; i < 8; i++) layers[i] = 4 * (i + 1) - 1;
        return 8;
    default:                    /* hidden_states[9, 18, 27] */
        layers[0] = 8;
        layers[1] = 17;
        layers[2] = 26;
        return 3;
    }
}

/* Apply RoPE rotation to Q and K for all attention heads. Uses split-half
 * rotation (dims [0..63] paired with [64..127]) within GQA: each of the
 * 32 Q heads is rotated independently, while only 8 K heads are rotated
 * (shared across groups of 4 Q heads). Position encoding creates
 * relative-position-dependent attention logit decay. */
static void apply_rope(float *q, float *k, const float *cos_cache, const float *sin_cache,
                       int seq_len, int key_len, int num_q_heads, int num_kv_heads, int head_dim) {
    int half_dim = head_dim / 2;

    /* Apply RoPE to Q */
    for (int s = 0; s < seq_len; s++) {
        const float *cos_row = cos_cache + s * half_dim;
        const float *sin_row = sin_cache + s * half_dim;

        for (int h = 0; h < num_q_heads; h++) {
            float *q_head = q + s * num_q_heads * head_dim + h * head_dim;

            for (int i = 0; i < half_dim; i++) {
                float x0 = q_head[i];
                float x1 = q_head[i + half_dim];
                float cos_val = cos_row[i];
                float sin_val = sin_row[i];

                q_head[i] = x0 * cos_val - x1 * sin_val;
                q_head[i + half_dim] = x0 * sin_val + x1 * cos_val;
            }
        }
    }

    /* Apply RoPE to K */
    for (int s = 0; s < key_len; s++) {
        const float *cos_row = cos_cache + s * half_dim;
        const float *sin_row = sin_cache + s * half_dim;

        for (int h = 0; h < num_kv_heads; h++) {
            float *k_head = k + s * num_kv_heads * head_dim + h * head_dim;

            for (int i = 0; i < half_dim; i++) {
                float x0 = k_head[i];
                float x1 = k_head[i + half_dim];
                float cos_val = cos_row[i];
                float sin_val = sin_row[i];

                k_head[i] = x0 * cos_val - x1 * sin_val;
                k_head[i + half_dim] = x0 * sin_val + x1 * cos_val;
            }
        }
    }
}

/* ========================================================================
 * Attention
 * ======================================================================== */

/* Full attention forward pass for one Qwen3 layer. Implements GQA (Grouped
 * Query Attention): 32 Q heads share 8 KV heads (4:1 ratio for 4B model).
 * Pipeline: Q/K/V projections -> per-head RMSNorm on Q and K -> RoPE ->
 * scaled dot-product attention with causal + padding mask -> output projection.
 * Each Q head attends to its corresponding KV group (h / heads_per_kv). */
static void qwen3_attention_forward(qwen3_model_t *model, qwen3_layer_t *layer,
                                    int seq_len, const int *attention_mask) {
    int num_heads = model->num_heads;
    int num_kv_heads = model->num_kv_heads;
    int head_dim = model->head_dim;
    int hidden = model->hidden_size;
    int kv_dim = num_kv_heads * head_dim;
    int q_dim = num_heads * head_dim;
    float scale = 1.0f / sqrtf((float)head_dim);

    int key_len = seq_len;
#ifndef USE_METAL
    /* Every query still needs an output. Skip trailing keys and values that
     * the padding mask excludes. Keep the original all-masked-row behavior
     * for masks whose first token is masked. */
    if (key_len > 1 && attention_mask && attention_mask[0]) {
        while (key_len > 1 && !attention_mask[key_len - 1]) key_len--;
    }
#endif

    /* Q, K, V projections */
    qwen3_project(model, model->q_buf, model->norm_buf, &layer->attn.q_proj,
                  seq_len, hidden, q_dim);
    qwen3_project(model, model->k_buf, model->norm_buf, &layer->attn.k_proj,
                  key_len, hidden, kv_dim);
    qwen3_project(model, model->v_buf, model->norm_buf, &layer->attn.v_proj,
                  key_len, hidden, kv_dim);

    /* Q/K RMS normalization (per-head) */
    qwen3_head_rms_norm(model->q_buf, model->q_buf, layer->attn.q_norm_weight,
                        seq_len, num_heads, head_dim, QWEN3_RMS_NORM_EPS);
    qwen3_head_rms_norm(model->k_buf, model->k_buf, layer->attn.k_norm_weight,
                        key_len, num_kv_heads, head_dim, QWEN3_RMS_NORM_EPS);

    /* Apply RoPE */
    apply_rope(model->q_buf, model->k_buf, model->rope_cos, model->rope_sin,
               seq_len, key_len, num_heads, num_kv_heads, head_dim);

#ifdef USE_METAL
    /* Try GPU-accelerated causal attention for all heads in parallel.
     * The GPU kernel uses both causal masking and attention mask.
     * This ensures exact parity with CPU implementation. */
    if (iris_metal_available()) {
        if (iris_metal_causal_attention(model->attn_out,
                                         model->q_buf, model->k_buf, model->v_buf,
                                         attention_mask,
                                         seq_len, num_heads, num_kv_heads,
                                         head_dim, scale)) {
            /* GPU attention succeeded - skip to output projection */
            goto output_proj;
        }
    }
#endif

    /* CPU fallback: compute attention for each head with GQA
     * Use BLAS for Q@K^T and scores@V matrix multiplications */
    {
        int heads_per_kv = num_heads / num_kv_heads;

        for (int h = 0; h < num_heads; h++) {
            int kv_h = h / heads_per_kv;  /* Which KV head to use */
            float *scores = model->attn_scores + (size_t)h * seq_len * key_len;

            /* Q accessed directly with strided lda (avoids copy)
             * Q[s,d] = q_buf[s * q_dim + h * head_dim + d] */
            const float *q_strided = model->q_buf + h * head_dim;

            /* K accessed directly with strided lda + CblasTrans (avoids transpose)
             * K[s,d] = k_buf[s * kv_dim + kv_h * head_dim + d] */
            const float *k_strided = model->k_buf + kv_h * head_dim;

            /* scores = scale * Q @ K^T using strided BLAS */
#ifdef USE_BLAS
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                        seq_len, key_len, head_dim,
                        scale, q_strided, q_dim, k_strided, kv_dim,
                        0.0f, scores, key_len);
#else
            /* Fallback: naive matmul */
            for (int i = 0; i < seq_len; i++) {
                for (int j = 0; j < key_len; j++) {
                    float dot = 0.0f;
                    for (int d = 0; d < head_dim; d++) {
                        dot += q_strided[i * q_dim + d] * k_strided[j * kv_dim + d];
                    }
                    scores[i * key_len + j] = dot * scale;
                }
            }
#endif

            /* Apply causal mask and attention mask, then softmax */
            for (int i = 0; i < seq_len; i++) {
                for (int j = 0; j < key_len; j++) {
                    if (j > i) {
                        scores[i * key_len + j] = -1e9f;
                    }
                    if (attention_mask && attention_mask[j] == 0) {
                        scores[i * key_len + j] = -1e9f;
                    }
                }
                qwen3_softmax(scores + i * key_len, key_len);
            }

            /* V can be accessed directly with strided lda (avoids copy)
             * V[s,d] = v_buf[s * kv_dim + kv_h * head_dim + d] */
            const float *v_strided = model->v_buf + kv_h * head_dim;

            /* Output can be written directly with strided ldc (avoids copy)
             * out[s,d] = attn_out[s * q_dim + h * head_dim + d] */
            float *out_strided = model->attn_out + h * head_dim;

            /* out = scores @ V using strided BLAS (avoids V copy and output copy)
             * scores: [seq_len, key_len], V: [key_len, head_dim] with ldb=kv_dim */
#ifdef USE_BLAS
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                        seq_len, head_dim, key_len,
                        1.0f, scores, key_len, v_strided, kv_dim,
                        0.0f, out_strided, q_dim);
#else
            for (int i = 0; i < seq_len; i++) {
                for (int d = 0; d < head_dim; d++) {
                    float sum = 0.0f;
                    for (int j = 0; j < key_len; j++) {
                        sum += scores[i * key_len + j] * v_strided[j * kv_dim + d];
                    }
                    out_strided[i * q_dim + d] = sum;
                }
            }
#endif
        }
    }

    /* Work buffers are pre-allocated in model, no free needed */

#ifdef USE_METAL
output_proj:
#endif
    /* Output projection */
    qwen3_project(model, model->hidden_state, model->attn_out, &layer->attn.o_proj,
                  seq_len, q_dim, hidden);
}

/* ========================================================================
 * MLP (SwiGLU)
 * ======================================================================== */

/* SwiGLU MLP: gate = W_gate @ x, up = W_up @ x, out = W_down @ (silu(gate) * up).
 * The gated activation lets the network learn which features to pass through:
 * silu(gate) acts as a learned soft switch on the up-projected features. */
static void qwen3_mlp_forward(qwen3_model_t *model, qwen3_layer_t *layer, int seq_len) {
    int hidden = model->hidden_size;
    int intermediate = model->intermediate_size;

    /* Gate and Up projections */
    qwen3_project(model, model->mlp_gate, model->norm_buf, &layer->mlp.gate_proj,
                  seq_len, hidden, intermediate);
    qwen3_project(model, model->mlp_up, model->norm_buf, &layer->mlp.up_proj,
                  seq_len, hidden, intermediate);

    /* SwiGLU: silu(gate) * up - fused for better performance */
    iris_silu_mul(model->mlp_gate, model->mlp_up, seq_len * intermediate);

    /* Down projection */
    qwen3_project(model, model->mlp_out, model->mlp_gate, &layer->mlp.down_proj,
                  seq_len, intermediate, hidden);
}

/* ========================================================================
 * Transformer Layer
 * ======================================================================== */

/* One Qwen3 transformer layer (pre-norm architecture):
 * RMSNorm -> self-attention -> residual add -> RMSNorm -> SwiGLU MLP ->
 * residual add. Pre-norm (normalizing before each sub-layer rather than
 * after) improves training stability and is standard in modern LLMs. */
static void qwen3_layer_forward(qwen3_model_t *model, qwen3_layer_t *layer,
                                int seq_len, const int *attention_mask) {
    int hidden = model->hidden_size;

    /* Save residual */
    memcpy(model->residual, model->hidden_state, seq_len * hidden * sizeof(float));

    /* Pre-attention LayerNorm */
    qwen3_rms_norm(model->norm_buf, model->hidden_state, layer->input_layernorm_weight,
                   seq_len, hidden, QWEN3_RMS_NORM_EPS);

    /* Self-attention */
    qwen3_attention_forward(model, layer, seq_len, attention_mask);

    /* Residual connection */
    for (int i = 0; i < seq_len * hidden; i++) {
        model->hidden_state[i] += model->residual[i];
    }

    /* Save residual */
    memcpy(model->residual, model->hidden_state, seq_len * hidden * sizeof(float));

    /* Pre-MLP LayerNorm */
    qwen3_rms_norm(model->norm_buf, model->hidden_state, layer->post_attention_layernorm_weight,
                   seq_len, hidden, QWEN3_RMS_NORM_EPS);

    /* MLP */
    qwen3_mlp_forward(model, layer, seq_len);

    /* Residual connection */
    for (int i = 0; i < seq_len * hidden; i++) {
        model->hidden_state[i] = model->residual[i] + model->mlp_out[i];
    }
}

#ifdef USE_METAL
/* ========================================================================
 * BF16 GPU-Accelerated Layer Forward
 * Uses GPU for linear layers, keeps attention/norm on CPU for simplicity.
 * ======================================================================== */

/* Helper to convert f32 array to bf16 GPU tensor */
static iris_gpu_tensor_t f32_to_bf16_tensor(const float *data, int n) {
    iris_gpu_tensor_t f32_tensor = iris_gpu_tensor_create(data, n);
    if (!f32_tensor) return NULL;
    iris_gpu_tensor_t bf16_tensor = iris_gpu_tensor_f32_to_bf16(f32_tensor);
    iris_gpu_tensor_free(f32_tensor);
    return bf16_tensor;
}

/* Helper to read bf16 GPU tensor back to f32 array */
static void bf16_tensor_to_f32(iris_gpu_tensor_t bf16_tensor, float *out) {
    iris_gpu_tensor_t f32_tensor = iris_gpu_tensor_bf16_to_f32(bf16_tensor);
    if (f32_tensor) {
        iris_gpu_tensor_read(f32_tensor, out);
        iris_gpu_tensor_free(f32_tensor);
    }
}

/* Convert bf16 value to f32 */
static inline float bf16_to_f32_val(uint16_t bf16) {
    uint32_t f32_bits = ((uint32_t)bf16) << 16;
    float result;
    memcpy(&result, &f32_bits, sizeof(float));
    return result;
}

/* Helper to create bf16 GPU tensor from bf16 CPU data (for small tensors like norm weights) */
static iris_gpu_tensor_t bf16_ptr_to_bf16_tensor(const uint16_t *bf16_data, int n) {
    /* Convert bf16->f32 on CPU, then f32->bf16 on GPU */
    float *f32_tmp = malloc(n * sizeof(float));
    if (!f32_tmp) return NULL;
    for (int i = 0; i < n; i++) {
        f32_tmp[i] = bf16_to_f32_val(bf16_data[i]);
    }
    iris_gpu_tensor_t result = f32_to_bf16_tensor(f32_tmp, n);
    free(f32_tmp);
    return result;
}

/* GPU-accelerated MLP using bf16 weights */
static void qwen3_mlp_forward_bf16(qwen3_model_t *model, qwen3_layer_t *layer, int seq_len) {
    int hidden = model->hidden_size;
    int intermediate = model->intermediate_size;
    int n = seq_len * intermediate;

    /* Convert input to bf16 tensor on GPU */
    iris_gpu_tensor_t x = f32_to_bf16_tensor(model->norm_buf, seq_len * hidden);
    if (!x) {
        qwen3_mlp_forward(model, layer, seq_len);
        return;
    }

    /* Gate and Up projections on GPU */
    iris_gpu_tensor_t gate = iris_gpu_linear_bf16_native(x, layer->mlp.gate_proj.bf16,
                                                          seq_len, hidden, intermediate);
    iris_gpu_tensor_t up = iris_gpu_linear_bf16_native(x, layer->mlp.up_proj.bf16,
                                                        seq_len, hidden, intermediate);
    iris_gpu_tensor_free(x);

    if (!gate || !up) {
        if (gate) iris_gpu_tensor_free(gate);
        if (up) iris_gpu_tensor_free(up);
        qwen3_mlp_forward(model, layer, seq_len);
        return;
    }

    /* SwiGLU: silu(gate) * up on GPU */
    iris_gpu_silu_mul_bf16(gate, up, n);
    iris_gpu_tensor_free(up);

    /* Down projection on GPU */
    iris_gpu_tensor_t out = iris_gpu_linear_bf16_native(gate, layer->mlp.down_proj.bf16,
                                                         seq_len, intermediate, hidden);
    iris_gpu_tensor_free(gate);

    if (!out) {
        qwen3_mlp_forward(model, layer, seq_len);
        return;
    }

    /* Read result back to CPU */
    bf16_tensor_to_f32(out, model->mlp_out);
    iris_gpu_tensor_free(out);
}

/* GPU-accelerated attention using bf16 weights for projections */
static void qwen3_attention_forward_bf16(qwen3_model_t *model, qwen3_layer_t *layer,
                                          int seq_len, const int *attention_mask) {
    int num_heads = model->num_heads;
    int num_kv_heads = model->num_kv_heads;
    int head_dim = model->head_dim;
    int hidden = model->hidden_size;
    int kv_dim = num_kv_heads * head_dim;
    int q_dim = num_heads * head_dim;
    float scale = 1.0f / sqrtf((float)head_dim);

    /* Convert input to bf16 tensor */
    iris_gpu_tensor_t x = f32_to_bf16_tensor(model->norm_buf, seq_len * hidden);
    if (!x) {
        qwen3_attention_forward(model, layer, seq_len, attention_mask);
        return;
    }

    /* Q, K, V projections on GPU */
    iris_gpu_tensor_t q = iris_gpu_linear_bf16_native(x, layer->attn.q_proj.bf16,
                                                       seq_len, hidden, q_dim);
    iris_gpu_tensor_t k = iris_gpu_linear_bf16_native(x, layer->attn.k_proj.bf16,
                                                       seq_len, hidden, kv_dim);
    iris_gpu_tensor_t v = iris_gpu_linear_bf16_native(x, layer->attn.v_proj.bf16,
                                                       seq_len, hidden, kv_dim);
    iris_gpu_tensor_free(x);

    if (!q || !k || !v) {
        if (q) iris_gpu_tensor_free(q);
        if (k) iris_gpu_tensor_free(k);
        if (v) iris_gpu_tensor_free(v);
        qwen3_attention_forward(model, layer, seq_len, attention_mask);
        return;
    }

    /* Try full bf16 pipeline: Q/K norm, RoPE, and attention all on GPU */
    iris_gpu_tensor_t attn_out = iris_gpu_tensor_alloc_f16(seq_len * q_dim);
    if (attn_out && layer->attn.q_norm_weight_bf16 && layer->attn.k_norm_weight_bf16) {
        /* Get bf16 weight tensors for Q/K norm */
        iris_gpu_tensor_t q_norm_w = bf16_ptr_to_bf16_tensor(layer->attn.q_norm_weight_bf16, head_dim);
        iris_gpu_tensor_t k_norm_w = bf16_ptr_to_bf16_tensor(layer->attn.k_norm_weight_bf16, head_dim);

        if (q_norm_w && k_norm_w) {

            /* Q/K RMS normalization on GPU - separate calls for GQA (different head counts) */
            int q_norm_ok = iris_gpu_head_rms_norm_bf16(q, q_norm_w, seq_len, num_heads, head_dim, QWEN3_RMS_NORM_EPS);
            int k_norm_ok = iris_gpu_head_rms_norm_bf16(k, k_norm_w, seq_len, num_kv_heads, head_dim, QWEN3_RMS_NORM_EPS);

            iris_gpu_tensor_free(q_norm_w);
            iris_gpu_tensor_free(k_norm_w);

            if (q_norm_ok && k_norm_ok) {
                /* Apply RoPE - GPU bf16 */
                iris_gpu_rope_text_bf16(q, k, model->rope_cos, model->rope_sin,
                                         seq_len, num_heads, num_kv_heads, head_dim);

                /* GPU causal attention (bf16) */
                if (iris_gpu_causal_attention_bf16(attn_out, q, k, v, attention_mask,
                                                    seq_len, num_heads, num_kv_heads,
                                                    head_dim, scale)) {
                    iris_gpu_tensor_free(q);
                    iris_gpu_tensor_free(k);
                    iris_gpu_tensor_free(v);

                    /* Output projection on GPU - input already bf16 */
                    iris_gpu_tensor_t out = iris_gpu_linear_bf16_native(attn_out, layer->attn.o_proj.bf16,
                                                                         seq_len, q_dim, hidden);
                    iris_gpu_tensor_free(attn_out);

                    if (out) {
                        bf16_tensor_to_f32(out, model->hidden_state);
                        iris_gpu_tensor_free(out);
                        return;  /* Success - full bf16 pipeline */
                    }
                }
            }
        } else {
            /* q_norm_w or k_norm_w allocation failed */
            if (q_norm_w) iris_gpu_tensor_free(q_norm_w);
            if (k_norm_w) iris_gpu_tensor_free(k_norm_w);
        }
        /* GPU bf16 path failed - free everything and use full CPU fallback */
        iris_gpu_tensor_free(q);
        iris_gpu_tensor_free(k);
        iris_gpu_tensor_free(v);
        iris_gpu_tensor_free(attn_out);
        qwen3_attention_forward(model, layer, seq_len, attention_mask);
        return;
    }

    /* Fallback: No attn_out or no bf16 norm weights - use CPU path */
    if (attn_out) iris_gpu_tensor_free(attn_out);
    bf16_tensor_to_f32(q, model->q_buf);
    bf16_tensor_to_f32(k, model->k_buf);
    bf16_tensor_to_f32(v, model->v_buf);
    iris_gpu_tensor_free(q);
    iris_gpu_tensor_free(k);
    iris_gpu_tensor_free(v);

    /* Q/K RMS normalization (per-head) - CPU */
    qwen3_head_rms_norm(model->q_buf, model->q_buf, layer->attn.q_norm_weight,
                        seq_len, num_heads, head_dim, QWEN3_RMS_NORM_EPS);
    qwen3_head_rms_norm(model->k_buf, model->k_buf, layer->attn.k_norm_weight,
                        seq_len, num_kv_heads, head_dim, QWEN3_RMS_NORM_EPS);

    /* Apply RoPE - CPU */
    apply_rope(model->q_buf, model->k_buf, model->rope_cos, model->rope_sin,
               seq_len, seq_len, num_heads, num_kv_heads, head_dim);

    /* GPU causal attention (f32) */
    if (!iris_metal_causal_attention(model->attn_out,
                                      model->q_buf, model->k_buf, model->v_buf,
                                      attention_mask,
                                      seq_len, num_heads, num_kv_heads,
                                      head_dim, scale)) {
        qwen3_attention_forward(model, layer, seq_len, attention_mask);
        return;
    }

    /* Output projection on GPU */
    iris_gpu_tensor_t attn = f32_to_bf16_tensor(model->attn_out, seq_len * q_dim);
    if (!attn) {
        qwen3_linear(model->hidden_state, model->attn_out, layer->attn.o_proj.f32,
                     seq_len, q_dim, hidden);
        return;
    }

    iris_gpu_tensor_t out = iris_gpu_linear_bf16_native(attn, layer->attn.o_proj.bf16,
                                                         seq_len, q_dim, hidden);
    iris_gpu_tensor_free(attn);

    if (!out) {
        qwen3_linear(model->hidden_state, model->attn_out, layer->attn.o_proj.f32,
                     seq_len, q_dim, hidden);
        return;
    }

    bf16_tensor_to_f32(out, model->hidden_state);
    iris_gpu_tensor_free(out);
}

/* GPU-accelerated layer forward */
static void qwen3_layer_forward_bf16(qwen3_model_t *model, qwen3_layer_t *layer,
                                      int seq_len, const int *attention_mask) {
    int hidden = model->hidden_size;

    /* Check if we have bf16 weights */
    if (!layer->attn.q_proj.bf16 || !layer->mlp.gate_proj.bf16) {
        qwen3_layer_forward(model, layer, seq_len, attention_mask);
        return;
    }

    /* Save residual */
    memcpy(model->residual, model->hidden_state, seq_len * hidden * sizeof(float));

    /* Pre-attention LayerNorm - CPU (GPU conversion overhead not worth it) */
    qwen3_rms_norm(model->norm_buf, model->hidden_state, layer->input_layernorm_weight,
                   seq_len, hidden, QWEN3_RMS_NORM_EPS);

    /* Self-attention with GPU projections */
    qwen3_attention_forward_bf16(model, layer, seq_len, attention_mask);

    /* Residual connection */
    for (int i = 0; i < seq_len * hidden; i++) {
        model->hidden_state[i] += model->residual[i];
    }

    /* Save residual */
    memcpy(model->residual, model->hidden_state, seq_len * hidden * sizeof(float));

    /* Pre-MLP LayerNorm - CPU (GPU conversion overhead not worth it) */
    qwen3_rms_norm(model->norm_buf, model->hidden_state, layer->post_attention_layernorm_weight,
                   seq_len, hidden, QWEN3_RMS_NORM_EPS);

    /* MLP with GPU */
    qwen3_mlp_forward_bf16(model, layer, seq_len);

    /* Residual connection */
    for (int i = 0; i < seq_len * hidden; i++) {
        model->hidden_state[i] = model->residual[i] + model->mlp_out[i];
    }
}

/* ========================================================================
 * Fully GPU-Resident Forward Pass
 *
 * Keeps hidden state on GPU (bf16) across all layers, eliminating the
 * 72 CPU-GPU syncs (2 per layer × 36 layers) of the mixed path above.
 * Only one GPU sync at the end for all 27 needed layers.
 * ======================================================================== */

/* GPU-only attention: bf16 tensor in, bf16 tensor out.
 * Returns O projection output or NULL on failure. */
static iris_gpu_tensor_t qwen3_attention_gpu(qwen3_model_t *model,
                                              qwen3_layer_t *layer,
                                              iris_gpu_tensor_t norm_out,
                                              int seq_len,
                                              const int *attention_mask) {
    int num_heads = model->num_heads;
    int num_kv_heads = model->num_kv_heads;
    int head_dim = model->head_dim;
    int hidden = model->hidden_size;
    int q_dim = num_heads * head_dim;
    int kv_dim = num_kv_heads * head_dim;
    float scale = 1.0f / sqrtf((float)head_dim);

    /* Q, K, V projections (bf16 → bf16) */
    iris_gpu_tensor_t q = iris_gpu_linear_bf16_native(norm_out, layer->attn.q_proj.bf16,
                                                       seq_len, hidden, q_dim);
    iris_gpu_tensor_t k = iris_gpu_linear_bf16_native(norm_out, layer->attn.k_proj.bf16,
                                                       seq_len, hidden, kv_dim);
    iris_gpu_tensor_t v = iris_gpu_linear_bf16_native(norm_out, layer->attn.v_proj.bf16,
                                                       seq_len, hidden, kv_dim);
    if (!q || !k || !v) goto fail_qkv;

    /* Q/K RMS normalization on GPU */
    if (layer->attn.q_norm_weight_bf16 && layer->attn.k_norm_weight_bf16) {
        iris_gpu_tensor_t q_norm_w = bf16_ptr_to_bf16_tensor(layer->attn.q_norm_weight_bf16, head_dim);
        iris_gpu_tensor_t k_norm_w = bf16_ptr_to_bf16_tensor(layer->attn.k_norm_weight_bf16, head_dim);
        if (!q_norm_w || !k_norm_w) {
            if (q_norm_w) iris_gpu_tensor_free(q_norm_w);
            if (k_norm_w) iris_gpu_tensor_free(k_norm_w);
            goto fail_qkv;
        }
        iris_gpu_head_rms_norm_bf16(q, q_norm_w, seq_len, num_heads, head_dim, QWEN3_RMS_NORM_EPS);
        iris_gpu_head_rms_norm_bf16(k, k_norm_w, seq_len, num_kv_heads, head_dim, QWEN3_RMS_NORM_EPS);
        iris_gpu_tensor_free(q_norm_w);
        iris_gpu_tensor_free(k_norm_w);
    }

    /* RoPE */
    iris_gpu_rope_text_bf16(q, k, model->rope_cos, model->rope_sin,
                             seq_len, num_heads, num_kv_heads, head_dim);

    /* Causal attention */
    iris_gpu_tensor_t attn_out = iris_gpu_tensor_alloc_f16(seq_len * q_dim);
    if (!attn_out) goto fail_qkv;
    if (!iris_gpu_causal_attention_bf16(attn_out, q, k, v, attention_mask,
                                        seq_len, num_heads, num_kv_heads,
                                        head_dim, scale)) {
        iris_gpu_tensor_free(attn_out);
        goto fail_qkv;
    }
    iris_gpu_tensor_free(q);
    iris_gpu_tensor_free(k);
    iris_gpu_tensor_free(v);

    /* O projection */
    iris_gpu_tensor_t out = iris_gpu_linear_bf16_native(attn_out, layer->attn.o_proj.bf16,
                                                         seq_len, q_dim, hidden);
    iris_gpu_tensor_free(attn_out);
    return out;

fail_qkv:
    if (q) iris_gpu_tensor_free(q);
    if (k) iris_gpu_tensor_free(k);
    if (v) iris_gpu_tensor_free(v);
    return NULL;
}

/* GPU-only MLP: bf16 tensor in, bf16 tensor out.
 * Returns down projection output or NULL on failure. */
static iris_gpu_tensor_t qwen3_mlp_gpu(qwen3_model_t *model, qwen3_layer_t *layer,
                                         iris_gpu_tensor_t norm_out,
                                         int seq_len) {
    int hidden = model->hidden_size;
    int intermediate = model->intermediate_size;

    iris_gpu_tensor_t gate = iris_gpu_linear_bf16_native(norm_out, layer->mlp.gate_proj.bf16,
                                                          seq_len, hidden, intermediate);
    iris_gpu_tensor_t up = iris_gpu_linear_bf16_native(norm_out, layer->mlp.up_proj.bf16,
                                                        seq_len, hidden, intermediate);
    if (!gate || !up) {
        if (gate) iris_gpu_tensor_free(gate);
        if (up) iris_gpu_tensor_free(up);
        return NULL;
    }

    iris_gpu_silu_mul_bf16(gate, up, seq_len * intermediate);
    iris_gpu_tensor_free(up);

    iris_gpu_tensor_t out = iris_gpu_linear_bf16_native(gate, layer->mlp.down_proj.bf16,
                                                         seq_len, intermediate, hidden);
    iris_gpu_tensor_free(gate);
    return out;
}

/* Fully GPU-resident forward pass.
 * hidden_state must already be set (from embedding lookup).
 * Processes layers up to the last extracted one and fills
 * model->layer_outputs[] with the outputs of the extracted layers.
 * Returns 1 on success, 0 on failure. */
/* Fully GPU-resident Qwen3 forward pass. Key optimization: keeps all hidden
 * states on GPU (bf16) across all layers, only reading back the extracted
 * layer outputs at the end. This reduces ~72 CPU-GPU round-trips (2 per
 * layer x 36 layers) down to a single GPU sync. Layer weights are still
 * loaded from mmap on demand and freed after each layer. */
static int qwen3_forward_gpu(qwen3_model_t *model, int seq_len, const int *attention_mask) {
    int hidden = model->hidden_size;
    int out_layers[QWEN3_MAX_OUTPUT_LAYERS];
    int num_saved = qwen3_output_layers(model, out_layers);
    int last_layer = out_layers[num_saved - 1];

    /* Upload hidden state to GPU as bf16 */
    iris_gpu_batch_begin();
    iris_gpu_tensor_t hidden_gpu = f32_to_bf16_tensor(model->hidden_state, seq_len * hidden);
    if (!hidden_gpu) {
        iris_gpu_batch_end();
        return 0;
    }

    /* Allocate tensors for saved layer outputs */
    iris_gpu_tensor_t saved[QWEN3_MAX_OUTPUT_LAYERS] = {NULL};
    for (int i = 0; i < num_saved; i++) {
        saved[i] = iris_gpu_tensor_alloc_f16(seq_len * hidden);
        if (!saved[i]) {
            for (int j = 0; j <= i; j++) if (saved[j]) iris_gpu_tensor_free(saved[j]);
            iris_gpu_tensor_free(hidden_gpu);
            iris_gpu_batch_end();
            return 0;
        }
    }

    int ok = 1;

    for (int layer_idx = 0; layer_idx <= last_layer; layer_idx++) {
        qwen3_layer_t *layer = &model->layers[layer_idx];

        /* Load weights on demand (mmap mode) */
        if (model->use_mmap) {
            if (load_layer_weights_small_f32(layer, model->sf_files, model->num_sf_files, model->prefix, layer_idx) != 0) {
                ok = 0; break;
            }
            load_layer_weights_bf16(layer, model->sf_files, model->num_sf_files, model->prefix, layer_idx);
        }

        if (!layer->attn.q_proj.bf16 || !layer->mlp.gate_proj.bf16) {
            ok = 0; break;
        }

        /* Input RMS norm */
        iris_gpu_tensor_t norm_w = f32_to_bf16_tensor(layer->input_layernorm_weight, hidden);
        iris_gpu_tensor_t norm_out = iris_gpu_tensor_alloc_f16(seq_len * hidden);
        if (!norm_w || !norm_out) {
            if (norm_w) iris_gpu_tensor_free(norm_w);
            if (norm_out) iris_gpu_tensor_free(norm_out);
            ok = 0; break;
        }
        iris_gpu_rms_norm_bf16(norm_out, hidden_gpu, norm_w, seq_len, hidden, QWEN3_RMS_NORM_EPS);
        iris_gpu_tensor_free(norm_w);

        /* Attention */
        iris_gpu_tensor_t attn_out = qwen3_attention_gpu(model, layer, norm_out, seq_len, attention_mask);
        iris_gpu_tensor_free(norm_out);
        if (!attn_out) { ok = 0; break; }

        /* Residual: hidden += attn_out */
        iris_gpu_add_bf16(hidden_gpu, hidden_gpu, attn_out, seq_len * hidden);
        iris_gpu_tensor_free(attn_out);

        /* Post-attention RMS norm */
        iris_gpu_tensor_t post_norm_w = f32_to_bf16_tensor(layer->post_attention_layernorm_weight, hidden);
        norm_out = iris_gpu_tensor_alloc_f16(seq_len * hidden);
        if (!post_norm_w || !norm_out) {
            if (post_norm_w) iris_gpu_tensor_free(post_norm_w);
            if (norm_out) iris_gpu_tensor_free(norm_out);
            ok = 0; break;
        }
        iris_gpu_rms_norm_bf16(norm_out, hidden_gpu, post_norm_w, seq_len, hidden, QWEN3_RMS_NORM_EPS);
        iris_gpu_tensor_free(post_norm_w);

        /* MLP */
        iris_gpu_tensor_t mlp_out = qwen3_mlp_gpu(model, layer, norm_out, seq_len);
        iris_gpu_tensor_free(norm_out);
        if (!mlp_out) { ok = 0; break; }

        /* Residual: hidden += mlp_out */
        iris_gpu_add_bf16(hidden_gpu, hidden_gpu, mlp_out, seq_len * hidden);
        iris_gpu_tensor_free(mlp_out);

        /* Free layer weights (mmap mode) */
        if (model->use_mmap) {
            free_layer_weights(layer);
        }

        /* Save output at extraction layers (GPU blit copy) */
        for (int i = 0; i < num_saved; i++)
            if (layer_idx == out_layers[i])
                iris_gpu_copy_bf16(saved[i], hidden_gpu, seq_len * hidden);

        if (iris_text_progress_callback)
            iris_text_progress_callback(layer_idx, model->num_layers);
    }

    if (!ok) {
        iris_gpu_batch_end();
        for (int i = 0; i < num_saved; i++) if (saved[i]) iris_gpu_tensor_free(saved[i]);
        iris_gpu_tensor_free(hidden_gpu);
        return 0;
    }

    /* Convert saved bf16 → f32 on GPU (still within batch) */
    iris_gpu_tensor_t saved_f32[QWEN3_MAX_OUTPUT_LAYERS] = {NULL};
    for (int i = 0; i < num_saved; i++)
        saved_f32[i] = iris_gpu_tensor_bf16_to_f32(saved[i]);

    /* Execute everything in one GPU sync */
    iris_gpu_batch_end();

    /* Signal full completion for progress display */
    if (iris_text_progress_callback)
        iris_text_progress_callback(model->num_layers - 1, model->num_layers);

    /* Read f32 results to CPU */
    int read_ok = 1;
    for (int i = 0; i < num_saved; i++) {
        if (saved_f32[i]) {
            iris_gpu_tensor_read(saved_f32[i], model->layer_outputs[i]);
            iris_gpu_tensor_free(saved_f32[i]);
        } else {
            read_ok = 0;
        }
        iris_gpu_tensor_free(saved[i]);
    }
    iris_gpu_tensor_free(hidden_gpu);

    return read_ok;
}

#endif /* USE_METAL */

/* ========================================================================
 * Forward Pass
 * ======================================================================== */

/* Main Qwen3 forward pass. Runs embedding lookup then processes through
 * transformer layers, saving the hidden states of the layers selected by
 * the extraction mode (see qwen3_output_layers()) and concatenating them
 * -> [seq, n*hidden]. Stops early at the last needed extraction layer to
 * skip unnecessary layers of compute. Tries fully GPU-resident path first,
 * falls back to mixed CPU/GPU or pure CPU. */
float *qwen3_forward(qwen3_model_t *model, const int *input_ids,
                     const int *attention_mask, int seq_len) {
    int hidden = model->hidden_size;
    int out_layers[QWEN3_MAX_OUTPUT_LAYERS];
    int num_out = qwen3_output_layers(model, out_layers);
    int last_layer = out_layers[num_out - 1];
    float *output;

    if (seq_len > model->max_seq_len) return NULL;
    if (last_layer < 0 || last_layer >= model->num_layers) {
        fprintf(stderr, "Qwen3: extraction requires layer %d, encoder has %d layers\n",
                last_layer, model->num_layers);
        return NULL;
    }
    qwen3_set_rope_positions(model, attention_mask, seq_len);

    /* Embedding lookup */
    for (int s = 0; s < seq_len; s++) {
        int token_id = input_ids[s];
        if (token_id >= 0 && token_id < model->vocab_size) {
            const void *row = model->embed_tokens + token_id * model->embed_stride;
            float *dst = model->hidden_state + s * hidden;
            if (model->embed_scales) {
                const int8_t *values = row;
                float scale = model->embed_scales[token_id];
                for (int j = 0; j < hidden; j++) dst[j] = values[j] * scale;
            } else if (safetensors_copy_f32(dst, row, model->embed_dtype, hidden) != 0) {
                return NULL;
            }
        } else {
            /* Unknown token - use zeros */
            memset(model->hidden_state + s * hidden, 0, hidden * sizeof(float));
        }
    }

    /* Run through transformer layers */
#ifdef QWEN3_DEV
    /* CUDA / ROCm: whole forward pass on the GPU, weights from the mmap */
    if (model->use_mmap && (model->int8_scratch ? iris_dev_compact_available() : iris_dev_available())) {
        if (qwen3_forward_dev(model, seq_len, attention_mask, out_layers, num_out))
            goto concatenate;
    } else if (model->dev) {
        qwen3_dev_free(model);
    }
#endif
#ifdef USE_METAL
    /* Try fully GPU-resident path: 1 sync instead of 72, skips unneeded layers */
    if (model->use_bf16 && iris_metal_available() && seq_len <= 512) {
        if (qwen3_forward_gpu(model, seq_len, attention_mask))
            goto concatenate;
        /* GPU path failed, fall through to mixed CPU/GPU path.
         * hidden_state is unmodified (GPU worked on a copy). */
    }

    /* Start batch mode to reduce GPU sync overhead between layers */
    int batch_mode = model->use_bf16 && iris_metal_available();
    if (batch_mode) {
        iris_gpu_batch_begin();
    }
#endif

    int load_on_demand = model->use_mmap && !model->int8_scratch;
    model->grouped_calls = 0;
    int map_bf16 = 0;
#ifdef IRIS_CUDA_UNIFIED
    map_bf16 = load_on_demand && iris_cuda_offload_available();
    if (iris_verbose)
        fprintf(stderr, "Qwen3: %s (%s)\n", iris_cuda_offload_available() ? "hybrid CUDA" : "CPU",
                model->int8_scratch ? "INT8" : map_bf16 ? "BF16" : "FP32");
#endif

    for (int layer_idx = 0; layer_idx <= last_layer; layer_idx++) {
        if (load_on_demand) {
#ifdef USE_METAL
            if (model->use_bf16) {
                /* Load only small f32 weights (layer norms) + bf16 projection weights */
                if (load_layer_weights_small_f32(&model->layers[layer_idx], model->sf_files, model->num_sf_files, model->prefix, layer_idx) != 0) {
                    fprintf(stderr, "Failed to load layer %d small weights\n", layer_idx);
#ifdef USE_METAL
                    if (batch_mode) iris_gpu_batch_end();
#endif
                    return NULL;
                }
                load_layer_weights_bf16(&model->layers[layer_idx], model->sf_files, model->num_sf_files, model->prefix, layer_idx);
            } else
#endif
            {
                if (load_layer_weights(model, layer_idx, map_bf16) != 0) {
                    free_layer_weights(&model->layers[layer_idx]);
                    fprintf(stderr, "Failed to load layer %d weights\n", layer_idx);
                    return NULL;
                }
            }
        }

#ifdef USE_METAL
        if (model->use_bf16 && iris_metal_available()) {
            qwen3_layer_forward_bf16(model, &model->layers[layer_idx], seq_len, attention_mask);
        } else
#endif
        {
            qwen3_layer_forward(model, &model->layers[layer_idx], seq_len, attention_mask);
        }

        if (load_on_demand) {
            free_layer_weights(&model->layers[layer_idx]);
        }

        /* Save output at extraction layers */
        for (int i = 0; i < num_out; i++)
            if (layer_idx == out_layers[i])
                memcpy(model->layer_outputs[i], model->hidden_state, seq_len * hidden * sizeof(float));

        /* Progress callback */
        if (iris_text_progress_callback)
            iris_text_progress_callback(layer_idx, model->num_layers);
    }

#ifdef USE_METAL
    /* End batch mode */
    if (batch_mode) {
        iris_gpu_batch_end();
    }
#endif

    if (iris_verbose && model->grouped_calls)
        fprintf(stderr, "Qwen3: %d CPU %s projections\n", model->grouped_calls, iris_cpu_int8_name());

    /* Build output embeddings */
#if defined(USE_METAL) || defined(QWEN3_DEV)
concatenate: (void)0; /* label needs a statement; can't precede a declaration in C */
#endif
    int text_dim = num_out * hidden;
    output = malloc((size_t)seq_len * text_dim * sizeof(float));
    if (!output) return NULL;

    /* Concatenate the extracted layers along the feature axis */
    for (int s = 0; s < seq_len; s++) {
        for (int i = 0; i < num_out; i++) {
            memcpy(output + (size_t)s * text_dim + i * hidden,
                   model->layer_outputs[i] + (size_t)s * hidden,
                   hidden * sizeof(float));
        }
    }

    return output;
}

/* ========================================================================
 * Model Loading
 * ======================================================================== */

/* Helper to load a tensor from safetensors files */
static float *load_tensor(safetensors_file_t **files, int num_files, const char *name) {
    for (int f = 0; f < num_files; f++) {
        const safetensor_t *t = safetensors_find(files[f], name);
        if (t) {
            return safetensors_get_f32(files[f], t);
        }
    }
    fprintf(stderr, "Error: required tensor not found: %s\n", name);
    return NULL;
}

#if defined(USE_METAL) || defined(QWEN3_DEV) || defined(IRIS_CUDA_UNIFIED)
/* Helper to load bf16 tensor directly (zero-copy from mmap region) */
static uint16_t *load_tensor_bf16(safetensors_file_t **files, int num_files, const char *name) {
    for (int f = 0; f < num_files; f++) {
        const safetensor_t *t = safetensors_find(files[f], name);
        if (t && safetensor_is_bf16(t)) {
            return safetensors_get_bf16_direct(files[f], t);
        }
    }
    return NULL;  /* Not found or not bf16 - fall back to f32 */
}
#endif

#ifdef USE_METAL

/* Load only small f32 weights for bf16 path (layer norms and q/k norms) */
static int load_layer_weights_small_f32(qwen3_layer_t *layer, safetensors_file_t **files,
                                        int num_files, const char *prefix, int layer_idx) {
    char name[256];

    /* Input layernorm */
    snprintf(name, sizeof(name), "%slayers.%d.input_layernorm.weight", prefix, layer_idx);
    layer->input_layernorm_weight = load_tensor(files, num_files, name);

    /* Post-attention layernorm */
    snprintf(name, sizeof(name), "%slayers.%d.post_attention_layernorm.weight", prefix, layer_idx);
    layer->post_attention_layernorm_weight = load_tensor(files, num_files, name);

    /* Q/K norm */
    snprintf(name, sizeof(name), "%slayers.%d.self_attn.q_norm.weight", prefix, layer_idx);
    layer->attn.q_norm_weight = load_tensor(files, num_files, name);

    snprintf(name, sizeof(name), "%slayers.%d.self_attn.k_norm.weight", prefix, layer_idx);
    layer->attn.k_norm_weight = load_tensor(files, num_files, name);

    return (layer->input_layernorm_weight && layer->post_attention_layernorm_weight &&
            layer->attn.q_norm_weight && layer->attn.k_norm_weight) ? 0 : -1;
}
#endif

static int load_projection(qwen3_model_t *model, const char *name, int map_bf16,
                           qwen3_projection_t *weight, int in, int out) {
    if (model->int8_scratch) {
        if (safetensors_read_int8(model->sf_files[0], name, in, out,
                                  &weight->int8, &weight->scales)) return 1;
        fprintf(stderr, "Invalid Qwen3 INT8 projection or scales: %s\n", name);
        return 0;
    }
#ifdef IRIS_CUDA_UNIFIED
    if (map_bf16) {
        weight->bf16 = load_tensor_bf16(model->sf_files, model->num_sf_files, name);
        if (weight->bf16) return 1;
    }
#else
    (void)map_bf16;
#endif
    weight->f32 = load_tensor(model->sf_files, model->num_sf_files, name);
    return weight->f32 != NULL;
}

static int load_layer_weights(qwen3_model_t *model, int layer_idx, int map_bf16) {
    qwen3_layer_t *layer = &model->layers[layer_idx];
    safetensors_file_t **files = model->sf_files;
    int num_files = model->num_sf_files;
    const char *prefix = model->prefix;
    int hidden = model->hidden_size, intermediate = model->intermediate_size;
    int q_dim = model->num_heads * model->head_dim;
    int kv_dim = model->num_kv_heads * model->head_dim;
    char name[256];

    /* Input layernorm */
    snprintf(name, sizeof(name), "%slayers.%d.input_layernorm.weight", prefix, layer_idx);
    layer->input_layernorm_weight = load_tensor(files, num_files, name);

    /* Post-attention layernorm */
    snprintf(name, sizeof(name), "%slayers.%d.post_attention_layernorm.weight", prefix, layer_idx);
    layer->post_attention_layernorm_weight = load_tensor(files, num_files, name);

    /* Attention weights */
    snprintf(name, sizeof(name), "%slayers.%d.self_attn.q_proj.weight", prefix, layer_idx);
    if (!load_projection(model, name, map_bf16, &layer->attn.q_proj, hidden, q_dim)) return -1;

    snprintf(name, sizeof(name), "%slayers.%d.self_attn.k_proj.weight", prefix, layer_idx);
    if (!load_projection(model, name, map_bf16, &layer->attn.k_proj, hidden, kv_dim)) return -1;

    snprintf(name, sizeof(name), "%slayers.%d.self_attn.v_proj.weight", prefix, layer_idx);
    if (!load_projection(model, name, map_bf16, &layer->attn.v_proj, hidden, kv_dim)) return -1;

    snprintf(name, sizeof(name), "%slayers.%d.self_attn.o_proj.weight", prefix, layer_idx);
    if (!load_projection(model, name, map_bf16, &layer->attn.o_proj, q_dim, hidden)) return -1;

    /* Q/K norm */
    snprintf(name, sizeof(name), "%slayers.%d.self_attn.q_norm.weight", prefix, layer_idx);
    layer->attn.q_norm_weight = load_tensor(files, num_files, name);

    snprintf(name, sizeof(name), "%slayers.%d.self_attn.k_norm.weight", prefix, layer_idx);
    layer->attn.k_norm_weight = load_tensor(files, num_files, name);

    /* MLP weights */
    snprintf(name, sizeof(name), "%slayers.%d.mlp.gate_proj.weight", prefix, layer_idx);
    if (!load_projection(model, name, map_bf16, &layer->mlp.gate_proj, hidden, intermediate)) return -1;

    snprintf(name, sizeof(name), "%slayers.%d.mlp.up_proj.weight", prefix, layer_idx);
    if (!load_projection(model, name, map_bf16, &layer->mlp.up_proj, hidden, intermediate)) return -1;

    snprintf(name, sizeof(name), "%slayers.%d.mlp.down_proj.weight", prefix, layer_idx);
    if (!load_projection(model, name, map_bf16, &layer->mlp.down_proj, intermediate, hidden)) return -1;

    return layer->input_layernorm_weight && layer->post_attention_layernorm_weight &&
           layer->attn.q_norm_weight && layer->attn.k_norm_weight ? 0 : -1;
}

#ifdef USE_METAL
/* Load bf16 weights for a layer (GPU acceleration path).
 * Returns 1 if all bf16 weights loaded successfully, 0 otherwise.
 * bf16 pointers are direct into mmap region - do NOT free them. */
static int load_layer_weights_bf16(qwen3_layer_t *layer, safetensors_file_t **files,
                                    int num_files, const char *prefix, int layer_idx) {
    char name[256];

    /* Attention weights */
    snprintf(name, sizeof(name), "%slayers.%d.self_attn.q_proj.weight", prefix, layer_idx);
    layer->attn.q_proj.bf16 = load_tensor_bf16(files, num_files, name);

    snprintf(name, sizeof(name), "%slayers.%d.self_attn.k_proj.weight", prefix, layer_idx);
    layer->attn.k_proj.bf16 = load_tensor_bf16(files, num_files, name);

    snprintf(name, sizeof(name), "%slayers.%d.self_attn.v_proj.weight", prefix, layer_idx);
    layer->attn.v_proj.bf16 = load_tensor_bf16(files, num_files, name);

    snprintf(name, sizeof(name), "%slayers.%d.self_attn.o_proj.weight", prefix, layer_idx);
    layer->attn.o_proj.bf16 = load_tensor_bf16(files, num_files, name);

    /* Q/K norm weights (small but needed for GPU path) */
    snprintf(name, sizeof(name), "%slayers.%d.self_attn.q_norm.weight", prefix, layer_idx);
    layer->attn.q_norm_weight_bf16 = load_tensor_bf16(files, num_files, name);

    snprintf(name, sizeof(name), "%slayers.%d.self_attn.k_norm.weight", prefix, layer_idx);
    layer->attn.k_norm_weight_bf16 = load_tensor_bf16(files, num_files, name);

    /* MLP weights */
    snprintf(name, sizeof(name), "%slayers.%d.mlp.gate_proj.weight", prefix, layer_idx);
    layer->mlp.gate_proj.bf16 = load_tensor_bf16(files, num_files, name);

    snprintf(name, sizeof(name), "%slayers.%d.mlp.up_proj.weight", prefix, layer_idx);
    layer->mlp.up_proj.bf16 = load_tensor_bf16(files, num_files, name);

    snprintf(name, sizeof(name), "%slayers.%d.mlp.down_proj.weight", prefix, layer_idx);
    layer->mlp.down_proj.bf16 = load_tensor_bf16(files, num_files, name);

    /* Check if all large weights loaded as bf16 */
    return (layer->attn.q_proj.bf16 && layer->attn.k_proj.bf16 &&
            layer->attn.v_proj.bf16 && layer->attn.o_proj.bf16 &&
            layer->mlp.gate_proj.bf16 && layer->mlp.up_proj.bf16 &&
            layer->mlp.down_proj.bf16);
}
#endif

/* Free a single layer's weights (used in mmap streaming mode) */
static void free_layer_weights(qwen3_layer_t *layer) {
    free(layer->input_layernorm_weight);
    free(layer->post_attention_layernorm_weight);
    free(layer->attn.q_proj.f32);
    free(layer->attn.k_proj.f32);
    free(layer->attn.v_proj.f32);
    free(layer->attn.o_proj.f32);
    free(layer->attn.q_norm_weight);
    free(layer->attn.k_norm_weight);
    free(layer->mlp.gate_proj.f32);
    free(layer->mlp.up_proj.f32);
    free(layer->mlp.down_proj.f32);
    /* Note: bf16 pointers are direct to mmap region, don't free them */
    memset(layer, 0, sizeof(*layer));
}

#ifdef QWEN3_DEV
/* ========================================================================
 * GPU Forward (CUDA / ROCm)
 * ======================================================================== */

/* Device copy of one layer, with q/k/v and gate/up fused into one GEMM each. */
typedef struct {
    void *w_qkv;                  /* [q_dim + 2 * kv_dim, hidden] */
    void *w_o;                    /* [hidden, q_dim] */
    void *w_gate_up;              /* [2 * intermediate, hidden] */
    void *w_down;                 /* [hidden, intermediate] */
    float *in_norm, *post_norm;   /* [hidden] */
    float *q_norm, *k_norm;       /* [head_dim] */
} qwen3_dev_layer_t;

struct qwen3_dev {
#ifdef IRIS_CUDA_UNIFIED
    unsigned int cuda_mode_gen;
#endif
    qwen3_dev_layer_t *layers;    /* [num_layers] */
    uint16_t *weight_scratch;     /* NULL for BF16 checkpoints */
    int streaming;
    int num_loaded;               /* layers [0, num_loaded) are uploaded */
    int seq;                      /* activations sized for seq tokens */
    float *x, *out;               /* [seq, hidden] residual stream, sublayer out */
    uint16_t *norm;               /* [seq, hidden] */
    uint16_t *qkv;                /* [seq, q_dim + 2 * kv_dim] */
    uint16_t *attn;               /* [seq, q_dim] */
    uint16_t *gate_up;            /* [seq, 2 * intermediate] */
    uint16_t *act;                /* [seq, intermediate] */
    float *rope_cos, *rope_sin;   /* [seq, head_dim / 2] */
    int *mask;                    /* [seq] */
};

static void *dev_copy(void *reuse, const void *src, size_t bytes) {
    void *d = reuse ? reuse : iris_dev_alloc(bytes);
    if (d) iris_dev_upload(d, src, bytes);
    return d;
}

/* Upload a small tensor (n elements) converted to f32. */
static float *dev_f32_tensor(float *reuse, qwen3_model_t *model, const char *name, size_t n) {
    float *host = load_tensor(model->sf_files, model->num_sf_files, name);
    if (!host) {
        iris_dev_free(reuse);
        return NULL;
    }
    float *d = dev_copy(reuse, host, n * sizeof(float));
    free(host);
    return d;
}

static int qwen3_dev_load_layer(qwen3_model_t *model, qwen3_dev_layer_t *dl, int idx) {
    size_t hidden = model->hidden_size, inter = model->intermediate_size;
    size_t q_dim = (size_t)model->num_heads * model->head_dim;
    size_t kv_dim = (size_t)model->num_kv_heads * model->head_dim;
    if (model->int8_scratch) {
        const qwen3_layer_t *layer = &model->layers[idx];
        const qwen3_attention_t *a = &layer->attn;
        const qwen3_mlp_t *m = &layer->mlp;
        iris_dev_int8_rows qkv[] = {
            {a->q_proj.int8, a->q_proj.scales, q_dim},
            {a->k_proj.int8, a->k_proj.scales, kv_dim},
            {a->v_proj.int8, a->v_proj.scales, kv_dim}
        };
        iris_dev_int8_rows gate_up[] = {
            {m->gate_proj.int8, m->gate_proj.scales, inter},
            {m->up_proj.int8, m->up_proj.scales, inter}
        };
        iris_dev_int8_rows o = {a->o_proj.int8, a->o_proj.scales, hidden};
        iris_dev_int8_rows down = {m->down_proj.int8, m->down_proj.scales, hidden};
        dl->w_qkv = iris_dev_pack_int8(dl->w_qkv, qkv, 3, hidden);
        dl->w_gate_up = iris_dev_pack_int8(dl->w_gate_up, gate_up, 2, hidden);
        dl->w_o = iris_dev_pack_int8(dl->w_o, &o, 1, q_dim);
        dl->w_down = iris_dev_pack_int8(dl->w_down, &down, 1, inter);
        dl->in_norm = dev_copy(dl->in_norm, layer->input_layernorm_weight, hidden * sizeof(float));
        dl->post_norm = dev_copy(dl->post_norm, layer->post_attention_layernorm_weight, hidden * sizeof(float));
        dl->q_norm = dev_copy(dl->q_norm, a->q_norm_weight, model->head_dim * sizeof(float));
        dl->k_norm = dev_copy(dl->k_norm, a->k_norm_weight, model->head_dim * sizeof(float));
        return dl->w_qkv && dl->w_gate_up && dl->w_o && dl->w_down &&
               dl->in_norm && dl->post_norm && dl->q_norm && dl->k_norm;
    }
    const char *names[7] = {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                            "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj",
                            "mlp.down_proj"};
    const uint16_t *w[7];
    char name[256];
    for (int i = 0; i < 7; i++) {
        snprintf(name, sizeof(name), "%slayers.%d.%s.weight", model->prefix, idx, names[i]);
        w[i] = load_tensor_bf16(model->sf_files, model->num_sf_files, name);
        if (!w[i]) return 0;
    }

    size_t es = sizeof(uint16_t);
    if (!dl->w_qkv) dl->w_qkv = iris_dev_alloc((q_dim + 2 * kv_dim) * hidden * es);
    if (dl->w_qkv) {
        iris_dev_upload(dl->w_qkv, w[0], q_dim * hidden * es);
        iris_dev_upload((uint16_t *)dl->w_qkv + q_dim * hidden, w[1], kv_dim * hidden * es);
        iris_dev_upload((uint16_t *)dl->w_qkv + (q_dim + kv_dim) * hidden, w[2], kv_dim * hidden * es);
        iris_dev_convert_bf16(dl->w_qkv, (q_dim + 2 * kv_dim) * hidden);
    }
    if (!dl->w_gate_up) dl->w_gate_up = iris_dev_alloc(2 * inter * hidden * es);
    if (dl->w_gate_up) {
        iris_dev_upload(dl->w_gate_up, w[4], inter * hidden * es);
        iris_dev_upload((uint16_t *)dl->w_gate_up + inter * hidden, w[5], inter * hidden * es);
        iris_dev_convert_bf16(dl->w_gate_up, 2 * inter * hidden);
    }
    dl->w_o = dev_copy(dl->w_o, w[3], hidden * q_dim * sizeof(uint16_t));
    if (dl->w_o) iris_dev_convert_bf16(dl->w_o, hidden * q_dim);
    dl->w_down = dev_copy(dl->w_down, w[6], hidden * inter * sizeof(uint16_t));
    if (dl->w_down) iris_dev_convert_bf16(dl->w_down, hidden * inter);

    snprintf(name, sizeof(name), "%slayers.%d.input_layernorm.weight", model->prefix, idx);
    dl->in_norm = dev_f32_tensor(dl->in_norm, model, name, hidden);
    snprintf(name, sizeof(name), "%slayers.%d.post_attention_layernorm.weight", model->prefix, idx);
    dl->post_norm = dev_f32_tensor(dl->post_norm, model, name, hidden);
    snprintf(name, sizeof(name), "%slayers.%d.self_attn.q_norm.weight", model->prefix, idx);
    dl->q_norm = dev_f32_tensor(dl->q_norm, model, name, model->head_dim);
    snprintf(name, sizeof(name), "%slayers.%d.self_attn.k_norm.weight", model->prefix, idx);
    dl->k_norm = dev_f32_tensor(dl->k_norm, model, name, model->head_dim);
    return dl->w_qkv && dl->w_gate_up && dl->w_o && dl->w_down &&
           dl->in_norm && dl->post_norm && dl->q_norm && dl->k_norm;
}

static void qwen3_dev_free_activations(struct qwen3_dev *d) {
    iris_dev_free(d->x);
    iris_dev_free(d->out);
    iris_dev_free(d->norm);
    iris_dev_free(d->qkv);
    iris_dev_free(d->attn);
    iris_dev_free(d->gate_up);
    iris_dev_free(d->act);
    iris_dev_free(d->rope_cos);
    iris_dev_free(d->rope_sin);
    iris_dev_free(d->mask);
    d->x = d->out = d->rope_cos = d->rope_sin = NULL;
    d->norm = d->qkv = d->attn = d->gate_up = d->act = NULL;
    d->mask = NULL;
    d->seq = 0;
}

static void qwen3_dev_free_layer(qwen3_dev_layer_t *dl) {
    iris_dev_free(dl->w_qkv);
    iris_dev_free(dl->w_o);
    iris_dev_free(dl->w_gate_up);
    iris_dev_free(dl->w_down);
    iris_dev_free(dl->in_norm);
    iris_dev_free(dl->post_norm);
    iris_dev_free(dl->q_norm);
    iris_dev_free(dl->k_norm);
    memset(dl, 0, sizeof(*dl));
}

static void qwen3_dev_free(qwen3_model_t *model) {
    struct qwen3_dev *d = model->dev;
    if (!d) return;
    for (int i = 0; i < d->num_loaded; i++) qwen3_dev_free_layer(&d->layers[i]);
    free(d->layers);
    iris_dev_free(d->weight_scratch);
    qwen3_dev_free_activations(d);
    free(d);
    model->dev = NULL;
}

/* Upload layers up to last_layer and size the activations for seq tokens. */
static int qwen3_dev_prepare(qwen3_model_t *model, int last_layer, int seq) {
#ifdef IRIS_CUDA_UNIFIED
    unsigned int gen = iris_cuda_mode_generation();
    if (model->dev && model->dev->cuda_mode_gen != gen)
        qwen3_dev_free(model);
#endif
    if (!model->dev) {
        model->dev = calloc(1, sizeof(struct qwen3_dev));
        if (!model->dev) return 0;
#ifdef IRIS_CUDA_UNIFIED
        model->dev->cuda_mode_gen = gen;
#endif
        model->dev->layers = calloc(model->num_layers, sizeof(qwen3_dev_layer_t));
        if (!model->dev->layers) return 0;
        size_t hidden = model->hidden_size;
        size_t heads = model->num_heads + model->num_kv_heads;
        size_t inter = model->intermediate_size;
        size_t elements = (2 * heads * model->head_dim + 3 * inter) * hidden;
        size_t weights = elements * sizeof(uint16_t);
        if (model->int8_scratch) {
            size_t qkv = (heads + model->num_kv_heads) * model->head_dim;
            size_t rows = qkv + 2 * hidden + 2 * inter;
            weights = elements + rows * sizeof(float);
            size_t largest = qkv > 2 * inter ? qkv : 2 * inter;
            model->dev->weight_scratch = iris_dev_alloc(largest * hidden * sizeof(uint16_t));
            if (!model->dev->weight_scratch) return 0;
        }
        model->dev->streaming = !iris_dev_weights_fit(weights * (last_layer + 1));
#ifdef IRIS_CUDA_UNIFIED
        if (model->stream_once) model->dev->streaming = 1;
#endif
        if (iris_verbose)
            fprintf(stderr, "Qwen3: %s GPU weights (%s)\n",
                    model->dev->streaming ? "streaming" : "resident",
                    model->int8_scratch ? "INT8" : "BF16");
    }
    struct qwen3_dev *d = model->dev;
    int previous = d->num_loaded;
    while (!d->streaming && d->num_loaded <= last_layer) {
        int ok = qwen3_dev_load_layer(model, &d->layers[d->num_loaded], d->num_loaded);
        d->num_loaded++;   /* free() handles a partially uploaded layer */
        if (!ok || !iris_dev_ok()) return 0;
    }
    /* Retaining the GPU cache should not also pin a prompt's worth of
     * mapped layers in RSS. Token lookup can fault its few rows back in. */
    if (d->num_loaded != previous) {
        for (int i = 0; i < model->num_sf_files; i++)
            safetensors_drop_pages(model->sf_files[i]);
    }
    if (seq > d->seq) {
        size_t hidden = model->hidden_size, inter = model->intermediate_size;
        size_t q_dim = (size_t)model->num_heads * model->head_dim;
        size_t kv_dim = (size_t)model->num_kv_heads * model->head_dim;
        size_t half = model->head_dim / 2;
        qwen3_dev_free_activations(d);
        d->x = iris_dev_alloc(seq * hidden * sizeof(float));
        d->out = iris_dev_alloc(seq * hidden * sizeof(float));
        d->norm = iris_dev_alloc(seq * hidden * sizeof(uint16_t));
        d->qkv = iris_dev_alloc(seq * (q_dim + 2 * kv_dim) * sizeof(uint16_t));
        d->attn = iris_dev_alloc(seq * q_dim * sizeof(uint16_t));
        d->gate_up = iris_dev_alloc(seq * 2 * inter * sizeof(uint16_t));
        d->act = iris_dev_alloc(seq * inter * sizeof(uint16_t));
        d->rope_cos = iris_dev_alloc(seq * half * sizeof(float));
        d->rope_sin = iris_dev_alloc(seq * half * sizeof(float));
        d->mask = iris_dev_alloc(seq * sizeof(int));
        if (!d->x || !d->out || !d->norm || !d->qkv || !d->attn || !d->gate_up ||
            !d->act || !d->rope_cos || !d->rope_sin || !d->mask) {
            qwen3_dev_free_activations(d);
            return 0;
        }
        d->seq = seq;
    }
    return 1;
}

/* Forward pass on the GPU. model->hidden_state holds the token embeddings
 * and the RoPE tables are filled; on success the outputs of the extracted
 * layers are in model->layer_outputs. Returns 0 to fall back to the CPU. */
static int qwen3_forward_dev(qwen3_model_t *model, int seq_len, const int *attention_mask,
                             const int *out_layers, int num_out) {
    int last_layer = out_layers[num_out - 1];
    iris_dev_clear_error();
    if (!qwen3_dev_prepare(model, last_layer, seq_len)) goto fail;
    struct qwen3_dev *d = model->dev;
    int hidden = model->hidden_size, inter = model->intermediate_size, hd = model->head_dim;
    int q_dim = model->num_heads * hd, kv_dim = model->num_kv_heads * hd;
    int ldqkv = q_dim + 2 * kv_dim;
    float eps = QWEN3_RMS_NORM_EPS;

    iris_dev_upload(d->x, model->hidden_state, (size_t)seq_len * hidden * sizeof(float));
    iris_dev_upload(d->rope_cos, model->rope_cos, (size_t)seq_len * (hd / 2) * sizeof(float));
    iris_dev_upload(d->rope_sin, model->rope_sin, (size_t)seq_len * (hd / 2) * sizeof(float));
    if (attention_mask) iris_dev_upload(d->mask, attention_mask, seq_len * sizeof(int));
    if (!iris_dev_ok()) goto fail;

#ifdef IRIS_CUDA_UNIFIED
    int slots = 2;
#else
    int slots = 1;
#endif
    for (int l = 0; l <= last_layer; l++) {
        int slot = d->streaming ? l % slots : l;
        qwen3_dev_layer_t *dl = &d->layers[slot];
        if (d->streaming) {
            /* Count partial slots too, so cleanup owns every allocation. */
            if (slot >= d->num_loaded) d->num_loaded = slot + 1;
            iris_dev_stage_begin(slot);
            int loaded = qwen3_dev_load_layer(model, dl, l);
            if (!iris_dev_stage_end()) goto fail;
            if (!loaded) {
                if (l != 1 || slots == 1) goto fail;
                qwen3_dev_free_layer(dl);
                slots = d->num_loaded = 1;
                slot = 0;
                dl = &d->layers[0];
                iris_dev_stage_begin(slot);
                loaded = qwen3_dev_load_layer(model, dl, l);
                if (!iris_dev_stage_end() || !loaded) goto fail;
            }
        }

        /* Self-attention (causal, padding keys masked) */
        iris_dev_rms_norm(d->norm, d->x, dl->in_norm, seq_len, hidden, eps);
        iris_dev_project_bf16(d->qkv, d->norm, dl->w_qkv, d->weight_scratch, seq_len, hidden, ldqkv);
        iris_dev_head_norm_rope(d->qkv, ldqkv, dl->q_norm, d->rope_cos, d->rope_sin,
                                seq_len, model->num_heads, hd, eps, 1);
        iris_dev_head_norm_rope(d->qkv + q_dim, ldqkv, dl->k_norm, d->rope_cos, d->rope_sin,
                                seq_len, model->num_kv_heads, hd, eps, 1);
        iris_dev_attention(d->attn, q_dim, d->qkv, d->qkv + q_dim, d->qkv + q_dim + kv_dim,
                           ldqkv, seq_len, seq_len, model->num_heads, model->num_kv_heads, hd,
                           1.0f / sqrtf((float)hd), 1, attention_mask ? d->mask : NULL);
        iris_dev_project_f32(d->out, d->attn, dl->w_o, d->weight_scratch, seq_len, q_dim, hidden);
        iris_dev_residual(d->x, d->out, NULL, seq_len, hidden);

        /* SwiGLU MLP */
        iris_dev_rms_norm(d->norm, d->x, dl->post_norm, seq_len, hidden, eps);
        iris_dev_project_bf16(d->gate_up, d->norm, dl->w_gate_up, d->weight_scratch, seq_len, hidden, 2 * inter);
        iris_dev_swiglu(d->act, inter, d->gate_up, d->gate_up + inter, 2 * inter, seq_len, inter);
        iris_dev_project_f32(d->out, d->act, dl->w_down, d->weight_scratch, seq_len, inter, hidden);
        iris_dev_residual(d->x, d->out, NULL, seq_len, hidden);

        for (int i = 0; i < num_out; i++)
            if (l == out_layers[i])
                iris_dev_download(model->layer_outputs[i], d->x,
                                  (size_t)seq_len * hidden * sizeof(float));
        if (d->streaming) iris_dev_stage_used(slot);
        if (!iris_dev_ok()) goto fail;
        if (iris_text_progress_callback)
            iris_text_progress_callback(l, model->num_layers);
    }
    if (d->streaming) {
        for (int i = 0; i < d->num_loaded; i++) qwen3_dev_free_layer(&d->layers[i]);
        d->num_loaded = 0;
    }
    return 1;
fail:
    fprintf(stderr, "Qwen3: GPU encoding failed, falling back\n");
    qwen3_dev_free(model);
    /* The hybrid fallback checks CUDA's per-thread error on its first projection. */
    iris_dev_clear_error();
    return 0;
}
#endif /* QWEN3_DEV */


/* Parse text_encoder/config.json to get architecture dimensions.
 * Sets model fields. Returns 0 on success, -1 on failure. */
static int parse_qwen3_config(const char *model_dir, qwen3_model_t *model) {
    char path[1024];
    snprintf(path, sizeof(path), "%s/config.json", model_dir);

    FILE *f = fopen(path, "r");
    if (!f) return -1;

    char buf[8192];
    size_t n = fread(buf, 1, sizeof(buf) - 1, f);
    buf[n] = '\0';
    fclose(f);

    char *p;
    int hidden = 0, intermediate = 0, num_heads = 0, num_kv_heads = 0;
    int head_dim = 0, vocab_size = 0, num_layers = 0;
    float rope_theta = 0;

    /* Qwen3-VL keeps the text model config in "text_config" (saved
     * before "vision_config", whose fields share the same names). */
    char *base = strstr(buf, "\"text_config\"");
    if (!base) base = buf;

    if ((p = strstr(base, "\"hidden_size\""))) {
        if ((p = strchr(p, ':'))) hidden = atoi(p + 1);
    }
    if ((p = strstr(base, "\"intermediate_size\""))) {
        if ((p = strchr(p, ':'))) intermediate = atoi(p + 1);
    }
    if ((p = strstr(base, "\"num_attention_heads\""))) {
        if ((p = strchr(p, ':'))) num_heads = atoi(p + 1);
    }
    if ((p = strstr(base, "\"num_key_value_heads\""))) {
        if ((p = strchr(p, ':'))) num_kv_heads = atoi(p + 1);
    }
    if ((p = strstr(base, "\"head_dim\""))) {
        if ((p = strchr(p, ':'))) head_dim = atoi(p + 1);
    }
    if ((p = strstr(base, "\"vocab_size\""))) {
        if ((p = strchr(p, ':'))) vocab_size = atoi(p + 1);
    }
    if ((p = strstr(base, "\"num_hidden_layers\""))) {
        if ((p = strchr(p, ':'))) num_layers = atoi(p + 1);
    }
    if ((p = strstr(base, "\"rope_theta\""))) {
        if ((p = strchr(p, ':'))) rope_theta = atof(p + 1);
    }

    if (hidden <= 0 || num_heads <= 0) return -1;

    model->hidden_size = hidden;
    model->intermediate_size = intermediate > 0 ? intermediate : 9728;
    model->num_heads = num_heads;
    model->num_kv_heads = num_kv_heads > 0 ? num_kv_heads : 8;
    model->head_dim = head_dim > 0 ? head_dim : 128;
    model->vocab_size = vocab_size > 0 ? vocab_size : QWEN3_VOCAB_SIZE;
    model->num_layers = num_layers > 0 ? num_layers : 36;
    model->rope_theta = rope_theta > 0 ? rope_theta : QWEN3_ROPE_THETA;

    return 0;
}

/* Set default Qwen3-4B architecture values. */
static void qwen3_set_defaults(qwen3_model_t *model) {
    model->hidden_size = 2560;
    model->intermediate_size = 9728;
    model->num_heads = 32;
    model->num_kv_heads = 8;
    model->head_dim = 128;
    model->vocab_size = QWEN3_VOCAB_SIZE;
    model->num_layers = 36;
    model->rope_theta = QWEN3_ROPE_THETA;
}

/* Open all safetensors shards dynamically by reading model.safetensors.index.json.
 * Returns number of files opened, 0 on failure. */
static int open_safetensors_shards(const char *model_dir,
                                    safetensors_file_t **files, int max_files) {
    char path[1024];

    /* First try: read the index JSON to discover shard filenames */
    snprintf(path, sizeof(path), "%s/model.safetensors.index.json", model_dir);
    FILE *f = fopen(path, "r");
    if (f) {
        /* Read the whole index file */
        fseek(f, 0, SEEK_END);
        long fsize = ftell(f);
        fseek(f, 0, SEEK_SET);
        char *buf = malloc(fsize + 1);
        if (!buf) { fclose(f); return 0; }
        fread(buf, 1, fsize, f);
        buf[fsize] = '\0';
        fclose(f);

        /* Collect unique shard filenames from weight_map values.
         * They look like: "model-00001-of-00003.safetensors" */
        char shard_names[QWEN3_MAX_SHARDS][128];
        int num_shards = 0;

        char *p = buf;
        while ((p = strstr(p, "model-")) != NULL) {
            /* Find the end of the filename */
            char *end = strstr(p, ".safetensors");
            if (!end) { p++; continue; }
            end += strlen(".safetensors");

            int len = (int)(end - p);
            if (len >= 128) { p = end; continue; }

            /* Check if we already have this shard */
            char name[128];
            memcpy(name, p, len);
            name[len] = '\0';

            int found = 0;
            for (int i = 0; i < num_shards; i++) {
                if (strcmp(shard_names[i], name) == 0) {
                    found = 1;
                    break;
                }
            }
            if (!found && num_shards < max_files && num_shards < QWEN3_MAX_SHARDS) {
                strcpy(shard_names[num_shards], name);
                num_shards++;
            }
            p = end;
        }
        free(buf);

        if (num_shards > 0) {
            for (int i = 0; i < num_shards; i++) {
                snprintf(path, sizeof(path), "%s/%s", model_dir, shard_names[i]);
                files[i] = safetensors_open(path);
                if (!files[i]) {
                    fprintf(stderr, "qwen3: failed to open shard %s\n", path);
                    for (int j = 0; j < i; j++) safetensors_close(files[j]);
                    return 0;
                }
            }
            return num_shards;
        }
    }

    /* A packed FLUX.2 encoder fits in one file without an index. */
    snprintf(path, sizeof(path), "%s/model.safetensors", model_dir);
    if (access(path, F_OK) == 0) {
        files[0] = safetensors_open(path);
        return files[0] ? 1 : 0;
    }

    /* Fallback: try model-00001-of-00002.safetensors pattern */
    char path1[512], path2[512];
    snprintf(path1, sizeof(path1), "%s/model-00001-of-00002.safetensors", model_dir);
    snprintf(path2, sizeof(path2), "%s/model-00002-of-00002.safetensors", model_dir);

    files[0] = safetensors_open(path1);
    files[1] = safetensors_open(path2);
    if (files[0] && files[1]) return 2;

    if (files[0]) safetensors_close(files[0]);
    if (files[1]) safetensors_close(files[1]);
    return 0;
}

/* Detect plain Qwen3 vs the text model of Qwen3-VL (Flux3) from the
 * tensor names, setting the name prefix and the maximum sequence length. */
static void qwen3_detect_variant(qwen3_model_t *model,
                                 safetensors_file_t **files, int num_files) {
    strcpy(model->prefix, "model.");
    model->max_seq_len = QWEN3_MAX_SEQ_LEN;
    for (int f = 0; f < num_files; f++) {
        if (safetensors_find(files[f], "model.language_model.embed_tokens.weight")) {
            strcpy(model->prefix, "model.language_model.");
            model->max_seq_len = QWEN3_VL_MAX_SEQ_LEN;
            break;
        }
    }
}

/* Keep the vocabulary mapped for the lifetime of the encoder. Only rows
 * selected by the tokenizer need to be widened into the hidden state. */
static int qwen3_load_globals(qwen3_model_t *model,
                              safetensors_file_t **files, int num_files) {
    char name[256];
    snprintf(name, sizeof(name), "%sembed_tokens.weight", model->prefix);
    for (int i = 0; i < num_files; i++) {
        const safetensor_t *t = safetensors_find(files[i], name);
        if (!t) continue;
        if (model->int8_scratch) {
            const int8_t *table;
            if (!safetensors_read_int8(files[i], name, model->hidden_size, model->vocab_size,
                                       &table, &model->embed_scales)) return -1;
            model->embed_tokens = (const unsigned char *)table;
            model->embed_stride = model->hidden_size;
            break;
        }
        if (t->ndim != 2 || t->shape[0] < model->vocab_size ||
            t->shape[1] != model->hidden_size ||
            (t->dtype != DTYPE_F32 && t->dtype != DTYPE_F16 && t->dtype != DTYPE_BF16))
            return -1;
        size_t stride = model->hidden_size * (t->dtype == DTYPE_F32 ? sizeof(float) : sizeof(uint16_t));
        if (t->data_size / stride != (size_t)t->shape[0] || t->data_size % stride) return -1;
        if (model->use_mmap) {
            model->embed_tokens = safetensors_data(files[i], t);
            model->embed_stride = stride;
            model->embed_dtype = t->dtype;
        } else {
            model->embed_tokens = (const unsigned char *)safetensors_get_f32(files[i], t);
            model->embed_stride = model->hidden_size * sizeof(float);
            model->embed_dtype = DTYPE_F32;
        }
        break;
    }
    snprintf(name, sizeof(name), "%snorm.weight", model->prefix);
    model->norm_weight = load_tensor(files, num_files, name);
    return (model->embed_tokens && model->norm_weight) ? 0 : -1;
}

/* Allocate working memory for Qwen3 model based on architecture fields. */
static void qwen3_alloc_work_buffers(qwen3_model_t *model) {
    int seq_len = model->max_seq_len;
    int hidden = model->hidden_size;
    int num_heads = model->num_heads;
    int num_kv_heads = model->num_kv_heads;
    int head_dim = model->head_dim;
    int intermediate = model->intermediate_size;

    model->hidden_state = malloc(seq_len * hidden * sizeof(float));
    model->residual = malloc(seq_len * hidden * sizeof(float));
    model->q_buf = malloc(seq_len * num_heads * head_dim * sizeof(float));
    model->k_buf = malloc(seq_len * num_kv_heads * head_dim * sizeof(float));
    model->v_buf = malloc(seq_len * num_kv_heads * head_dim * sizeof(float));
    model->attn_scores = malloc(num_heads * seq_len * seq_len * sizeof(float));
    model->attn_out = malloc(seq_len * num_heads * head_dim * sizeof(float));
    model->mlp_gate = malloc(seq_len * intermediate * sizeof(float));
    model->mlp_up = malloc(seq_len * intermediate * sizeof(float));
    model->mlp_out = malloc(seq_len * hidden * sizeof(float));
    model->norm_buf = malloc(seq_len * hidden * sizeof(float));

    model->attn_q_head = malloc(seq_len * head_dim * sizeof(float));
    model->attn_v_head = malloc(seq_len * head_dim * sizeof(float));
    model->attn_out_head = malloc(seq_len * head_dim * sizeof(float));

    for (int i = 0; i < QWEN3_MAX_OUTPUT_LAYERS; i++) {
        model->layer_outputs[i] = malloc(seq_len * hidden * sizeof(float));
    }

    int half_dim = head_dim / 2;
    model->rope_cos = malloc(seq_len * half_dim * sizeof(float));
    model->rope_sin = malloc(seq_len * half_dim * sizeof(float));
}

/* Compact INT8 matrices borrow their storage from the checkpoint even when
 * the caller requested eager loading. Only the CPU fallback needs a tile. */
static qwen3_model_t *qwen3_load(const char *model_dir, int use_mmap) {
    qwen3_model_t *model = calloc(1, sizeof(qwen3_model_t));
    if (!model) return NULL;
    if (parse_qwen3_config(model_dir, model) != 0) qwen3_set_defaults(model);
    model->layers = calloc(model->num_layers, sizeof(qwen3_layer_t));
    if (!model->layers) goto error;

    model->num_sf_files = open_safetensors_shards(model_dir, model->sf_files, QWEN3_MAX_SHARDS);
    if (!model->num_sf_files) {
        fprintf(stderr, "Qwen3: failed to open safetensors files\n");
        goto error;
    }
    qwen3_detect_variant(model, model->sf_files, model->num_sf_files);
    model->use_mmap = use_mmap;
    if (safetensors_find(model->sf_files[0], IRIS_COMPACT_INT8_TENSOR)) {
        if (model->num_sf_files != 1 || !safetensors_compact_int8_valid(model->sf_files[0])) {
            fprintf(stderr, "Invalid compact INT8 encoder\n");
            goto error;
        }
        size_t width = (size_t)model->num_heads * model->head_dim;
        if (width < (size_t)model->hidden_size) width = model->hidden_size;
        if (width < (size_t)model->intermediate_size) width = model->intermediate_size;
        model->int8_scratch_bytes = width * IRIS_INT8_TILE_ROWS * sizeof(float);
        model->int8_scratch = malloc(model->int8_scratch_bytes);
        if (!model->int8_scratch) goto error;
        model->use_mmap = 1;
        if (iris_verbose) fprintf(stderr, "Using compact INT8 Qwen3 encoder\n");
    }
#ifdef USE_METAL
    model->use_bf16 = model->use_mmap && !model->int8_scratch &&
                      iris_metal_available() && !getenv("IRIS_QWEN3_NO_BF16");
    if (model->use_bf16 && iris_verbose)
        fprintf(stderr, "Qwen3: bf16 GPU acceleration enabled\n");
#endif
    if (qwen3_load_globals(model, model->sf_files, model->num_sf_files) != 0) {
        fprintf(stderr, "Qwen3: failed to load embeddings/final norm\n");
        goto error;
    }
    if (!model->use_mmap || model->int8_scratch) {
        /* Validate every packed matrix and scale before the first forward. */
        for (int i = 0; i < model->num_layers; i++) {
            if (load_layer_weights(model, i, 0) != 0) {
                fprintf(stderr, "Qwen3: failed to load layer %d\n", i);
                goto error;
            }
        }
        if (!model->use_mmap) {
            for (int i = 0; i < model->num_sf_files; i++) safetensors_close(model->sf_files[i]);
            model->num_sf_files = 0;
        }
    } else if (iris_verbose) {
        fprintf(stderr, "Mmap mode: layer weights will be loaded on-demand\n");
    }
    qwen3_alloc_work_buffers(model);
    return model;

error:
    qwen3_model_free(model);
    return NULL;
}

qwen3_model_t *qwen3_model_load(const char *model_dir) {
    return qwen3_load(model_dir, 0);
}

qwen3_model_t *qwen3_model_load_mmap(const char *model_dir) {
    return qwen3_load(model_dir, 1);
}

void qwen3_model_free(qwen3_model_t *model) {
    if (!model) return;

    if (!model->use_mmap) free((void *)model->embed_tokens);
    free(model->int8_scratch);
    free(model->norm_weight);
    free(model->rope_cos);
    free(model->rope_sin);

    if (model->layers) {
        for (int i = 0; i < model->num_layers; i++)
            free_layer_weights(&model->layers[i]);
        free(model->layers);
    }

    free(model->hidden_state);
    free(model->residual);
    free(model->q_buf);
    free(model->k_buf);
    free(model->v_buf);
    free(model->attn_scores);
    free(model->attn_out);
    free(model->mlp_gate);
    free(model->mlp_up);
    free(model->mlp_out);
    free(model->norm_buf);

    /* Free attention work buffers */
    free(model->attn_q_head);
    free(model->attn_v_head);
    free(model->attn_out_head);

    for (int i = 0; i < QWEN3_MAX_OUTPUT_LAYERS; i++) {
        free(model->layer_outputs[i]);
    }

#ifdef QWEN3_DEV
    qwen3_dev_free(model);
#endif

    /* Close mmap'd safetensors files if open */
    for (int i = 0; i < model->num_sf_files; i++) {
        if (model->sf_files[i]) safetensors_close(model->sf_files[i]);
    }

    free(model);
}

/* ========================================================================
 * Combined Encoder API
 * ======================================================================== */

qwen3_encoder_t *qwen3_encoder_load(const char *model_dir, int use_mmap) {
    qwen3_encoder_t *enc = calloc(1, sizeof(qwen3_encoder_t));
    if (!enc) return NULL;

    /* Load tokenizer (Flux3 ships it inside text_encoder/) */
    char tok_path[512];
    snprintf(tok_path, sizeof(tok_path), "%s/tokenizer/tokenizer.json", model_dir);
    FILE *tf = fopen(tok_path, "r");
    if (tf) fclose(tf);
    else snprintf(tok_path, sizeof(tok_path), "%s/text_encoder/tokenizer.json", model_dir);
    enc->tokenizer = qwen3_tokenizer_load(tok_path);
    if (!enc->tokenizer) {
        fprintf(stderr, "qwen3_encoder_load: failed to load tokenizer\n");
        free(enc);
        return NULL;
    }

    /* Load model - use mmap mode if requested (saves ~14GB RAM) */
#ifdef QWEN3_DEV
    /* The GPU path uploads the bf16 weights straight from the mapped files. */
    if (iris_dev_available()) use_mmap = 1;
#endif
    char model_path[512];
    snprintf(model_path, sizeof(model_path), "%s/text_encoder", model_dir);
    if (use_mmap) {
        enc->model = qwen3_model_load_mmap(model_path);
    } else {
        enc->model = qwen3_model_load(model_path);
    }
    if (!enc->model) {
        fprintf(stderr, "qwen3_encoder_load: failed to load model\n");
        qwen3_tokenizer_free(enc->tokenizer);
        free(enc);
        return NULL;
    }

    return enc;
}

/* Select which hidden states form the embeddings (QWEN3_EXTRACT_*), which
 * determines the embedding size the transformer expects. Must be called
 * before encoding. */
void qwen3_set_extraction_mode(qwen3_encoder_t *enc, int mode) {
    if (!enc || !enc->model) return;
    enc->model->extraction_mode = mode;
}

#ifdef IRIS_CUDA_UNIFIED
void qwen3_set_stream_once(qwen3_encoder_t *enc, int enabled) {
    qwen3_model_t *model = enc->model;
    if (model->stream_once != enabled) qwen3_dev_free(model);
    model->stream_once = enabled;
}

int qwen3_has_resident_weights(const qwen3_encoder_t *enc) {
    const struct qwen3_dev *d = enc->model->dev;
    return d && !d->streaming && d->num_loaded > 0 &&
           d->cuda_mode_gen == iris_cuda_mode_generation();
}
#endif

void qwen3_encoder_free(qwen3_encoder_t *enc) {
    if (!enc) return;
    qwen3_tokenizer_free(enc->tokenizer);
    qwen3_model_free(enc->model);
    free(enc);
}

/* Main text encoding API. Tokenizes the prompt using Qwen3 chat template
 * (with <think> tags for FLUX.2), pads it for the selected model,
 * runs the forward pass, and returns the
 * extracted embeddings. Also returns the number of real (non-padding)
 * tokens via out_num_tokens, which Z-Image needs for its unpadded
 * attention over text tokens, and the padded length via out_seq_len. */
float *qwen3_encode_text_ex(qwen3_encoder_t *enc, const char *prompt,
                              int *out_num_tokens, int *out_seq_len) {
    if (!enc || !enc->tokenizer || !enc->model || !prompt) return NULL;

    int mode = enc->model->extraction_mode;
    int rdm = mode == QWEN3_EXTRACT_RDM;
    int flux2 = mode == QWEN3_EXTRACT_FLUX || mode == QWEN3_EXTRACT_QUALITY || rdm;
    int max_len = rdm ? IRIS_RDM_SEQ_LEN :
                  mode == QWEN3_EXTRACT_FLUX3 ? enc->model->max_seq_len : QWEN3_MAX_SEQ_LEN;

    /* One extra token distinguishes truncation from an exact fit. */
    int num_tokens;
    int *tokens = qwen3_tokenize_chat(enc->tokenizer, prompt, &num_tokens,
                                      max_len + flux2, !flux2);
    if (!tokens) return NULL;
    if (num_tokens > max_len) {
        fprintf(stderr, "Warning: %s truncated the prompt to %d tokens including the chat template. "
                        "Shorten the prompt to preserve all details.\n", rdm ? "Fast" : "FLUX.2", max_len);
        num_tokens = max_len;
    }

    int seq_len = max_len;
    if (mode == QWEN3_EXTRACT_QUALITY) {
        /* Count the full template first. Only the amount of padding changes. */
        seq_len = num_tokens <= IRIS_QUALITY_MIN_ROWS ? IRIS_QUALITY_MIN_ROWS :
                  num_tokens <= 256 ? 256 : max_len;
    } else if (mode == QWEN3_EXTRACT_FLUX3) {
        int m = QWEN3_FLUX3_PAD_MULTIPLE;
        seq_len = (num_tokens + m - 1) / m * m;
        if (seq_len > max_len) seq_len = max_len;
    }

    if (iris_verbose && flux2)
        fprintf(stderr, "Text context: %d tokens, %d rows\n", num_tokens, seq_len);

    /* Pad to the sequence length */
    int *attention_mask = malloc(seq_len * sizeof(int));
    int *padded_tokens = qwen3_pad_tokens(tokens, num_tokens, seq_len, attention_mask);
    free(tokens);

    if (!padded_tokens) {
        free(attention_mask);
        return NULL;
    }

    if (out_num_tokens) *out_num_tokens = num_tokens;
    if (out_seq_len) *out_seq_len = seq_len;

    /* Forward pass */
    float *embeddings = qwen3_forward(enc->model, padded_tokens, attention_mask, seq_len);

    free(padded_tokens);
    free(attention_mask);

    return embeddings;
}

float *qwen3_encode_text(qwen3_encoder_t *enc, const char *prompt) {
    return qwen3_encode_text_ex(enc, prompt, NULL, NULL);
}
