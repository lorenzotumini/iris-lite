/* CPU inference with selective CUDA projections and streamed BF16 or INT8 weights. */
#include "iris_cuda_offload.h"
#include "iris_taef2.h"
#include "iris_upscale.h"
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern "C" int iris_verbose;

static const size_t mib = (size_t)1 << 20;
static const size_t staging_limit = 32 * mib;
static const size_t base_workspace = 640 * mib;
static const size_t projection_target = 1024 * mib;
static const size_t workspace_reserve = 192 * mib;
static size_t workspace_limit = 1536 * mib;
static bool adaptive_workspace = true;
static cudaStream_t stream;
static cublasHandle_t blas;
static void *workspace;
static uint16_t *staging;
static size_t workspace_size, staging_size, peak_workspace;
static size_t projections, int8_projections;
struct TransposedLayout {
    bool enabled;
    size_t calls;
};
static TransposedLayout transposed_fused, transposed_output, transposed_double_mlp;
static TransposedLayout transposed_bf16;
static bool int8_panels_enabled;
static size_t int8_panel_calls;
struct Int8Uploads {
    cudaStream_t copies;
    cudaEvent_t ready, copied[2], transposed[2];
    bool disabled;
    size_t calls;
};
static Int8Uploads uploads;
static size_t attention_calls;
static size_t joint_attention_calls;
static size_t packed_attention_calls;
static size_t cached_softmax_calls;
static int attention_enabled;
static int joint_attention_enabled;
static bool pack_attention_qk_enabled;
static bool long_attention_enabled;
static int single_block_enabled;
static int single_chain_enabled;
static size_t single_block_calls;
static size_t int8_single_block_calls;
static size_t single_block_chains;
static size_t resident_double_blocks;
static size_t vae_convolutions;
static int vae_enabled;
static int initialized, available;

static void free_workspace(void) {
    if (workspace) cudaFree(workspace);
    workspace = NULL;
    workspace_size = 0;
}

void iris_cuda_offload_trim(void) {
    if (adaptive_workspace && workspace_size > base_workspace) free_workspace();
}

static void disable_int8_upload_overlap(void) {
    if (uploads.copies) cudaStreamDestroy(uploads.copies);
    if (uploads.ready) cudaEventDestroy(uploads.ready);
    for (int i = 0; i < 2; i++) {
        if (uploads.copied[i]) cudaEventDestroy(uploads.copied[i]);
        if (uploads.transposed[i]) cudaEventDestroy(uploads.transposed[i]);
    }
    const size_t calls = uploads.calls;
    uploads = {};
    uploads.calls = calls;
    uploads.disabled = true;
}

static bool int8_upload_overlap_available(void) {
    if (uploads.disabled) return false;
    if (uploads.copies) return true;
    const char *enabled = getenv("IRIS_CUDA_OVERLAP_UPLOADS");
    if (enabled && !strcmp(enabled, "0")) {
        uploads.disabled = true;
        return false;
    }
    cudaEvent_t *events[] = { &uploads.ready, &uploads.copied[0], &uploads.copied[1],
                              &uploads.transposed[0], &uploads.transposed[1] };
    if (cudaStreamCreateWithFlags(&uploads.copies, cudaStreamNonBlocking) == cudaSuccess) {
        for (auto *event : events) {
            if (cudaEventCreateWithFlags(event, cudaEventDisableTiming) != cudaSuccess)
                goto failed;
        }
        return true;
    }
failed:
    disable_int8_upload_overlap();
    cudaGetLastError();
    return false;
}

static void cleanup(void) {
    if (iris_verbose && available)
        fprintf(stderr, "CUDA offload: %zu projections, %.1f MiB peak device workspace\n",
                projections, (double)peak_workspace / mib);
    if (iris_verbose && attention_calls)
        fprintf(stderr, "CUDA offload: %zu tiled FP32 attention calls\n", attention_calls);
    if (iris_verbose && single_block_calls)
        fprintf(stderr, "CUDA offload: %zu FP32 single blocks with GPU-resident intermediates\n",
                single_block_calls);
    if (iris_verbose && joint_attention_calls)
        fprintf(stderr, "CUDA offload: %zu tiled FP32 joint attention calls\n",
                joint_attention_calls);
    if (iris_verbose && packed_attention_calls)
        fprintf(stderr, "CUDA offload: %zu attention calls with head-major Q/K\n", packed_attention_calls);
    if (iris_verbose && cached_softmax_calls)
        fprintf(stderr, "CUDA offload: %zu attention calls with cached softmax\n", cached_softmax_calls);
    if (iris_verbose && int8_single_block_calls)
        fprintf(stderr, "CUDA offload: %zu INT8 single blocks with GPU-resident intermediates\n",
                int8_single_block_calls);
    if (iris_verbose && single_block_chains)
        fprintf(stderr, "CUDA offload: %zu single-block sequences kept GPU-resident\n",
                single_block_chains);
    if (iris_verbose && resident_double_blocks)
        fprintf(stderr, "CUDA offload: %zu double blocks with GPU-resident intermediates\n",
                resident_double_blocks);
    if (iris_verbose && vae_convolutions)
        fprintf(stderr, "CUDA offload: %zu tiled FP32 VAE convolutions\n", vae_convolutions);
    if (iris_verbose && int8_projections)
        fprintf(stderr, "CUDA offload: %zu INT8 projections\n", int8_projections);
    if (iris_verbose && transposed_bf16.calls)
        fprintf(stderr, "CUDA offload: %zu transposed BF16 projections\n",
                transposed_bf16.calls);
    if (iris_verbose && transposed_fused.calls)
        fprintf(stderr, "CUDA offload: %zu transposed fused INT8 projections\n",
                transposed_fused.calls);
    if (iris_verbose && transposed_output.calls)
        fprintf(stderr, "CUDA offload: %zu transposed single-block INT8 output projections\n",
                transposed_output.calls);
    if (iris_verbose && transposed_double_mlp.calls)
        fprintf(stderr, "CUDA offload: %zu transposed double-block INT8 MLP projections\n",
                transposed_double_mlp.calls);
    if (iris_verbose && uploads.calls)
        fprintf(stderr, "CUDA offload: %zu INT8 projections with overlapped uploads\n", uploads.calls);
    if (iris_verbose && int8_panel_calls)
        fprintf(stderr, "CUDA offload: %zu INT8 projections with panel GEMMs\n", int8_panel_calls);
    if (uploads.copies) disable_int8_upload_overlap();
    free_workspace();
    if (staging) cudaFreeHost(staging);
    if (blas) cublasDestroy(blas);
    if (stream) cudaStreamDestroy(stream);
}

int iris_cuda_offload_available(void) {
    if (initialized) return available;
    initialized = 1;
    const char *enabled = getenv("IRIS_CUDA_OFFLOAD");
    if (enabled && !strcmp(enabled, "0")) return 0;
    const char *attention = getenv("IRIS_CUDA_ATTENTION");
    attention_enabled = !attention || strcmp(attention, "0") != 0;
    const char *single_block = getenv("IRIS_CUDA_SINGLE_BLOCK");
    single_block_enabled = !single_block || strcmp(single_block, "0") != 0;
    const char *single_chain = getenv("IRIS_CUDA_SINGLE_CHAIN");
    single_chain_enabled = !single_chain || strcmp(single_chain, "0") != 0;
    const char *joint_attention = getenv("IRIS_CUDA_JOINT_ATTENTION");
    joint_attention_enabled = !joint_attention || strcmp(joint_attention, "0") != 0;
    const char *vae = getenv("IRIS_CUDA_VAE");
    vae_enabled = !vae || strcmp(vae, "0") != 0;
    const char *limit = getenv("IRIS_CUDA_OFFLOAD_MIB");
    if (limit) {
        char *end;
        unsigned long value = strtoul(limit, &end, 10);
        // Keep the workspace bounded even when a much larger GPU is available.
        if (!*limit || *end || value < 32 || value > 2048) {
            fputs("CUDA offload: IRIS_CUDA_OFFLOAD_MIB must be 32–2048, using OpenBLAS\n", stderr);
            return 0;
        }
        workspace_limit = value * mib;
        adaptive_workspace = false;
    }
    int device;
    cudaDeviceProp properties;
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaGetDeviceProperties(&properties, device) != cudaSuccess ||
        cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess ||
        cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS ||
        cublasSetStream(blas, stream) != CUBLAS_STATUS_SUCCESS ||
        cublasSetMathMode(blas, CUBLAS_PEDANTIC_MATH) != CUBLAS_STATUS_SUCCESS) {
        fputs("CUDA offload unavailable, using OpenBLAS\n", stderr);
        cleanup();
        cudaGetLastError();
        return 0;
    }
    if (properties.major == 6 && properties.minor == 1) {
        const char *bf16 = getenv("IRIS_CUDA_TRANSPOSED_BF16");
        const char *fused = getenv("IRIS_CUDA_TRANSPOSED_FUSED");
        const char *output = getenv("IRIS_CUDA_TRANSPOSED_OUTPUT");
        const char *double_mlp = getenv("IRIS_CUDA_TRANSPOSED_DOUBLE_MLP");
        const char *panels = getenv("IRIS_CUDA_INT8_PANELS");
        const char *long_attention = getenv("IRIS_CUDA_LONG_ATTENTION");
        const char *pack_qk = getenv("IRIS_CUDA_ATTENTION_PACK_QK");
        transposed_bf16.enabled = !bf16 || strcmp(bf16, "0") != 0;
        transposed_fused.enabled = !fused || strcmp(fused, "0") != 0;
        transposed_output.enabled = !output || strcmp(output, "0") != 0;
        transposed_double_mlp.enabled = !double_mlp || strcmp(double_mlp, "0") != 0;
        int8_panels_enabled = !panels || strcmp(panels, "0") != 0;
        long_attention_enabled = !long_attention || strcmp(long_attention, "0") != 0;
        pack_attention_qk_enabled = !pack_qk || strcmp(pack_qk, "0") != 0;
    }
    atexit(cleanup);
    available = 1;
    if (iris_verbose)
        fprintf(stderr, "CUDA offload: %s, %zu MiB device workspace limit%s\n",
                properties.name, workspace_limit / mib, adaptive_workspace ? " (adaptive)" : "");
    return 1;
}

int iris_cuda_offload_single_chain_available(void) {
    return iris_cuda_offload_available() && attention_enabled && single_block_enabled && single_chain_enabled;
}

// A resize replaces the old allocation. Check before releasing it so a
// rejected block can reuse the same storage for its separate operations.
static bool workspace_fits(size_t bytes) {
    if (bytes > workspace_limit) return false;
    if (!adaptive_workspace || bytes <= workspace_size || bytes <= base_workspace) return true;
    size_t free_bytes, total;
    if (cudaMemGetInfo(&free_bytes, &total) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return free_bytes >= bytes - workspace_size + workspace_reserve;
}

static int prepare(size_t device_bytes, size_t host_bytes) {
    if (!workspace_fits(device_bytes)) return 0;
    if (device_bytes > workspace_size) {
        free_workspace();
        if (cudaMalloc(&workspace, device_bytes) != cudaSuccess) {
            cudaGetLastError();
            return 0;
        }
        workspace_size = device_bytes;
        if (workspace_size > peak_workspace) peak_workspace = workspace_size;
    }
    if (host_bytes > staging_size) {
        if (staging) cudaFreeHost(staging);
        staging = NULL;
        staging_size = 0;
        if (cudaMallocHost(&staging, host_bytes) != cudaSuccess) {
            cudaGetLastError();
            return 0;
        }
        staging_size = host_bytes;
    }
    return 1;
}

__global__ static void widen_cuda(float *dest, const uint16_t *src, size_t count) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) dest[i] = __uint_as_float((uint32_t)src[i] << 16);
}

__global__ static void widen_int8_cuda(float *dest, const int8_t *src, unsigned count,
                                       const float *scales, unsigned cols, unsigned offset) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) dest[i] = src[i] * scales[(offset + i) / cols];
}

/* A scale array selects row-scaled INT8 storage. Chunk boundaries can
 * fall inside a row, so scale indexing uses the full matrix offset. */
static int upload_weights(float *dest, void *packed, const void *src,
                          size_t count, size_t chunk_bytes,
                          const float *scales = nullptr, int cols = 0) {
    size_t element_bytes = scales ? sizeof(int8_t) : sizeof(uint16_t);
    size_t capacity = chunk_bytes / element_bytes;
    for (size_t offset = 0; offset < count; offset += capacity) {
        size_t length = count - offset < capacity ? count - offset : capacity;
        size_t bytes = length * element_bytes;
        memcpy(staging, (const char *)src + offset * element_bytes, bytes);
        if (cudaMemcpyAsync(packed, staging, bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess)
            return 0;
        unsigned blocks = (unsigned)((length + 255) / 256);
        if (scales)
            widen_int8_cuda<<<blocks, 256, 0, stream>>>(dest + offset, (const int8_t *)packed,
                                                       length, scales, cols, offset);
        else
            widen_cuda<<<blocks, 256, 0, stream>>>(dest + offset, (const uint16_t *)packed, length);
        if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(stream) != cudaSuccess)
            return 0;
    }
    return 1;
}

static size_t align_bytes(size_t bytes) {
    return (bytes + 255) & ~(size_t)255;
}

static size_t capped_staging_bytes(size_t bytes) {
    return bytes < staging_limit ? bytes : staging_limit;
}

static bool projection_eligible(int rows, int in, int out, bool short_sequence = false) {
    // Keep short text projections resident even below the usual work threshold.
    if (short_sequence && (rows == IRIS_RDM_SEQ_LEN || rows == IRIS_QUALITY_MIN_ROWS) &&
        in >= 2560 && out >= 1024) return true;
    const int min_rows = short_sequence ? IRIS_QUALITY_MIN_ROWS : 256;
    return rows >= min_rows && in > 0 && out > 0 && (double)rows * in * out >= 2147483648.0;
}

static int abort_offload(bool drop_workspace) {
    cudaStreamSynchronize(stream);
    if (drop_workspace) free_workspace();
    cudaGetLastError();
    return 0;
}

static int project_f32(float *out, const float *input, const float *weights,
                       int rows, int in, int channels) {
    const float one = 1.0f, zero = 0.0f;
    return cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, channels, rows, in, &one,
                       weights, in, input, in, &zero, out, channels) == CUBLAS_STATUS_SUCCESS;
}

static int upload_f32(float *out, const float *input, size_t bytes) {
    return !bytes || cudaMemcpyAsync(out, input, bytes, cudaMemcpyHostToDevice, stream) == cudaSuccess;
}

static int linear_f32(float *y, const float *x, const void *weights, const float *scales,
                      int rows, int in, int out, bool short_text) {
    // Keep latency-sensitive and low-arithmetic-intensity projections on CPU.
    if (!projection_eligible(rows, in, out, short_text) || !iris_cuda_offload_available()) return 0;
    size_t count = (size_t)in * out;
    if (count > workspace_limit / sizeof(float)) return 0;
    size_t x_bytes = (size_t)rows * in * sizeof(float);
    size_t y_bytes = (size_t)rows * out * sizeof(float);
    if (x_bytes > workspace_limit || y_bytes > workspace_limit) return 0;
    size_t w_bytes = count * sizeof(float);
    size_t packed_bytes = capped_staging_bytes(count * (scales ? sizeof(int8_t) : sizeof(uint16_t)));
    size_t scale_bytes = scales ? out * sizeof(float) : 0;
    size_t bytes = align_bytes(x_bytes) + align_bytes(y_bytes) +
                   align_bytes(w_bytes) + align_bytes(scale_bytes) + packed_bytes;
    if (!prepare(bytes, packed_bytes)) return 0;
    char *base = (char *)workspace;
    float *dx = (float *)base;
    float *dy = (float *)(base + align_bytes(x_bytes));
    float *dw = (float *)((char *)dy + align_bytes(y_bytes));
    float *ds = (float *)((char *)dw + align_bytes(w_bytes));
    void *packed = (char *)ds + align_bytes(scale_bytes);
    if (upload_f32(dx, x, x_bytes) &&
        upload_f32(ds, scales, scale_bytes) &&
        upload_weights(dw, packed, weights, count, packed_bytes, scales ? ds : nullptr, in) &&
        project_f32(dy, dx, dw, rows, in, out) &&
        cudaMemcpyAsync(y, dy, y_bytes, cudaMemcpyDeviceToHost, stream) == cudaSuccess &&
        cudaStreamSynchronize(stream) == cudaSuccess) {
        projections++;
        return 1;
    }
    // Complete any copies before the caller reuses its buffers on the CPU.
    abort_offload(true);
    static int warned;
    if (iris_verbose && !warned) {
        warned = 1;
        fputs("CUDA offload: GPU projection failed, using OpenBLAS for this operation\n", stderr);
    }
    return 0;
}

int iris_cuda_offload_linear(float *y, const float *x, const uint16_t *weights,
                             int rows, int in, int out) {
    // Klein 4B's BF16 text input projection.
    return linear_f32(y, x, weights, nullptr, rows, in, out, in == 7680 && out == 3072);
}

int iris_cuda_offload_linear_int8_weights(float *y, const float *x, const int8_t *weights,
                                          const float *scales, int rows, int in, int out, int short_text) {
    return linear_f32(y, x, weights, scales, rows, in, out, short_text);
}

static const int attention_head_dim = 128;
static const int softmax_threads = 128;

__device__ static float reduce_row(float value, float *scratch, bool maximum) {
    scratch[threadIdx.x] = value;
    __syncthreads();
    for (int width = softmax_threads / 2; width > 0; width /= 2) {
        if (threadIdx.x < width) {
            float other = scratch[threadIdx.x + width];
            scratch[threadIdx.x] = maximum ? fmaxf(scratch[threadIdx.x], other)
                                           : scratch[threadIdx.x] + other;
        }
        __syncthreads();
    }
    float result = scratch[0];
    __syncthreads();
    return result;
}

__global__ static void softmax_rows(float *scores, int seq) {
    __shared__ float scratch[softmax_threads];
    float *row = scores + (size_t)blockIdx.x * seq;
    float maximum = -CUDART_INF_F;
    for (int key = threadIdx.x; key < seq; key += softmax_threads)
        maximum = fmaxf(maximum, row[key]);
    maximum = reduce_row(maximum, scratch, true);

    float sum = 0.0f;
    for (int key = threadIdx.x; key < seq; key += softmax_threads) {
        float weight = expf(row[key] - maximum);
        row[key] = weight;
        sum += weight;
    }
    float inv_sum = 1.0f / reduce_row(sum, scratch, false);
    for (int key = threadIdx.x; key < seq; key += softmax_threads)
        row[key] *= inv_sum;
}

// Reuse each lane's scores and exponentials from registers before writing
// the normalized row. Keep the same FP32 reduction and summation order.
template<int Items>
__global__ static void softmax_rows_cached(float *scores, int seq) {
    __shared__ float scratch[softmax_threads];
    float *row = scores + (size_t)blockIdx.x * seq;
    float values[Items];
    float maximum = -CUDART_INF_F;

    #pragma unroll
    for (int i = 0; i < Items; ++i) {
        const int key = threadIdx.x + i * softmax_threads;
        const float value = key < seq ? row[key] : -CUDART_INF_F;
        values[i] = value;
        maximum = fmaxf(maximum, value);
    }
    maximum = reduce_row(maximum, scratch, true);

    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < Items; ++i) {
        if (threadIdx.x + i * softmax_threads < seq) {
            const float weight = expf(values[i] - maximum);
            values[i] = weight;
            sum += weight;
        }
    }
    const float inv_sum = 1.0f / reduce_row(sum, scratch, false);

    #pragma unroll
    for (int i = 0; i < Items; ++i) {
        const int key = threadIdx.x + i * softmax_threads;
        if (key < seq) row[key] = values[i] * inv_sum;
    }
}

__global__ static void interleave_heads(float *out, const float *in, int seq,
                                        int heads, int dim, size_t elements) {
    size_t index = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= elements) return;
    size_t position = index / dim;
    size_t token = position / heads;
    size_t head = position % heads;
    out[index] = in[(head * seq + token) * dim + index % dim];
}

// Cover up to 1536x1536 plus 512 text rows without changing reduction order.
static const int max_cached_items = 76;
static const int max_tuned_tokens = max_cached_items * softmax_threads;

static bool long_attention_shape(int seq, int heads) {
    return long_attention_enabled && heads == 24 && seq >= 2048 && seq <= max_tuned_tokens;
}

static int attention_tile(int seq, int heads, size_t fixed_bytes, bool resident = true) {
    if (fixed_bytes >= workspace_limit) return 0;
    const size_t score_row_bytes = (size_t)seq * heads * sizeof(float);
    const size_t capacity = (workspace_limit - fixed_bytes) / score_row_bytes;
    const bool tuned = long_attention_shape(seq, heads);
    // At 1024x1024 and above, 32 MiB gives short, unaligned score tiles.
    // Prefer 128 or 64 rows when the other live buffers leave room.
    if (tuned && seq > 4096) {
        if (capacity >= 128) return 128;
        if (capacity >= 64) return 64;
    }
    size_t tile = 32 * mib / score_row_bytes;
    if (tile > 256) tile = 256;
    // At these long shapes, cuBLAS scores tiles of 128 rows faster than
    // the larger unaligned tiles that fit in the score budget.
    if (tuned && seq > 2048 && tile > 128)
        tile = 128;
    if (tile > (size_t)seq) tile = seq;
    // Standalone attention can shrink further after a resident block fails.
    if (tile > capacity) return resident ? 0 : (int)capacity;
    return (int)tile;
}

__global__ static void pack_attention_heads(float *dest, const float *source,
                                           int seq, int heads, int dim, size_t elements) {
    const size_t index = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= elements) return;
    const size_t position = index / dim;
    const size_t token = position / heads;
    const size_t head = position % heads;
    dest[(head * seq + token) * dim + index % dim] = source[index];
}

// The caller uses the returned head-major result, which may reuse the
// original K buffer when the score multiply uses packed Q and K.
static float *device_attention(float *result, float *dq, float *dk, const float *dv,
                               float *scores, int seq, int heads, int dim, int tile, float scale) {
    const float one = 1.0f, zero = 0.0f;
    const int hidden = heads * dim;
    const long long head_stride = (long long)seq * dim;
    const bool cached_softmax = long_attention_shape(seq, heads);
    const bool pack_qk = pack_attention_qk_enabled && heads == 24 && seq >= 512 && seq <= max_tuned_tokens;
    const int qk_leading = pack_qk ? dim : hidden;
    const long long qk_stride = pack_qk ? head_stride : dim;
    if (pack_qk) {
        // Pack Q into the idle result buffer, then pack K into the old Q
        // buffer. Both launches precede reuse of the old K buffer for output.
        const size_t elements = (size_t)seq * hidden;
        const unsigned blocks = (unsigned)((elements + 255) / 256);
        pack_attention_heads<<<blocks, 256, 0, stream>>>(result, dq, seq, heads, dim, elements);
        pack_attention_heads<<<blocks, 256, 0, stream>>>(dq, dk, seq, heads, dim, elements);
        if (cudaGetLastError() != cudaSuccess) return nullptr;
        float *packed_k = dq;
        dq = result;
        result = dk;
        dk = packed_k;
    }
    for (int start = 0; start < seq; start += tile) {
        int rows = seq - start < tile ? seq - start : tile;
        long long score_stride = (long long)rows * seq;
        // V stays interleaved. Each tile writes distinct head-major outputs.
        if (cublasSgemmStridedBatched(blas, CUBLAS_OP_T, CUBLAS_OP_N, seq, rows, dim, &scale,
                                     dk, qk_leading, qk_stride,
                                     dq + (size_t)start * qk_leading, qk_leading, qk_stride,
                                     &zero, scores, seq, score_stride, heads) != CUBLAS_STATUS_SUCCESS)
            return nullptr;
        const int score_rows = heads * rows;
        if (!cached_softmax)
            softmax_rows<<<score_rows, softmax_threads, 0, stream>>>(scores, seq);
        else if (seq <= 16 * softmax_threads)
            softmax_rows_cached<16><<<score_rows, softmax_threads, 0, stream>>>(scores, seq);
        else if (seq <= 24 * softmax_threads)
            softmax_rows_cached<24><<<score_rows, softmax_threads, 0, stream>>>(scores, seq);
        else if (seq <= 32 * softmax_threads)
            softmax_rows_cached<32><<<score_rows, softmax_threads, 0, stream>>>(scores, seq);
        else if (seq <= 36 * softmax_threads)
            softmax_rows_cached<36><<<score_rows, softmax_threads, 0, stream>>>(scores, seq);
        else if (seq <= 56 * softmax_threads)
            softmax_rows_cached<56><<<score_rows, softmax_threads, 0, stream>>>(scores, seq);
        else
            softmax_rows_cached<max_cached_items><<<score_rows, softmax_threads, 0, stream>>>(scores, seq);
        if (cudaGetLastError() != cudaSuccess ||
            cublasSgemmStridedBatched(blas, CUBLAS_OP_N, CUBLAS_OP_N, dim, rows, seq, &one,
                                     dv, hidden, dim, scores, seq, score_stride, &zero,
                                     result + (size_t)start * dim, dim, head_stride,
                                     heads) != CUBLAS_STATUS_SUCCESS)
            return nullptr;
    }
    if (pack_qk) packed_attention_calls++;
    if (cached_softmax) cached_softmax_calls++;
    return result;
}

static int offload_attention(float *first_out, float *second_out,
                             const float *first_q, const float *second_q,
                             const float *k, const float *v,
                             int first_seq, int second_seq, int heads,
                             int dim, float scale) {
    int seq = first_seq + second_seq;
    if (seq < 512 || heads < 1 || dim != attention_head_dim ||
        !iris_cuda_offload_available() || !attention_enabled ||
        (second_seq && !joint_attention_enabled))
        return 0;

    size_t positions = (size_t)seq * heads;
    if (positions > workspace_limit / (4 * dim * sizeof(float))) return 0;
    size_t elements = positions * dim;
    size_t matrix_bytes = elements * sizeof(float);
    size_t score_row_bytes = positions * sizeof(float);
    int tile = attention_tile(seq, heads, 4 * matrix_bytes, false);
    if (!tile || !prepare(4 * matrix_bytes + tile * score_row_bytes, 0)) return 0;

    float *dq = (float *)workspace;
    float *dk = dq + elements;
    float *dv = dk + elements;
    float *result = dv + elements;
    float *scores = result + elements;
    const int hidden = heads * dim;
    const size_t first_elements = (size_t)first_seq * hidden;
    const size_t first_bytes = first_elements * sizeof(float);
    const size_t second_bytes = matrix_bytes - first_bytes;
    if (cudaMemcpyAsync(dq, first_q, first_bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        (second_seq && cudaMemcpyAsync(dq + first_elements, second_q, second_bytes,
                                      cudaMemcpyHostToDevice, stream) != cudaSuccess) ||
        cudaMemcpyAsync(dk, k, matrix_bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(dv, v, matrix_bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess)
        goto failed;

    result = device_attention(result, dq, dk, dv, scores, seq, heads, dim, tile, scale);
    if (!result) goto failed;
    // The input Q buffer is now free to hold the final interleaved result.
    interleave_heads<<<(unsigned)((elements + 255) / 256), 256, 0, stream>>>(
        dq, result, seq, heads, dim, elements);
    if (cudaGetLastError() == cudaSuccess &&
        cudaMemcpyAsync(first_out, dq, first_bytes, cudaMemcpyDeviceToHost, stream) == cudaSuccess &&
        (!second_seq || cudaMemcpyAsync(second_out, dq + first_elements, second_bytes,
                                       cudaMemcpyDeviceToHost, stream) == cudaSuccess) &&
        cudaStreamSynchronize(stream) == cudaSuccess) {
        if (second_seq) joint_attention_calls++;
        else attention_calls++;
        return 1;
    }

failed:
    // Complete pending transfers before the caller computes the CPU fallback.
    return abort_offload(false);
}

int iris_cuda_offload_attention(float *out, const float *q, const float *k,
                                const float *v, int seq, int heads, int dim,
                                float scale) {
    return offload_attention(out, NULL, q, NULL, k, v, seq, 0, heads, dim, scale);
}

// The hybrid block keeps the fused, attention and MLP activations on device.
// AdaLN and the final gated residual use the caller's existing CPU kernels.
__device__ static void normalize_qk_rope(float &a, float &b, float *scratch,
                                         float qw, float kw, float c, float s,
                                         int d, float epsilon) {
    float qinv = 1.0f / sqrtf(reduce_row(a * a, scratch, false) / attention_head_dim + epsilon);
    float kinv = 1.0f / sqrtf(reduce_row(b * b, scratch, false) / attention_head_dim + epsilon);
    a = (a * qinv) * qw;
    b = (b * kinv) * kw;
    float adjacent_a = __shfl_xor_sync(0xffffffff, a, 1);
    float adjacent_b = __shfl_xor_sync(0xffffffff, b, 1);
    a = a * c + ((d & 1) ? adjacent_a : -adjacent_a) * s;
    b = b * c + ((d & 1) ? adjacent_b : -adjacent_b) * s;
}

__global__ static void unpack_qkv(float *q, float *k, float *v, const float *fused,
                                  const float *qw, const float *kw, const float *cosine,
                                  const float *sine, int heads, int fused_width, float epsilon) {
    __shared__ float scratch[attention_head_dim];
    int d = threadIdx.x;
    int position = blockIdx.x;
    int token = position / heads;
    int head = position % heads;
    int hidden = heads * attention_head_dim;
    const float *src = fused + (size_t)token * fused_width + head * attention_head_dim;
    size_t index = (size_t)position * attention_head_dim + d;
    float a = src[d], b = src[hidden + d];
    int angle = token * attention_head_dim + (d & ~1);
    normalize_qk_rope(a, b, scratch, qw[d], kw[d], cosine[angle], sine[angle], d, epsilon);
    q[index] = a;
    k[index] = b;
    v[index] = src[2 * hidden + d];
}

__global__ static void assemble_projection(float *combined, const float *fused,
                                            const float *attention, size_t count,
                                            int seq, int hidden, int mlp, int dim,
                                            bool compact) {
    size_t index = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;
    int width = hidden + mlp;
    int token = index / width, feature = index % width;
    if (feature < hidden) {
        size_t head_row = (size_t)(feature / dim) * seq + token;
        combined[index] = attention[head_row * dim + feature % dim];
    } else {
        const float *gate = fused + (size_t)token * (3 * hidden + (compact ? mlp : 2 * mlp)) + 3 * hidden;
        int j = feature - hidden;
        combined[index] = compact ? gate[j] : (gate[j] / (1.0f + expf(-gate[j]))) * gate[mlp + j];
    }
}

// The FP32 projection emits gate and up separately. The INT8 epilogue emits
// the gated MLP result. Both layouts begin with the same Q, K, and V columns.
static int single_block_middle(bool compact, float *combined, const float *fused, float *scratch,
                               const float *norm_q, const float *norm_k,
                               const float *text_cos, const float *text_sin,
                               const float *image_cos, const float *image_sin,
                               int seq, int text_seq, int heads, int dim, int mlp,
                               int tile, float eps) {
    const int hidden = heads * dim;
    const int fused_width = 3 * hidden + (compact ? mlp : 2 * mlp);
    const size_t matrix_elements = (size_t)seq * hidden;
    const size_t rope_elements = (size_t)seq * dim;
    float *result = scratch;
    float *k = result + matrix_elements;
    float *v = k + matrix_elements;
    float *q = v + matrix_elements;
    float *scores = q + matrix_elements;
    float *cosine = scores + (size_t)tile * heads * seq;
    float *sine = cosine + rope_elements;
    float *q_weight = sine + rope_elements;
    float *k_weight = q_weight + dim;
    const size_t text_bytes = (size_t)text_seq * dim * sizeof(float);
    const size_t image_bytes = rope_elements * sizeof(float) - text_bytes;
    const size_t norm_bytes = dim * sizeof(float);
    if (!upload_f32(cosine, text_cos, text_bytes) ||
        !upload_f32(sine, text_sin, text_bytes) ||
        !upload_f32(cosine + (size_t)text_seq * dim, image_cos, image_bytes) ||
        !upload_f32(sine + (size_t)text_seq * dim, image_sin, image_bytes) ||
        !upload_f32(q_weight, norm_q, norm_bytes) || !upload_f32(k_weight, norm_k, norm_bytes))
        return 0;
    unpack_qkv<<<seq * heads, dim, 0, stream>>>(q, k, v, fused, q_weight, k_weight,
                                               cosine, sine, heads, fused_width, eps);
    if (cudaGetLastError() != cudaSuccess ||
        !(result = device_attention(result, q, k, v, scores, seq, heads, dim, tile,
                                    1.0f / sqrtf((float)dim))))
        return 0;
    const size_t combined_elements = (size_t)seq * (hidden + mlp);
    assemble_projection<<<(combined_elements + 255) / 256, 256, 0, stream>>>(
        combined, fused, result, combined_elements, seq, hidden, mlp, dim, compact);
    return cudaGetLastError() == cudaSuccess;
}

__global__ static void block_adaln(float *out, const float *state, const float *mod,
                                   int hidden, float eps);
__global__ static void block_gated_add(float *state, const float *projection,
                                       const float *gate, int hidden, size_t count);

static int single_block_input(float *norm, float *state, const float *input, int seq,
                              int hidden, float eps, const iris_cuda_single_chain_t *chain) {
    const size_t count = (size_t)seq * hidden;
    if (!chain) return upload_f32(norm, input, count * sizeof(float));
    float *mod = state + count;
    if (chain->first &&
        (!upload_f32(state, input, count * sizeof(float)) ||
         !upload_f32(mod, chain->mod, (size_t)3 * hidden * sizeof(float))))
        return 0;
    block_adaln<<<seq, softmax_threads, 0, stream>>>(norm, state, mod, hidden, eps);
    return cudaGetLastError() == cudaSuccess;
}

static int single_block_output(float *out, float *state, const float *projection, size_t count,
                               int hidden, const iris_cuda_single_chain_t *chain) {
    if (chain) {
        const float *gate = state + count + 2 * hidden;
        block_gated_add<<<(count + 255) / 256, 256, 0, stream>>>(state, projection, gate, hidden, count);
        if (cudaGetLastError() != cudaSuccess) return 0;
        if (!chain->last) return 1;
        projection = state;
    }
    if (cudaMemcpyAsync(out, projection, count * sizeof(float), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess)
        return 0;
    if (chain) single_block_chains++;
    return 1;
}

int iris_cuda_offload_joint_attention(float *first_out, float *second_out,
                                      const float *first_q, const float *second_q,
                                      const float *k, const float *v,
                                      int first_seq, int second_seq, int heads,
                                      int dim, float scale) {
    return offload_attention(first_out, second_out, first_q, second_q, k, v,
                              first_seq, second_seq, heads, dim, scale);
}

/* One thread packs all nine taps for an output pixel in one input channel.
 * Adjacent threads write adjacent pixels in each row of the SGEMM input. */
__global__ static void vae_im2col(float *columns, const float *in,
                                  int h, int w, int start, int count, int out_w,
                                  int step, int pad) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int channel = blockIdx.y;
    int y = (start + i) / out_w * step - pad;
    int x = (start + i) % out_w * step - pad;
    const float *plane = in + (size_t)channel * h * w;
    float *dst = columns + (size_t)channel * 9 * count + i;
    for (int ky = 0; ky < 3; ky++) {
        int sy = y + ky;
        for (int kx = 0; kx < 3; kx++) {
            int sx = x + kx;
            bool valid = (unsigned)sy < (unsigned)h && (unsigned)sx < (unsigned)w;
            dst[(ky * 3 + kx) * count] = valid ? plane[sy * w + sx] : 0.0f;
        }
    }
}

__global__ static void vae_add_bias(float *out, const float *bias, int pixels,
                                    size_t elements) {
    size_t index = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (index < elements) out[index] += bias[index / pixels];
}

/* Tiled 3x3 convolution shared by the original VAE, TAEF2 and x2plus. */
static bool vae_conv_device(float *out, const float *in, const float *weight,
                            int h, int w, int taps, int channels, float *columns, int tile,
                            int step = 1, int pad = 1) {
    const float one = 1.0f, zero = 0.0f;
    const int out_h = (h + 2 * pad - 3) / step + 1;
    const int out_w = (w + 2 * pad - 3) / step + 1;
    int pixels = out_h * out_w;
    for (int start = 0; start < pixels; start += tile) {
        int count = pixels - start < tile ? pixels - start : tile;
        dim3 grid((count + 127) / 128, taps / 9);
        vae_im2col<<<grid, 128, 0, stream>>>(columns, in, h, w, start, count, out_w, step, pad);
        if (cudaGetLastError() != cudaSuccess ||
            cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, count, channels, taps, &one,
                        columns, count, weight, taps, &zero, out + start,
                        pixels) != CUBLAS_STATUS_SUCCESS) return false;
    }
    return true;
}

/* x2plus shares the denoiser's bounded allocation and tiled cuBLAS convolution. */
static const int x2_tile = 4096;
static const int x2_columns = x2_tile * 9 * 192;

__global__ static void x2_bias(float *dst, const float *bias, int area, int n, int activate) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = dst[i] + bias[i / area];
        dst[i] = activate && v < 0 ? 0.2f*v : v;
    }
}

static int x2_conv(float *dst, const float *src, const float *weight,
                   int h, int w, int in, int out, int activate, float *columns) {
    if (!vae_conv_device(dst, src, weight, h, w, in*9, out, columns, x2_tile)) return 0;
    int n = h*w*out;
    x2_bias<<<(n+255)/256,256,0,stream>>>(dst, weight+in*9*out, h*w, n, activate);
    return cudaGetLastError() == cudaSuccess;
}

static int x2_copy(float *dst, const float *src, int count) {
    return cudaMemcpyAsync(dst, src, count*sizeof(float), cudaMemcpyDeviceToDevice, stream) == cudaSuccess;
}

__global__ static void x2_residual(float *dst, const float *a, const float *b, float scale, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = a[i] + scale*b[i];
}

static int x2_add(float *dst, const float *a, const float *b, float scale, int count) {
    x2_residual<<<(count+255)/256,256,0,stream>>>(dst, a, b, scale, count);
    return cudaGetLastError() == cudaSuccess;
}

__global__ static void x2_nearest(float *dst, const float *src, int h, int w,
                                  int start, int rows, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        int y = i/(2*w);
        int sy = (y/rows)*h + (start+y%rows)/2;
        dst[i] = src[sy*w + (i%(2*w))/2];
    }
}

static int x2_expand(float *dst, const float *src, int h, int w, int start, int rows) {
    int n = 64*rows*2*w;
    x2_nearest<<<(n+255)/256,256,0,stream>>>(dst, src, h, w, start, rows, n);
    return cudaGetLastError() == cudaSuccess;
}

int iris_cuda_x2_limit(int h, int w) {
    if (!iris_cuda_offload_available()) return 0;
    // Keep the standalone upscaler's existing tile selection.
    const size_t limit = adaptive_workspace ? base_workspace : workspace_limit;
    for (int side = 1024; side >= 128; side -= 128) {
        size_t count = iris_x2_elements((h < side ? h : side)/2, (w < side ? w : side)/2);
        size_t bytes = (count + x2_columns + IRIS_X2_WEIGHTS)*sizeof(float);
        if (bytes > limit) continue;
        if (prepare(bytes, 0)) return side;
        cudaGetLastError();
    }
    return 0;
}

int iris_cuda_x2_tile(float *io, const float *weights, int h, int w) {
    static const iris_x2_ops ops = {x2_conv, x2_copy, x2_add, x2_expand};
    size_t area = (size_t)h*w;
    if ((iris_x2_elements(h,w) + x2_columns + IRIS_X2_WEIGHTS)*sizeof(float) > workspace_size)
        return 0;
    float *buf = (float *)workspace;
    float *columns = buf + iris_x2_elements(h,w);
    float *params = columns + x2_columns;
    if (cudaMemcpyAsync(params, weights, IRIS_X2_WEIGHTS*sizeof(float), cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(buf, io, area*12*sizeof(float), cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        !iris_x2_run(&ops, buf, params, h, w, columns) ||
        cudaMemcpyAsync(io, buf, area*48*sizeof(float), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess) return abort_offload(true);
    return 1;
}

int iris_cuda_offload_vae_conv(float *out, const float *in, const float *weight,
                               const float *bias, int in_ch, int out_ch, int h, int w,
                               int stride, int pad) {
    if (in_ch < 64 || out_ch < 64 || h <= 0 || w <= 0 ||
        (stride != 1 && stride != 2) || (pad != 0 && pad != 1) ||
        h + 2 * pad < 3 || w + 2 * pad < 3) return 0;
    const int out_h = (h + 2 * pad - 3) / stride + 1;
    const int out_w = (w + 2 * pad - 3) / stride + 1;
    const size_t in_pixels = (size_t)h * w;
    const size_t out_pixels = (size_t)out_h * out_w;
    if ((double)out_pixels * in_ch * out_ch * 9 < 1073741824.0 ||
        !iris_cuda_offload_available() || !vae_enabled) return 0;
    size_t capacity = workspace_limit / sizeof(float);
    if (in_pixels > capacity / in_ch || out_pixels > capacity / out_ch ||
        (size_t)in_ch * out_ch > capacity / 9) return 0;

    int taps = in_ch * 9;
    size_t input_elements = in_pixels * in_ch;
    size_t output_elements = out_pixels * out_ch;
    size_t weight_elements = (size_t)taps * out_ch;
    size_t fixed_elements = input_elements + output_elements + weight_elements +
                            (bias ? out_ch : 0);
    if (fixed_elements >= capacity) return 0;
    size_t column_capacity = capacity - fixed_elements;
    if (column_capacity > 64 * mib / sizeof(float))
        column_capacity = 64 * mib / sizeof(float);
    int tile = (int)(column_capacity / taps);
    if (tile > 4096) tile = 4096;
    if ((size_t)tile > out_pixels) tile = (int)out_pixels;
    if (!tile || !prepare((fixed_elements + (size_t)tile * taps) * sizeof(float), 0))
        return 0;

    float *di = (float *)workspace;
    float *dout = di + input_elements;
    float *dw = dout + output_elements;
    float *columns = (float *)workspace + fixed_elements;
    float *db = dw + weight_elements;
    if (cudaMemcpyAsync(di, in, input_elements * sizeof(float), cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(dw, weight, weight_elements * sizeof(float), cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        (bias && cudaMemcpyAsync(db, bias, out_ch * sizeof(float), cudaMemcpyHostToDevice, stream) != cudaSuccess))
        goto failed;

    if (!vae_conv_device(dout, di, dw, h, w, taps, out_ch, columns, tile, stride, pad)) goto failed;

    if (bias)
        vae_add_bias<<<(unsigned)((output_elements + 255) / 256), 256, 0, stream>>>(
            dout, db, (int)out_pixels, output_elements);
    if (cudaGetLastError() == cudaSuccess &&
        cudaMemcpyAsync(out, dout, output_elements * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess &&
        cudaStreamSynchronize(stream) == cudaSuccess) {
        vae_convolutions++;
        return 1;
    }

failed:
    // The CPU fallback overwrites the result once any pending copies finish.
    return abort_offload(false);
}

__global__ static void tae_finish(float *x, const float *bias, const float *skip,
                                  int elements, int pixels, int relu) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= elements) return;
    float v = x[i] + (bias ? bias[i / pixels] : 0) + (skip ? skip[i] : 0);
    x[i] = relu ? fmaxf(v, 0.f) : v;
}

__global__ static void tae_upsample(float *out, const float *in, int w, int elements) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < elements) out[i] = in[(i / (2*w) / 2) * w + (i % (2*w)) / 2];
}

/* Four groups of 64 channels at the lowest spatial resolution. */
__global__ static void tae_group_norm(float *x, const float *gamma, const float *beta, int pixels) {
    __shared__ float buf[256];
    int lane = threadIdx.x;
    int start = blockIdx.x * 64 * pixels, end = start + 64 * pixels;
    float mean = 0.f;
    for (int pass = 0; pass < 2; pass++) {
        float sum = 0.f;
        for (int i = start + lane; i < end; i += 256) {
            float v = x[i] - mean;
            sum += pass ? v * v : v;
        }
        buf[lane] = sum;
        __syncthreads();
        for (int k = 128; k; k /= 2) {
            if (lane < k) buf[lane] += buf[lane + k];
            __syncthreads();
        }
        if (!pass) mean = buf[0] / (64 * pixels);
        __syncthreads();
    }
    float inv = rsqrtf(buf[0] / (64 * pixels) + 1.e-5f);
    for (int i = start + lane; i < end; i += 256)
        x[i] = fmaxf(0.f, (x[i] - mean) * inv * gamma[i / pixels] + beta[i / pixels]);
}

static int tae_layers(const iris_taef2 *net, int first, int end, int &h, int &w,
                      float **buf, float *columns, const float *weights, int tile) {
    for (int i = first; i < end; i++) {
        const iris_tae_op *op = net->ops + i;
        float *x = buf[op->a], *y = buf[op->b];
        const float *weight = weights + op->weight;
        const float *bias = op->bias >= 0 ? weights + op->bias : nullptr;
        int pixels = h * w, elements = pixels * op->out;
        if (op->kind == TAE_UP) {
            elements = pixels * 4 * 64;
            tae_upsample<<<(elements + 255)/256, 256, 0, stream>>>(y, x, w, elements);
            h *= 2;
            w *= 2;
        } else if (op->kind == TAE_NORM) {
            tae_group_norm<<<4, 256, 0, stream>>>(y, weight, bias, pixels);
        } else {
            if (op->kernel == 1) {
                const float one = 1.f, zero = 0.f;
                if (cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, pixels, op->out, op->in,
                                &one, x, pixels, weight, op->in, &zero, y, pixels) != CUBLAS_STATUS_SUCCESS)
                    return abort_offload(false);
            } else {
                const int step = op->kind == TAE_DOWN ? 2 : 1;
                if (!vae_conv_device(y, x, weight, h, w, op->in * 9, op->out, columns, tile, step))
                    return abort_offload(false);
                h /= step;
                w /= step;
                pixels = h * w;
                elements = pixels * op->out;
            }
            const float *skip = op->skip >= 0 ? buf[op->skip] : nullptr;
            if (bias || skip || op->relu)
                tae_finish<<<(elements + 255)/256, 256, 0, stream>>>(y, bias, skip, elements, pixels, op->relu);
        }
        if (cudaGetLastError() != cudaSuccess) return abort_offload(false);
    }
    return 1;
}

int iris_cuda_offload_taef2(const iris_taef2 *net, const float *input, float *output, int h, int w) {
    if (!iris_cuda_offload_available() || !vae_enabled) return 0;
    const int tile = 4096;
    const size_t stride = (size_t)h * w * (net->encoder ? 1 : 64) * 64;
    // Five 3x3 convolutions touch full resolution on both halves (four convs
    // plus the first stride-2 downsample on encode; five convs after the last
    // 2x expansion on decode). Round the halo up to six rows for even alignment.
    const int strip = 128, halo = 6;
    const int full_w = net->encoder ? w : w * 8;
    const size_t extra = tile * 64 * 9 + net->nweights;
    const size_t band = (size_t)(strip + 2 * halo) * full_w * 64;
    const size_t full = (3 * stride + extra) * sizeof(float);
    const size_t limit = adaptive_workspace ? base_workspace : workspace_limit;
    const bool split = full > limit && full > workspace_size &&
                       stride/4 + band < stride;
    const size_t plane = split ? stride/4 : stride;
    const size_t size = 3 * (plane + (split ? band : 0));
    const size_t bytes = (size + extra) * sizeof(float);
    if (!prepare(bytes, 0)) return 0;
    float *base = (float *)workspace;
    float *buf[] = {base, base + plane, base + 2 * plane};
    float *columns = base + size;
    float *weights = columns + tile * 64 * 9;
    if (!upload_f32(weights, net->weights, net->nweights * sizeof(float))) return abort_offload(false);
    const iris_tae_op *last = &net->ops[net->count-1];
    if (!split) {
        if (!upload_f32(base, input, (size_t)h * w * net->ops[0].in * sizeof(float)))
            return abort_offload(false);
        if (!tae_layers(net, 0, net->count, h, w, buf, columns, weights, tile)) return 0;
        if (cudaMemcpyAsync(output, buf[last->b], (size_t)last->out * h * w * sizeof(float),
                            cudaMemcpyDeviceToHost, stream) != cudaSuccess) return abort_offload(false);
    } else if (net->encoder) {
        // Run the full-resolution prefix through the first stride-2 downsample
        // in strips, assemble the half-resolution feature map, then run the rest.
        int stop = 0;
        while (stop < net->count && net->ops[stop].kind != TAE_DOWN) ++stop;
        if (stop >= net->count) return abort_offload(false);
        const int next = stop + 1;
        const int dest = net->ops[stop].b;
        float *bands[] = {base + 3*plane, base + 3*plane + band, base + 3*plane + 2*band};
        const int half_h = h / 2, half_w = w / 2;
        for (int start = 0; start < h; start += strip) {
            const int end = start + strip < h ? start + strip : h;
            const int top = start > halo ? start - halo : 0;
            const int bottom = end + halo < h ? end + halo : h;
            int bh = bottom - top, bw = w;
            if (cudaMemcpy2DAsync(bands[0], (size_t)bh * w * sizeof(float),
                                  input + (size_t)top * w, (size_t)h * w * sizeof(float),
                                  (size_t)bh * w * sizeof(float), net->ops[0].in,
                                  cudaMemcpyHostToDevice, stream) != cudaSuccess)
                return abort_offload(false);
            if (!tae_layers(net, 0, next, bh, bw, bands, columns, weights, tile)) return 0;
            const int keep = (end - start) / 2;
            const int skip_top = (start - top) / 2;
            if (cudaMemcpy2DAsync(buf[dest] + (size_t)(start / 2) * half_w,
                                  (size_t)half_h * half_w * sizeof(float),
                                  bands[dest] + (size_t)skip_top * bw,
                                  (size_t)bh * bw * sizeof(float),
                                  (size_t)keep * half_w * sizeof(float), 64,
                                  cudaMemcpyDeviceToDevice, stream) != cudaSuccess)
                return abort_offload(false);
        }
        h = half_h;
        w = half_w;
        if (!tae_layers(net, next, net->count, h, w, buf, columns, weights, tile)) return 0;
        if (cudaMemcpyAsync(output, buf[last->b], (size_t)last->out * h * w * sizeof(float),
                            cudaMemcpyDeviceToHost, stream) != cudaSuccess) return abort_offload(false);
    } else {
        if (!upload_f32(base, input, (size_t)h * w * net->ops[0].in * sizeof(float)))
            return abort_offload(false);
        // Keep group normalization and all lower resolutions full-frame.
        int stop = net->count;
        while (stop && net->ops[stop-1].kind != TAE_UP) --stop;
        if (!stop) return abort_offload(false);
        --stop;
        if (!tae_layers(net, 0, stop, h, w, buf, columns, weights, tile)) return 0;
        const int source = net->ops[stop].a;
        float *bands[] = {base + 3*plane, base + 3*plane + band, base + 3*plane + 2*band};
        const int height = 2*h, width = 2*w;
        for (int start = 0; start < height; start += strip) {
            const int end = start + strip < height ? start + strip : height;
            const int top = start > halo ? start - halo : 0;
            const int bottom = end + halo < height ? end + halo : height;
            int bh = (bottom - top)/2, bw = w;
            if (cudaMemcpy2DAsync(bands[source], bh*w*sizeof(float),
                                  buf[source]+(top/2)*w, h*w*sizeof(float), bh*w*sizeof(float),
                                  64, cudaMemcpyDeviceToDevice, stream) != cudaSuccess)
                return abort_offload(false);
            if (!tae_layers(net, stop, net->count, bh, bw, bands, columns, weights, tile)) return 0;
            if (cudaMemcpy2DAsync(output+start*width, height*width*sizeof(float),
                                  bands[last->b]+(start-top)*width, bh*bw*sizeof(float),
                                  (end-start)*width*sizeof(float), last->out,
                                  cudaMemcpyDeviceToHost, stream) != cudaSuccess)
                return abort_offload(false);
        }
        h = height;
        w = width;
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess) return abort_offload(false);
    if (iris_verbose) fprintf(stderr, "CUDA offload: TAEF2 %dx%d %s%s\n",
                              net->encoder ? w*8 : w, net->encoder ? h*8 : h,
                              net->encoder ? "encode" : "decode", split ? " in strips" : "");
    return 1;
}

__global__ static void quantize_rows(int8_t *dst, float *scales, const float *src, int cols) {
    __shared__ float maxima[256];
    const int row = blockIdx.x;
    const int lane = threadIdx.x;
    size_t base = static_cast<size_t>(row) * cols;
    float max_abs = 0;
    for (int col = lane; col < cols; col += blockDim.x)
        max_abs = fmaxf(max_abs, fabsf(src[base + col]));
    maxima[lane] = max_abs;
    __syncthreads();
    for (int step = 128; step; step /= 2) {
        if (lane < step) maxima[lane] = fmaxf(maxima[lane], maxima[lane + step]);
        __syncthreads();
    }
    const float scale = maxima[0] > 0 ? maxima[0] / 127.0f : 1.0f;
    if (lane == 0) scales[row] = scale;
    for (int col = lane; col < cols; col += blockDim.x) {
        int value = __float2int_rn(src[base + col] / scale);
        dst[base + col] = static_cast<int8_t>(max(-127, min(127, value)));
    }
}

__global__ static void dequantize_int8(float *dst, const int32_t *src, const float *row_scale,
                                       const float *weight_scale, int cols, size_t count) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count)
        dst[i] = static_cast<float>(src[i]) * row_scale[i / cols] * weight_scale[i % cols];
}

__device__ static float swiglu_value(float value, float up) {
    // Match the CPU's range reduction and polynomial for the exponential.
    float x = -value;
    float e = 0.0f;
    if (x > 88.7f) {
        e = 1e38f;
    } else if (x >= -87.3f) {
        float n = floorf(x * 1.4426950408889634f + 0.5f);
        float r = x - n * 0.6931471805599453f;
        float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f +
                  r * (0.04166667f + r * 0.00833333f))));
        e = __uint_as_float(__float_as_uint(p) + ((unsigned)(int)n << 23));
    }
    return (value / (1.0f + e)) * up;
}

// Pack Q/K/V and the gated MLP rows into the now-idle GEMM input workspace.
__global__ static void pack_int8_swiglu(float *packed, const int32_t *accum,
                                       const float *row_scale, const float *weight_scale,
                                       int out, int qkv_cols, int mlp, size_t count) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int width = qkv_cols + mlp;
    size_t row = i / width;
    int col = i % width;
    size_t pos = row * out + col;
    float value = (float)accum[pos] * row_scale[row] * weight_scale[col];
    if (col >= qkv_cols) {
        float up = (float)accum[pos + mlp] * row_scale[row] * weight_scale[col + mlp];
        value = swiglu_value(value, up);
    }
    packed[i] = value;
}

struct Int8ProjectionBuffers {
    int8_t *input;
    int8_t *weights;
    int32_t *accum;
    float *row_scale;
    float *weight_scale;
};

static size_t int8_projection_bytes(int rows, int in, int out) {
    return align_bytes((size_t)rows * in) + align_bytes((size_t)out * in) +
           align_bytes((size_t)rows * out * sizeof(int32_t)) +
           align_bytes(rows * sizeof(float)) + out * sizeof(float);
}

static Int8ProjectionBuffers int8_projection_buffers(char *base, int rows, int in, int out) {
    int8_t *input = (int8_t *)base;
    int8_t *weights = input + align_bytes((size_t)rows * in);
    int32_t *accum = (int32_t *)(weights + align_bytes((size_t)out * in));
    float *row_scale = (float *)((char *)accum + align_bytes((size_t)rows * out * sizeof(int32_t)));
    float *weight_scale = (float *)((char *)row_scale + align_bytes(rows * sizeof(float)));
    return { input, weights, accum, row_scale, weight_scale };
}

static int int8_project_eligible(int rows, int in, int out, bool short_sequence = false) {
    return projection_eligible(rows, in, out, short_sequence) && in % 4 == 0 && in <= INT32_MAX / (127 * 127);
}

static constexpr int weight_tile = 32;
static constexpr int weight_tile_rows = 8;

__device__ static int8_t unpack_weight(int8_t x) { return x; }
__device__ static float unpack_weight(uint16_t x) { return __uint_as_float((uint32_t)x << 16); }

template<typename Dest, typename Src>
__global__ static void transpose_weight_rows(Dest *dst, const Src *src, int in,
                                            int out, int start_row, int rows) {
    __shared__ Dest tile[weight_tile][weight_tile + 1];
    const int x = threadIdx.x, y = threadIdx.y;
    const int input_col = blockIdx.x * weight_tile + x;
    const int weight_row = blockIdx.y * weight_tile + y;
    for (int j = 0; j < weight_tile; j += weight_tile_rows) {
        if (input_col < in && weight_row + j < rows)
            tile[y + j][x] = unpack_weight(src[(size_t)(weight_row + j) * in + input_col]);
    }
    __syncthreads();
    const int output_row = blockIdx.x * weight_tile + y;
    const int output_col = blockIdx.y * weight_tile + x;
    for (int j = 0; j < weight_tile; j += weight_tile_rows) {
        if (output_row + j < in && output_col < rows)
            dst[(size_t)(output_row + j) * out + start_row + output_col] = tile[x][y + j];
    }
}

// Stream whole BF16 rows into the existing packed buffer and widen directly
// into the layout used by SGEMM NN. Only the measured Klein 4B shapes opt in.
static int project_bf16_device(float *out, const float *input, const uint16_t *src,
                               int rows, int in, int channels, float *weights, size_t packed_bytes) {
    const size_t count = (size_t)in * channels;
    auto *packed = (uint16_t *)((char *)weights + align_bytes(count * sizeof(float)));
    int chunk = 0;
    if (transposed_bf16.enabled && rows >= 768) {
        if (in == 3072 && (channels == 27648 || channels == 9216)) chunk = 3072;
        if ((in == 12288 || in == 9216) && channels == 3072) chunk = 1024;
    }
    const size_t bytes = (size_t)chunk * in * sizeof(uint16_t);
    if (chunk && bytes <= packed_bytes) {
        const dim3 grid(in / weight_tile, chunk / weight_tile);
        const dim3 block(weight_tile, weight_tile_rows);
        for (int first = 0; first < channels; first += chunk) {
            memcpy(staging, src + (size_t)first * in, bytes);
            if (cudaMemcpyAsync(packed, staging, bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess)
                return 0;
            transpose_weight_rows<<<grid, block, 0, stream>>>(weights, packed, in, channels, first, chunk);
            if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(stream) != cudaSuccess)
                return 0;
        }
        const float one = 1.0f, zero = 0.0f;
        const cublasStatus_t status = cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, channels, rows,
            in, &one, weights, channels, input, in, &zero, out, channels);
        if (status == CUBLAS_STATUS_SUCCESS) {
            transposed_bf16.calls++;
            return 1;
        }
        if (status != CUBLAS_STATUS_NOT_SUPPORTED && status != CUBLAS_STATUS_ARCH_MISMATCH &&
            status != CUBLAS_STATUS_INVALID_VALUE) return 0;
        // Re-upload the original layout before retrying with SGEMM TN.
        transposed_bf16.enabled = false;
    }
    return upload_weights(weights, packed, src, count, packed_bytes) &&
           project_f32(out, input, weights, rows, in, channels);
}

// A panel spans the whole reduction dimension. Only the output columns are
// partitioned, and the accumulator always has the full output stride.
static cublasStatus_t int8_gemm(const Int8ProjectionBuffers &buffers, const int8_t *weights,
                               int rows, int in, int out, bool transpose, int start, int cols) {
    const int32_t one = 1, zero = 0;
    return cublasGemmEx(blas, transpose ? CUBLAS_OP_N : CUBLAS_OP_T, CUBLAS_OP_N,
                        cols, rows, in, &one, weights, CUDA_R_8I, transpose ? cols : in,
                        buffers.input, CUDA_R_8I, in, &zero, buffers.accum + start, CUDA_R_32I, out,
                        CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT);
}

enum class Int8Transfer { Original, Transpose, Overlap, Panels };

static int stream_int8_weights(const Int8ProjectionBuffers &buffers, const int8_t *weights,
                               int in, int out, size_t chunk_limit, Int8Transfer mode, int rows = 0) {
    const size_t count = (size_t)in * out;
    const bool panels = mode == Int8Transfer::Panels;
    const bool transpose = mode != Int8Transfer::Original;
    const bool overlap = panels || mode == Int8Transfer::Overlap;
    const cudaStream_t copies = overlap ? uploads.copies : stream;
    // Panel GEMMs need the accumulator for results from the first chunk onward.
    // Fit two raw slots and one transposed panel in the existing weight buffer.
    int8_t *raw = panels ? buffers.weights : (int8_t *)buffers.accum;
    int8_t *matrix = panels ? buffers.weights + 2 * chunk_limit : buffers.weights;
    // Earlier work on the compute stream can still be using this workspace.
    if (overlap && (cudaEventRecord(uploads.ready, stream) != cudaSuccess ||
                    cudaStreamWaitEvent(copies, uploads.ready, 0) != cudaSuccess)) return 0;
    int slot = 0;
    for (size_t offset = 0; offset < count; offset += chunk_limit) {
        const size_t bytes = count - offset < chunk_limit ? count - offset : chunk_limit;
        // A copy releases its host slot. The transpose releases its device slot.
        if (overlap && offset >= 2 * chunk_limit &&
            (cudaEventSynchronize(uploads.copied[slot]) != cudaSuccess ||
             cudaStreamWaitEvent(copies, uploads.transposed[slot], 0) != cudaSuccess)) return 0;
        int8_t *host = (int8_t *)staging + slot * chunk_limit;
        int8_t *upload = transpose ? raw + slot * chunk_limit : buffers.weights + offset;
        memcpy(host, weights + offset, bytes);
        if (cudaMemcpyAsync(upload, host, bytes, cudaMemcpyHostToDevice, copies) != cudaSuccess)
            return 0;
        if (overlap && (cudaEventRecord(uploads.copied[slot], copies) != cudaSuccess ||
                        cudaStreamWaitEvent(stream, uploads.copied[slot], 0) != cudaSuccess)) return 0;
        const int cols = bytes / in;
        const int start = offset / in;
        if (transpose) {
            const dim3 grid((in + weight_tile - 1) / weight_tile, (cols + weight_tile - 1) / weight_tile);
            const dim3 block(weight_tile, weight_tile_rows);
            transpose_weight_rows<<<grid, block, 0, stream>>>(matrix, upload, in, panels ? cols : out,
                                                             panels ? 0 : start, cols);
            if (cudaGetLastError() != cudaSuccess) return 0;
        }
        if (overlap) {
            if (cudaEventRecord(uploads.transposed[slot], stream) != cudaSuccess) return 0;
            slot ^= 1;
        } else if (cudaStreamSynchronize(stream) != cudaSuccess) return 0;
        if (panels && int8_gemm(buffers, matrix, rows, in, out, true, start, cols) != CUBLAS_STATUS_SUCCESS)
            return 0;
    }
    // The next projection may immediately reuse pinned memory. The final GEMM
    // can remain queued because its consumers use the same compute stream.
    if (panels) return cudaStreamSynchronize(copies) == cudaSuccess;
    return !overlap || cudaStreamSynchronize(stream) == cudaSuccess;
}

static bool drain_int8_uploads(void) {
    const cudaError_t copied = cudaStreamSynchronize(uploads.copies);
    const cudaError_t computed = cudaStreamSynchronize(stream);
    cudaGetLastError();
    return copied == cudaSuccess && computed == cudaSuccess;
}

static int upload_transposed_int8(const Int8ProjectionBuffers &buffers, const int8_t *weights,
                                  int in, int out, size_t capacity) {
    // Both pinned storage and the idle accumulator must fit two complete tiles.
    const size_t tile = (size_t)in * weight_tile;
    const size_t limit = capacity / 2 < 4 * mib ? capacity / 2 : 4 * mib;
    const size_t chunk = limit / tile * tile;
    if (chunk && int8_upload_overlap_available()) {
        if (stream_int8_weights(buffers, weights, in, out, chunk, Int8Transfer::Overlap)) {
            uploads.calls++;
            return 1;
        }
        // Drain both streams before reusing either buffer in the serial retry.
        const bool drained = drain_int8_uploads();
        disable_int8_upload_overlap();
        if (!drained) return 0;
    }
    return stream_int8_weights(buffers, weights, in, out, capacity, Int8Transfer::Transpose);
}

static int project_int8_device(const float *dx, const int8_t *weights, const float *scales,
                               int rows, int in, int out, const Int8ProjectionBuffers &buffers,
                               iris_cuda_int8_projection_t role) {
    size_t w_count = (size_t)in * out;
    size_t pin_bytes = capped_staging_bytes(w_count);
    quantize_rows<<<rows, 256, 0, stream>>>(buffers.input, buffers.row_scale, dx, in);
    if (cudaGetLastError() != cudaSuccess ||
        cudaMemcpyAsync(buffers.weight_scale, scales, out * sizeof(float), cudaMemcpyHostToDevice, stream) != cudaSuccess)
        return 0;

    // Restrict transposition to measured Klein 4B shapes with enough tokens
    // to recover the cost of transposing streamed weights.
    TransposedLayout *layout = nullptr;
    int panel_cols = 0;
    if (role == IRIS_CUDA_INT8_SINGLE_INPUT && rows >= 512 && in == 3072 && out == 27648) {
        layout = &transposed_fused;
        panel_cols = 512;
    } else if (role == IRIS_CUDA_INT8_SINGLE_OUTPUT && rows >= 512 && in == 12288 && out == 3072) {
        layout = &transposed_output;
        panel_cols = 256;
    } else if (role == IRIS_CUDA_INT8_DOUBLE_MLP && rows >= 512 &&
               ((in == 3072 && out == 9216) || (in == 9216 && out == 3072))) {
        layout = &transposed_double_mlp;
        panel_cols = in == 3072 ? 768 : 384;
    }
    if (layout && layout->enabled) {
        const size_t panel_bytes = (size_t)panel_cols * in;
        if (int8_panels_enabled && 3 * panel_bytes <= w_count && 2 * panel_bytes <= pin_bytes &&
            int8_upload_overlap_available()) {
            if (stream_int8_weights(buffers, weights, in, out, panel_bytes, Int8Transfer::Panels, rows)) {
                uploads.calls++;
                int8_panel_calls++;
                layout->calls++;
                return 1;
            }
            // Retry the entire matrix with beta = 0, overwriting any partial result.
            int8_panels_enabled = false;
            if (!drain_int8_uploads()) return 0;
        }
        const size_t accum_bytes = (size_t)rows * out * sizeof(int32_t);
        const size_t copy_limit = pin_bytes < accum_bytes ? pin_bytes : accum_bytes;
        const size_t tile_bytes = (size_t)in * weight_tile;
        const size_t chunk_bytes = copy_limit / tile_bytes * tile_bytes;
        if (chunk_bytes) {
            if (!upload_transposed_int8(buffers, weights, in, out, chunk_bytes)) return 0;
            const cublasStatus_t status = int8_gemm(buffers, buffers.weights, rows, in, out, true, 0, out);
            if (status == CUBLAS_STATUS_SUCCESS) {
                layout->calls++;
                return 1;
            }
            if (status != CUBLAS_STATUS_NOT_SUPPORTED && status != CUBLAS_STATUS_ARCH_MISMATCH &&
                status != CUBLAS_STATUS_INVALID_VALUE)
                return 0;
            layout->enabled = false;
        }
    }
    return stream_int8_weights(buffers, weights, in, out, pin_bytes, Int8Transfer::Original) &&
           int8_gemm(buffers, buffers.weights, rows, in, out, false, 0, out) == CUBLAS_STATUS_SUCCESS;
}

int iris_cuda_offload_linear_int8(float *y, const float *x, const int8_t *weights,
                                  const float *scales, int rows, int in, int out, int qkv_cols,
                                  iris_cuda_int8_projection_t role) {
    if (!int8_project_eligible(rows, in, out) || !iris_cuda_offload_available())
        return 0;
    if (qkv_cols && (!single_block_enabled || qkv_cols >= out || (out - qkv_cols) % 2))
        return 0;
    size_t x_count = (size_t)rows * in;
    size_t w_count = (size_t)out * in;
    size_t y_count = (size_t)rows * out;
    size_t x_bytes = align_bytes(x_count * sizeof(float));
    size_t x8_bytes = align_bytes(x_count);
    size_t w_bytes = align_bytes(w_count);
    size_t y_bytes = align_bytes(y_count * sizeof(int32_t));
    size_t row_scale_bytes = align_bytes(rows * sizeof(float));
    int mlp = qkv_cols ? (out - qkv_cols) / 2 : 0;
    size_t download_count = (size_t)rows * (out - mlp);
    size_t accum_offset = x_bytes + x8_bytes + w_bytes;
    if (qkv_cols) {
        size_t compact_bytes = align_bytes(download_count * sizeof(float));
        if (compact_bytes > accum_offset) accum_offset = compact_bytes;
    }
    size_t bytes = accum_offset + y_bytes + row_scale_bytes + out * sizeof(float);
    size_t pin_bytes = capped_staging_bytes(w_count);
    if (!prepare(bytes, pin_bytes)) return 0;
    char *base = (char *)workspace;
    float *dx = (float *)base;
    int8_t *dx8 = (int8_t *)(base + x_bytes);
    int8_t *dw8 = dx8 + x8_bytes;
    int32_t *accum = (int32_t *)(base + accum_offset);
    float *row_scale = (float *)((char *)accum + y_bytes);
    float *weight_scale = (float *)((char *)row_scale + row_scale_bytes);
    if (cudaMemcpyAsync(dx, x, x_count * sizeof(float), cudaMemcpyHostToDevice, stream) != cudaSuccess)
        return abort_offload(false);
    if (!project_int8_device(dx, weights, scales, rows, in, out,
                             { dx8, dw8, accum, row_scale, weight_scale }, role))
        return abort_offload(false);
    if (qkv_cols) {
        pack_int8_swiglu<<<(unsigned)((download_count + 255) / 256), 256, 0, stream>>>(
            dx, accum, row_scale, weight_scale, out, qkv_cols, mlp, download_count);
    } else {
        dequantize_int8<<<(unsigned)((y_count + 255) / 256), 256, 0, stream>>>(
            (float *)accum, accum, row_scale, weight_scale, out, y_count);
    }
    if (cudaGetLastError() == cudaSuccess &&
        cudaMemcpyAsync(y, qkv_cols ? (void *)dx : (void *)accum,
                        download_count * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess &&
        cudaStreamSynchronize(stream) == cudaSuccess) {
        int8_projections++;
        return 1;
    }
    return abort_offload(false);
}

// Reuse projection scratch after the first GEMM and attention scratch after assembly.
int iris_cuda_offload_single_block(float *out, const iris_cuda_single_block_t *block) {
    if (!block || !block->input || !block->norm_q || !block->norm_k ||
        block->seq < IRIS_QUALITY_MIN_ROWS || block->heads < 1 || block->mlp < 1 ||
        block->dim != attention_head_dim || block->text_seq < 0 || block->text_seq > block->seq ||
        (block->text_seq > 0 && (!block->text_cos || !block->text_sin)) ||
        (block->text_seq < block->seq && (!block->image_cos || !block->image_sin)) ||
        !iris_cuda_offload_available() || !attention_enabled || !single_block_enabled)
        return 0;

    const int seq = block->seq;
    const int text_seq = block->text_seq;
    const int heads = block->heads;
    const int dim = block->dim;
    const int mlp = block->mlp;
    const int hidden = heads * dim;
    const int fused_width = 3 * hidden + 2 * mlp;
    const int compact_width = 3 * hidden + mlp;
    const int combined_width = hidden + mlp;
    const bool input_int8 = block->input_int8 != nullptr;
    const bool output_int8 = block->output_int8 != nullptr;
    // A 256x256 image with 128 text rows has just 384 combined rows.
    // Preserve the resident INT8 chain as the prompt padding shrinks.
    const bool adaptive = input_int8 && output_int8 &&
                          (text_seq == IRIS_QUALITY_MIN_ROWS || text_seq == 256);
    if (seq < 512 && !adaptive) return 0;

    if (input_int8) {
        if (!block->input_scales || !int8_project_eligible(seq, hidden, fused_width, adaptive)) return 0;
    } else if (!block->input_bf16) {
        return 0;
    }
    if (output_int8) {
        if (!block->output_scales || !int8_project_eligible(seq, combined_width, hidden, adaptive)) return 0;
    } else if (!block->output_bf16) {
        return 0;
    }

    const size_t matrix_elements = (size_t)seq * hidden;
    const size_t fused_cols = input_int8 ? compact_width : fused_width;
    const size_t fused_elements = (size_t)seq * fused_cols;
    const size_t combined_elements = (size_t)seq * combined_width;
    const size_t matrix_bytes = align_bytes(matrix_elements * sizeof(float));
    const size_t fused_bytes = align_bytes(fused_elements * sizeof(float));
    const size_t combined_bytes = align_bytes(combined_elements * sizeof(float));

    const size_t score_row = (size_t)heads * seq;
    const size_t rope_elements = (size_t)seq * dim;
    const size_t state_bytes = block->chain ? matrix_bytes + (size_t)3 * hidden * sizeof(float) : 0;
    const size_t fixed = (4 * matrix_elements + 2 * rope_elements + 2 * dim) * sizeof(float);
    const int tile = attention_tile(seq, heads, fused_bytes + state_bytes + fixed);
    if (!tile) return 0;
    const size_t attention_bytes = align_bytes(fixed + tile * score_row * sizeof(float));

    const size_t input_weight_count = (size_t)hidden * fused_width;
    const size_t output_weight_count = (size_t)hidden * combined_width;
    const size_t input_packed_bytes = capped_staging_bytes(
        input_weight_count * (input_int8 ? sizeof(int8_t) : sizeof(uint16_t)));
    const size_t output_packed_bytes = capped_staging_bytes(
        output_weight_count * (output_int8 ? sizeof(int8_t) : sizeof(uint16_t)));
    const size_t pin_bytes = input_packed_bytes > output_packed_bytes
                           ? input_packed_bytes : output_packed_bytes;

    size_t input_stage_bytes = matrix_bytes + (input_int8
        ? int8_projection_bytes(seq, hidden, fused_width)
        : align_bytes(input_weight_count * sizeof(float)) + input_packed_bytes);
    const size_t output_stage_bytes = output_int8
        ? int8_projection_bytes(seq, combined_width, hidden)
        : matrix_bytes + align_bytes(output_weight_count * sizeof(float)) + output_packed_bytes;

    // Attention returns either result or K. Once it finishes, Q, V and scores
    // can hold the combined activation. Output projection reuses the fused input.
    size_t combined_offset = fused_bytes + 2 * matrix_bytes;
    if (combined_offset < output_stage_bytes) combined_offset = output_stage_bytes;
    size_t state_offset = combined_offset + combined_bytes;
    if (state_offset < fused_bytes + attention_bytes) state_offset = fused_bytes + attention_bytes;
    if (state_offset + state_bytes > workspace_limit) return 0;
    int chunk = seq;
    // Later blocks must use the first block's state offset even if another
    // application releases memory during the chain.
    const bool continuing = block->chain && !block->chain->first;
    const size_t full = fused_bytes + input_stage_bytes + state_bytes;
    // On WSL, CUDA can report room for a full projection even with another
    // GPU user. Prefer smaller accumulators above 1 GiB in automatic mode.
    if (input_int8 && fused_bytes + input_stage_bytes > state_offset &&
        ((adaptive_workspace && full > projection_target) ||
         (continuing ? full > workspace_size : !workspace_fits(full)))) {
        // Keep the entire normalized input, but only part of the INT32 accumulator.
        while (chunk > 512 && fused_bytes + input_stage_bytes > state_offset) {
            chunk = (chunk + 1) / 2;
            input_stage_bytes = matrix_bytes + int8_projection_bytes(chunk, hidden, fused_width);
        }
    }
    if (state_offset < fused_bytes + input_stage_bytes) state_offset = fused_bytes + input_stage_bytes;
    if (continuing && state_offset + state_bytes > workspace_size) return 0;
    if (!prepare(state_offset + state_bytes, pin_bytes)) return 0;

    float *fused = (float *)workspace;
    char *scratch = (char *)workspace + fused_bytes;
    float *combined = (float *)((char *)workspace + combined_offset);
    float *input = (float *)scratch;
    float *state = (float *)((char *)workspace + state_offset);

    if (!single_block_input(input, state, block->input, seq, hidden, block->eps, block->chain))
        return abort_offload(true);

    if (input_int8) {
        for (int start = 0; start < seq; start += chunk) {
            const int rows = seq - start < chunk ? seq - start : chunk;
            const auto first = int8_projection_buffers(scratch + matrix_bytes, rows, hidden, fused_width);
            if (!project_int8_device(input + (size_t)start * hidden, block->input_int8, block->input_scales,
                                     rows, hidden, fused_width, first, IRIS_CUDA_INT8_SINGLE_INPUT))
                return abort_offload(true);
            const size_t count = (size_t)rows * fused_cols;
            pack_int8_swiglu<<<(count + 255) / 256, 256, 0, stream>>>(
                fused + (size_t)start * fused_cols, first.accum, first.row_scale, first.weight_scale,
                fused_width, 3 * hidden, mlp, count);
            if (cudaGetLastError() != cudaSuccess) return abort_offload(true);
        }
    } else {
        float *weights = (float *)(scratch + matrix_bytes);
        if (!project_bf16_device(fused, input, block->input_bf16, seq, hidden, fused_width,
                                 weights, input_packed_bytes))
            return abort_offload(true);
    }

    if (!single_block_middle(input_int8, combined, fused, (float *)scratch, block->norm_q, block->norm_k,
                             block->text_cos, block->text_sin, block->image_cos, block->image_sin,
                             seq, text_seq, heads, dim, mlp, tile, block->eps))
        return abort_offload(true);

    scratch = (char *)workspace;
    const float *output_device = (const float *)scratch;
    if (output_int8) {
        const auto last = int8_projection_buffers(scratch, seq, combined_width, hidden);
        if (!project_int8_device(combined, block->output_int8, block->output_scales,
                                 seq, combined_width, hidden, last, IRIS_CUDA_INT8_SINGLE_OUTPUT))
            return abort_offload(true);
        dequantize_int8<<<(matrix_elements + 255) / 256, 256, 0, stream>>>(
            (float *)last.accum, last.accum, last.row_scale, last.weight_scale, hidden, matrix_elements);
        if (cudaGetLastError() != cudaSuccess) return abort_offload(true);
        output_device = (const float *)last.accum;
    } else {
        float *weights = (float *)(scratch + matrix_bytes);
        if (!project_bf16_device((float *)scratch, combined, block->output_bf16, seq, combined_width,
                                 hidden, weights, output_packed_bytes))
            return abort_offload(true);
    }

    if (!single_block_output(out, state, output_device, matrix_elements, hidden, block->chain))
        return abort_offload(true);

    if (input_int8) int8_projections++; else projections++;
    if (output_int8) int8_projections++; else projections++;
    attention_calls++;
    if (input_int8 || output_int8) int8_single_block_calls++;
    else single_block_calls++;
    return 1;
}

__global__ static void block_adaln(float *out, const float *state, const float *mod,
                                   int hidden, float eps) {
    __shared__ float scratch[softmax_threads];
    const float *input = state + (size_t)blockIdx.x * hidden;
    float *output = out + (size_t)blockIdx.x * hidden;
    float sum = 0.0f;
    for (int col = threadIdx.x; col < hidden; col += blockDim.x) sum += input[col];
    const float mean = reduce_row(sum, scratch, false) / hidden;
    float sq = 0.0f;
    for (int col = threadIdx.x; col < hidden; col += blockDim.x) {
        const float delta = input[col] - mean;
        sq += delta * delta;
    }
    const float inv = 1.0f / sqrtf(reduce_row(sq, scratch, false) / hidden + eps);
    for (int col = threadIdx.x; col < hidden; col += blockDim.x)
        output[col] = ((input[col] - mean) * inv) * (1.0f + mod[hidden + col]) + mod[col];
}

__global__ static void double_qk_rope(float *q, float *k, const float *qw, const float *kw,
                                      const float *cosine, const float *sine, int heads, float eps) {
    __shared__ float scratch[softmax_threads];
    const int d = threadIdx.x;
    const int token = blockIdx.x / heads;
    size_t index = (size_t)blockIdx.x * attention_head_dim + d;
    float a = q[index], b = k[index];
    const size_t angle = (size_t)token * attention_head_dim + (d & ~1);
    normalize_qk_rope(a, b, scratch, qw[d], kw[d], cosine[angle], sine[angle], d, eps);
    q[index] = a;
    k[index] = b;
}

__global__ static void block_gated_add(float *state, const float *projection,
                                       const float *gate, int hidden, size_t count) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) state[i] += gate[i % hidden] * projection[i];
}

__global__ static void double_swiglu(float *gate, const int32_t *up,
                                      const float *row_scale, const float *weight_scale,
                                      int mlp, size_t count) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        const float u = (float)up[i] * row_scale[i / mlp] * weight_scale[i % mlp];
        gate[i] = swiglu_value(gate[i], u);
    }
}

static int double_project_f32(float *out, const float *input, const uint16_t *bf16,
                              int rows, int in, int channels, char *scratch,
                              const iris_int8_matrix_t *matrix = nullptr) {
    const size_t count = (size_t)in * channels;
    float *weights = (float *)scratch;
    if (matrix && matrix->weights) {
        float *scales = weights + count;
        if (!upload_f32(scales, matrix->scales, channels * sizeof(float)) ||
            !upload_weights(weights, scales + channels, matrix->weights, count,
                            capped_staging_bytes(count), scales, in)) return 0;
        return project_f32(out, input, weights, rows, in, channels);
    }
    return project_bf16_device(out, input, bf16, rows, in, channels, weights,
                               capped_staging_bytes(count * sizeof(uint16_t)));
}

__global__ static void double_swiglu_f32(float *gate, const float *up, size_t count) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) gate[i] = swiglu_value(gate[i], up[i]);
}

static int double_ffn_bf16(float *state, float *norm, float *gate, char *scratch,
                            const iris_cuda_double_stream_t &data, const float *mod,
                            int hidden, int mlp, float eps) {
    const int rows = data.rows;
    const size_t gate_count = (size_t)rows * mlp;
    const size_t state_count = (size_t)rows * hidden;
    float *up = gate + gate_count;
    block_adaln<<<rows, softmax_threads, 0, stream>>>(norm, state, mod, hidden, eps);
    if (cudaGetLastError() != cudaSuccess ||
        !double_project_f32(gate, norm, data.mlp_gate_bf16, rows, hidden, mlp, scratch) ||
        !double_project_f32(up, norm, data.mlp_up_bf16, rows, hidden, mlp, scratch))
        return 0;
    double_swiglu_f32<<<(gate_count + 255) / 256, 256, 0, stream>>>(gate, up, gate_count);
    if (cudaGetLastError() != cudaSuccess ||
        !double_project_f32(norm, gate, data.mlp_down_bf16, rows, mlp, hidden, scratch))
        return 0;
    block_gated_add<<<(state_count + 255) / 256, 256, 0, stream>>>(
        state, norm, mod + 2 * hidden, hidden, state_count);
    return cudaGetLastError() == cudaSuccess;
}

static int double_ffn_int8(float *state, float *norm, float *gate, char *scratch,
                       const iris_cuda_double_stream_t &data, const float *mod,
                       int hidden, int mlp, float eps) {
    const int rows = data.rows;
    const size_t gate_count = (size_t)rows * mlp;
    const size_t state_count = (size_t)rows * hidden;
    const auto in = int8_projection_buffers(scratch, rows, hidden, mlp);
    const auto out = int8_projection_buffers(scratch, rows, mlp, hidden);
    block_adaln<<<rows, softmax_threads, 0, stream>>>(norm, state, mod, hidden, eps);
    if (cudaGetLastError() != cudaSuccess ||
        !project_int8_device(norm, data.mlp_input, data.mlp_input_scales, rows, hidden, mlp, in,
                             IRIS_CUDA_INT8_DOUBLE_MLP))
        return 0;
    dequantize_int8<<<(gate_count + 255) / 256, 256, 0, stream>>>(
        gate, in.accum, in.row_scale, in.weight_scale, mlp, gate_count);
    if (cudaGetLastError() != cudaSuccess ||
        !project_int8_device(norm, data.mlp_input + (size_t)hidden * mlp,
                             data.mlp_input_scales + mlp, rows, hidden, mlp, in,
                             IRIS_CUDA_INT8_DOUBLE_MLP))
        return 0;
    double_swiglu<<<(gate_count + 255) / 256, 256, 0, stream>>>(
        gate, in.accum, in.row_scale, in.weight_scale, mlp, gate_count);
    if (cudaGetLastError() != cudaSuccess ||
        !project_int8_device(gate, data.mlp_output, data.mlp_output_scales, rows, mlp, hidden, out,
                             IRIS_CUDA_INT8_DOUBLE_MLP))
        return 0;
    dequantize_int8<<<(state_count + 255) / 256, 256, 0, stream>>>(
        (float *)out.accum, out.accum, out.row_scale, out.weight_scale, hidden, state_count);
    if (cudaGetLastError() != cudaSuccess) return 0;
    block_gated_add<<<(state_count + 255) / 256, 256, 0, stream>>>(
        state, (const float *)out.accum, mod + 2 * hidden, hidden, state_count);
    return cudaGetLastError() == cudaSuccess;
}

int iris_cuda_offload_double_block(float *host_result, const iris_cuda_double_stream_t *text,
                                 const iris_cuda_double_stream_t *image,
                                 int heads, int dim, int mlp, float eps) {
    if (!iris_cuda_offload_available() || !attention_enabled || !joint_attention_enabled ||
        heads < 1 || dim != attention_head_dim || mlp < 1) return 0;
    const int hidden = heads * dim;
    const int seq = text->rows + image->rows;
    const int rows_max = text->rows > image->rows ? text->rows : image->rows;
    const iris_cuda_double_stream_t *parts[] = {text, image};
    const bool int8_mlp = text->mlp_input != nullptr;
    for (const auto *part : parts) {
        if (!projection_eligible(part->rows, hidden, hidden, part == text) ||
            !part->state || !part->mod || !part->cosine || !part->sine ||
            (!part->q && !part->attention_int8.q.weights) ||
            (!part->k && !part->attention_int8.k.weights) ||
            (!part->v && !part->attention_int8.v.weights) ||
            (!part->attention_out && !part->attention_int8.out.weights) ||
            !part->norm_q || !part->norm_k)
            return 0;
        if (int8_mlp) {
            if (!int8_project_eligible(part->rows, hidden, mlp, part == text) ||
                !int8_project_eligible(part->rows, mlp, hidden, part == text) ||
                !part->mlp_input || !part->mlp_output || !part->mlp_input_scales || !part->mlp_output_scales)
                return 0;
        } else if (!part->mlp_gate_bf16 || !part->mlp_up_bf16 || !part->mlp_down_bf16 ||
                   !projection_eligible(part->rows, hidden, mlp, part == text)) {
            return 0;
        }
    }

    const auto ffn = int8_mlp ? double_ffn_int8 : double_ffn_bf16;
    const size_t matrix_elements = (size_t)seq * hidden;
    const size_t matrix_bytes = align_bytes(matrix_elements * sizeof(float));
    const size_t norm_bytes = align_bytes((size_t)rows_max * hidden * sizeof(float));
    const size_t mod_bytes = align_bytes((size_t)12 * hidden * sizeof(float));
    const size_t score_row = (size_t)heads * seq;
    const size_t rope_elements = (size_t)seq * dim;
    const size_t gate_bytes = align_bytes((size_t)rows_max * mlp * sizeof(float) * (int8_mlp ? 1 : 2));
    const size_t attention_weights = (size_t)hidden * hidden;
    const size_t mlp_weights = (size_t)mlp * hidden;
    const size_t max_bf16_count = !int8_mlp && mlp_weights > attention_weights ? mlp_weights : attention_weights;
    const size_t bf16_bytes = max_bf16_count * sizeof(uint16_t);
    const size_t packed_bytes = capped_staging_bytes(bf16_bytes);
    size_t projection_bytes = align_bytes(max_bf16_count * sizeof(float)) + packed_bytes;
    // The INT8 upload shares the BF16 scratch and also needs one scale per row.
    const size_t int8_attention_bytes = (attention_weights + hidden) * sizeof(float) +
                                        capped_staging_bytes(attention_weights);
    if (int8_attention_bytes > projection_bytes) projection_bytes = int8_attention_bytes;
    if (int8_mlp) {
        const size_t input_scratch = int8_projection_bytes(rows_max, hidden, mlp);
        const size_t output_scratch = int8_projection_bytes(rows_max, mlp, hidden);
        if (input_scratch > projection_bytes) projection_bytes = input_scratch;
        if (output_scratch > projection_bytes) projection_bytes = output_scratch;
    }
    const size_t outside = matrix_bytes + norm_bytes + mod_bytes + projection_bytes;
    const size_t fixed = (4 * matrix_elements + 2 * rope_elements + 4 * dim) * sizeof(float);
    const int tile = attention_tile(seq, heads, outside + fixed);
    if (!tile) return 0;
    const size_t attention_bytes = align_bytes(fixed + tile * score_row * sizeof(float));
    const size_t middle_bytes = gate_bytes > attention_bytes ? gate_bytes : attention_bytes;
    const size_t bytes = outside + middle_bytes;
    const size_t largest_upload = int8_mlp && mlp_weights > bf16_bytes ? mlp_weights : bf16_bytes;
    const size_t pin_bytes = capped_staging_bytes(largest_upload);
    if (!prepare(bytes, pin_bytes)) return 0;

    // Both streams share the normalization and projection buffers.
    char *base = (char *)workspace;
    float *state = (float *)base;
    float *norm = (float *)(base + matrix_bytes);
    float *mod = (float *)(base + matrix_bytes + norm_bytes);
    float *q = (float *)(base + matrix_bytes + norm_bytes + mod_bytes);
    float *k = q + matrix_elements;
    float *v = k + matrix_elements;
    float *result = v + matrix_elements;
    float *scores = result + matrix_elements;
    float *cosine = scores + tile * score_row;
    float *sine = cosine + rope_elements;
    float *norm_weights = sine + rope_elements;
    char *scratch = (char *)q + middle_bytes;

    for (int part = 0; part < 2; part++) {
        const auto &data = *parts[part];
        const size_t first = part ? text->rows : 0;
        const size_t offset = first * hidden;
        const size_t rope_offset = first * dim;
        const size_t rope_bytes = (size_t)data.rows * dim * sizeof(float);
        float *part_mod = mod + (size_t)part * 6 * hidden;
        float *qw = norm_weights + part * 2 * dim;
        float *kw = qw + dim;
        if (!upload_f32(state + offset, data.state, (size_t)data.rows * hidden * sizeof(float)) ||
            !upload_f32(part_mod, data.mod, (size_t)6 * hidden * sizeof(float)) ||
            !upload_f32(cosine + rope_offset, data.cosine, rope_bytes) ||
            !upload_f32(sine + rope_offset, data.sine, rope_bytes) ||
            !upload_f32(qw, data.norm_q, dim * sizeof(float)) ||
            !upload_f32(kw, data.norm_k, dim * sizeof(float)))
            goto failed;
        block_adaln<<<data.rows, softmax_threads, 0, stream>>>(norm, state + offset, part_mod, hidden, eps);
        if (cudaGetLastError() != cudaSuccess ||
            !double_project_f32(q + offset, norm, data.q, data.rows, hidden, hidden, scratch,
                                &data.attention_int8.q) ||
            !double_project_f32(k + offset, norm, data.k, data.rows, hidden, hidden, scratch,
                                &data.attention_int8.k) ||
            !double_project_f32(v + offset, norm, data.v, data.rows, hidden, hidden, scratch,
                                &data.attention_int8.v))
            goto failed;
        double_qk_rope<<<data.rows * heads, dim, 0, stream>>>(
            q + offset, k + offset, qw, kw, cosine + rope_offset, sine + rope_offset, heads, eps);
        if (cudaGetLastError() != cudaSuccess) goto failed;
    }

    result = device_attention(result, q, k, v, scores, seq, heads, dim, tile, 1.0f / sqrtf((float)dim));
    if (!result) goto failed;
    interleave_heads<<<(matrix_elements + 255) / 256, 256, 0, stream>>>(q, result, seq, heads, dim, matrix_elements);
    if (cudaGetLastError() != cudaSuccess) goto failed;
    for (int part = 0; part < 2; part++) {
        const auto &data = *parts[part];
        const size_t first = part ? text->rows : 0;
        const size_t offset = first * hidden;
        const size_t count = (size_t)data.rows * hidden;
        if (!double_project_f32(norm, q + offset, data.attention_out, data.rows, hidden, hidden, scratch,
                                &data.attention_int8.out))
            goto failed;
        block_gated_add<<<(count + 255) / 256, 256, 0, stream>>>(
            state + offset, norm, mod + (part * 6 + 2) * hidden, hidden, count);
        if (cudaGetLastError() != cudaSuccess) goto failed;
    }

    // Joint attention and its output projections are finished. Reuse that arena for the MLP.
    if (!ffn(state, norm, q, scratch, *text, mod + 3 * hidden, hidden, mlp, eps) ||
        !ffn(state + (size_t)text->rows * hidden, norm, q, scratch, *image,
                    mod + 9 * hidden, hidden, mlp, eps) ||
        cudaMemcpyAsync(host_result, state, matrix_elements * sizeof(float), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess)
        goto failed;

    projections += int8_mlp ? 8 : 14;
    if (int8_mlp) int8_projections += 6;
    joint_attention_calls++;
    resident_double_blocks++;
    return 1;

failed:
    return abort_offload(true);
}
