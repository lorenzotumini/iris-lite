/* CUDA routing policy. No runtime calls here so the choices can also be
 * checked on machines without a GPU. */
#ifndef IRIS_CUDA_POLICY_H
#define IRIS_CUDA_POLICY_H

#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    IRIS_CUDA_AUTO, IRIS_CUDA_DEVICE, IRIS_CUDA_STREAM,
    IRIS_CUDA_HYBRID, IRIS_CUDA_CPU, IRIS_CUDA_INVALID
} iris_cuda_mode_t;

static inline iris_cuda_mode_t iris_cuda_parse_mode(const char *s) {
    if (!s || !*s || !strcmp(s, "auto")) return IRIS_CUDA_AUTO;
    if (!strcmp(s, "device")) return IRIS_CUDA_DEVICE;
    if (!strcmp(s, "stream")) return IRIS_CUDA_STREAM;
    if (!strcmp(s, "hybrid")) return IRIS_CUDA_HYBRID;
    if (!strcmp(s, "cpu")) return IRIS_CUDA_CPU;
    return IRIS_CUDA_INVALID;
}

static inline const char *iris_cuda_mode_name(iris_cuda_mode_t mode) {
    switch (mode) {
        case IRIS_CUDA_AUTO: return "auto";
        case IRIS_CUDA_DEVICE: return "device";
        case IRIS_CUDA_STREAM: return "stream";
        case IRIS_CUDA_HYBRID: return "hybrid";
        case IRIS_CUDA_CPU: return "cpu";
        default: return "invalid";
    }
}

#ifdef IRIS_CUDA_UNIFIED
iris_cuda_mode_t iris_cuda_active_mode(void);
unsigned int iris_cuda_mode_generation(void);
static inline iris_cuda_mode_t iris_cuda_mode(void) {
    return iris_cuda_active_mode();
}
#else
static inline iris_cuda_mode_t iris_cuda_mode(void) {
    return iris_cuda_parse_mode(getenv("IRIS_CUDA_MODE"));
}
static inline unsigned int iris_cuda_mode_generation(void) {
    return 0;
}
#endif

static inline int iris_cuda_use_device(iris_cuda_mode_t mode, int major) {
    return major >= 7 && (mode == IRIS_CUDA_AUTO || mode == IRIS_CUDA_DEVICE ||
                          mode == IRIS_CUDA_STREAM);
}

/* Volta/Turing (SM 7.x) lack native BF16 tensor cores, so the device
 * backend uses IEEE FP16 inputs with FP32 accumulation instead. */
static inline int iris_cuda_use_fp16(int major) {
    return major == 7;
}

/* Match dev_ensure_flux: FP32 x/out, BF16 norm/h/cat, two FP32 RoPE
 * tables of half a head each, and FP32/BF16 input staging. */
static inline size_t iris_cuda_flux_activations(size_t seq, size_t in_elems,
                                                size_t dim, size_t mlp,
                                                size_t channels, size_t head_dim) {
    size_t out = dim > channels ? dim : channels;
    return seq * (4 * (dim + out + head_dim) + 2 * (5 * dim + 3 * mlp)) + 6 * in_elems;
}

/* A streamed double block needs both streams. The same space accommodates
 * the two alternating single blocks. Leave room for CUDA library scratch
 * and allocator rounding. */
static inline size_t iris_cuda_flux_reserve(size_t activations, size_t block) {
    return activations + block + ((size_t)256 << 20);
}

/* The denoiser releases streamed slots before decode, but keeps its
 * activations. TAEF2 needs three 64-channel FP32 planes at output size,
 * plus space for weights and im2col. Large decodes can run in strips.
 * Keep the conservative 2 GiB floor for the original VAE. */
static inline size_t iris_cuda_flux_cache_reserve(size_t activations, size_t block,
                                                  size_t image_rows, int tiny) {
    size_t reserve = iris_cuda_flux_reserve(activations, block);
    size_t floor = (size_t)2 << 30;
    if (tiny) {
        size_t decode = image_rows * 16 * 16 * 3 * 64 * sizeof(float) + ((size_t)32 << 20);
        size_t need = iris_cuda_flux_reserve(activations, decode);
        if (need < floor) floor = need;
    }
    return reserve > floor ? reserve : floor;
}

static inline int iris_cuda_prefer_hybrid(iris_cuda_mode_t mode, size_t free_bytes,
                                           size_t shared, size_t reserve) {
    return mode == IRIS_CUDA_AUTO && (free_bytes < shared || free_bytes - shared < reserve);
}

/* Releasing tf->dev only helps if auto mode can switch to hybrid or if
 * cached transformer blocks can be given back to make room. */
static inline int iris_cuda_should_evict_flux(iris_cuda_mode_t mode, int resident_blocks) {
    return mode == IRIS_CUDA_AUTO || resident_blocks > 0;
}

static inline size_t iris_cuda_weight_budget(iris_cuda_mode_t mode, size_t free_bytes,
                                              size_t reserve) {
    if (mode == IRIS_CUDA_STREAM) return 0;
    /* Other models have no activation estimate yet. */
    if (!reserve) reserve = (size_t)2 << 30;
    return free_bytes > reserve ? free_bytes - reserve : 0;
}

#ifdef __cplusplus
}
#endif

#endif
