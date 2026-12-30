/*
 * Iris - C Image Generation Engine
 *
 * A dependency-free C inference engine for image synthesis models.
 * Supports FLUX.2 Klein and Z-Image-Turbo model families.
 *
 * Usage:
 *   iris_ctx *ctx = iris_load_dir("path/to/model");
 *   if (!ctx) { handle error }
 *
 *   iris_params params = IRIS_PARAMS_DEFAULT;
 *   iris_image *img = iris_generate(ctx, "a cat sitting on a rainbow", &params);
 *   iris_image_save(img, "output.png");
 *   iris_image_free(img);
 *   iris_free(ctx);
 */

#ifndef IRIS_H
#define IRIS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ========================================================================
 * Configuration Constants
 * ======================================================================== */

/* Model architecture constants (same across model sizes) */
#define IRIS_LATENT_CHANNELS    128  /* Flux: 32*2*2, Z-Image: 16*2*2=64 */

/* VAE architecture */
#define IRIS_VAE_Z_CHANNELS     32   /* Flux default; Z-Image uses 16 */
#define IRIS_VAE_BASE_CH        128
#define IRIS_VAE_CH_MULT_0      1
#define IRIS_VAE_CH_MULT_1      2
#define IRIS_VAE_CH_MULT_2      4
#define IRIS_VAE_CH_MULT_3      4
#define IRIS_VAE_NUM_RES        2
#define IRIS_VAE_GROUPS         32
#define IRIS_VAE_MAX_DIM        1792  /* Max image dimension for VAE */

/* Tokenizer */
#define IRIS_MAX_SEQ_LEN        512
#define IRIS_QUALITY_MIN_ROWS   128  /* Smallest adaptive Quality context */
#define IRIS_RDM_SEQ_LEN         48  /* Fast, including the chat template */
#define IRIS_RDM_SIZE           512  /* Fast training resolution */
#define IRIS_VOCAB_HASH_SIZE    150001

/* Sampling */
#define IRIS_MAX_STEPS          256

/* ========================================================================
 * Opaque Types
 * ======================================================================== */

typedef struct iris_ctx iris_ctx;
typedef struct iris_image iris_image;
typedef struct iris_tokenizer iris_tokenizer;

/* ========================================================================
 * Image Structure
 * ======================================================================== */

struct iris_image {
    int width;
    int height;
    int channels;       /* 3 for RGB, 4 for RGBA */
    uint8_t *data;      /* Row-major, channel-interleaved */
};

/* ========================================================================
 * Generation Parameters
 * ======================================================================== */

/* Schedule type: 0 = model default (sigmoid for Flux, flowmatch for Z-Image) */
enum {
    IRIS_SCHEDULE_DEFAULT   = 0,
    IRIS_SCHEDULE_LINEAR    = 1,
    IRIS_SCHEDULE_POWER     = 2,
    IRIS_SCHEDULE_SIGMOID   = 3,  /* Flux shifted sigmoid */
    IRIS_SCHEDULE_FLOWMATCH = 4,  /* Z-Image FlowMatch Euler */
    IRIS_SCHEDULE_COMPOSITION = 5, /* Quality, 3 steps: earlier second evaluation */
    IRIS_SCHEDULE_DETAIL      = 6, /* Quality, 3 steps: later last evaluation */
    /* Distilled FLUX.2 Klein 4B, four steps. Fractions apply to both dimensions. */
    IRIS_SCHEDULE_PROGRESSIVE_BALANCED = 7, /* 1/2, 1/2, 3/4, full */
    IRIS_SCHEDULE_PROGRESSIVE_REFINED  = 8, /* 1/2, 1/2, full, full */
    IRIS_SCHEDULE_PROGRESSIVE_PREVIEW  = 9, /* choose after step 2 */
};

typedef struct {
    int width;              /* Output width (default: 256) */
    int height;             /* Output height (default: 256) */
    int num_steps;          /* 0 selects the checkpoint default, including 1 for Fast */
    int64_t seed;           /* Random seed (-1 for random) */
    float guidance;         /* CFG guidance scale (0 = auto from model type) */
    int schedule;           /* Schedule type (IRIS_SCHEDULE_*) */
    float power_alpha;      /* Exponent for power schedule (default: 2.0) */
} iris_params;

/* Default parameters */
#define IRIS_DEFAULT_WIDTH  256
#define IRIS_DEFAULT_HEIGHT 256
#define IRIS_PARAMS_DEFAULT { IRIS_DEFAULT_WIDTH, IRIS_DEFAULT_HEIGHT, 0, -1, 0.0f, IRIS_SCHEDULE_DEFAULT, 2.0f }

/* ========================================================================
 * Core API
 * ======================================================================== */

/*
 * Load model from HuggingFace-style directory containing safetensors files.
 * Directory should contain: vae/, transformer/, tokenizer/ subdirectories.
 * Returns NULL on error.
 */
iris_ctx *iris_load_dir(const char *model_dir);

/* AUTO prefers installed TAEF2 weights for compatible FLUX.2 models.
 * iris_load_dir_with_decoder(..., IRIS_DECODER_ORIGINAL) preserves both
 * original paths. Use iris_load_dir_with_vae to select them independently. */
typedef enum {
    IRIS_ENCODER_AUTO,
    IRIS_ENCODER_ORIGINAL,
    IRIS_ENCODER_TAEF2
} iris_encoder;
typedef enum {
    IRIS_DECODER_AUTO,
    IRIS_DECODER_ORIGINAL,
    IRIS_DECODER_TAEF2
} iris_decoder;
iris_ctx *iris_load_dir_with_decoder(const char *model_dir, iris_decoder decoder);
iris_ctx *iris_load_dir_with_vae(const char *model_dir, iris_encoder encoder, iris_decoder decoder);
/* Switch the FLUX.2 reference encoder on an open context (clears cached
 * reference latents when the active encoder changes). Returns 0 or -1. */
int iris_set_encoder(iris_ctx *ctx, iris_encoder encoder);
const char *iris_encoder_name(const iris_ctx *ctx);
const char *iris_decoder_name(const iris_ctx *ctx);

/*
 * Free model and all associated resources.
 */
void iris_free(iris_ctx *ctx);

/*
 * Release the text encoder and any cached GPU weights.
 * Call this after encoding if you don't need to encode more prompts.
 * The encoder will be reloaded automatically if needed for a new prompt.
 */
void iris_release_text_encoder(iris_ctx *ctx);

/* Unified CUDA keeps a resident FLUX.2 text encoder between prompts when it
 * fits alongside the denoiser. Disable for a one-shot workload (distilled
 * models then stream layers) and release any existing encoder cache. Enabled by default. */
void iris_set_text_encoder_cache(iris_ctx *ctx, int enable);

/*
 * Enable mmap mode for text encoder (--mmap).
 * Uses memory-mapped bf16 weights directly instead of converting to f32.
 * Reduces memory usage from ~16GB to ~8GB but is slower due to on-the-fly conversion.
 * Call this after iris_load_dir() and before first generation.
 */
void iris_set_mmap(iris_ctx *ctx, int enable);

/* Reuse FLUX.2 reference encodings in this context (off by default).
 * Retains up to four exact pixel/latent pairs within 8 MiB. Disabling
 * releases the entries. iris_encode_image still returns a caller-owned copy. */
void iris_set_reference_cache(iris_ctx *ctx, int enable);

/*
 * Check if model is distilled or base (with CFG).
 * Returns 1 for distilled, 0 for base.
 */
int iris_is_distilled(iris_ctx *ctx);

/* One-step FLUX.2 Klein RDM (Iris Lite Fast). */
int iris_is_rdm(iris_ctx *ctx);

/* Check schedule compatibility before generation. Composition and detail
 * require three Quality steps. Progressive sampling requires four distilled
 * Klein 4B steps (0 selects auto). Returns 0 on success, -1 with iris_get_error()
 * on failure. Generation also performs this check. */
int iris_validate_schedule(const iris_ctx *ctx, const iris_params *params);

/*
 * Check if model is Z-Image (S3-DiT architecture).
 * Returns 1 for Z-Image, 0 for Flux.
 */
int iris_is_zimage(iris_ctx *ctx);

/*
 * Check if model is FLUX.3 (Image Klein).
 */
int iris_is_flux3(iris_ctx *ctx);

/*
 * Default number of steps and guidance scale for the loaded model.
 */
int iris_default_steps(iris_ctx *ctx);
float iris_default_guidance(iris_ctx *ctx);

/*
 * Force base model mode (overrides autodetection).
 * Call after iris_load_dir() if model_index.json is missing.
 */
void iris_set_base_mode(iris_ctx *ctx);

/*
 * Text-to-image generation.
 * Returns newly allocated image, caller must free with iris_image_free().
 * Returns NULL on error.
 */
iris_image *iris_generate(iris_ctx *ctx, const char *prompt,
                          const iris_params *params);

/*
 * Image-to-image generation.
 * Takes an input image and modifies it according to the prompt.
 * Uses in-context conditioning: the reference image is passed as additional
 * tokens that the model attends to during generation.
 */
iris_image *iris_img2img(iris_ctx *ctx, const char *prompt,
                         const iris_image *input, const iris_params *params);

/*
 * Multi-reference generation (up to 4 reference images for klein).
 */
iris_image *iris_multiref(iris_ctx *ctx, const char *prompt,
                          const iris_image **refs, int num_refs,
                          const iris_params *params);

/*
 * Debug: img2img using Python's exact inputs from /tmp/py_*.bin files.
 * Used for comparing C and Python implementations.
 */
iris_image *iris_img2img_debug_py(iris_ctx *ctx, const iris_params *params);

/*
 * Text-to-image generation with pre-computed embeddings.
 * text_emb: float array of shape [text_seq, text_dim]
 * text_seq: embedding rows returned by iris_encode_text (exactly 48 for Fast)
 */
iris_image *iris_generate_with_embeddings(iris_ctx *ctx,
                                           const float *text_emb, int text_seq,
                                           const iris_params *params);

/*
 * Generate image with external embeddings and external noise.
 * For testing and debugging to match Python exactly. Progressive
 * schedules require seeded noise and cannot use this entry point.
 * noise: [latent_channels, height/16, width/16] in NCHW format
 * noise_size: total number of floats in noise array
 */
iris_image *iris_generate_with_embeddings_and_noise(iris_ctx *ctx,
                                                     const float *text_emb, int text_seq,
                                                     const float *noise, int noise_size,
                                                     const iris_params *params);

/* ========================================================================
 * Image I/O
 * ======================================================================== */

/*
 * Load image from file (PNG or PPM).
 * Returns NULL on error.
 */
iris_image *iris_image_load(const char *path);
/* Returns -1 in seed if the input has no Iris PNG seed. */
iris_image *iris_image_load_with_seed(const char *path, int64_t *seed);

typedef enum {
    IRIS_UPSCALE_NONE, IRIS_UPSCALE_FAST, IRIS_UPSCALE_QUALITY
} iris_upscale_mode;

/* 2x final RGB enlargement. Quality requires the optional x2plus weights.
 * Returns a new image or NULL. The input stays owned by the caller. */
int iris_upscale_available(iris_upscale_mode mode);
iris_image *iris_upscale(const iris_image *image, iris_upscale_mode mode);

/*
 * Save image to file (format determined by extension).
 * Supports: .png, .ppm
 * Returns 0 on success, -1 on error.
 */
int iris_image_save(const iris_image *img, const char *path);

/*
 * Save image to PNG with seed embedded as metadata.
 * The seed is stored in a tEXt chunk with keyword "iris:seed".
 * Returns 0 on success, -1 on error.
 */
int iris_image_save_with_seed(const iris_image *img, const char *path, int64_t seed);

/*
 * Create a new image with given dimensions.
 */
iris_image *iris_image_create(int width, int height, int channels);

/*
 * Free image memory.
 */
void iris_image_free(iris_image *img);

/*
 * Resize image (Lanczos-3, antialiased when downscaling).
 */
iris_image *iris_image_resize(const iris_image *img, int new_width, int new_height);

/* ========================================================================
 * Utility Functions
 * ======================================================================== */

/*
 * Set random seed for reproducible generation.
 */
void iris_set_seed(int64_t seed);

/*
 * Get model info string.
 */
const char *iris_model_info(iris_ctx *ctx);

/*
 * Get text embedding dimension (7680 for 4B, varies by model).
 */
int iris_text_dim(iris_ctx *ctx);

/* Rows in a saved FLUX.2 prompt. Returns zero for variable-length models. */
int iris_text_rows(iris_ctx *ctx);

/* Prompt encoding only. Use zero for the model default, 512 for the
 * original FLUX.2 context, or IRIS_TEXT_CONTEXT_ADAPTIVE for distilled
 * Klein 4B (128/256/512 rows). Returns -1 for an unsupported mode. */
#define IRIS_TEXT_CONTEXT_ADAPTIVE (-1)
int iris_set_text_context(iris_ctx *ctx, int rows);

/* Select the CUDA execution mode for unified CUDA builds:
 * "auto" (default), "device", "stream", "hybrid", or "cpu".
 * Pass NULL to clear any override and follow IRIS_CUDA_MODE ("auto" if unset).
 * Returns 0 on success or -1 with iris_get_error() on an invalid or unsupported mode. */
int iris_set_cuda_mode(const char *mode);
const char *iris_get_cuda_mode(void);

/* Query the compiled backend and currently active execution path.
 * Safe to call before loading a model (initializes the backend if needed). */
typedef struct {
    const char *backend;    /* Build backend: "cuda", "cuda-offload", "rocm", "mps", "blas", or "cpu" */
    const char *device;     /* Device name (e.g. GPU model), "disabled", or "none" */
    const char *execution;  /* Active execution path: "device", "hybrid", or "cpu" */
    const char *cuda_mode;  /* Requested CUDA mode ("auto", "device", "stream", "hybrid", "cpu") */
    int gpu_available;      /* 1 if a GPU execution path is currently active */
    int compact_available;  /* 1 if the GPU device backend runs compact INT8/BF16 */
} iris_backend_info;

void iris_get_backend_info(iris_backend_info *info);

/*
 * Check if model has non-commercial license (e.g., 9B model).
 */
int iris_is_non_commercial(iris_ctx *ctx);

/*
 * License notice to show the user for models with usage restrictions,
 * or NULL for permissively licensed models.
 */
const char *iris_license_notice(iris_ctx *ctx);

/*
 * Get last error message.
 */
const char *iris_get_error(void);

/*
 * Set step image callback to receive decoded images after each denoising step.
 * Useful for visualizing the generation process.
 * Pass NULL to disable. The callback receives images that must NOT be freed.
 */
typedef void (*iris_step_image_cb_t)(int step, int total, const iris_image *img);
void iris_set_step_image_callback(iris_ctx *ctx, iris_step_image_cb_t callback);

/* FLUX.2 clean predictions before the final step. Steps are one-based.
 * The borrowed FP32 latent [1, IRIS_LATENT_CHANNELS, h, w] is valid only
 * during the callback. Progressive predictions use the current step size.
 * Copy it to retain it, or use iris_decode_latent().
 * No image is decoded automatically. Pass NULL to disable. Returns -1 for
 * unsupported models. One-step runs produce no intermediate predictions. */
typedef void (*iris_prediction_cb_t)(int step, int total, const float *latent,
                                     int h, int w, void *user);
int iris_set_prediction_callback(iris_ctx *ctx, iris_prediction_cb_t callback, void *user);

/* Required for IRIS_SCHEDULE_PROGRESSIVE_PREVIEW. Receives the borrowed
 * clean prediction instead of the regular step-2 prediction callback.
 * Return IRIS_SCHEDULE_PROGRESSIVE_BALANCED or IRIS_SCHEDULE_PROGRESSIVE_REFINED
 * to finish in the same call. Return 0 to stop (generation returns NULL).
 * Decode or copy the preview before returning. Do not start another run
 * inside the callback, since the current run still owns the noise stream. */
typedef int (*iris_progressive_cb_t)(const float *latent, int h, int w, void *user);
void iris_set_progressive_callback(iris_ctx *ctx, iris_progressive_cb_t callback, void *user);

/* ========================================================================
 * Advanced / Low-level API
 * ======================================================================== */

/*
 * Encode image to latent space using VAE encoder.
 * Returns latent tensor [1, 128, H/16, W/16].
 * Caller must free() the returned pointer.
 */
float *iris_encode_image(iris_ctx *ctx, const iris_image *img,
                         int *out_h, int *out_w);

/*
 * Decode latent to image using VAE decoder.
 */
iris_image *iris_decode_latent(iris_ctx *ctx, const float *latent,
                               int latent_h, int latent_w);

/*
 * Encode text prompt to embeddings.
 * Returns embedding tensor [1, seq_len, 7680].
 * Caller must free() the returned pointer.
 */
float *iris_encode_text(iris_ctx *ctx, const char *prompt, int *out_seq_len);

/*
 * Save raw FP32 prompt embeddings for distilled models or Z-Image.
 * The output path must be new. Returns 0 on success or -1 on error.
 */
int iris_save_text_embeddings(iris_ctx *ctx, const char *prompt, const char *path);

/*
 * Run single denoising step.
 * z: current latent [1, 128, H, W]
 * t: timestep (0.0 to 1.0)
 * text_emb: text embeddings
 * Returns velocity prediction.
 */
float *iris_denoise_step(iris_ctx *ctx, const float *z, float t,
                         const float *text_emb, int text_len,
                         int latent_h, int latent_w);

#ifdef __cplusplus
}
#endif

#endif /* IRIS_H */
