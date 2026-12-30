/*
 * Iris Main Implementation
 *
 * Main entry point for the Iris inference engine.
 * Ties together all components: tokenizer, text encoder, VAE, transformer, sampling.
 */

#include "iris.h"
#include "iris_sample.h"
#include "iris_upscale.h"
#ifdef USE_CUDA_OFFLOAD
#include "iris_cuda_offload.h"
#endif
#ifdef IRIS_DEV
#include "iris_dev.h"
#endif
#include "iris_cuda_policy.h"
#include "iris_kernels.h"
#include "iris_safetensors.h"
#include "iris_qwen3.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <sys/stat.h>
#include <unistd.h>

#ifdef USE_METAL
#include "iris_metal.h"
#endif

/* ========================================================================
 * Forward Declarations for Internal Types
 * ======================================================================== */

typedef struct iris_tokenizer iris_tokenizer;
typedef struct iris_vae iris_vae_t;
typedef struct iris_transformer_flux iris_transformer_flux_t;

/* Internal function declarations */
extern iris_tokenizer *iris_tokenizer_load(const char *path);
extern void iris_tokenizer_free(iris_tokenizer *tok);
extern int *iris_tokenize(iris_tokenizer *tok, const char *text,
                          int *num_tokens, int max_len);

extern iris_vae_t *iris_vae_load(FILE *f);
extern iris_vae_t *iris_vae_load_taef2(const char *path, const char *original);
extern int iris_vae_use_taef2_encoder(iris_vae_t *vae, const char *path);
extern iris_vae_t *iris_vae_load_safetensors(safetensors_file_t *sf);
extern iris_vae_t *iris_vae_load_safetensors_ex(safetensors_file_t *sf,
                                                  int z_channels,
                                                  float scaling_factor,
                                                  float shift_factor);
extern void iris_vae_free(iris_vae_t *vae);
extern float *iris_vae_encode(iris_vae_t *vae, const float *img,
                              int batch, int H, int W, int *out_h, int *out_w);
extern iris_image *iris_vae_decode(iris_vae_t *vae, const float *latent,
                                   int batch, int latent_h, int latent_w);
#if defined(IRIS_DEV) && !defined(USE_METAL)
extern void iris_vae_set_memory_callbacks(iris_vae_t *vae, void *opaque,
                                          int (*encode)(void *), int (*decode)(void *));
static int iris_release_transformers_for_decode(void *opaque);
#ifdef IRIS_CUDA_UNIFIED
static int iris_release_for_encode(void *opaque);
#endif
#endif
extern float *iris_image_to_tensor(const iris_image *img);

extern iris_transformer_flux_t *iris_transformer_load_flux(FILE *f);
extern iris_transformer_flux_t *iris_transformer_load_safetensors_flux(const char *model_dir);
extern iris_transformer_flux_t *iris_transformer_load_safetensors_mmap_flux(const char *model_dir);
extern void iris_transformer_free_flux(iris_transformer_flux_t *tf);
#ifdef IRIS_CUDA_UNIFIED
extern void iris_transformer_set_cuda_context_flux(iris_transformer_flux_t *tf, iris_ctx *ctx, iris_decoder decoder);
extern void iris_transformer_release_device_flux(iris_transformer_flux_t *tf);
#endif
extern int iris_transformer_has_dev_flux(const iris_transformer_flux_t *tf);
extern float *iris_transformer_forward_flux(iris_transformer_flux_t *tf,
                                        const float *img_latent, int img_h, int img_w,
                                        const float *txt_emb, int txt_seq,
                                        float timestep);


extern float *iris_schedule_linear(int num_steps);
extern float *iris_schedule_power(int num_steps, float alpha);
extern float *iris_schedule_flux(int num_steps, int image_seq_len);
extern float *iris_schedule_zimage(int num_steps, int image_seq_len);
extern float *iris_schedule_flux3(int num_steps);
extern float *iris_init_noise(int batch, int channels, int h, int w, int64_t seed);

/* FLUX.3 transformer and sampling */
typedef struct iris_transformer_flux3 iris_transformer_flux3_t;
extern iris_transformer_flux3_t *iris_transformer_load_flux3(const char *model_dir);
extern void iris_transformer_free_flux3(iris_transformer_flux3_t *tf);
extern float *iris_sample_euler_flux3(void *transformer,
                                      const float *z, int channels, int h, int w,
                                      const float *text_emb, int text_seq,
                                      const float *uncond_emb, int uncond_seq,
                                      const float *const *refs, const int *ref_h,
                                      const int *ref_w, int num_refs,
                                      const float *schedule, int num_steps,
                                      float guidance,
                                      void (*progress_callback)(int step, int total));

/* Z-Image transformer and sampling */
typedef struct zi_transformer zi_transformer_t;
extern zi_transformer_t *zi_transformer_load_safetensors(const char *model_dir,
                                                           int dim, int n_heads,
                                                           int n_layers, int n_refiner,
                                                           int cap_feat_dim, int in_channels,
                                                           int patch_size, float rope_theta,
                                                           const int *axes_dims);
extern void iris_transformer_free_zimage(zi_transformer_t *tf);
extern float *iris_sample_euler_zimage(void *transformer,
                                        float *z, int batch, int channels, int h, int w,
                                        int patch_size,
                                        const float *cap_feats, int cap_seq,
                                        const float *schedule, int num_steps,
                                        void (*progress_callback)(int step, int total));

/* Each Quality preset replaces one interior time on the three-step grid
 * with the corresponding four-step time at the same resolution. */
static float *iris_selected_schedule(const iris_params *p, int image_seq_len) {
    switch (p->schedule) {
    case IRIS_SCHEDULE_LINEAR:    return iris_schedule_linear(p->num_steps);
    case IRIS_SCHEDULE_POWER:     return iris_schedule_power(p->num_steps, p->power_alpha);
    case IRIS_SCHEDULE_FLOWMATCH: return iris_schedule_zimage(p->num_steps, image_seq_len);
    case IRIS_SCHEDULE_COMPOSITION:
    case IRIS_SCHEDULE_DETAIL: {
        float *three = iris_schedule_flux(3, image_seq_len);
        float *four = iris_schedule_flux(4, image_seq_len);
        if (p->schedule == IRIS_SCHEDULE_COMPOSITION)
            three[1] = four[1];
        else
            three[2] = four[3];
        free(four);
        return three;
    }
    default:                      return iris_schedule_flux(p->num_steps, image_seq_len);
    }
}

/* Return schedule for FLUX.3 models based on params.
 * Default is FlowMatch with FLUX.3's large static shift; overrides: linear,
 * power, sigmoid, flowmatch (Z-Image's shift). */
static float *iris_selected_flux3_schedule(const iris_params *p, int image_seq_len) {
    switch (p->schedule) {
    case IRIS_SCHEDULE_LINEAR:    return iris_schedule_linear(p->num_steps);
    case IRIS_SCHEDULE_POWER:     return iris_schedule_power(p->num_steps, p->power_alpha);
    case IRIS_SCHEDULE_SIGMOID:   return iris_schedule_flux(p->num_steps, image_seq_len);
    case IRIS_SCHEDULE_FLOWMATCH: return iris_schedule_zimage(p->num_steps, image_seq_len);
    default:                      return iris_schedule_flux3(p->num_steps);
    }
}

/* Return schedule for Z-Image models based on params.
 * Default is FlowMatch Euler; overrides: linear, power, sigmoid. */
static float *iris_selected_zimage_schedule(const iris_params *p, int image_seq_len) {
    switch (p->schedule) {
    case IRIS_SCHEDULE_LINEAR:  return iris_schedule_linear(p->num_steps);
    case IRIS_SCHEDULE_POWER:   return iris_schedule_power(p->num_steps, p->power_alpha);
    case IRIS_SCHEDULE_SIGMOID: return iris_schedule_flux(p->num_steps, image_seq_len);
    default:                    return iris_schedule_zimage(p->num_steps, image_seq_len);
    }
}

/* ========================================================================
 * Text Encoder (Qwen3)
 * ======================================================================== */

/* Qwen3 text encoder is implemented in iris_qwen3.c */

/* ========================================================================
 * Main Context Structure
 * ======================================================================== */

#define REF_CACHE_SLOTS 4
#define REF_CACHE_BYTES (8u * 1024 * 1024)

typedef struct {
    int width, height, channels;
    size_t bytes;
    float *latent;  /* Followed by the exact input pixels in the same allocation. */
} iris_cached_ref;

struct iris_ctx {
    /* Components */
    iris_tokenizer *tokenizer;
    qwen3_encoder_t *qwen3_encoder;
    int disable_text_cache;
    iris_vae_t *vae;
    iris_encoder encoder;
    iris_decoder decoder;
    iris_prediction_sink predictions;
    iris_transformer_flux_t *transformer;
    zi_transformer_t *zi_transformer;
    iris_transformer_flux3_t *flux3_transformer;

    /* Configuration */
    int max_width;
    int max_height;
    int default_steps;
    float default_guidance;
    int is_distilled;  /* 1 = distilled, 0 = base with CFG */
    int is_rdm;        /* Fast uses a different transformer and text context */
    int is_quality;
    int adaptive_context;
    int text_dim;      /* Text embedding dimension (7680 for 4B, varies for 9B) */
    int is_non_commercial; /* 1 if model has non-commercial license (9B) */
    int num_heads;     /* Transformer attention heads (24 for 4B, 32 for 9B) */
    int is_zimage;     /* 1 = Z-Image S3-DiT, 0 = Flux MMDiT */
    int is_flux3;      /* 1 = FLUX.3 Image Klein */

    /* Z-Image specific config (from transformer/config.json) */
    int zi_dim;            /* Hidden dim (3840) */
    int zi_n_layers;       /* Main transformer layers (30) */
    int zi_n_refiner;      /* Noise/context refiner layers (2) */
    int zi_cap_feat_dim;   /* Caption feature dim (2560) */
    int zi_in_channels;    /* VAE latent channels (16) */
    int zi_patch_size;     /* Spatial patch size (2) */
    float zi_rope_theta;   /* RoPE theta (256.0) */
    int zi_axes_dims[3];   /* RoPE axis dims [32, 48, 48] */
    int zi_latent_channels;/* Patchified latent channels (64 = 16*2*2) */

    /* VAE config (read from vae/config.json) */
    int vae_z_channels;    /* Latent channels before patchify (32 Flux, 16 Z-Image) */
    float vae_scaling;     /* Scaling factor (0.3611 for Z-Image, 0 = use batch norm) */
    float vae_shift;       /* Shift factor (0.1159 for Z-Image, 0 = use batch norm) */

    /* Model info */
    char model_name[64];
    char model_version[32];
    char model_dir[512];  /* For reloading text encoder if released */

    /* Memory mode */
    int use_mmap;  /* Use mmap for text encoder (lower memory, slower) */
    int in_sampling; /* Guard against freeing active transformer during preview decode */
    int cache_refs, cached_count;
    iris_cached_ref cached_refs[REF_CACHE_SLOTS];  /* Most recently used first */
};

/* Global error message */
static char g_error_msg[256] = {0};

const char *iris_get_error(void) {
    return g_error_msg;
}

static void set_error(const char *msg) {
    strncpy(g_error_msg, msg, sizeof(g_error_msg) - 1);
    g_error_msg[sizeof(g_error_msg) - 1] = '\0';
}

#ifdef IRIS_CUDA_UNIFIED
static int g_cuda_mode_set = 0;
static iris_cuda_mode_t g_cuda_mode_override = IRIS_CUDA_AUTO;
static unsigned int g_cuda_mode_gen = 0;

iris_cuda_mode_t iris_cuda_active_mode(void) {
    if (g_cuda_mode_set) return g_cuda_mode_override;
    return iris_cuda_parse_mode(getenv("IRIS_CUDA_MODE"));
}

unsigned int iris_cuda_mode_generation(void) {
    return g_cuda_mode_gen;
}
#endif

int iris_set_cuda_mode(const char *mode) {
    if (!mode) {
#ifdef IRIS_CUDA_UNIFIED
        iris_cuda_mode_t before = iris_cuda_active_mode();
        g_cuda_mode_set = 0;
        iris_cuda_mode_t active = iris_cuda_active_mode();
        if (active != before) g_cuda_mode_gen++;
        if (active == IRIS_CUDA_HYBRID || active == IRIS_CUDA_CPU)
            iris_dev_release_scratch();
        if (active == IRIS_CUDA_CPU)
            iris_cuda_offload_trim();
#endif
        return 0;
    }
    if (!*mode) {
        set_error("Invalid CUDA mode (choose auto, device, stream, hybrid or cpu)");
        return -1;
    }
    iris_cuda_mode_t parsed = iris_cuda_parse_mode(mode);
    if (parsed == IRIS_CUDA_INVALID) {
        set_error("Invalid CUDA mode (choose auto, device, stream, hybrid or cpu)");
        return -1;
    }
#ifdef IRIS_CUDA_UNIFIED
    iris_cuda_mode_t before = iris_cuda_active_mode();
    g_cuda_mode_override = parsed;
    g_cuda_mode_set = 1;
    if (parsed != before) g_cuda_mode_gen++;
    if (parsed == IRIS_CUDA_HYBRID || parsed == IRIS_CUDA_CPU)
        iris_dev_release_scratch();
    if (parsed == IRIS_CUDA_CPU)
        iris_cuda_offload_trim();
    return 0;
#else
    if (parsed == IRIS_CUDA_AUTO) return 0;
    set_error("CUDA mode selection requires the unified CUDA build");
    return -1;
#endif
}

const char *iris_get_cuda_mode(void) {
#ifdef IRIS_CUDA_UNIFIED
    return iris_cuda_mode_name(iris_cuda_active_mode());
#else
    return "auto";
#endif
}

void iris_get_backend_info(iris_backend_info *info) {
    if (!info) return;
    memset(info, 0, sizeof(*info));
    info->cuda_mode = iris_get_cuda_mode();
#ifdef IRIS_CUDA_UNIFIED
    iris_dev_init();
    int dev = iris_dev_available();
    int hyb = !dev && iris_cuda_offload_available();
    info->backend = iris_dev_backend_name();
    info->device = iris_dev_name();
    info->execution = dev ? "device" : hyb ? "hybrid" : "cpu";
    info->gpu_available = dev || hyb;
    info->compact_available = iris_dev_compact_available();
#elif defined(USE_CUDA_OFFLOAD)
    int hyb = iris_cuda_offload_available();
    info->backend = "cuda-offload";
    info->device = iris_cuda_offload_device_name();
    info->execution = hyb ? "hybrid" : "cpu";
    info->gpu_available = hyb;
#elif defined(USE_METAL)
#ifdef IRIS_DEV
    iris_dev_init();
    int dev = iris_dev_available();
#else
    int dev = 0;
#endif
    int metal = iris_metal_available();
    info->backend = "mps";
#ifdef IRIS_DEV
    info->device = dev ? iris_dev_name() : metal ? "Apple Silicon" : "none";
#else
    info->device = metal ? "Apple Silicon" : "none";
#endif
    info->execution = (dev || metal) ? "device" : "cpu";
    info->gpu_available = dev || metal;
#elif defined(IRIS_DEV)
    iris_dev_init();
    int dev = iris_dev_available();
    info->backend = iris_dev_backend_name();
    info->device = iris_dev_name();
    info->execution = dev ? "device" : "cpu";
    info->gpu_available = dev;
    info->compact_available = iris_dev_compact_available();
#elif defined(USE_BLAS)
    info->backend = "blas";
    info->device = "CPU";
    info->execution = "cpu";
#else
    info->backend = "cpu";
    info->device = "CPU";
    info->execution = "cpu";
#endif
}

int iris_set_prediction_callback(iris_ctx *ctx, iris_prediction_cb_t callback, void *user) {
    if (!ctx || (callback && (ctx->is_zimage || ctx->is_flux3 || ctx->is_rdm))) {
        set_error("Predicted previews require a multi-step FLUX.2 model");
        return -1;
    }
    ctx->predictions.callback = callback;
    ctx->predictions.user = callback ? user : NULL;
    return 0;
}

void iris_set_progressive_callback(iris_ctx *ctx, iris_progressive_cb_t callback, void *user) {
    if (!ctx) return;
    ctx->predictions.choose = callback;
    ctx->predictions.choose_user = callback ? user : NULL;
}

void iris_set_step_image_callback(iris_ctx *ctx, iris_step_image_cb_t callback) {
    iris_step_image_callback = callback;
    iris_step_image_vae = callback ? ctx->vae : NULL;
}

/* ========================================================================
 * Model Loading from HuggingFace-style directory with safetensors files
 * ======================================================================== */

static int file_exists(const char *path) {
    struct stat st;
    return stat(path, &st) == 0;
}

static int cache_path(char *path, size_t size, const char *name) {
    int n;
    const char *cache = getenv("XDG_CACHE_HOME");
    if (cache && *cache == '/') {
        n = snprintf(path, size, "%s/iris-lite/%s", cache, name);
    } else {
        const char *home = getenv("HOME");
        if (!home || !*home) return 0;
        n = snprintf(path, size, "%s/.cache/iris-lite/%s", home, name);
    }
    return n >= 0 && (size_t)n < size && file_exists(path);
}

static int find_taef2(char *path, size_t size, const char *dir) {
    int n = snprintf(path, size, "%s/vae/taef2.safetensors", dir);
    if (n >= 0 && (size_t)n < size && file_exists(path)) return 1;
    return cache_path(path, size, "taef2.safetensors");
}

int iris_x2_path(char *path, size_t size) {
    const char *override = getenv("IRIS_X2PLUS_PATH");
    if (override && *override) {
        if (strlen(override) >= size) return 0;
        strcpy(path, override);
    } else if (!cache_path(path, size, "x2plus.bin")) return 0;
    struct stat st;
    return stat(path, &st) == 0 && S_ISREG(st.st_mode) &&
           st.st_size == (long)(IRIS_X2_WEIGHTS * sizeof(float)) && access(path, R_OK) == 0;
}

int iris_upscale_available(iris_upscale_mode mode) {
    char path[4096];
    return mode == IRIS_UPSCALE_FAST ||
           (mode == IRIS_UPSCALE_QUALITY && iris_x2_path(path, sizeof(path)));
}

/* Published Quality weights predate the Fast variant field. Check both
 * compact headers so a shared encoder or a directory name is insufficient. */
static int compact_weights(const char *dir, const char *name) {
    char path[1024];
    int n = snprintf(path, sizeof(path), "%s/%s", dir, name);
    if (n < 0 || (size_t)n >= sizeof(path) || !file_exists(path)) return 0;
    safetensors_file_t *sf = safetensors_open(path);
    if (!sf) return 0;
    int compact = safetensors_compact_int8_valid(sf);
    safetensors_close(sf);
    return compact;
}

static int distilled_klein_4b(const iris_ctx *ctx) {
    return ctx->is_distilled && !ctx->is_rdm && !ctx->is_zimage &&
           !ctx->is_flux3 && ctx->num_heads == 24 && ctx->text_dim == 7680;
}

iris_ctx *iris_load_dir(const char *model_dir) {
    return iris_load_dir_with_decoder(model_dir, IRIS_DECODER_AUTO);
}

iris_ctx *iris_load_dir_with_decoder(const char *model_dir, iris_decoder decoder) {
    iris_encoder encoder = decoder == IRIS_DECODER_ORIGINAL ? IRIS_ENCODER_ORIGINAL : IRIS_ENCODER_AUTO;
    return iris_load_dir_with_vae(model_dir, encoder, decoder);
}

const char *iris_encoder_name(const iris_ctx *ctx) {
    return ctx && ctx->encoder == IRIS_ENCODER_TAEF2 ? "taef2" : "original";
}

const char *iris_decoder_name(const iris_ctx *ctx) {
    return ctx && ctx->decoder == IRIS_DECODER_TAEF2 ? "taef2" : "original";
}

/* Main model loading entry point. Parses model_index.json to auto-detect
 * the model type (Flux vs Z-Image, distilled vs base), then reads
 * transformer/config.json and vae/config.json for architecture parameters
 * (hidden dim, heads, layers, etc.). Load the selected decoder eagerly.
 * The text encoder and transformer are deferred to generation time. */
iris_ctx *iris_load_dir_with_vae(const char *model_dir, iris_encoder encoder, iris_decoder decoder) {
    char path[1024];
    if (!model_dir || (encoder != IRIS_ENCODER_AUTO && encoder != IRIS_ENCODER_ORIGINAL &&
                       encoder != IRIS_ENCODER_TAEF2) ||
        (decoder != IRIS_DECODER_AUTO && decoder != IRIS_DECODER_ORIGINAL && decoder != IRIS_DECODER_TAEF2)) {
        set_error("Invalid model directory, image encoder or decoder");
        return NULL;
    }

#ifdef IRIS_CUDA_UNIFIED
    /* Library callers need the same selection as the CLI. This is a no-op
     * when the device backend has already been initialized. */
    if (iris_cuda_mode() == IRIS_CUDA_INVALID) {
        set_error("Invalid IRIS_CUDA_MODE (choose auto, device, stream, hybrid or cpu)");
        return NULL;
    }
    iris_dev_init();
#endif
    iris_ctx *ctx = calloc(1, sizeof(iris_ctx));
    if (!ctx) {
        set_error("Out of memory");
        return NULL;
    }

    /* Set defaults - max 1792x1792 (requires ~18GB VAE work buffers) */
    ctx->max_width = IRIS_VAE_MAX_DIM;
    ctx->max_height = IRIS_VAE_MAX_DIM;
#ifdef IRIS_CUDA_UNIFIED
    ctx->use_mmap = 1;
#endif
    strncpy(ctx->model_version, "1.0", sizeof(ctx->model_version) - 1);
    strncpy(ctx->model_dir, model_dir, sizeof(ctx->model_dir) - 1);

    /* Autodetect model type from model_index.json.
     * Distilled model has "is_distilled": true, base model does not.
     * Z-Image has "_class_name": "ZImagePipeline". */
    ctx->is_distilled = 1;  /* Default to distilled */
    ctx->is_zimage = 0;
    snprintf(path, sizeof(path), "%s/model_index.json", model_dir);
    if (file_exists(path)) {
        FILE *f = fopen(path, "r");
        if (f) {
            char buf[4096];
            size_t n = fread(buf, 1, sizeof(buf) - 1, f);
            buf[n] = '\0';
            fclose(f);
            /* Check for Z-Image pipeline */
            if (strstr(buf, "ZImagePipeline") || strstr(buf, "Z-Image")) {
                ctx->is_zimage = 1;
            }
            /* If "is_distilled" is present and true, it's distilled.
             * If absent, it's the base model. */
            if (!strstr(buf, "\"is_distilled\": true") &&
                !strstr(buf, "\"is_distilled\":true")) {
                ctx->is_distilled = 0;
            }
        }
    }

    /* Read transformer/config.json to determine model size and architecture. */
    int num_heads = 24;  /* default 4B */
    ctx->text_dim = 7680;  /* default 4B: 3 * 2560 */
    snprintf(path, sizeof(path), "%s/transformer/config.json", model_dir);
    if (file_exists(path)) {
        FILE *f = fopen(path, "r");
        if (f) {
            char buf[8192];
            size_t n = fread(buf, 1, sizeof(buf) - 1, f);
            buf[n] = '\0';
            fclose(f);
            char *p;
            if ((p = strstr(buf, "\"num_attention_heads\""))) {
                if ((p = strchr(p, ':'))) num_heads = atoi(p + 1);
            }
            int joint_dim = 0;
            if ((p = strstr(buf, "\"joint_attention_dim\""))) {
                if ((p = strchr(p, ':'))) joint_dim = atoi(p + 1);
            }
            if (joint_dim > 0) ctx->text_dim = joint_dim;

            /* RDM has the same tensor shapes as ordinary Klein. Only the
             * variant in the transformer's own config selects this profile. */
            if ((p = strstr(buf, "\"iris_lite_variant\""))) {
                const char variant[] = "\"flux2-klein-4b-rdm-v1\"";
                p = strchr(p, ':');
                if (p) p += 1 + strspn(p + 1, " \t\r\n");
                if (!p || strncmp(p, variant, sizeof(variant) - 1) ||
                    !ctx->is_distilled || ctx->is_zimage || num_heads != 24 ||
                    joint_dim != 7680 || !strstr(buf, "\"Flux2Transformer2DModel\"")) {
                    set_error("Unsupported or incompatible Iris Lite transformer variant");
                    free(ctx);
                    return NULL;
                }
                ctx->is_rdm = 1;
            }

            /* Z-Image autodetection: look for Z-Image-specific fields */
            if ((p = strstr(buf, "\"cap_feat_dim\""))) {
                ctx->is_zimage = 1;
            }

            /* FLUX.3: step-distilled checkpoints are flow maps */
            if (strstr(buf, "Flux3Transformer2DModel")) {
                ctx->is_flux3 = 1;
                ctx->is_distilled = 0;
                if ((p = strstr(buf, "\"flow_map\"")) && (p = strchr(p, ':'))) {
                    p += 1 + strspn(p + 1, " ");
                    ctx->is_distilled = strncmp(p, "true", 4) == 0;
                }
            }

            /* Parse Z-Image config if detected */
            if (ctx->is_zimage) {
                /* dim (hidden size) */
                ctx->zi_dim = 3840;
                if ((p = strstr(buf, "\"dim\""))) {
                    char *colon = strchr(p, ':');
                    if (colon) ctx->zi_dim = atoi(colon + 1);
                }
                num_heads = ctx->zi_dim / 128;  /* head_dim = 128 */

                /* n_layers */
                ctx->zi_n_layers = 30;
                if ((p = strstr(buf, "\"n_layers\""))) {
                    char *colon = strchr(p, ':');
                    if (colon) ctx->zi_n_layers = atoi(colon + 1);
                }

                /* n_refiner_layers */
                ctx->zi_n_refiner = 2;
                if ((p = strstr(buf, "\"n_refiner_layers\""))) {
                    char *colon = strchr(p, ':');
                    if (colon) ctx->zi_n_refiner = atoi(colon + 1);
                }

                /* cap_feat_dim */
                ctx->zi_cap_feat_dim = 2560;
                if ((p = strstr(buf, "\"cap_feat_dim\""))) {
                    char *colon = strchr(p, ':');
                    if (colon) ctx->zi_cap_feat_dim = atoi(colon + 1);
                }

                /* in_channels */
                ctx->zi_in_channels = 16;
                if ((p = strstr(buf, "\"in_channels\""))) {
                    char *colon = strchr(p, ':');
                    if (colon) ctx->zi_in_channels = atoi(colon + 1);
                }

                /* patch_size */
                ctx->zi_patch_size = 2;
                if ((p = strstr(buf, "\"patch_size\""))) {
                    char *colon = strchr(p, ':');
                    if (colon) ctx->zi_patch_size = atoi(colon + 1);
                }

                /* rope_theta */
                ctx->zi_rope_theta = 256.0f;
                if ((p = strstr(buf, "\"rope_theta\""))) {
                    char *colon = strchr(p, ':');
                    if (colon) ctx->zi_rope_theta = atof(colon + 1);
                }

                /* axes_dims - parse JSON array [32, 48, 48] */
                ctx->zi_axes_dims[0] = 32;
                ctx->zi_axes_dims[1] = 48;
                ctx->zi_axes_dims[2] = 48;
                if ((p = strstr(buf, "\"axes_dims\""))) {
                    char *bracket = strchr(p, '[');
                    if (bracket) {
                        ctx->zi_axes_dims[0] = atoi(bracket + 1);
                        char *comma1 = strchr(bracket, ',');
                        if (comma1) {
                            ctx->zi_axes_dims[1] = atoi(comma1 + 1);
                            char *comma2 = strchr(comma1 + 1, ',');
                            if (comma2) {
                                ctx->zi_axes_dims[2] = atoi(comma2 + 1);
                            }
                        }
                    }
                }

                /* Derived values */
                ctx->zi_latent_channels = ctx->zi_in_channels *
                                          ctx->zi_patch_size * ctx->zi_patch_size;
                ctx->text_dim = ctx->zi_cap_feat_dim;  /* 2560 for Z-Image */
            }
        }
    }

    /* Read vae/config.json for Z-Image scaling/shift factors */
    ctx->vae_z_channels = IRIS_VAE_Z_CHANNELS;  /* default: 32 */
    ctx->vae_scaling = 0.0f;
    ctx->vae_shift = 0.0f;
    snprintf(path, sizeof(path), "%s/vae/config.json", model_dir);
    if (file_exists(path)) {
        FILE *f = fopen(path, "r");
        if (f) {
            char buf[4096];
            size_t n = fread(buf, 1, sizeof(buf) - 1, f);
            buf[n] = '\0';
            fclose(f);
            char *p;
            if ((p = strstr(buf, "\"latent_channels\""))) {
                char *colon = strchr(p, ':');
                if (colon) {
                    int lc = atoi(colon + 1);
                    if (lc > 0) ctx->vae_z_channels = lc;
                }
            }
            if ((p = strstr(buf, "\"scaling_factor\""))) {
                char *colon = strchr(p, ':');
                if (colon) ctx->vae_scaling = atof(colon + 1);
            }
            if ((p = strstr(buf, "\"shift_factor\""))) {
                char *colon = strchr(p, ':');
                if (colon) ctx->vae_shift = atof(colon + 1);
            }
        }
    }

    /* Determine model variant name based on architecture. */
    if (ctx->is_zimage) {
        int hidden_size = ctx->zi_dim;
        const char *size_label = "6B";  /* Z-Image-Turbo is 6B */
        if (hidden_size != 3840) {
            size_label = (hidden_size > 3840) ? "large" : "small";
        }
        ctx->is_non_commercial = 0;  /* Z-Image is Apache 2.0 */
        ctx->num_heads = num_heads;
        ctx->default_steps = 9;       /* 8 NFE = 9 scheduler steps */
        ctx->default_guidance = 0.0f; /* No CFG for Z-Image-Turbo */
        ctx->is_distilled = 1;        /* Treat as distilled (no CFG) */
        snprintf(ctx->model_name, sizeof(ctx->model_name),
                 "Z-Image-Turbo-%s", size_label);
    } else if (ctx->is_flux3) {
        ctx->num_heads = num_heads;
        ctx->is_non_commercial = 1;   /* FLUX Kommunity License */
        ctx->default_steps = ctx->is_distilled ? 16 : 50;
        ctx->default_guidance = ctx->is_distilled ? 0.0f : 3.5f;
        snprintf(ctx->model_name, sizeof(ctx->model_name),
                 ctx->is_distilled ? "FLUX.3-image-klein" : "FLUX.3-image-klein-base");
    } else {
        int hidden_size = num_heads * 128;  /* head_dim is always 128 */
        const char *size_label = (hidden_size > 3072) ? "9B" : "4B";
        ctx->is_non_commercial = (hidden_size > 3072) ? 1 : 0;
        ctx->num_heads = num_heads;

        if (ctx->is_distilled) {
            ctx->default_steps = ctx->is_rdm ? 1 : 4;
            ctx->default_guidance = 1.0f;
            snprintf(ctx->model_name, sizeof(ctx->model_name),
                     "FLUX.2-klein-%s%s", size_label, ctx->is_rdm ? " RDM (Iris Lite Fast)" : "");
        } else {
            ctx->default_steps = 50;
            ctx->default_guidance = 4.0f;
            snprintf(ctx->model_name, sizeof(ctx->model_name),
                     "FLUX.2-klein-base-%s", size_label);
        }
    }

    ctx->is_quality = distilled_klein_4b(ctx) &&
        compact_weights(model_dir, "text_encoder/model.safetensors") &&
        compact_weights(model_dir, "transformer/diffusion_pytorch_model.safetensors");
    ctx->adaptive_context = ctx->is_quality;

    /* Select once per context, independently of transformer precision. */
    snprintf(path, sizeof(path), "%s/vae/diffusion_pytorch_model.safetensors", model_dir);
    int compatible = !ctx->is_zimage && !ctx->is_flux3 &&
                     ctx->vae_z_channels == 32 && ctx->vae_scaling == 0.f;
    char tiny[1024];
    int found = compatible && (decoder != IRIS_DECODER_ORIGINAL || encoder != IRIS_ENCODER_ORIGINAL) &&
                find_taef2(tiny, sizeof(tiny), model_dir);
    ctx->decoder = IRIS_DECODER_ORIGINAL;
    if (decoder != IRIS_DECODER_ORIGINAL) {
        if (found) ctx->vae = iris_vae_load_taef2(tiny, path);
        if (ctx->vae) {
            ctx->decoder = IRIS_DECODER_TAEF2;
        } else if (decoder == IRIS_DECODER_TAEF2) {
            set_error(!compatible ? "TAEF2 requires FLUX.2 with 32 latent channels" :
                      found ? "Invalid TAEF2 decoder weights" :
                      "Missing TAEF2 weights. Install vae/taef2.safetensors or use --decoder original");
            iris_free(ctx);
            return NULL;
        } else if (found) {
            fprintf(stderr, "Cannot load decoder from %s, using the original decoder\n", tiny);
        }
    }
    if (!ctx->vae && file_exists(path)) {
        safetensors_file_t *sf = safetensors_open(path);
        if (sf) {
            ctx->vae = iris_vae_load_safetensors_ex(sf,
                ctx->vae_z_channels, ctx->vae_scaling, ctx->vae_shift);
            safetensors_close(sf);
        }
    }

    /* Verify VAE is loaded */
    if (!ctx->vae) {
        set_error("Failed to load VAE - cannot generate images");
        iris_free(ctx);
        return NULL;
    }

    ctx->encoder = IRIS_ENCODER_ORIGINAL;
    if (encoder != IRIS_ENCODER_ORIGINAL) {
        if (found && iris_vae_use_taef2_encoder(ctx->vae, tiny)) {
            ctx->encoder = IRIS_ENCODER_TAEF2;
        } else if (encoder == IRIS_ENCODER_TAEF2) {
            set_error(!compatible ? "TAEF2 requires FLUX.2 with 32 latent channels" :
                      found ? "Invalid TAEF2 encoder weights" :
                      "Missing TAEF2 weights. Install vae/taef2.safetensors or use --encoder original");
            iris_free(ctx);
            return NULL;
        } else if (found) {
            fprintf(stderr, "Cannot load encoder from %s, using the original encoder\n", tiny);
        }
    }

    /* Verify transformer dir exists (will be loaded on-demand) */
    snprintf(path, sizeof(path), "%s/transformer/config.json", model_dir);
    if (!file_exists(path)) {
        /* Fallback: check for single safetensors file */
        snprintf(path, sizeof(path), "%s/transformer/diffusion_pytorch_model.safetensors", model_dir);
        if (!file_exists(path)) {
            set_error("Transformer model not found (missing config.json and safetensors)");
            iris_free(ctx);
            return NULL;
        }
    }
    /* Text encoder and transformer are loaded on-demand to reduce peak memory. */

    /* Bind retries to the VAE so sampler previews use the same policy as
     * final decodes, even when the caller has only the VAE pointer. */
#ifdef IRIS_CUDA_UNIFIED
    iris_vae_set_memory_callbacks(ctx->vae, ctx,
                                  ctx->is_flux3 || ctx->is_zimage ? NULL : iris_release_for_encode,
                                  iris_release_transformers_for_decode);
#elif defined(IRIS_DEV) && !defined(USE_METAL)
    iris_vae_set_memory_callbacks(ctx->vae, ctx, NULL, iris_release_transformers_for_decode);
#endif

    /* Initialize RNG */
    iris_rng_seed((uint64_t)time(NULL));

    return ctx;
}

static void clear_reference_cache(iris_ctx *ctx) {
    while (ctx->cached_count)
        free(ctx->cached_refs[--ctx->cached_count].latent);
}

int iris_set_encoder(iris_ctx *ctx, iris_encoder encoder) {
    if (!ctx || !ctx->vae ||
        (encoder != IRIS_ENCODER_AUTO && encoder != IRIS_ENCODER_ORIGINAL &&
         encoder != IRIS_ENCODER_TAEF2)) {
        set_error("Invalid context or image encoder");
        return -1;
    }
    if (ctx->is_rdm) {
        set_error("Fast is a text-to-image checkpoint. Use Quality for edits.");
        return -1;
    }

    int compatible = !ctx->is_zimage && !ctx->is_flux3 &&
                     ctx->vae_z_channels == 32 && ctx->vae_scaling == 0.f;
    char tiny[1024];
    int found = compatible && encoder != IRIS_ENCODER_ORIGINAL &&
                find_taef2(tiny, sizeof(tiny), ctx->model_dir);

    if (encoder != IRIS_ENCODER_ORIGINAL) {
        if (found && iris_vae_use_taef2_encoder(ctx->vae, tiny)) {
            if (ctx->encoder != IRIS_ENCODER_TAEF2) {
                ctx->encoder = IRIS_ENCODER_TAEF2;
                clear_reference_cache(ctx);
            }
            return 0;
        }
        if (encoder == IRIS_ENCODER_TAEF2) {
            set_error(!compatible ? "TAEF2 requires FLUX.2 with 32 latent channels" :
                      found ? "Invalid TAEF2 encoder weights" :
                      "Missing TAEF2 weights. Install vae/taef2.safetensors or use --encoder original");
            return -1;
        }
    }

    if (ctx->decoder == IRIS_DECODER_TAEF2) {
        char path[1024];
        snprintf(path, sizeof(path), "%s/vae/diffusion_pytorch_model.safetensors", ctx->model_dir);
        if (!file_exists(path)) {
            set_error("Missing original VAE weights");
            return -1;
        }
    }
    iris_vae_use_taef2_encoder(ctx->vae, NULL);
    if (ctx->encoder != IRIS_ENCODER_ORIGINAL) {
        ctx->encoder = IRIS_ENCODER_ORIGINAL;
        clear_reference_cache(ctx);
    }
    return 0;
}

void iris_set_reference_cache(iris_ctx *ctx, int enable) {
    if (!ctx) return;
    ctx->cache_refs = enable && !ctx->is_zimage && !ctx->is_flux3 && !ctx->is_rdm &&
                      ctx->vae_z_channels == IRIS_VAE_Z_CHANNELS;
    if (!ctx->cache_refs) clear_reference_cache(ctx);
}

void iris_free(iris_ctx *ctx) {
    if (!ctx) return;
#ifdef USE_CUDA_OFFLOAD
    iris_cuda_offload_trim();
#endif
    if (ctx->vae && iris_step_image_vae == ctx->vae) iris_set_step_image_callback(ctx, NULL);

    iris_set_reference_cache(ctx, 0);
    iris_tokenizer_free(ctx->tokenizer);
    qwen3_encoder_free(ctx->qwen3_encoder);
    iris_vae_free(ctx->vae);
    iris_transformer_free_flux(ctx->transformer);
    iris_transformer_free_zimage(ctx->zi_transformer);
    iris_transformer_free_flux3(ctx->flux3_transformer);
#if defined(IRIS_DEV) && !defined(USE_METAL)
    iris_dev_release_scratch();
#endif

    free(ctx);
}

void iris_set_mmap(iris_ctx *ctx, int enable) {
    if (ctx) ctx->use_mmap = enable;
}

int iris_is_distilled(iris_ctx *ctx) {
    return ctx ? ctx->is_distilled : 1;
}

int iris_is_rdm(iris_ctx *ctx) {
    return ctx && ctx->is_rdm;
}

int iris_validate_schedule(const iris_ctx *ctx, const iris_params *params) {
    if (!ctx) {
        set_error("Invalid context");
        return -1;
    }
    if (params && iris_progressive_flux(params->schedule)) {
        if (!distilled_klein_4b(ctx)) {
            set_error("Progressive sampling requires distilled FLUX.2 Klein 4B or Iris Lite Quality.");
            return -1;
        }
        if ((params->num_steps ? params->num_steps : ctx->default_steps) != 4) {
            set_error("Progressive sampling requires exactly 4 steps.");
            return -1;
        }
        if (params->schedule == IRIS_SCHEDULE_PROGRESSIVE_PREVIEW && !ctx->predictions.choose) {
            set_error("Progressive preview requires iris_set_progressive_callback().");
            return -1;
        }
    }
    if (params && (params->schedule == IRIS_SCHEDULE_COMPOSITION ||
                   params->schedule == IRIS_SCHEDULE_DETAIL) &&
        (!ctx->is_quality || params->num_steps != 3)) {
        set_error("Composition and detail schedules require Iris Lite Quality and exactly 3 steps.");
        return -1;
    }
    return 0;
}

int iris_text_rows(iris_ctx *ctx) {
    if (!ctx || ctx->is_zimage || ctx->is_flux3) return 0;
    if (ctx->adaptive_context) return 0;
    return ctx->is_rdm ? IRIS_RDM_SEQ_LEN : QWEN3_MAX_SEQ_LEN;
}

int iris_set_text_context(iris_ctx *ctx, int rows) {
    if (rows == IRIS_TEXT_CONTEXT_ADAPTIVE) {
        if (!ctx || !distilled_klein_4b(ctx)) {
            set_error("Adaptive text context requires distilled FLUX.2 Klein 4B or Iris Lite Quality");
            return -1;
        }
    } else if (!ctx || (rows && (rows != QWEN3_MAX_SEQ_LEN || ctx->is_rdm ||
                                 ctx->is_zimage || ctx->is_flux3))) {
        set_error("512-row text context requires a non-Fast FLUX.2 model");
        return -1;
    }
    ctx->adaptive_context = rows == IRIS_TEXT_CONTEXT_ADAPTIVE || (!rows && ctx->is_quality);
    return 0;
}

static int valid_rdm_context(iris_ctx *ctx, int rows) {
    if (!ctx->is_rdm || rows == IRIS_RDM_SEQ_LEN) return 1;
    set_error("Fast requires 48-row embeddings. Re-encode the prompt with Fast.");
    return 0;
}

int iris_is_zimage(iris_ctx *ctx) {
    return ctx ? ctx->is_zimage : 0;
}

int iris_is_flux3(iris_ctx *ctx) {
    return ctx ? ctx->is_flux3 : 0;
}

int iris_default_steps(iris_ctx *ctx) {
    return ctx ? ctx->default_steps : 4;
}

float iris_default_guidance(iris_ctx *ctx) {
    return ctx ? ctx->default_guidance : 1.0f;
}

void iris_set_base_mode(iris_ctx *ctx) {
    /* FLUX.3 checkpoints declare whether they are flow maps (distilled). */
    if (!ctx || ctx->is_flux3 || ctx->is_rdm) return;
    ctx->is_quality = 0;
    ctx->adaptive_context = 0;
    ctx->is_distilled = 0;
    ctx->default_steps = 50;
    ctx->default_guidance = 4.0f;
    const char *size_label = ctx->is_non_commercial ? "9B" : "4B";
    snprintf(ctx->model_name, sizeof(ctx->model_name),
             "FLUX.2-klein-base-%s", size_label);
}

/* A caller can always release both the host encoder and its device cache. */
void iris_set_text_encoder_cache(iris_ctx *ctx, int enable) {
    if (!ctx) return;
    ctx->disable_text_cache = !enable;
    if (!enable) iris_release_text_encoder(ctx);
}

void iris_release_text_encoder(iris_ctx *ctx) {
    if (!ctx || !ctx->qwen3_encoder) return;

    qwen3_encoder_free(ctx->qwen3_encoder);
    ctx->qwen3_encoder = NULL;
#ifdef IRIS_CUDA_UNIFIED
    if (ctx->transformer)
        iris_transformer_set_cuda_context_flux(ctx->transformer, NULL, ctx->decoder);
    iris_dev_release_attention();
#endif

#ifdef USE_METAL
    /* Reset all GPU state to ensure clean slate for transformer.
     * This clears weight caches, activation pools, and pending commands. */
    iris_metal_reset();
#endif
}

#if defined(IRIS_DEV) && !defined(USE_METAL)
#ifdef IRIS_CUDA_UNIFIED
static int iris_evict_text_cache(iris_ctx *ctx) {
    if (!ctx->qwen3_encoder || !qwen3_has_resident_weights(ctx->qwen3_encoder)) return 0;
    iris_release_text_encoder(ctx);
    return 1;
}

static int iris_release_for_encode(void *opaque) {
    iris_ctx *ctx = opaque;
    int freed = iris_dev_release_scratch();
    if (iris_evict_text_cache(ctx)) return 1;
    if (ctx->in_sampling || !iris_transformer_has_dev_flux(ctx->transformer)) return freed;
    /* Reference encoding follows prepare_flux(). Keep the prepared transformer
     * alive so the first denoising step can reload its device weights. */
    iris_transformer_release_device_flux(ctx->transformer);
    return 1;
}
#endif

static int iris_release_transformers_for_decode(void *opaque) {
    iris_ctx *ctx = opaque;
    int freed = iris_dev_release_scratch();
#ifdef IRIS_CUDA_UNIFIED
    if (iris_evict_text_cache(ctx)) return 1;
#endif
    /* A preview can give back the text cache, but the sampler still owns FLUX. */
    if (ctx->in_sampling) return freed;
    int had_flux = iris_transformer_has_dev_flux(ctx->transformer);
    int had_other = ctx->flux3_transformer != NULL || ctx->zi_transformer != NULL;
    if (!had_flux && !had_other) return freed;
    if (iris_verbose)
        fprintf(stderr, "VAE: releasing transformer weights and retrying GPU decode\n");
    if (had_flux) {
        iris_transformer_free_flux(ctx->transformer);
        ctx->transformer = NULL;
    }
    iris_transformer_free_flux3(ctx->flux3_transformer);
    iris_transformer_free_zimage(ctx->zi_transformer);
    ctx->flux3_transformer = NULL;
    ctx->zi_transformer = NULL;
    iris_dev_release_scratch();
    return 1;
}
#endif

static iris_image *iris_decode_final(iris_ctx *ctx, const float *latent, int h, int w) {
#ifdef IRIS_CUDA_UNIFIED
    /* A hybrid denoiser may have run between device encoding and decode. */
    if (iris_dev_available()) iris_cuda_offload_trim();
#endif
    iris_image *image = iris_vae_decode(ctx->vae, latent, 1, h, w);
#ifdef USE_CUDA_OFFLOAD
    iris_cuda_offload_trim();
#endif
    return image;
}

static int iris_load_transformer_if_needed(iris_ctx *ctx) {
    if (ctx->transformer) return 1;  /* Already loaded */

    if (iris_phase_callback) iris_phase_callback("Loading FLUX.2 transformer", 0);
    if (ctx->use_mmap) {
        ctx->transformer = iris_transformer_load_safetensors_mmap_flux(ctx->model_dir);
    } else {
        ctx->transformer = iris_transformer_load_safetensors_flux(ctx->model_dir);
    }
    if (iris_phase_callback) iris_phase_callback("Loading FLUX.2 transformer", 1);

    if (!ctx->transformer) {
        set_error("Failed to load transformer");
        return 0;
    }
    return 1;
}

/* The interactive and embeddings paths can have a live encoder too. Only
 * keep complete device weights. FLUX gets first claim on the available
 * memory once it knows the real prompt, references and target dimensions. */
static int prepare_flux(iris_ctx *ctx, int encoded_here) {
#ifdef IRIS_CUDA_UNIFIED
    if (ctx->qwen3_encoder) {
        if (ctx->is_distilled && ctx->use_mmap && !ctx->disable_text_cache &&
            iris_dev_available() && qwen3_has_resident_weights(ctx->qwen3_encoder)) {
            iris_dev_release_attention();
            encoded_here = 0;
        } else {
            encoded_here = 1;
        }
    }
#endif
    if (encoded_here) iris_release_text_encoder(ctx);
    if (!iris_load_transformer_if_needed(ctx)) return 0;
#ifdef IRIS_CUDA_UNIFIED
    iris_transformer_set_cuda_context_flux(ctx->transformer,
        ctx->qwen3_encoder ? ctx : NULL, ctx->decoder);
#endif
    return 1;
}

/* Load FLUX.3 transformer on-demand if not already loaded */
static int iris_load_flux3_transformer_if_needed(iris_ctx *ctx) {
    if (ctx->flux3_transformer) return 1;

    if (iris_phase_callback) iris_phase_callback("Loading FLUX.3 transformer", 0);
    ctx->flux3_transformer = iris_transformer_load_flux3(ctx->model_dir);
    if (iris_phase_callback) iris_phase_callback("Loading FLUX.3 transformer", 1);

    if (!ctx->flux3_transformer) {
        set_error("Failed to load FLUX.3 transformer");
        return 0;
    }
    return 1;
}

/* Load Z-Image transformer on-demand if not already loaded */
static int iris_load_zimage_transformer_if_needed(iris_ctx *ctx) {
    if (ctx->zi_transformer) return 1;  /* Already loaded */

    if (iris_phase_callback) iris_phase_callback("Loading Z-Image transformer", 0);
    ctx->zi_transformer = zi_transformer_load_safetensors(
        ctx->model_dir,
        ctx->zi_dim, ctx->zi_dim / 128, ctx->zi_n_layers, ctx->zi_n_refiner,
        ctx->zi_cap_feat_dim, ctx->zi_in_channels, ctx->zi_patch_size,
        ctx->zi_rope_theta, ctx->zi_axes_dims);
    if (iris_phase_callback) iris_phase_callback("Loading Z-Image transformer", 1);

    if (!ctx->zi_transformer) {
        set_error("Failed to load Z-Image transformer");
        return 0;
    }
    return 1;
}

/* Get transformer for debugging */
void *iris_get_transformer(iris_ctx *ctx) {
    if (!ctx) return NULL;
    if (ctx->is_zimage) return ctx->zi_transformer;
    if (ctx->is_flux3) return ctx->flux3_transformer;
    return ctx->transformer;
}

/* ========================================================================
 * Text Encoding
 * ======================================================================== */

/* Run the prompt through Qwen3 to produce text embeddings. For Flux models,
 * hidden states from layers 8, 17, 26 form [padded_len, text_dim] for FLUX.2.
 * For Z-Image, takes hidden_states[-2] and reports the real (unpadded) token
 * count via out_seq_len. The returned embedding buffer is still max-seq padded;
 * Z-Image consumes only the first out_seq_len tokens. */
static float *encode_text(iris_ctx *ctx, const char *prompt, int *out_seq_len,
                          int require_encoder) {
    if (!ctx || !prompt) {
        *out_seq_len = 0;
        return NULL;
    }

    /* Load encoder if not already loaded */
    if (!ctx->qwen3_encoder && ctx->model_dir[0]) {
        if (iris_phase_callback) iris_phase_callback("Loading Qwen3 encoder", 0);
        ctx->qwen3_encoder = qwen3_encoder_load(ctx->model_dir, ctx->use_mmap);
        if (iris_phase_callback) iris_phase_callback("Loading Qwen3 encoder", 1);
        if (!ctx->qwen3_encoder) {
            fprintf(stderr, "Warning: Failed to load Qwen3 text encoder\n");
        }
    }

    if (!ctx->qwen3_encoder) {
        if (require_encoder || ctx->is_zimage || ctx->is_flux3 || ctx->is_rdm ||
            ctx->is_quality || ctx->adaptive_context) {
            /* The sequence length depends on the prompt's token count. */
            *out_seq_len = 0;
            set_error("Qwen3 text encoder unavailable");
            return NULL;
        }
        /* Flux fallback: return zero padded embeddings. */
        *out_seq_len = QWEN3_MAX_SEQ_LEN;
        return (float *)calloc(QWEN3_MAX_SEQ_LEN * ctx->text_dim, sizeof(float));
    }

    /* Set extraction mode: which hidden states form the embeddings */
    qwen3_set_extraction_mode(ctx->qwen3_encoder,
        ctx->is_zimage ? QWEN3_EXTRACT_ZIMAGE :
        ctx->is_rdm ? QWEN3_EXTRACT_RDM :
        ctx->is_flux3 ? QWEN3_EXTRACT_FLUX3 :
        ctx->adaptive_context ? QWEN3_EXTRACT_QUALITY : QWEN3_EXTRACT_FLUX);

#ifdef IRIS_CUDA_UNIFIED
    qwen3_set_stream_once(ctx->qwen3_encoder, ctx->disable_text_cache && ctx->is_distilled &&
                          !ctx->is_zimage && !ctx->is_flux3);
#endif
    /* Encode text using Qwen3 */
    if (iris_phase_callback) iris_phase_callback("encoding text", 0);

    int num_real_tokens = 0, padded_len = 0;
    float *embeddings = qwen3_encode_text_ex(ctx->qwen3_encoder, prompt,
                                               &num_real_tokens, &padded_len);
    if (iris_phase_callback) iris_phase_callback("encoding text", 1);

    /* Z-Image uses only the real tokens of the padded embedding buffer,
     * FLUX.2 and FLUX.3 attend to the padding too. */
    *out_seq_len = ctx->is_zimage ? num_real_tokens : padded_len;
    return embeddings;
}

float *iris_encode_text(iris_ctx *ctx, const char *prompt, int *out_seq_len) {
    return encode_text(ctx, prompt, out_seq_len, 0);
}

int iris_save_text_embeddings(iris_ctx *ctx, const char *prompt, const char *path) {
    if (!ctx || !prompt || !path || !*path) {
        set_error("Model, prompt, and embeddings output path are required");
        return -1;
    }
    if (!ctx->is_distilled && !ctx->is_zimage) {
        set_error("Embedding export requires a distilled model or Z-Image");
        return -1;
    }

    int seq_len;
    float *embeddings = encode_text(ctx, prompt, &seq_len, 1);
    if (!embeddings || seq_len <= 0) {
        free(embeddings);
        set_error("Failed to encode prompt for export");
        return -1;
    }

    char *temp = malloc(strlen(path) + sizeof(".tmp.XXXXXX"));
    if (!temp) {
        free(embeddings);
        set_error("Out of memory");
        return -1;
    }
    sprintf(temp, "%s.tmp.XXXXXX", path);
    int fd = mkstemp(temp);
    FILE *file = fd >= 0 ? fdopen(fd, "wb") : NULL;
    size_t count = (size_t)seq_len * ctx->text_dim;
    int ok = file && fwrite(embeddings, sizeof(float), count, file) == count;
    if (file) {
        if (fclose(file) != 0) ok = 0;
    } else if (fd >= 0) {
        close(fd);
    }
    free(embeddings);
    /* Publish a complete file without replacing an existing destination. */
    if (ok && link(temp, path) != 0) ok = 0;
    if (fd >= 0) unlink(temp);
    free(temp);
    if (!ok) set_error("Could not save embeddings (choose a new writable path)");
    return ok ? 0 : -1;
}

/* ========================================================================
 * Z-Image Generation
 * ======================================================================== */

/* Z-Image txt2img pipeline with pre-computed embeddings. Unlike Flux which
 * works in post-patchification space [128, H/16, W/16], Z-Image initializes
 * noise at pre-patchification dimensions [16, H/8, W/8] and the transformer
 * operates there. After denoising (8 NFE from 9 scheduler steps, where the
 * last step is a no-op because sigma_min=0), the output is patchified to
 * [64, H/16, W/16] for VAE decode. */
static iris_image *iris_generate_zimage_with_embeddings(iris_ctx *ctx,
                                                          const float *text_emb,
                                                          int text_seq,
                                                          const iris_params *p_in) {
    if (!ctx || !text_emb || text_seq <= 0) {
        set_error("Invalid context or embeddings");
        return NULL;
    }

    iris_params p;
    if (p_in) {
        p = *p_in;
    } else {
        p = (iris_params)IRIS_PARAMS_DEFAULT;
    }

    /* Validate dimensions */
    if (p.width <= 0) p.width = 1024;   /* Z-Image default: 1024x1024 */
    if (p.height <= 0) p.height = 1024;
    if (p.num_steps <= 0) p.num_steps = ctx->default_steps;

    /* Ensure dimensions are divisible by 16 */
    p.width = (p.width / 16) * 16;
    p.height = (p.height / 16) * 16;
    if (p.width < 64) p.width = 64;
    if (p.height < 64) p.height = 64;
    if (p.width > IRIS_VAE_MAX_DIM || p.height > IRIS_VAE_MAX_DIM) {
        set_error("Image dimensions exceed maximum (1792x1792)");
        return NULL;
    }

    /* Release text encoder to free memory before loading transformer */
    iris_release_text_encoder(ctx);

    /* Load Z-Image transformer on-demand (persistent across generations). */
    if (!iris_load_zimage_transformer_if_needed(ctx)) {
        return NULL;
    }

    /* Z-Image latent dimensions:
     * The transformer works at pre-patchification: [in_ch, H/8, W/8]
     * where in_ch=16, and patchification happens inside the transformer.
     * VAE decode expects post-patchification: [latent_ch, H/16, W/16]
     * where latent_ch = in_ch * ps * ps = 64. */
    int ps = ctx->zi_patch_size;  /* 2 */
    int pre_h = p.height / 8;    /* H/8: pre-patchification spatial */
    int pre_w = p.width / 8;
    int in_ch = ctx->zi_in_channels;  /* 16 */
    int post_h = pre_h / ps;     /* H/16: post-patchification spatial */
    int post_w = pre_w / ps;
    int image_seq_len = post_h * post_w;

    /* Initialize noise at pre-patchification dimensions: [in_ch, H/8, W/8] */
    int64_t seed = (p.seed < 0) ? (int64_t)time(NULL) : p.seed;
    float *z = iris_init_noise(1, in_ch, pre_h, pre_w, seed);

    /* Get Z-Image schedule (default FlowMatch; linear/power if explicitly requested). */
    float *schedule = iris_selected_zimage_schedule(&p, image_seq_len);

    /* Sample using Z-Image Euler method.
     * The transformer takes [in_ch, pre_h, pre_w] and returns same shape. */
    ctx->in_sampling = 1;
    float *denoised = iris_sample_euler_zimage(
        ctx->zi_transformer, z, 1, in_ch, pre_h, pre_w,
        ps,
        text_emb, text_seq,
        schedule, p.num_steps,
        NULL
    );
    ctx->in_sampling = 0;

    free(z);
    free(schedule);

    if (!denoised) {
        set_error("Sampling failed");
        return NULL;
    }

    /* Patchify transformer output for VAE decode:
     * [1, in_ch, H/8, W/8] -> [1, latent_ch, H/16, W/16]
     * where latent_ch = in_ch * ps * ps = 64 */
    int latent_ch = in_ch * ps * ps;
    float *latent = (float *)malloc(latent_ch * post_h * post_w * sizeof(float));
    iris_patchify(latent, denoised, 1, in_ch, pre_h, pre_w, ps);
    free(denoised);

    /* Decode latent to image */
    iris_image *img = NULL;
    if (ctx->vae) {
        if (iris_phase_callback) iris_phase_callback("decoding image", 0);
        img = iris_decode_final(ctx, latent, post_h, post_w);
        if (iris_phase_callback) iris_phase_callback("decoding image", 1);
    }

    free(latent);
    return img;
}

static iris_image *iris_generate_zimage(iris_ctx *ctx, const char *prompt,
                                          const iris_params *p_in) {
    /* Encode text (Z-Image mode: extraction mode 1, single layer) */
    int text_seq;
    float *text_emb = iris_encode_text(ctx, prompt, &text_seq);
    if (!text_emb) {
        set_error("Failed to encode prompt");
        return NULL;
    }

    iris_image *img = iris_generate_zimage_with_embeddings(ctx, text_emb, text_seq, p_in);
    free(text_emb);
    return img;
}

/* ========================================================================
 * FLUX.3 Generation
 * ======================================================================== */

/* FLUX.3 txt2img from pre-computed embeddings: denoise a noise latent
 * [128, H/16, W/16] with the FLUX.3 Euler sampler (CFG when uncond_emb is
 * given) and decode it with the (FLUX.2) VAE. */
static iris_image *iris_generate_flux3_with_embeddings(iris_ctx *ctx,
                                                       const float *text_emb, int text_seq,
                                                       const float *uncond_emb, int uncond_seq,
                                                       const iris_params *params) {
    iris_params p = params ? *params : (iris_params)IRIS_PARAMS_DEFAULT;
    if (p.width <= 0) p.width = IRIS_DEFAULT_WIDTH;
    if (p.height <= 0) p.height = IRIS_DEFAULT_HEIGHT;
    if (p.num_steps <= 0) p.num_steps = ctx->default_steps;
    float guidance = (p.guidance > 0) ? p.guidance : ctx->default_guidance;

    p.width = (p.width / 16) * 16;
    p.height = (p.height / 16) * 16;
    if (p.width < 64) p.width = 64;
    if (p.height < 64) p.height = 64;
    if (p.width > IRIS_VAE_MAX_DIM || p.height > IRIS_VAE_MAX_DIM) {
        set_error("Image dimensions exceed maximum (1792x1792)");
        return NULL;
    }

    iris_release_text_encoder(ctx);
    if (!iris_load_flux3_transformer_if_needed(ctx)) return NULL;

    int latent_h = p.height / 16;
    int latent_w = p.width / 16;
    int64_t seed = (p.seed < 0) ? (int64_t)time(NULL) : p.seed;
    float *z = iris_init_noise(1, IRIS_LATENT_CHANNELS, latent_h, latent_w, seed);
    float *schedule = iris_selected_flux3_schedule(&p, latent_h * latent_w);

    ctx->in_sampling = 1;
    float *latent = iris_sample_euler_flux3(ctx->flux3_transformer, z,
                                            IRIS_LATENT_CHANNELS, latent_h, latent_w,
                                            text_emb, text_seq, uncond_emb, uncond_seq,
                                            NULL, NULL, NULL, 0,
                                            schedule, p.num_steps, guidance, NULL);
    ctx->in_sampling = 0;
    free(z);
    free(schedule);
    if (!latent) {
        set_error("Sampling failed");
        return NULL;
    }

    if (iris_phase_callback) iris_phase_callback("decoding image", 0);
    iris_image *img = iris_decode_final(ctx, latent, latent_h, latent_w);
    if (iris_phase_callback) iris_phase_callback("decoding image", 1);
    free(latent);
    return img;
}

/* FLUX.3 reference image preparation, following the official image
 * processor. One reference is kept whole: downscaled so that its canvas
 * (its size rounded up to the 16-pixel token grid) fits under 4 megapixels,
 * then reflect-padded to the canvas; crop receives the box of the image in
 * the canvas. Each of several references is downscaled under 1 megapixel
 * and center-cropped to the grid. Sides are capped at the VAE maximum
 * (the official cap is 4096). */
#define FLUX3_REF_AREA_SINGLE (4 * 1024 * 1024)
#define FLUX3_REF_AREA_MULTI (1024 * 1024)

static int flux3_canvas_side(int side) {
    int c = (side + 15) / 16 * 16;
    if (c < 64) c = 64;
    return c > IRIS_VAE_MAX_DIM ? IRIS_VAE_MAX_DIM : c;
}

/* Index into [0, n) for a padded coordinate: numpy "reflect" (edge pixel
 * not repeated), or "symmetric" (repeated) for tiny images. */
static int flux3_pad_index(int i, int n, int symmetric) {
    if (n == 1) return 0;
    while (i < 0 || i >= n) {
        if (i < 0) i = symmetric ? -i - 1 : -i;
        if (i >= n) i = symmetric ? 2 * n - 1 - i : 2 * (n - 1) - i;
    }
    return i;
}

static iris_image *flux3_prepare_reference(const iris_image *img, int single, int crop[4]) {
    int w = img->width, h = img->height, ch = img->channels;
    int nw = w, nh = h;
    double scale;

    if (single) {
        scale = sqrt((double)FLUX3_REF_AREA_SINGLE / ((double)w * h));
        if (scale > 1.0) scale = 1.0;
        if (scale > (double)IRIS_VAE_MAX_DIM / (w > h ? w : h))
            scale = (double)IRIS_VAE_MAX_DIM / (w > h ? w : h);
        for (;;) {
            nw = (int)lround(w * scale);
            nh = (int)lround(h * scale);
            if (nw < 1) nw = 1;
            if (nh < 1) nh = 1;
            if ((long)flux3_canvas_side(nw) * flux3_canvas_side(nh) <= FLUX3_REF_AREA_SINGLE) break;
            scale *= 0.995;
        }
    } else {
        scale = 1.0;
        if ((long)w * h > FLUX3_REF_AREA_MULTI) scale = sqrt((double)FLUX3_REF_AREA_MULTI / ((double)w * h));
        if (scale > (double)IRIS_VAE_MAX_DIM / (w > h ? w : h))
            scale = (double)IRIS_VAE_MAX_DIM / (w > h ? w : h);
        if (scale < 1.0) {
            nw = (int)(w * scale);
            nh = (int)(h * scale);
        }
        if (nw < 16) nw = 16;
        if (nh < 16) nh = 16;
    }
    iris_image *src = (nw == w && nh == h) ? NULL : iris_image_resize(img, nw, nh);
    const iris_image *s = src ? src : img;
    if (src == NULL && (nw != w || nh != h)) return NULL;

    /* Target size and the source box inside it. */
    int tw, th, left, top;
    if (single) {
        tw = flux3_canvas_side(nw);
        th = flux3_canvas_side(nh);
        left = (tw - nw) / 2;
        top = (th - nh) / 2;
        crop[0] = left;
        crop[1] = top;
        crop[2] = left + nw;
        crop[3] = top + nh;
    } else {
        tw = nw - nw % 16;
        th = nh - nh % 16;
        left = -((nw - tw) / 2);
        top = -((nh - th) / 2);
    }
    iris_image *out = iris_image_create(tw, th, 3);
    if (out) {
        int symmetric = (nw < nh ? nw : nh) <= 16;
        for (int y = 0; y < th; y++) {
            int sy = flux3_pad_index(y - top, nh, symmetric);
            for (int x = 0; x < tw; x++) {
                int sx = flux3_pad_index(x - left, nw, symmetric);
                const uint8_t *px = s->data + ((size_t)sy * nw + sx) * ch;
                uint8_t *o = out->data + ((size_t)y * tw + x) * 3;
                for (int c = 0; c < 3; c++) o[c] = px[ch >= 3 ? c : 0];
            }
        }
    }
    iris_image_free(src);
    return out;
}

/* FLUX.3 image-conditioned generation: the prepared references are
 * VAE-encoded and passed to the transformer as extra tokens. Without an
 * explicit size the output takes the first reference's size and, for a
 * single padded reference, is cropped back to the image. */
static iris_image *iris_generate_flux3_refs(iris_ctx *ctx, const char *prompt,
                                            const iris_image **refs, int num_refs,
                                            const iris_params *params) {
    iris_params p = params ? *params : (iris_params)IRIS_PARAMS_DEFAULT;
    int size_given = p.width > 0 && p.height > 0;
    int crop[4] = {0, 0, 0, 0};
    float **lat = calloc(num_refs, sizeof(float *));
    int *lh = calloc(num_refs, sizeof(int)), *lw = calloc(num_refs, sizeof(int));
    iris_image *img = NULL;
    float *text_emb = NULL, *uncond_emb = NULL;
    if (!lat || !lh || !lw) goto done;

    if (iris_phase_callback) iris_phase_callback("encoding reference images", 0);
    for (int i = 0; i < num_refs; i++) {
        iris_image *prep = flux3_prepare_reference(refs[i], num_refs == 1, crop);
        if (!prep) {
            set_error("Failed to prepare reference image");
            goto done;
        }
        float *tensor = iris_image_to_tensor(prep);
        lat[i] = iris_vae_encode(ctx->vae, tensor, 1, prep->height, prep->width, &lh[i], &lw[i]);
        free(tensor);
        iris_image_free(prep);
        if (!lat[i]) {
            set_error("Failed to encode reference image");
            goto done;
        }
    }
    if (iris_phase_callback) iris_phase_callback("encoding reference images", 1);

    if (!size_given) {
        p.width = lw[0] * 16;
        p.height = lh[0] * 16;
    }
    p.width = (p.width / 16) * 16;
    p.height = (p.height / 16) * 16;
    if (p.width < 64) p.width = 64;
    if (p.height < 64) p.height = 64;
    if (p.width > IRIS_VAE_MAX_DIM || p.height > IRIS_VAE_MAX_DIM) {
        set_error("Image dimensions exceed maximum (1792x1792)");
        goto done;
    }
    if (p.num_steps <= 0) p.num_steps = ctx->default_steps;
    float guidance = (p.guidance > 0) ? p.guidance : ctx->default_guidance;

    int text_seq, uncond_seq = 0;
    text_emb = iris_encode_text(ctx, prompt, &text_seq);
    if (!text_emb) {
        set_error("Failed to encode prompt");
        goto done;
    }
    if (!ctx->is_distilled) {
        uncond_emb = iris_encode_text(ctx, "", &uncond_seq);
        if (!uncond_emb) {
            set_error("Failed to encode empty prompt for CFG");
            goto done;
        }
    }
    iris_release_text_encoder(ctx);
    if (!iris_load_flux3_transformer_if_needed(ctx)) goto done;

    int latent_h = p.height / 16, latent_w = p.width / 16;
    int64_t seed = (p.seed < 0) ? (int64_t)time(NULL) : p.seed;
    float *z = iris_init_noise(1, IRIS_LATENT_CHANNELS, latent_h, latent_w, seed);
    float *schedule = iris_selected_flux3_schedule(&p, latent_h * latent_w);
    ctx->in_sampling = 1;
    float *latent = iris_sample_euler_flux3(ctx->flux3_transformer, z,
                                            IRIS_LATENT_CHANNELS, latent_h, latent_w,
                                            text_emb, text_seq, uncond_emb, uncond_seq,
                                            (const float *const *)lat, lh, lw, num_refs,
                                            schedule, p.num_steps, guidance, NULL);
    ctx->in_sampling = 0;
    free(z);
    free(schedule);
    if (!latent) {
        set_error("Sampling failed");
        goto done;
    }
    if (iris_phase_callback) iris_phase_callback("decoding image", 0);
    img = iris_decode_final(ctx, latent, latent_h, latent_w);
    if (iris_phase_callback) iris_phase_callback("decoding image", 1);
    free(latent);

    /* A single padded reference: crop the output back to the image. */
    if (img && num_refs == 1 && !size_given &&
        (crop[2] - crop[0] != img->width || crop[3] - crop[1] != img->height)) {
        iris_image *c = iris_image_create(crop[2] - crop[0], crop[3] - crop[1], img->channels);
        if (c) {
            for (int y = 0; y < c->height; y++)
                memcpy(c->data + (size_t)y * c->width * c->channels,
                       img->data + ((size_t)(y + crop[1]) * img->width + crop[0]) * img->channels,
                       (size_t)c->width * c->channels);
            iris_image_free(img);
            img = c;
        }
    }

done:
    if (lat)
        for (int i = 0; i < num_refs; i++) free(lat[i]);
    free(lat);
    free(lh);
    free(lw);
    free(text_emb);
    free(uncond_emb);
    return img;
}

/* FLUX.3 txt2img: encode the prompt (and, for base models, the empty
 * prompt used by CFG), then generate from the embeddings. */
static iris_image *iris_generate_flux3(iris_ctx *ctx, const char *prompt,
                                       const iris_params *params) {
    int text_seq, uncond_seq = 0;
    float *text_emb = iris_encode_text(ctx, prompt, &text_seq);
    if (!text_emb) {
        set_error("Failed to encode prompt");
        return NULL;
    }
    float *uncond_emb = NULL;
    if (!ctx->is_distilled) {
        uncond_emb = iris_encode_text(ctx, "", &uncond_seq);
        if (!uncond_emb) {
            free(text_emb);
            set_error("Failed to encode empty prompt for CFG");
            return NULL;
        }
    }
    iris_image *img = iris_generate_flux3_with_embeddings(ctx, text_emb, text_seq,
                                                          uncond_emb, uncond_seq, params);
    free(text_emb);
    free(uncond_emb);
    return img;
}

/* ========================================================================
 * Image Generation
 * ======================================================================== */

static float *target_noise_flux(int h, int w, int preset, int64_t seed) {
    return iris_init_noise(1, IRIS_LATENT_CHANNELS, iris_step_dim_flux(h, preset, 0),
                           iris_step_dim_flux(w, preset, 0), seed);
}

/* Main text-to-image entry point. Routes to Z-Image or Flux pipeline based
 * on model type. For Flux: encodes text via Qwen3, frees the encoder, loads
 * the transformer, initializes Gaussian noise in latent space, then runs
 * Euler ODE denoising (1 or 4 steps distilled / 50 steps base with CFG) followed
 * by VAE decode. For base models, an empty-prompt encoding is also produced
 * for Classifier-Free Guidance (two sequential transformer passes per step). */
iris_image *iris_generate(iris_ctx *ctx, const char *prompt,
                          const iris_params *params) {
    if (!ctx || !prompt) {
        set_error("Invalid context or prompt");
        return NULL;
    }

    if (iris_validate_schedule(ctx, params) != 0) return NULL;

    /* Route to Z-Image / FLUX.3 pipelines if appropriate */
    if (ctx->is_zimage) {
        return iris_generate_zimage(ctx, prompt, params);
    }
    if (ctx->is_flux3) {
        return iris_generate_flux3(ctx, prompt, params);
    }

    /* Use defaults if params is NULL */
    iris_params p;
    if (params) {
        p = *params;
    } else {
        p = (iris_params)IRIS_PARAMS_DEFAULT;
    }

    /* Validate dimensions */
    if (p.width <= 0) p.width = IRIS_DEFAULT_WIDTH;
    if (p.height <= 0) p.height = IRIS_DEFAULT_HEIGHT;
    if (p.num_steps <= 0) p.num_steps = ctx->default_steps;
    float guidance = (p.guidance > 0) ? p.guidance : ctx->default_guidance;

    /* Ensure dimensions are divisible by 16 */
    p.width = (p.width / 16) * 16;
    p.height = (p.height / 16) * 16;
    if (p.width < 64) p.width = 64;
    if (p.height < 64) p.height = 64;
    if (p.width > IRIS_VAE_MAX_DIM || p.height > IRIS_VAE_MAX_DIM) {
        set_error("Image dimensions exceed maximum (1792x1792)");
        return NULL;
    }

    /* Encode text (and unconditioned text for CFG in base model) */
    int text_seq;
    float *text_emb = iris_encode_text(ctx, prompt, &text_seq);
    if (!text_emb) {
        set_error("Failed to encode prompt");
        return NULL;
    }

    float *text_emb_uncond = NULL;
    int text_seq_uncond = 0;
    if (!ctx->is_distilled) {
        text_emb_uncond = iris_encode_text(ctx, "", &text_seq_uncond);
        if (!text_emb_uncond) {
            free(text_emb);
            set_error("Failed to encode empty prompt for CFG");
            return NULL;
        }
    }

    if (!prepare_flux(ctx, 1)) {
        free(text_emb);
        free(text_emb_uncond);
        return NULL;
    }

    /* Compute latent dimensions */
    int latent_h = p.height / 16;
    int latent_w = p.width / 16;
    int image_seq_len = latent_h * latent_w;

    /* Initialize noise */
    int64_t seed = (p.seed < 0) ? (int64_t)time(NULL) : p.seed;
    float *z = target_noise_flux(latent_h, latent_w, p.schedule, seed);

    /* Get schedule */
    float *schedule = iris_selected_schedule(&p, image_seq_len);

    /* Sample */
    float *latent;
    ctx->in_sampling = 1;
    if (ctx->is_distilled) {
        latent = iris_sample_euler_flux(
            ctx->transformer, &ctx->predictions,
            z, 1, IRIS_LATENT_CHANNELS, latent_h, latent_w,
            NULL, 0, text_emb, text_seq,
            schedule, p.num_steps, p.schedule,
            NULL
        );
    } else {
        latent = iris_sample_euler_cfg_flux(
            ctx->transformer, &ctx->predictions,
            z, 1, IRIS_LATENT_CHANNELS, latent_h, latent_w,
            text_emb, text_seq,
            text_emb_uncond, text_seq_uncond,
            guidance,
            schedule, p.num_steps,
            NULL
        );
    }
    ctx->in_sampling = 0;

    free(z);
    free(schedule);
    free(text_emb);
    free(text_emb_uncond);

    if (!latent) {
        set_error("Sampling failed");
        return NULL;
    }

    /* Decode latent to image */
    iris_image *img = NULL;
    if (ctx->vae) {
        if (iris_phase_callback) iris_phase_callback("decoding image", 0);
        img = iris_decode_final(ctx, latent, latent_h, latent_w);
        if (iris_phase_callback) iris_phase_callback("decoding image", 1);
    }

    free(latent);

    return img;
}

/* ========================================================================
 * Generation with Pre-computed Embeddings
 * ======================================================================== */

/* Generate from pre-computed text embeddings, skipping the Qwen3 encoding
 * step. Useful for the embedding cache (repeat prompts without re-encoding).
 * Only supports distilled models and Z-Image -- base model CFG requires two
 * separate embeddings (conditioned + empty prompt) which this API doesn't
 * provide, so it would produce incorrect results. */
iris_image *iris_generate_with_embeddings(iris_ctx *ctx,
                                           const float *text_emb, int text_seq,
                                           const iris_params *params) {
    if (!ctx || !text_emb) {
        set_error("Invalid context or embeddings");
        return NULL;
    }
    if (iris_validate_schedule(ctx, params) != 0 || !valid_rdm_context(ctx, text_seq)) return NULL;

    if (ctx->is_zimage) {
        return iris_generate_zimage_with_embeddings(ctx, text_emb, text_seq, params);
    }

    /* This API only supports the distilled (non-CFG) sampler since the
     * caller provides a single embedding.  Warn if used with a base model
     * because results will be incorrect without CFG. */
    if (!ctx->is_distilled) {
        fprintf(stderr, "Warning: iris_generate_with_embeddings() does not "
                        "support CFG. Use iris_generate() for base models.\n");
    }

    if (ctx->is_flux3) {
        return iris_generate_flux3_with_embeddings(ctx, text_emb, text_seq,
                                                   NULL, 0, params);
    }

    /* Load transformer if not already loaded */
    if (!prepare_flux(ctx, 0)) {
        return NULL;
    }

    iris_params p;
    if (params) {
        p = *params;
    } else {
        p = (iris_params)IRIS_PARAMS_DEFAULT;
    }

    /* Validate dimensions */
    if (p.width <= 0) p.width = IRIS_DEFAULT_WIDTH;
    if (p.height <= 0) p.height = IRIS_DEFAULT_HEIGHT;
    if (p.num_steps <= 0) p.num_steps = ctx->default_steps;

    p.width = (p.width / 16) * 16;
    p.height = (p.height / 16) * 16;
    if (p.width < 64) p.width = 64;
    if (p.height < 64) p.height = 64;
    if (p.width > IRIS_VAE_MAX_DIM || p.height > IRIS_VAE_MAX_DIM) {
        set_error("Image dimensions exceed maximum (1792x1792)");
        return NULL;
    }

    /* Compute latent dimensions */
    int latent_h = p.height / 16;
    int latent_w = p.width / 16;
    int image_seq_len = latent_h * latent_w;

    /* Initialize noise */
    int64_t seed = (p.seed < 0) ? (int64_t)time(NULL) : p.seed;
    float *z = target_noise_flux(latent_h, latent_w, p.schedule, seed);

    /* Get schedule */
    float *schedule = iris_selected_schedule(&p, image_seq_len);

    /* Sample - note: pre-computed embeddings only support distilled path.
     * CFG requires two embeddings which the caller doesn't provide. */
    ctx->in_sampling = 1;
    float *latent = iris_sample_euler_flux(
        ctx->transformer, &ctx->predictions,
        z, 1, IRIS_LATENT_CHANNELS, latent_h, latent_w,
        NULL, 0, text_emb, text_seq,
        schedule, p.num_steps, p.schedule,
        NULL  /* progress_callback */
    );
    ctx->in_sampling = 0;

    free(z);
    free(schedule);

    if (!latent) {
        set_error("Sampling failed");
        return NULL;
    }

    /* Decode latent to image */
    iris_image *img = NULL;
    if (ctx->vae) {
        if (iris_phase_callback) iris_phase_callback("decoding image", 0);
        img = iris_decode_final(ctx, latent, latent_h, latent_w);
        if (iris_phase_callback) iris_phase_callback("decoding image", 1);
    } else {
        set_error("No VAE loaded");
        free(latent);
        return NULL;
    }

    free(latent);
    return img;
}

/* Generate with external embeddings and external noise */
iris_image *iris_generate_with_embeddings_and_noise(iris_ctx *ctx,
                                                     const float *text_emb, int text_seq,
                                                     const float *noise, int noise_size,
                                                     const iris_params *params) {
    if (!ctx || !text_emb || !noise) {
        set_error("Invalid context, embeddings, or noise");
        return NULL;
    }
    if (iris_validate_schedule(ctx, params) != 0 || !valid_rdm_context(ctx, text_seq)) return NULL;
    if (params && iris_progressive_flux(params->schedule)) {
        set_error("Progressive sampling needs seeded noise. Remove the external noise input.");
        return NULL;
    }

    if (ctx->is_zimage || ctx->is_flux3) {
        set_error("This model does not support the external embedding/noise "
                  "generation API. Use iris_generate() with a prompt.");
        return NULL;
    }

    /* Load transformer if not already loaded */
    if (!prepare_flux(ctx, 0)) {
        return NULL;
    }

    iris_params p;
    if (params) {
        p = *params;
    } else {
        p = (iris_params)IRIS_PARAMS_DEFAULT;
    }

    /* Validate dimensions */
    if (p.width <= 0) p.width = IRIS_DEFAULT_WIDTH;
    if (p.height <= 0) p.height = IRIS_DEFAULT_HEIGHT;
    if (p.num_steps <= 0) p.num_steps = ctx->default_steps;

    p.width = (p.width / 16) * 16;
    p.height = (p.height / 16) * 16;
    if (p.width < 64) p.width = 64;
    if (p.height < 64) p.height = 64;
    if (p.width > IRIS_VAE_MAX_DIM || p.height > IRIS_VAE_MAX_DIM) {
        set_error("Image dimensions exceed maximum (1792x1792)");
        return NULL;
    }

    /* Compute latent dimensions */
    int latent_h = p.height / 16;
    int latent_w = p.width / 16;
    int image_seq_len = latent_h * latent_w;
    int expected_noise_size = IRIS_LATENT_CHANNELS * latent_h * latent_w;

    if (noise_size != expected_noise_size) {
        char err[256];
        snprintf(err, sizeof(err), "Noise size mismatch: got %d, expected %d",
                 noise_size, expected_noise_size);
        set_error(err);
        return NULL;
    }

    /* Copy external noise */
    float *z = (float *)malloc(expected_noise_size * sizeof(float));
    memcpy(z, noise, expected_noise_size * sizeof(float));

    /* Get schedule */
    float *schedule = iris_selected_schedule(&p, image_seq_len);

    /* Sample */
    ctx->in_sampling = 1;
    float *latent = iris_sample_euler_flux(
        ctx->transformer, &ctx->predictions,
        z, 1, IRIS_LATENT_CHANNELS, latent_h, latent_w,
        NULL, 0, text_emb, text_seq,
        schedule, p.num_steps, p.schedule,
        NULL  /* progress_callback */
    );
    ctx->in_sampling = 0;

    free(z);
    free(schedule);

    if (!latent) {
        set_error("Sampling failed");
        return NULL;
    }

    /* Decode latent to image */
    iris_image *img = NULL;
    if (ctx->vae) {
        if (iris_phase_callback) iris_phase_callback("decoding image", 0);
        img = iris_decode_final(ctx, latent, latent_h, latent_w);
        if (iris_phase_callback) iris_phase_callback("decoding image", 1);
    } else {
        set_error("No VAE loaded");
        free(latent);
        return NULL;
    }

    free(latent);
    return img;
}

/* ========================================================================
 * Attention Memory Budget
 * ======================================================================== */

/* 4 GB — MPSTemporaryNDArray hard limit. */
#define ATTENTION_MAX_BYTES ((size_t)4ULL << 30)

/* Compute worst-case attention matrix size in bytes.
 * All image dimensions are in pixels (multiples of 16).
 * ref_dims is [h0, w0, h1, w1, ...] in pixels. */
static size_t attention_bytes(int num_heads,
                              int out_h, int out_w,
                              const int *ref_dims, int num_refs,
                              int txt_seq)
{
    size_t total_seq = (size_t)(out_h / 16) * (out_w / 16);
    for (int i = 0; i < num_refs; i++)
        total_seq += (size_t)(ref_dims[i*2] / 16) * (ref_dims[i*2+1] / 16);
    total_seq += txt_seq;
    return (size_t)num_heads * total_seq * total_seq * sizeof(float);
}

/* Shrink reference pixel dimensions so attention fits under 4 GB.
 * ref_dims: [h0, w0, h1, w1, ...] in pixels, modified in-place.
 * Returns 1 if any reference was shrunk, 0 if already fits. */
static int fit_refs_for_attention(int num_heads,
                                  int out_h, int out_w,
                                  int *ref_dims, int num_refs,
                                  int txt_seq)
{
    if (attention_bytes(num_heads, out_h, out_w,
                        ref_dims, num_refs, txt_seq) <= ATTENTION_MAX_BYTES)
        return 0;

    int shrunk = 0;
    for (;;) {
        /* Find reference with the most latent tokens. */
        int best = -1;
        size_t best_tok = 0;
        for (int i = 0; i < num_refs; i++) {
            size_t tok = (size_t)(ref_dims[i*2] / 16) *
                         (ref_dims[i*2+1] / 16);
            if (tok > best_tok) { best_tok = tok; best = i; }
        }
        if (best < 0 || best_tok <= 1) break;  /* can't shrink further */

        /* Scale both dimensions by 0.9, round down to multiple of 16. */
        int h = (int)(ref_dims[best*2] * 0.9f) / 16 * 16;
        int w = (int)(ref_dims[best*2+1] * 0.9f) / 16 * 16;
        if (h < 16) h = 16;
        if (w < 16) w = 16;

        /* No progress — already at minimum. */
        if (h == ref_dims[best*2] && w == ref_dims[best*2+1]) break;

        ref_dims[best*2]   = h;
        ref_dims[best*2+1] = w;
        shrunk = 1;

        if (attention_bytes(num_heads, out_h, out_w,
                            ref_dims, num_refs, txt_seq) <= ATTENTION_MAX_BYTES)
            break;
    }
    return shrunk;
}

/* ========================================================================
 * Image-to-Image Generation
 * ======================================================================== */

/* Image-to-image generation via in-context conditioning. The reference image
 * is VAE-encoded into latent tokens with a RoPE T offset (T=10), while the
 * target starts from pure noise (T=0). Both are concatenated and fed to the
 * transformer, which attends to reference tokens via joint attention -- this
 * is fundamentally different from traditional img2img that adds noise to the
 * encoded image. References are dynamically resized if the resulting attention
 * matrix would exceed the 4GB MPS memory limit. */
iris_image *iris_img2img(iris_ctx *ctx, const char *prompt,
                         const iris_image *input, const iris_params *params) {
    if (!ctx || !prompt || !input) {
        set_error("Invalid parameters");
        return NULL;
    }
    if (iris_validate_schedule(ctx, params) != 0) return NULL;
    if (ctx->is_zimage) {
        set_error("img2img is not supported for Z-Image");
        return NULL;
    }
    if (ctx->is_rdm) {
        set_error("Fast is a text-to-image checkpoint. Use Quality for edits.");
        return NULL;
    }
    if (ctx->is_flux3) return iris_generate_flux3_refs(ctx, prompt, &input, 1, params);

    iris_params p;
    if (params) {
        p = *params;
    } else {
        p = (iris_params)IRIS_PARAMS_DEFAULT;
    }

    /* Use input image dimensions if not specified */
    if (p.width <= 0) p.width = input->width;
    if (p.height <= 0) p.height = input->height;

    /* Clamp to VAE max dimensions, preserving aspect ratio */
    if (p.width > IRIS_VAE_MAX_DIM || p.height > IRIS_VAE_MAX_DIM) {
        float scale = (float)IRIS_VAE_MAX_DIM /
                      (p.width > p.height ? p.width : p.height);
        p.width = (int)(p.width * scale);
        p.height = (int)(p.height * scale);
    }

    /* Ensure divisible by 16 */
    p.width = (p.width / 16) * 16;
    p.height = (p.height / 16) * 16;

    /* Check attention memory budget — shrink reference if needed. */
    int ref_w = p.width, ref_h = p.height;
    {
        int ref_dims[2] = { p.height, p.width };
        if (fit_refs_for_attention(ctx->num_heads, p.height, p.width,
                                    ref_dims, 1, IRIS_MAX_SEQ_LEN)) {
            fprintf(stderr, "Note: reference image resized from %dx%d to %dx%d "
                    "(GPU attention memory limit)\n",
                    p.width, p.height, ref_dims[1], ref_dims[0]);
            ref_h = ref_dims[0];
            ref_w = ref_dims[1];
        }
    }

    /* Resize input if needed */
    iris_image *resized = NULL;
    const iris_image *img_to_use = input;
    if (input->width != ref_w || input->height != ref_h) {
        resized = iris_image_resize(input, ref_w, ref_h);
        if (!resized) {
            set_error("Failed to resize input image");
            return NULL;
        }
        img_to_use = resized;
    }

    /* Resolve steps and guidance */
    if (p.num_steps <= 0) p.num_steps = ctx->default_steps;
    float guidance = (p.guidance > 0) ? p.guidance : ctx->default_guidance;

    /* Encode text */
    int text_seq;
    float *text_emb = iris_encode_text(ctx, prompt, &text_seq);
    if (!text_emb) {
        if (resized) iris_image_free(resized);
        set_error("Failed to encode prompt");
        return NULL;
    }

    float *text_emb_uncond = NULL;
    int text_seq_uncond = 0;
    if (!ctx->is_distilled) {
        text_emb_uncond = iris_encode_text(ctx, "", &text_seq_uncond);
        if (!text_emb_uncond) {
            free(text_emb);
            if (resized) iris_image_free(resized);
            set_error("Failed to encode empty prompt for CFG");
            return NULL;
        }
    }

    if (!prepare_flux(ctx, 1)) {
        free(text_emb);
        free(text_emb_uncond);
        if (resized) iris_image_free(resized);
        return NULL;
    }

    /* Encode image to latent */
    if (iris_phase_callback) iris_phase_callback("encoding reference image", 0);
    int latent_h, latent_w;
    float *img_latent = iris_encode_image(ctx, img_to_use, &latent_h, &latent_w);
    if (resized) iris_image_free(resized);
    if (iris_phase_callback) iris_phase_callback("encoding reference image", 1);

    if (!img_latent) {
        free(text_emb);
        free(text_emb_uncond);
        set_error("Failed to encode image");
        return NULL;
    }

    /*
     * FLUX.2 img2img uses in-context conditioning:
     * - Reference image is encoded to latent with T offset in RoPE (T=10)
     * - Target image starts from pure noise (T=0)
     * - Both are concatenated as tokens in the transformer
     * - Model attends to reference via joint attention
     * - Only target tokens are output
     *
     * This is fundamentally different from traditional img2img that adds
     * noise directly to the encoded image.
     */
    int num_steps = p.num_steps;
    int out_lat_h = p.height / 16;
    int out_lat_w = p.width / 16;
    int image_seq_len = out_lat_h * out_lat_w;  /* For schedule calculation */

    /* Get schedule */
    float *schedule = iris_selected_schedule(&p, image_seq_len);

    /* Initialize target latent with pure noise */
    int64_t seed = (p.seed < 0) ? (int64_t)time(NULL) : p.seed;
    float *z = target_noise_flux(out_lat_h, out_lat_w, p.schedule, seed);

    /* Reference image latent is img_latent, with T offset = 10 */
    int t_offset = 10;

    /* Sample using in-context conditioning */
    float *latent;
    ctx->in_sampling = 1;
    if (ctx->is_distilled) {
        latent = iris_sample_euler_flux(
            ctx->transformer, &ctx->predictions,
            z, 1, IRIS_LATENT_CHANNELS, out_lat_h, out_lat_w,
            &(iris_ref_t){img_latent, latent_h, latent_w, t_offset}, 1,
            text_emb, text_seq,
            schedule, num_steps, p.schedule,
            NULL
        );
    } else {
        latent = iris_sample_euler_cfg_refs_flux(
            ctx->transformer, &ctx->predictions,
            z, 1, IRIS_LATENT_CHANNELS, out_lat_h, out_lat_w,
            img_latent, latent_h, latent_w,
            t_offset,
            text_emb, text_seq,
            text_emb_uncond, text_seq_uncond,
            guidance,
            schedule, num_steps,
            NULL
        );
    }
    ctx->in_sampling = 0;

    free(z);
    free(img_latent);
    free(schedule);
    free(text_emb);
    free(text_emb_uncond);

    if (!latent) {
        set_error("Sampling failed");
        return NULL;
    }

    /* Decode */
    iris_image *result = NULL;
    if (ctx->vae) {
        if (iris_phase_callback) iris_phase_callback("decoding image", 0);
        result = iris_decode_final(ctx, latent, out_lat_h, out_lat_w);
        if (iris_phase_callback) iris_phase_callback("decoding image", 1);
    }

    free(latent);
    return result;
}

/* ========================================================================
 * Multi-Reference Generation
 * ======================================================================== */

/* Multi-reference image generation dispatcher. Zero refs routes to txt2img,
 * one ref to the optimized single-reference img2img path. For multiple refs,
 * each reference is VAE-encoded with a distinct RoPE T offset (10, 20, 30...)
 * so the transformer can distinguish them spatially. All reference latents
 * participate in joint attention alongside the noised target tokens. */
iris_image *iris_multiref(iris_ctx *ctx, const char *prompt,
                          const iris_image **refs, int num_refs,
                          const iris_params *params) {
    if (!ctx || !prompt) {
        set_error("Invalid parameters");
        return NULL;
    }
    if (iris_validate_schedule(ctx, params) != 0) return NULL;
    if (ctx->is_zimage) {
        set_error("multi-reference img2img is not supported for Z-Image");
        return NULL;
    }
    if (ctx->is_flux3 && refs && num_refs > 0)
        return iris_generate_flux3_refs(ctx, prompt, refs, num_refs, params);

    /* No references - text-to-image */
    if (!refs || num_refs == 0) {
        return iris_generate(ctx, prompt, params);
    }
    if (ctx->is_rdm) {
        set_error("Fast is a text-to-image checkpoint. Use Quality for edits.");
        return NULL;
    }

    /* Single reference - use optimized path */
    if (num_refs == 1) {
        return iris_img2img(ctx, prompt, refs[0], params);
    }

    iris_params p;
    if (params) {
        p = *params;
    } else {
        p = (iris_params)IRIS_PARAMS_DEFAULT;
    }

    /* Use first reference dimensions if not specified */
    if (p.width <= 0) p.width = refs[0]->width;
    if (p.height <= 0) p.height = refs[0]->height;

    /* Clamp to VAE max dimensions */
    if (p.width > IRIS_VAE_MAX_DIM || p.height > IRIS_VAE_MAX_DIM) {
        float scale = (float)IRIS_VAE_MAX_DIM /
                      (p.width > p.height ? p.width : p.height);
        p.width = (int)(p.width * scale);
        p.height = (int)(p.height * scale);
    }

    p.width = (p.width / 16) * 16;
    p.height = (p.height / 16) * 16;

    /* Resolve steps and guidance */
    if (p.num_steps <= 0) p.num_steps = ctx->default_steps;
    float guidance = (p.guidance > 0) ? p.guidance : ctx->default_guidance;

    /* Encode text */
    int text_seq;
    float *text_emb = iris_encode_text(ctx, prompt, &text_seq);
    if (!text_emb) {
        set_error("Failed to encode prompt");
        return NULL;
    }

    float *text_emb_uncond = NULL;
    int text_seq_uncond = 0;
    if (!ctx->is_distilled) {
        text_emb_uncond = iris_encode_text(ctx, "", &text_seq_uncond);
        if (!text_emb_uncond) {
            free(text_emb);
            set_error("Failed to encode empty prompt for CFG");
            return NULL;
        }
    }

    if (!prepare_flux(ctx, 1)) {
        free(text_emb);
        free(text_emb_uncond);
        return NULL;
    }

    /* Build reference pixel dimensions, clamped and rounded to 16. */
    int *ref_pixel_dims = (int *)malloc(num_refs * 2 * sizeof(int));
    for (int i = 0; i < num_refs; i++) {
        int rh = (refs[i]->height / 16) * 16;
        int rw = (refs[i]->width / 16) * 16;
        if (rh > IRIS_VAE_MAX_DIM) rh = IRIS_VAE_MAX_DIM;
        if (rw > IRIS_VAE_MAX_DIM) rw = IRIS_VAE_MAX_DIM;
        if (rh < 16) rh = 16;
        if (rw < 16) rw = 16;
        ref_pixel_dims[i*2]   = rh;
        ref_pixel_dims[i*2+1] = rw;
    }

    /* Shrink references if attention would exceed 4 GB. */
    if (fit_refs_for_attention(ctx->num_heads, p.height, p.width,
                                ref_pixel_dims, num_refs, IRIS_MAX_SEQ_LEN)) {
        fprintf(stderr,
                "Note: reference images resized to fit GPU attention "
                "memory limit\n");
    }

    /* Encode all reference images */
    iris_ref_t *ref_latents = (iris_ref_t *)malloc(num_refs * sizeof(iris_ref_t));
    float **ref_data = (float **)malloc(num_refs * sizeof(float *));
    iris_image **resized_imgs = (iris_image **)calloc(num_refs, sizeof(iris_image *));

    if (iris_phase_callback) iris_phase_callback("encoding reference images", 0);
    for (int i = 0; i < num_refs; i++) {
        const iris_image *ref = refs[i];
        const iris_image *img_to_use = ref;

        int ref_h = ref_pixel_dims[i*2];
        int ref_w = ref_pixel_dims[i*2+1];

        /* Resize only if dimensions differ from original */
        if (ref->width != ref_w || ref->height != ref_h) {
            resized_imgs[i] = iris_image_resize(ref, ref_w, ref_h);
            if (!resized_imgs[i]) {
                if (iris_phase_callback) iris_phase_callback("encoding reference images", 1);
                for (int j = 0; j < i; j++) {
                    free(ref_data[j]);
                    if (resized_imgs[j]) iris_image_free(resized_imgs[j]);
                }
                free(ref_latents);
                free(ref_data);
                free(resized_imgs);
                free(ref_pixel_dims);
                free(text_emb);
                free(text_emb_uncond);
                set_error("Failed to resize reference image");
                return NULL;
            }
            img_to_use = resized_imgs[i];
        }

        /* Encode to latent at reference's own size */
        int lat_h, lat_w;
        ref_data[i] = iris_encode_image(ctx, img_to_use, &lat_h, &lat_w);

        if (!ref_data[i]) {
            if (iris_phase_callback) iris_phase_callback("encoding reference images", 1);
            for (int j = 0; j < i; j++) {
                free(ref_data[j]);
                if (resized_imgs[j]) iris_image_free(resized_imgs[j]);
            }
            if (resized_imgs[i]) iris_image_free(resized_imgs[i]);
            free(ref_latents);
            free(ref_data);
            free(resized_imgs);
            free(ref_pixel_dims);
            free(text_emb);
            free(text_emb_uncond);
            set_error("Failed to encode reference image");
            return NULL;
        }

        ref_latents[i].latent = ref_data[i];
        ref_latents[i].h = lat_h;
        ref_latents[i].w = lat_w;
        ref_latents[i].t_offset = 10 * (i + 1);  /* 10, 20, 30, ... */
    }
    if (iris_phase_callback) iris_phase_callback("encoding reference images", 1);

    /* Free resized images (latents are now encoded) */
    for (int i = 0; i < num_refs; i++) {
        if (resized_imgs[i]) iris_image_free(resized_imgs[i]);
    }
    free(resized_imgs);
    free(ref_pixel_dims);

    int latent_h = p.height / 16;
    int latent_w = p.width / 16;
    int image_seq_len = latent_h * latent_w;

    float *schedule = iris_selected_schedule(&p, image_seq_len);
    int64_t seed = (p.seed < 0) ? (int64_t)time(NULL) : p.seed;
    float *z = target_noise_flux(latent_h, latent_w, p.schedule, seed);

    /* Sample with multi-reference conditioning */
    float *latent;
    ctx->in_sampling = 1;
    if (ctx->is_distilled) {
        latent = iris_sample_euler_flux(
            ctx->transformer, &ctx->predictions,
            z, 1, IRIS_LATENT_CHANNELS, latent_h, latent_w,
            ref_latents, num_refs,
            text_emb, text_seq,
            schedule, p.num_steps, p.schedule,
            NULL
        );
    } else {
        latent = iris_sample_euler_cfg_multirefs_flux(
            ctx->transformer, &ctx->predictions,
            z, 1, IRIS_LATENT_CHANNELS, latent_h, latent_w,
            ref_latents, num_refs,
            text_emb, text_seq,
            text_emb_uncond, text_seq_uncond,
            guidance,
            schedule, p.num_steps,
            NULL
        );
    }
    ctx->in_sampling = 0;

    /* Cleanup */
    free(z);
    for (int i = 0; i < num_refs; i++) {
        free(ref_data[i]);
    }
    free(ref_data);
    free(ref_latents);
    free(schedule);
    free(text_emb);
    free(text_emb_uncond);

    if (!latent) {
        set_error("Sampling failed");
        return NULL;
    }

    /* Decode */
    iris_image *result = NULL;
    if (ctx->vae) {
        if (iris_phase_callback) iris_phase_callback("decoding image", 0);
        result = iris_decode_final(ctx, latent, latent_h, latent_w);
        if (iris_phase_callback) iris_phase_callback("decoding image", 1);
    }

    free(latent);
    return result;
}

/* ========================================================================
 * Utility Functions
 * ======================================================================== */

void iris_set_seed(int64_t seed) {
    iris_rng_seed((uint64_t)seed);
}

const char *iris_model_info(iris_ctx *ctx) {
    static char info[256];
    const char *type;
    if (!ctx) {
        return "No model loaded";
    }
    if (ctx->is_zimage) type = "zimage";
    else type = ctx->is_distilled ? "distilled" : "base";
    snprintf(info, sizeof(info), "%s v%s (%s, %d step%s, guidance %.1f)",
             ctx->model_name, ctx->model_version,
             type,
             ctx->default_steps, ctx->default_steps == 1 ? "" : "s", ctx->default_guidance);
    return info;
}

int iris_text_dim(iris_ctx *ctx) {
    return ctx ? ctx->text_dim : 7680;
}

const char *iris_license_notice(iris_ctx *ctx) {
    if (!ctx || !ctx->is_non_commercial) return NULL;
    if (ctx->is_flux3) {
        return "This model is released under the FLUX Kommunity License:\n"
               "non-commercial use, plus commercial use of the outputs for\n"
               "users with less than US$5M gross annualized revenue.\n"
               "https://huggingface.co/black-forest-labs/flux-3-image-klein/blob/main/LICENSE.md";
    }
    return "This model is released under a NON COMMERCIAL LICENSE.\n"
           "The output can only be used under the terms of the\n"
           "FLUX non-commercial license:\n"
           "https://huggingface.co/black-forest-labs/FLUX.2-klein-9B/blob/main/LICENSE.md";
}

int iris_is_non_commercial(iris_ctx *ctx) {
    return ctx ? ctx->is_non_commercial : 0;
}

/* ========================================================================
 * Low-level API
 * ======================================================================== */

/* Compare prepared pixels, never caller addresses or filenames. A copy on
 * hit keeps active multi-reference inputs valid when later entries evict. */
static float *cached_reference(iris_ctx *ctx, const iris_image *img,
                               size_t pixels, size_t latent_bytes) {
    for (int i = 0; i < ctx->cached_count; i++) {
        iris_cached_ref entry = ctx->cached_refs[i];
        if (entry.width != img->width || entry.height != img->height ||
            entry.channels != img->channels ||
            memcmp((const char *)entry.latent + latent_bytes, img->data, pixels)) continue;
        float *copy = malloc(latent_bytes);
        if (!copy) return NULL;
        memcpy(copy, entry.latent, latent_bytes);
        memmove(ctx->cached_refs + 1, ctx->cached_refs, i * sizeof(entry));
        ctx->cached_refs[0] = entry;
        return copy;
    }
    return NULL;
}

static void remember_reference(iris_ctx *ctx, const iris_image *img, const float *latent,
                               size_t pixels, size_t latent_bytes) {
    size_t bytes = pixels + latent_bytes, total = bytes;
    int keep = 0;
    while (keep < ctx->cached_count && keep + 1 < REF_CACHE_SLOTS &&
           total + ctx->cached_refs[keep].bytes <= REF_CACHE_BYTES)
        total += ctx->cached_refs[keep++].bytes;
    while (ctx->cached_count > keep)
        free(ctx->cached_refs[--ctx->cached_count].latent);
    float *copy = malloc(bytes);
    if (!copy) return;  /* The caller can still use the original encoding. */
    memcpy(copy, latent, latent_bytes);
    memcpy((char *)copy + latent_bytes, img->data, pixels);
    memmove(ctx->cached_refs + 1, ctx->cached_refs, keep * sizeof(iris_cached_ref));
    ctx->cached_refs[0] = (iris_cached_ref){img->width, img->height, img->channels, bytes, copy};
    ctx->cached_count++;
}

/* Public API: VAE-encode an RGB image to latent space. Converts the image
 * to a float tensor, runs the VAE encoder, and returns the latent buffer
 * with dimensions in out_h/out_w (each 1/16 of the pixel dimensions). */
float *iris_encode_image(iris_ctx *ctx, const iris_image *img,
                         int *out_h, int *out_w) {
    if (!ctx || !img || !ctx->vae) {
        *out_h = *out_w = 0;
        return NULL;
    }

    size_t pixels = 0, latent_bytes = 0;
    if (ctx->cache_refs && img->width > 0 && img->height > 0 &&
        img->width <= IRIS_VAE_MAX_DIM && img->height <= IRIS_VAE_MAX_DIM &&
        img->width % 16 == 0 && img->height % 16 == 0 &&
        (img->channels == 3 || img->channels == 4)) {
        pixels = (size_t)img->width * img->height * img->channels;
        latent_bytes = (size_t)(img->width / 16) * (img->height / 16) *
                       IRIS_LATENT_CHANNELS * sizeof(float);
        if (pixels + latent_bytes <= REF_CACHE_BYTES) {
            float *copy = cached_reference(ctx, img, pixels, latent_bytes);
            if (copy) {
                *out_h = img->height / 16;
                *out_w = img->width / 16;
                return copy;
            }
        } else {
            latent_bytes = 0;
        }
    }
    float *tensor = iris_image_to_tensor(img);
    if (!tensor) return NULL;

    float *latent = iris_vae_encode(ctx->vae, tensor, 1,
                                    img->height, img->width, out_h, out_w);
    free(tensor);
    if (latent && latent_bytes && *out_h == img->height / 16 && *out_w == img->width / 16)
        remember_reference(ctx, img, latent, pixels, latent_bytes);
    return latent;
}

/* Public API: VAE-decode a latent tensor back to an RGB image.
 * Latent dimensions are 1/16 of the output pixel dimensions. */
iris_image *iris_decode_latent(iris_ctx *ctx, const float *latent,
                               int latent_h, int latent_w) {
    if (!ctx || !latent || !ctx->vae) return NULL;
    if (iris_phase_callback) iris_phase_callback("decoding image", 0);
    iris_image *img = iris_decode_final(ctx, latent, latent_h, latent_w);
    if (iris_phase_callback) iris_phase_callback("decoding image", 1);
    return img;
}

float *iris_denoise_step(iris_ctx *ctx, const float *z, float t,
                         const float *text_emb, int text_len,
                         int latent_h, int latent_w) {
    if (!ctx || !z || !text_emb) return NULL;
    if (!valid_rdm_context(ctx, text_len)) return NULL;

    /* Load transformer if not already loaded */
    if (!prepare_flux(ctx, 0)) {
        return NULL;
    }

    return iris_transformer_forward_flux(ctx->transformer,
                                    z, latent_h, latent_w,
                                    text_emb, text_len, t);
}

/* Debug function: img2img with external inputs from Python */
iris_image *iris_img2img_debug_py(iris_ctx *ctx, const iris_params *params) {
    if (iris_validate_schedule(ctx, params) != 0) return NULL;
    if (params && iris_progressive_flux(params->schedule)) {
        set_error("Progressive sampling needs seeded noise. Remove the external noise input.");
        return NULL;
    }

    iris_params p;
    if (params) {
        p = *params;
    } else {
        p = (iris_params)IRIS_PARAMS_DEFAULT;
    }

    /* Load Python's noise */
    FILE *f_noise = fopen("/tmp/py_noise.bin", "rb");
    if (!f_noise) {
        set_error("Cannot open /tmp/py_noise.bin");
        return NULL;
    }
    fseek(f_noise, 0, SEEK_END);
    int noise_size = ftell(f_noise) / sizeof(float);
    fseek(f_noise, 0, SEEK_SET);
    float *noise = (float *)malloc(noise_size * sizeof(float));
    fread(noise, sizeof(float), noise_size, f_noise);
    fclose(f_noise);
    fprintf(stderr, "[DEBUG] Loaded noise: %d floats\n", noise_size);

    /* Load Python's ref_latent */
    FILE *f_ref = fopen("/tmp/py_ref_latent.bin", "rb");
    if (!f_ref) {
        free(noise);
        set_error("Cannot open /tmp/py_ref_latent.bin");
        return NULL;
    }
    fseek(f_ref, 0, SEEK_END);
    int ref_size = ftell(f_ref) / sizeof(float);
    fseek(f_ref, 0, SEEK_SET);
    float *ref_latent = (float *)malloc(ref_size * sizeof(float));
    fread(ref_latent, sizeof(float), ref_size, f_ref);
    fclose(f_ref);
    fprintf(stderr, "[DEBUG] Loaded ref_latent: %d floats\n", ref_size);

    /* Load Python's text_emb */
    FILE *f_txt = fopen("/tmp/py_text_emb.bin", "rb");
    if (!f_txt) {
        free(noise);
        free(ref_latent);
        set_error("Cannot open /tmp/py_text_emb.bin");
        return NULL;
    }
    fseek(f_txt, 0, SEEK_END);
    int txt_size = ftell(f_txt) / sizeof(float);
    fseek(f_txt, 0, SEEK_SET);
    float *text_emb = (float *)malloc(txt_size * sizeof(float));
    fread(text_emb, sizeof(float), txt_size, f_txt);
    fclose(f_txt);
    int text_seq = 512;
    fprintf(stderr, "[DEBUG] Loaded text_emb: %d floats (%d x %d)\n",
            txt_size, text_seq, txt_size / text_seq);

    /* Load transformer */
    if (!prepare_flux(ctx, 0)) {
        free(noise);
        free(ref_latent);
        free(text_emb);
        return NULL;
    }

    /* Dimensions */
    int latent_h = p.height / 16;
    int latent_w = p.width / 16;
    int image_seq_len = latent_h * latent_w;

    /* Get schedule */
    float *schedule = iris_selected_schedule(&p, image_seq_len);

    /* Sample with refs */
    ctx->in_sampling = 1;
    float *latent = iris_sample_euler_flux(
        ctx->transformer, &ctx->predictions,
        noise, 1, IRIS_LATENT_CHANNELS, latent_h, latent_w,
        &(iris_ref_t){ref_latent, latent_h, latent_w, 10}, 1,
        text_emb, text_seq,
        schedule, p.num_steps, p.schedule,
        NULL  /* progress_callback */
    );
    ctx->in_sampling = 0;

    free(noise);
    free(ref_latent);
    free(schedule);
    free(text_emb);

    if (!latent) {
        set_error("Sampling failed");
        return NULL;
    }

    /* Decode */
    iris_image *result = NULL;
    if (ctx->vae) {
        if (iris_phase_callback) iris_phase_callback("decoding image", 0);
        result = iris_decode_final(ctx, latent, latent_h, latent_w);
        if (iris_phase_callback) iris_phase_callback("decoding image", 1);
    }

    free(latent);
    return result;
}
