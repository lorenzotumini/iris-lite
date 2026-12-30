/* Compare a Klein 4B checkpoint under different weight streaming budgets.
 * Linker wrappers limit the loader's view of free memory and verify that
 * the test actually reuses device buffers, even on a large desktop GPU. */
#include "iris.h"
#include "iris_dev.h"
#include "iris_cuda_offload.h"
#include "iris_safetensors.h"
#include "iris_taef2.h"
#include <cuda_runtime_api.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static size_t limit = SIZE_MAX;
static int uploads;
static int bf16;
static int fail_modulation, hybrid_blocks;
static int fail_upload, copies, fail_remap, fail_second_slot;
static int fail_copy, fail_buffers, fail_tiny[2], tiny_runs[2], previews;
static int memory_queries, queries_after_eviction;

/* Packed uploads run inside the CUDA translation unit, bypassing the
 * iris_dev_upload wrapper. Deny a copy between stage_begin and stage_end. */
cudaError_t __real_cudaMemcpy2DAsync(void *, size_t, const void *, size_t, size_t, size_t,
                                     enum cudaMemcpyKind, cudaStream_t);
cudaError_t __wrap_cudaMemcpy2DAsync(void *dst, size_t dp, const void *src, size_t sp,
                                     size_t w, size_t h, enum cudaMemcpyKind kind, cudaStream_t stream) {
    if (fail_copy && !--fail_copy) return cudaErrorInvalidValue;
    return __real_cudaMemcpy2DAsync(dst, dp, src, sp, w, h, kind, stream);
}

int __real_iris_cuda_device_taef2(const iris_taef2 *, const float *, float *, int, int);
int __wrap_iris_cuda_device_taef2(const iris_taef2 *net, const float *in, float *out, int h, int w) {
    if (fail_tiny[net->encoder]) {
        fail_tiny[net->encoder]--;
        /* Only the model caches can make the retry possible. */
        iris_dev_release_scratch();
        return 0;
    }
    int ok = __real_iris_cuda_device_taef2(net, in, out, h, w);
    tiny_runs[net->encoder] += ok;
    return ok;
}

void __real_iris_dev_upload(void *, const void *, size_t);
void __wrap_iris_dev_upload(void *dst, const void *src, size_t bytes) {
    copies++;
    if (fail_upload && bytes >= 2) {
        /* A pitch smaller than the row triggers a real CUDA copy error
         * without invalidating the context or the destination allocation. */
        fail_upload = 0;
        iris_dev_upload_2d(dst, 1, src, 2, 2, 1);
        return;
    }
    __real_iris_dev_upload(dst, src, bytes);
}

float *__real_safetensors_get_f32(const safetensors_file_t *, const safetensor_t *);
float *__wrap_safetensors_get_f32(const safetensors_file_t *sf, const safetensor_t *t) {
    if (fail_remap && !strcmp(t->name, "context_embedder.weight")) {
        fail_remap = 0;
        return NULL;
    }
    return __real_safetensors_get_f32(sf, t);
}

void *__real_iris_dev_alloc(size_t bytes);
void *__wrap_iris_dev_alloc(size_t bytes) {
    /* Largest original VAE activation for the 80x64 reference below. */
    if (fail_buffers && bytes == 80 * 64 * 256 * sizeof(float)) {
        fail_buffers--;
        return NULL;
    }
    /* Each Qwen3 layer has two FP32 hidden norms. Deny the first
     * norm of the second layer after its matrix uploads are queued. */
    if (fail_second_slot && bytes == 2560 * sizeof(float) && !--fail_second_slot)
        return NULL;
    /* Fail the first double-stream modulation after several successful
     * uploads. An intact host mapping must still support the hybrid path. */
    if (fail_modulation && bytes == 6 * 3072 * 3072 * sizeof(uint16_t)) {
        fail_modulation = 0;
        return NULL;
    }
    return __real_iris_dev_alloc(bytes);
}

int __real_iris_cuda_offload_single_block(float *, const iris_cuda_single_block_t *);
int __wrap_iris_cuda_offload_single_block(float *out, const iris_cuda_single_block_t *block) {
    int ok = __real_iris_cuda_offload_single_block(out, block);
    if (ok) hybrid_blocks++;
    return ok;
}

size_t __real_iris_dev_memory_available(void);
size_t __wrap_iris_dev_memory_available(void) {
    memory_queries++;
    size_t available = __real_iris_dev_memory_available();
    return available < limit ? available : limit;
}

int __real_iris_dev_restage_int8(void *dst, const iris_dev_int8_rows *part, size_t in);
int __wrap_iris_dev_restage_int8(void *dst, const iris_dev_int8_rows *part, size_t in) {
    if (!bf16) uploads++;
    return __real_iris_dev_restage_int8(dst, part, in);
}

int __real_iris_dev_restage(void *dst, const void *src, size_t bytes);
int __wrap_iris_dev_restage(void *dst, const void *src, size_t bytes) {
    if (bf16) uploads++;
    return __real_iris_dev_restage(dst, src, bytes);
}

static iris_image *generate(const char *dir, size_t budget) {
    limit = budget;
    uploads = hybrid_blocks = 0;
    iris_ctx *ctx = iris_load_dir_with_decoder(dir, bf16 ? IRIS_DECODER_ORIGINAL : IRIS_DECODER_TAEF2);
    if (!ctx) {
        fprintf(stderr, "%s\n", iris_get_error());
        return NULL;
    }
    iris_set_mmap(ctx, 1);
    int rows = bf16 ? 512 : 0;
    if (iris_text_rows(ctx) != rows ||
        iris_set_text_context(ctx, IRIS_TEXT_CONTEXT_ADAPTIVE) || iris_text_rows(ctx) != 0 ||
        iris_set_text_context(ctx, 512) || iris_text_rows(ctx) != 512 ||
        iris_set_text_context(ctx, 0) || iris_text_rows(ctx) != rows) {
        fprintf(stderr, "Unexpected text context\n");
        iris_free(ctx);
        return NULL;
    }
    iris_params params = IRIS_PARAMS_DEFAULT;
    params.width = 256;
    params.height = 192;
    params.seed = 123;
    iris_image *image = iris_generate(ctx, "A red apple on a wooden table", &params);
    iris_free(ctx);
    return image;
}

static int same_pixels(const iris_image *a, const iris_image *b) {
    return a && b && a->width == b->width && a->height == b->height &&
           a->channels == b->channels &&
           !memcmp(a->data, b->data, (size_t)a->width * a->height * a->channels);
}

static uint16_t f32_to_bf16_ref(float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof(bits));
    return (uint16_t)((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}

static uint16_t f32_to_f16_ref(float f) {
    if (f > 65504.0f) f = 65504.0f;
    else if (f < -65504.0f) f = -65504.0f;
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    uint16_t sign = (uint16_t)((u >> 16) & 0x8000);
    uint32_t abs_u = u & 0x7fffffff;
    int exp = (int)(abs_u >> 23) - 127;
    uint32_t mant = abs_u & 0x7fffff;
    if (exp >= -14) {
        uint32_t half_exp = (uint32_t)(exp + 15) << 10;
        uint32_t rounded = (mant + 0xfff + ((mant >> 13) & 1)) >> 13;
        return (uint16_t)(sign | (half_exp + rounded));
    }
    if (exp < -25) return sign;
    uint32_t sig = mant | 0x800000;
    int shift = -1 - exp;
    uint32_t half = 1u << (shift - 1);
    uint32_t rem = sig & ((1u << shift) - 1);
    uint32_t res = sig >> shift;
    if (rem > half || (rem == half && (res & 1))) res++;
    return (uint16_t)(sign | res);
}

/* Aligned vector path, unaligned row scales, a scalar tail and a
 * misaligned destination. Compare all bits including rounding ties. */
static int test_expansion(int in, int out, int offset) {
    int8_t w[3072 * 4];
    uint16_t got[3072 * 4];
    float scales[] = {0.00390625f, 0.3046875f, 0.027f, 1.0f};
    for (int i = 0; i < in*out; i++) w[i] = (int8_t)(i * 73 - 128);
    iris_dev_int8_rows part = {w, scales, out};
    void *packed = iris_dev_pack_int8(NULL, &part, 1, in);
    uint16_t *d = iris_dev_alloc((in*out + offset) * sizeof(*d));
    int ok = packed && d;
    if (ok) {
        iris_dev_expand_int8(d + offset, packed, in, out);
        iris_dev_download(got, d + offset, in*out * sizeof(*got));
        ok = iris_dev_ok();
    }
    int fp16 = iris_dev_uses_fp16();
    for (int i = 0; ok && i < in*out; i++) {
        float f = w[i] * scales[i / in];
        uint16_t want = fp16 ? f32_to_f16_ref(f) : f32_to_bf16_ref(f);
        ok = got[i] == want;
    }
    iris_dev_free(d);
    iris_dev_free(packed);
    return ok;
}

static int test_convert_bf16(void) {
    const float vals[] = {0.0f, -0.0f, 1.0f, -3.25f, 1e-5f, 65504.0f, 100000.0f, -1e9f};
    const size_t n = sizeof(vals) / sizeof(*vals);
    uint16_t src[sizeof(vals) / sizeof(*vals)];
    uint16_t got[sizeof(vals) / sizeof(*vals)];
    for (size_t i = 0; i < n; i++) src[i] = f32_to_bf16_ref(vals[i]);
    uint16_t *d = iris_dev_alloc(n * sizeof(*d));
    int ok = d != NULL;
    if (ok) {
        iris_dev_stage_begin(0);
        iris_dev_upload(d, src, n * sizeof(*d));
        iris_dev_convert_bf16(d, n);
        ok = iris_dev_stage_end();
        iris_dev_download(got, d, n * sizeof(*d));
        iris_dev_stage_used(0);
        ok = ok && iris_dev_ok();
    }
    int fp16 = iris_dev_uses_fp16();
    for (size_t i = 0; ok && i < n; i++) {
        uint32_t bf_bits = (uint32_t)src[i] << 16;
        float bf_val;
        memcpy(&bf_val, &bf_bits, sizeof(bf_val));
        uint16_t want = fp16 ? f32_to_f16_ref(bf_val) : src[i];
        ok = got[i] == want;
    }
    iris_dev_free(d);
    return ok;
}

static int test_packed_upload_error(void) {
    int8_t w[256] = {0};
    float scale = 1;
    iris_dev_int8_rows part = {w, &scale, 1};
    for (int copy = 1; copy <= 2; copy++) {
        fail_copy = copy;
        iris_dev_stage_begin(1);
        void *packed = iris_dev_pack_int8(NULL, &part, 1, sizeof(w));
        int staged = iris_dev_stage_end();
        iris_dev_free(packed);
        iris_dev_clear_error();
        if (fail_copy || packed || staged) return 0;
    }
    return 1;
}

static int test_text_cache(const char *dir) {
    iris_ctx *ctx = iris_load_dir(dir);
    if (!ctx) return 0;
    iris_set_mmap(ctx, 1);
    iris_set_text_context(ctx, IRIS_TEXT_CONTEXT_ADAPTIVE);
    const char *prompt = "A small cat";
    int rows = 0, n = 0;
    copies = 0;
    float *ref = iris_encode_text(ctx, prompt, &rows);
    int cold = copies;
    int ok = ref && rows > 0 && cold > 0;
    /* A warm auto cache may already be streaming on a smaller card.
     * Both stream calls must reload layers, then auto must behave as before. */
    const char *modes[] = {"auto", "stream", "stream", "auto", "auto"};
    int warm = 0;
    for (size_t i = 0; ok && i < sizeof(modes) / sizeof(*modes); i++) {
        iris_set_cuda_mode(modes[i]);
        copies = 0;
        float *emb = iris_encode_text(ctx, prompt, &n);
        if (i == 0) warm = copies;
        int expected = i == 0 || i == 4 ? warm : cold;
        ok = emb && n == rows && copies == expected &&
             !memcmp(emb, ref, (size_t)rows * iris_text_dim(ctx) * sizeof(float));
        free(emb);
    }
    fprintf(stderr, "Qwen3 auto/stream/auto (%d cold, %d warm copies): %s\n",
            cold, warm, ok ? "passed" : "failed");
    if (ok) {
        iris_release_text_encoder(ctx);
        fail_upload = 1;
        float *fallback = iris_encode_text(ctx, prompt, &n);
        ok = fallback && n == rows && !fail_upload;
        free(fallback);
        copies = 0;
        float *retry = iris_encode_text(ctx, prompt, &n);
        ok = ok && retry && n == rows && copies == cold &&
             !memcmp(retry, ref, (size_t)rows * iris_text_dim(ctx) * sizeof(float));
        free(retry);
        fprintf(stderr, "Qwen3 retry after failed upload: %s\n", ok ? "passed" : "failed");
    }
    if (ok && !bf16 && __real_iris_dev_memory_available() > ((size_t)8 << 30)) {
        /* On a roomy card keep both models across fresh prompts. */
        iris_params params = IRIS_PARAMS_DEFAULT;
        params.width = params.height = 64;
        params.seed = 123;
        iris_image *im = iris_generate(ctx, "A green tree", &params);
        copies = 0;
        float *again = iris_encode_text(ctx, prompt, &n);
        ok = im && again && n == rows && copies == warm && warm < cold &&
             !memcmp(again, ref, (size_t)rows * iris_text_dim(ctx) * sizeof(float));
        iris_image_free(im);
        free(again);
        fprintf(stderr, "Qwen3 cache across generation: %s\n", ok ? "passed" : "failed");
    }
    if (ok) {
        iris_set_text_encoder_cache(ctx, 0);
        fail_second_slot = 3;
        float *one = iris_encode_text(ctx, prompt, &n);
        ok = one && !fail_second_slot && n == rows &&
             !memcmp(one, ref, (size_t)rows * iris_text_dim(ctx) * sizeof(float));
        free(one);
        fprintf(stderr, "Qwen3 one-slot fallback: %s\n", ok ? "passed" : "failed");
    }
    free(ref);
    iris_free(ctx);
    return ok;
}

static int has_original_vae(const char *dir) {
    char path[1024];
    int n = snprintf(path, sizeof(path), "%s/vae/diffusion_pytorch_model.safetensors", dir);
    if (n < 0 || (size_t)n >= sizeof(path)) return 0;
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    fclose(f);
    return 1;
}

static int test_vae_uploads(const char *dir) {
    iris_ctx *ctx = iris_load_dir_with_decoder(dir, IRIS_DECODER_ORIGINAL);
    if (!ctx) return 0;
    iris_set_reference_cache(ctx, 0);
    /* With no scratch to release, a failed load goes directly to CPU.
     * The next call must upload weights as well as the single input. */
    iris_dev_release_scratch();
    float z[IRIS_LATENT_CHANNELS * 4 * 4] = {0};
    fail_upload = 1;
    iris_image *fallback = iris_decode_latent(ctx, z, 4, 4);
    int ok = fallback && !fail_upload;
    iris_image_free(fallback);
    copies = 0;
    iris_image *img = iris_decode_latent(ctx, z, 4, 4);
    ok = ok && img && copies > 1 && iris_dev_ok();
    if (ok) {
        int h, w;
        fail_upload = 1;
        float *first = iris_encode_image(ctx, img, &h, &w);
        ok = first && !fail_upload;
        free(first);
        copies = 0;
        float *retry = iris_encode_image(ctx, img, &h, &w);
        ok = ok && retry && h == 4 && w == 4 && copies > 1 && iris_dev_ok();
        free(retry);
    }
    iris_image_free(img);
    iris_free(ctx);
    fprintf(stderr, "Original VAE retries after failed uploads: %s\n", ok ? "passed" : "failed");
    return ok;
}

static void step_image(int step, int total, const iris_image *image) {
    if (step < total && image) previews++;
}

static void prediction(int step, int total, const float *z, int h, int w, void *ctx) {
    /* With Qwen3 evicted and FLUX fully resident, the next fixed-size
     * forward should no longer need to query available device memory. */
    if (step == 2) queries_after_eviction = memory_queries;
    iris_image *image = iris_decode_latent(ctx, z, h, w);
    if (step == 1) memory_queries = 0;
    step_image(step, total, image);
    iris_image_free(image);
}

/* Use a roomy card so Qwen3 and FLUX are both resident on the second prompt.
 * The first refused allocation evicts Qwen3, the second evicts FLUX device
 * weights. Sampling must still work with the prepared host transformer. */
static int test_vae_eviction(const char *dir) {
    iris_ctx *ctx = iris_load_dir_with_vae(dir, IRIS_ENCODER_ORIGINAL, IRIS_DECODER_TAEF2);
    if (!ctx) return 0;
    iris_set_mmap(ctx, 1);
    iris_set_reference_cache(ctx, 0);
    iris_params p = IRIS_PARAMS_DEFAULT;
    p.width = 80;
    p.height = 64;
    p.num_steps = 2;
    p.seed = 123;
    const char *prompt = "A green tree";
    iris_image *input = iris_image_create(p.width, p.height, 3);
    if (!input) { iris_free(ctx); return 0; }
    memset(input->data, 128, p.width * p.height * 3);
    iris_image *ref = iris_img2img(ctx, prompt, input, &p);
    fail_buffers = 2;
    iris_image *again = iris_img2img(ctx, prompt, input, &p);
    int ok = !fail_buffers && same_pixels(ref, again);
    iris_image_free(again);
    fprintf(stderr, "Original VAE img2img after two allocation failures: %s\n", ok ? "matched" : "failed");
    if (ok) {
        const iris_image *refs[] = {input, ref};
        ok = iris_set_encoder(ctx, IRIS_ENCODER_TAEF2) == 0;
        iris_image *base = iris_multiref(ctx, prompt, refs, 2, &p);
        fail_tiny[1] = 2;
        tiny_runs[1] = 0;
        again = iris_multiref(ctx, prompt, refs, 2, &p);
        ok = ok && !fail_tiny[1] && tiny_runs[1] == 2 && same_pixels(base, again);
        iris_image_free(base);
        iris_image_free(again);
        fprintf(stderr, "TAEF2 multi-reference retry: %s\n", ok ? "matched" : "failed");
    }
    iris_image_free(ref);
    iris_image_free(input);
    for (int predicted = 0; ok && predicted <= 1; predicted++) {
        p.num_steps = predicted ? 3 : 2;
        iris_set_step_image_callback(ctx, predicted ? NULL : step_image);
        if (predicted) iris_set_prediction_callback(ctx, prediction, ctx);
        fail_tiny[0] = 1;
        previews = tiny_runs[0] = 0;
        iris_image *image = iris_generate(ctx, prompt, &p);
        ok = image && previews == p.num_steps - 1 && !fail_tiny[0] &&
             tiny_runs[0] == p.num_steps && !queries_after_eviction;
        iris_image_free(image);
        fprintf(stderr, "%s preview and final GPU decode: %s\n",
                predicted ? "Prediction" : "Step", ok ? "passed" : "failed");
    }
    iris_free(ctx);
    return ok;
}

int main(int argc, char **argv) {
    if (argc != 3 || !iris_dev_init() || !iris_dev_compact_available()) {
        fprintf(stderr, "Expected bf16|compact, a model directory and a device-capable CUDA GPU (SM 7.0+)\n");
        return 2;
    }
    bf16 = !strcmp(argv[1], "bf16");
    if (!test_packed_upload_error()) {
        fprintf(stderr, "Packed INT8 upload error was not propagated\n");
        return 1;
    }
    if (!test_convert_bf16()) {
        fprintf(stderr, "BF16-to-device conversion mismatch\n");
        return 1;
    }
    if (!test_expansion(3072, 4, 0) || !test_expansion(256, 3, 0) ||
        !test_expansion(97, 4, 0) || !test_expansion(512, 4, 1)) {
        fprintf(stderr, "INT8 expansion mismatch\n");
        return 1;
    }
    iris_image *reference = generate(argv[2], SIZE_MAX);
    int ok = reference != NULL;
    /* The smaller cap forces double-block reuse too. Keep this below
     * the full model even with the smaller TAEF2 reserve. */
    int previous = 0;
    int budgets[] = {bf16 ? 6144 : 3072, bf16 ? 2048 : 1280};
    for (int i = 0; ok && i < 2; i++) {
        int mib = budgets[i];
        iris_image *image = generate(argv[2], (size_t)mib << 20);
        ok = uploads > previous && !hybrid_blocks && same_pixels(image, reference);
        fprintf(stderr, "%d MiB loader limit, %d matrix refreshes, %s\n",
                mib, uploads, ok ? "matched" : "failed");
        previous = uploads;
        iris_image_free(image);
    }
    iris_image_free(reference);
    if (ok) {
        /* Mode overrides must not permanently latch backends off, and
         * iris_get_backend_info() must reflect the active mode consistently. */
        iris_backend_info info;
        ok = iris_set_cuda_mode("oops") == -1 && iris_set_cuda_mode("") == -1 &&
             iris_set_cuda_mode("cpu") == 0 && !strcmp(iris_get_cuda_mode(), "cpu");
        iris_get_backend_info(&info);
        ok = ok && !strcmp(info.backend, "cuda") && !strcmp(info.device, "disabled") &&
             !strcmp(info.execution, "cpu") && !strcmp(info.cuda_mode, "cpu") &&
             !info.gpu_available && !info.compact_available &&
             !iris_dev_available() && !iris_cuda_offload_available();
        ok = ok && iris_set_cuda_mode("hybrid") == 0;
        iris_get_backend_info(&info);
        ok = ok && !strcmp(info.execution, "hybrid") && info.gpu_available &&
             !info.compact_available && strcmp(info.device, "disabled") != 0 &&
             !iris_dev_available() && iris_cuda_offload_available();
        ok = ok && iris_set_cuda_mode(NULL) == 0;
        iris_get_backend_info(&info);
        ok = ok && !strcmp(info.execution, "device") && info.gpu_available &&
             info.compact_available && iris_dev_available();
        iris_dev_cleanup();
        ok = ok && iris_set_cuda_mode("cpu") == 0 && !iris_dev_init() &&
             !iris_dev_available() && iris_set_cuda_mode("hybrid") == 0;
        iris_get_backend_info(&info);
        ok = ok && !strcmp(info.execution, "hybrid") && info.gpu_available &&
             strcmp(info.device, "none") != 0 && strcmp(info.device, "disabled") != 0 &&
             iris_set_cuda_mode(NULL) == 0 && iris_dev_available() &&
             iris_dev_compact_available();
        fprintf(stderr, "CUDA mode switching & backend info: %s\n", ok ? "passed" : "failed");
    }
    limit = SIZE_MAX;
    if (ok) ok = test_text_cache(argv[2]);
    if (ok && has_original_vae(argv[2])) ok = test_vae_uploads(argv[2]);
    if (ok && !bf16 && has_original_vae(argv[2]) &&
        __real_iris_dev_memory_available() > ((size_t)9 << 30))
        ok = test_vae_eviction(argv[2]);
    if (ok) {
        /* Switch modes live on one open context without reloading:
         * load transformer in cpu mode -> hybrid -> stream -> auto. */
        iris_set_cuda_mode("cpu");
        iris_ctx *ctx = iris_load_dir_with_decoder(argv[2], bf16 ? IRIS_DECODER_ORIGINAL : IRIS_DECODER_TAEF2);
        int text_seq = 0;
        float *emb = ctx ? iris_encode_text(ctx, "A small cat", &text_seq) : NULL;
        float zero_lat[IRIS_LATENT_CHANNELS * 4 * 4] = {0};
        float *cpu_step = emb ? iris_denoise_step(ctx, zero_lat, 1.0f, emb, text_seq, 4, 4) : NULL;
        int cpu_ok = cpu_step != NULL;

        iris_params p = IRIS_PARAMS_DEFAULT;
        p.width = 64;
        p.height = 64;
        p.seed = 42;

        uploads = hybrid_blocks = 0;
        iris_set_cuda_mode("hybrid");
        iris_image *hyb_img = (ctx && emb && cpu_ok) ? iris_generate_with_embeddings(ctx, emb, text_seq, &p) : NULL;
        int hyb_count = hybrid_blocks;

        uploads = hybrid_blocks = 0;
        iris_set_cuda_mode("stream");
        iris_image *stream_img = hyb_img ? iris_generate_with_embeddings(ctx, emb, text_seq, &p) : NULL;
        int stream_uploads = uploads, stream_hyb = hybrid_blocks;

        uploads = hybrid_blocks = 0;
        iris_set_cuda_mode(NULL);
        iris_image *auto_img = stream_img ? iris_generate_with_embeddings(ctx, emb, text_seq, &p) : NULL;
        int auto_uploads = uploads, auto_hyb = hybrid_blocks;

        ok = hyb_img && hyb_count == 80 &&
             stream_img && stream_uploads > 0 && !stream_hyb &&
             auto_img && auto_uploads < stream_uploads && !auto_hyb &&
             same_pixels(stream_img, auto_img);
        fprintf(stderr, "Live context mode switch (hybrid=%d, stream_up=%d, auto_up=%d): %s\n",
                hyb_count, stream_uploads, auto_uploads, ok ? "passed" : "failed");
        iris_image_free(hyb_img);
        iris_image_free(stream_img);
        iris_image_free(auto_img);
        if (ok) {
            iris_set_cuda_mode("cpu");
            fail_remap = 1;
            float *failed = iris_denoise_step(ctx, zero_lat, 1.0f, emb, text_seq, 4, 4);
            ok = !failed && !fail_remap;
            free(failed);
            float *retry = iris_denoise_step(ctx, zero_lat, 1.0f, emb, text_seq, 4, 4);
            ok = ok && retry && !memcmp(retry, cpu_step, sizeof(zero_lat));
            free(retry);
            iris_set_cuda_mode(NULL);
            fprintf(stderr, "FLUX.2 retry after failed remap: %s\n", ok ? "passed" : "failed");
        }
        free(cpu_step);
        free(emb);
        iris_free(ctx);
    }
    if (ok) {
        /* Both runs use streamed device Qwen3 and hybrid FLUX. The first
         * chooses hybrid by budget, the second recovers from a failed upload. */
        iris_image *planned = generate(argv[2], (size_t)768 << 20);
        int planned_blocks = hybrid_blocks;
        fail_modulation = 1;
        iris_image *retried = generate(argv[2], (size_t)2 << 30);
        ok = planned_blocks == 80 && hybrid_blocks == 80 && !fail_modulation &&
             same_pixels(planned, retried);
        fprintf(stderr, "Hybrid blocks (budget / allocation failure): %d / %d, %s\n",
                planned_blocks, hybrid_blocks, ok ? "matched" : "failed");
        iris_image_free(planned);
        iris_image_free(retried);
    }
    iris_dev_cleanup();
    return ok ? 0 : 1;
}
