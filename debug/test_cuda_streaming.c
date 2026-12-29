/* Compare a Klein 4B checkpoint under different weight streaming budgets.
 * Linker wrappers limit the loader's view of free memory and verify that
 * the test actually reuses device buffers, even on a large desktop GPU. */
#include "iris.h"
#include "iris_dev.h"
#include "iris_cuda_offload.h"
#include "iris_safetensors.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static size_t limit = SIZE_MAX;
static int uploads;
static int bf16;
static int fail_modulation, hybrid_blocks;
static int fail_upload, copies, fail_remap;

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

int main(int argc, char **argv) {
    if (argc != 3 || !iris_dev_init() || !iris_dev_compact_available()) {
        fprintf(stderr, "Expected bf16|compact, a model directory and a BF16-capable CUDA GPU\n");
        return 2;
    }
    bf16 = !strcmp(argv[1], "bf16");
    iris_image *reference = generate(argv[2], SIZE_MAX);
    int ok = reference != NULL;
    /* With 2 GiB reserved for workspace the smaller budget streams every
     * block. The larger one must keep some single blocks on the GPU. */
    int previous = 0;
    int budgets[] = {bf16 ? 6 : 4, 2};
    for (int i = 0; ok && i < 2; i++) {
        int gib = budgets[i];
        iris_image *image = generate(argv[2], (size_t)gib << 30);
        ok = uploads > previous && !hybrid_blocks && same_pixels(image, reference);
        fprintf(stderr, "%d GiB loader limit, %d matrix refreshes, %s\n",
                gib, uploads, ok ? "matched" : "failed");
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
