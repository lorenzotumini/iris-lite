/* Compare a Klein 4B checkpoint under different weight streaming budgets.
 * Linker wrappers limit the loader's view of free memory and verify that
 * the test actually reuses device buffers, even on a large desktop GPU. */
#include "iris.h"
#include "iris_dev.h"
#include "iris_cuda_offload.h"
#include <stdio.h>
#include <string.h>

static size_t limit = SIZE_MAX;
static int uploads;
static int bf16;
static int fail_modulation, hybrid_blocks;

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
