/* Compare the same compact checkpoint with and without weight streaming.
 * Linker wrappers limit the loader's view of free memory and verify that
 * the test actually reuses device buffers, even on a large desktop GPU. */
#include "iris.h"
#include "iris_dev.h"
#include <stdio.h>
#include <string.h>

static size_t limit = SIZE_MAX;
static int uploads;

size_t __real_iris_dev_memory_available(void);
size_t __wrap_iris_dev_memory_available(void) {
    size_t available = __real_iris_dev_memory_available();
    return available < limit ? available : limit;
}

int __real_iris_dev_restage_int8(void *dst, const iris_dev_int8_rows *part, size_t in);
int __wrap_iris_dev_restage_int8(void *dst, const iris_dev_int8_rows *part, size_t in) {
    uploads++;
    return __real_iris_dev_restage_int8(dst, part, in);
}

static iris_image *generate(const char *dir, size_t budget) {
    limit = budget;
    uploads = 0;
    iris_ctx *ctx = iris_load_dir_with_vae(dir, IRIS_ENCODER_AUTO, IRIS_DECODER_TAEF2);
    if (!ctx) {
        fprintf(stderr, "%s\n", iris_get_error());
        return NULL;
    }
    iris_set_mmap(ctx, 1);
    iris_params params = IRIS_PARAMS_DEFAULT;
    params.width = 256;
    params.height = 192;
    params.seed = 123;
    iris_image *image = iris_generate(ctx, "A red apple on a wooden table", &params);
    iris_free(ctx);
    return image;
}

int main(int argc, char **argv) {
    if (argc != 2 || !iris_dev_init() || !iris_dev_compact_available()) {
        fprintf(stderr, "Expected a compact model directory and a BF16-capable CUDA GPU\n");
        return 2;
    }
    iris_image *reference = generate(argv[1], SIZE_MAX);
    int ok = reference != NULL;
    for (int gib = 4; ok && gib >= 2; gib -= 2) {
        iris_image *image = generate(argv[1], (size_t)gib << 30);
        ok = uploads > 0 && image && image->width == reference->width &&
             image->height == reference->height && image->channels == reference->channels &&
             !memcmp(image->data, reference->data,
                     (size_t)image->width * image->height * image->channels);
        fprintf(stderr, "%d GiB loader limit, %d matrix refreshes, %s\n",
                gib, uploads, ok ? "matched" : "failed");
        iris_image_free(image);
    }
    iris_image_free(reference);
    iris_dev_cleanup();
    return ok ? 0 : 1;
}
