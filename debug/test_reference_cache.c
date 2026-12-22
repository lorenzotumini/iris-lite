/* Exercise cache ownership and eviction without a checkpoint. Only the VAE
 * call is replaced, so every miss still converts the actual image pixels. */
#undef NDEBUG
#include <assert.h>
#define iris_vae_encode counting_encode
#include "../iris.c"
#undef iris_vae_encode

static int calls;

float *counting_encode(iris_vae_t *vae, const float *img, int batch, int h, int w,
                       int *out_h, int *out_w) {
    (void)vae;
    assert(batch == 1 && img);
    *out_h = h / 16;
    *out_w = w / 16;
    float *latent = calloc((size_t)*out_h * *out_w * IRIS_LATENT_CHANNELS, sizeof(float));
    assert(latent);
    latent[0] = ++calls;
    return latent;
}

static void check(iris_ctx *ctx, int w, int h, int channels, int last, int expected) {
    size_t size = (size_t)w * h * channels;
    iris_image img = {w, h, channels, calloc(size, 1)};
    assert(img.data);
    img.data[size - 1] = last;
    int lh, lw;
    float *z = iris_encode_image(ctx, &img, &lh, &lw);
    assert(z && lh == h / 16 && lw == w / 16 && z[0] == expected);
    z[0] = -1;  /* Caller changes must never affect later hits. */
    free(z);
    free(img.data);
}

int main(void) {
    iris_ctx *ctx = calloc(1, sizeof(*ctx));
    assert(ctx);
    ctx->vae = (iris_vae_t *)ctx;  /* Non-null placeholder for counting_encode. */
    ctx->vae_z_channels = IRIS_VAE_Z_CHANNELS;
    check(ctx, 32, 16, 3, 0, 1);
    iris_set_reference_cache(ctx, 1);
    check(ctx, 32, 16, 3, 0, 2);
    check(ctx, 32, 16, 3, 0, 2);
    check(ctx, 32, 16, 3, 1, 3);
    check(ctx, 16, 32, 3, 0, 4);
    check(ctx, 32, 16, 4, 0, 5);
    check(ctx, 32, 16, 3, 0, 2);  /* Promote the oldest entry. */
    check(ctx, 32, 16, 3, 2, 6);
    check(ctx, 32, 16, 3, 0, 2);
    check(ctx, 32, 16, 3, 1, 7);  /* Evicted by the slot limit. */
    check(ctx, 1024, 1024, 3, 0, 8);
    check(ctx, 1024, 1024, 3, 1, 9);
    check(ctx, 1024, 1024, 3, 0, 10);  /* Evicted by the byte limit. */
    check(ctx, 1536, 1536, 3, 0, 11);
    check(ctx, 1536, 1536, 3, 0, 12);  /* Oversized input bypasses cache. */
    check(ctx, 1024, 1024, 3, 0, 10);
    iris_set_reference_cache(ctx, 0);
    assert(ctx->cached_count == 0);
    iris_set_reference_cache(ctx, 1);
    check(ctx, 1024, 1024, 3, 0, 13);
    ctx->vae = NULL;
    iris_free(ctx);
    puts("Reference cache checks passed");
    return 0;
}
