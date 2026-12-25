/* Test TAEF2 independently of the prompt encoder, denoiser and original VAE
 * reference PNGs. The rectangular input also exercises spatial unpacking. */
#include "iris.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int check_encoder(iris_ctx *ctx) {
    /* Every 31st packed latent from an independent FP32 NumPy encode
     * with the same revision as the decoder test. */
    static const float expected[] = {
         0.2055591f, -0.5017463f, -0.9746353f,  0.3197888f,  0.4643061f, -0.3688810f,
        -0.9016312f,  0.8903821f,  0.1438107f, -0.3567011f, -1.2303348f,  0.7632512f,
         1.4868388f, -1.8515147f,  0.2746398f,  1.0463699f, -0.0475229f, -0.1662989f,
        -0.0494985f, -0.3085158f,  0.2292362f,  0.2447084f, -0.6213269f, -0.3332513f
    };
    if (!ctx || strcmp(iris_encoder_name(ctx), "taef2")) return 0;
    iris_image *im = iris_image_create(48, 32, 3);
    if (!im) return 0;
    for (int i = 0; i < 48 * 32 * 3; i++) im->data[i] = (37 * i + 17) % 251;
    int h = 0, w = 0;
    float *z = iris_encode_image(ctx, im, &h, &w);
    int ok = z && h == 2 && w == 3;
    for (size_t i = 0; ok && i < sizeof(expected)/sizeof(*expected); i++)
        ok = fabsf(z[31 * i] - expected[i]) < 0.0002f;
    free(z);
    iris_image_free(im);
    if (!ok) fprintf(stderr, "TAEF2 encoder reference mismatch\n");
    return ok;
}

static int check_decoder(iris_ctx *ctx) {
    /* Sampled from an independent FP32 NumPy decode of the latent below
     * with madebyollin/taef2 at bd244ebfe4398c84fbf312a2f1c868c676b500e3. */
    static const unsigned char expected[] = {
        128,127,108, 136,132,116, 135,133,114,  56, 47, 34, 116,112, 86, 130,122,106,
        136,132,113, 141,131,115, 107, 95, 82, 108,103, 83, 153,137,119,  93, 85, 70,
         97, 92, 78, 119,106, 96, 132,123,106, 102, 96, 85, 117,109, 89, 133,126,110,
        137,130,115, 163,152,143, 122,112,103, 132,127,105, 102, 95, 83,  98, 91, 77
    };
    if (!ctx || strcmp(iris_decoder_name(ctx), "taef2") != 0) {
        fprintf(stderr, "Expected TAEF2. Check the decoder installation. %s\n", iris_get_error());
        return 0;
    }
    float z[128 * 2 * 3];
    for (int i = 0; i < 128 * 2 * 3; i++) z[i] = ((37 * i) % 127 - 63) / 32.f;
    iris_image *im = iris_decode_latent(ctx, z, 2, 3);
    int ok = im && im->width == 48 && im->height == 32 && im->channels == 3;
    int n = 0;
    for (int y = 2; ok && y < 32; y += 8)
        for (int x = 3; x < 48; x += 8)
            for (int c = 0; c < 3; c++)
                if (abs(im->data[3 * (48 * y + x) + c] - expected[n++]) > 1) ok = 0;
    iris_image_free(im);
    if (!ok) fprintf(stderr, "TAEF2 reference mismatch\n");
    return ok;
}

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    iris_ctx *ctx = iris_load_dir(argv[1]);
    int ok = check_decoder(ctx) && check_encoder(ctx);
    iris_free(ctx);
    if (!ok) return 1;
    ctx = iris_load_dir_with_vae(argv[1], IRIS_ENCODER_ORIGINAL, IRIS_DECODER_TAEF2);
    ok = check_decoder(ctx) && !strcmp(iris_encoder_name(ctx), "original");
    iris_free(ctx);
    if (!ok) return 1;
    ctx = iris_load_dir_with_vae(argv[1], IRIS_ENCODER_TAEF2, IRIS_DECODER_ORIGINAL);
    ok = check_encoder(ctx) && !strcmp(iris_decoder_name(ctx), "original");
    iris_free(ctx);
    if (!ok) return 1;
    ctx = iris_load_dir_with_decoder(argv[1], IRIS_DECODER_ORIGINAL);
    ok = ctx && !strcmp(iris_decoder_name(ctx), "original") && !strcmp(iris_encoder_name(ctx), "original");
    iris_free(ctx);
    if (!ok) return 1;

    /* Runtime encoder switching must update the active encoder and invalidate
     * cached reference latents across encoder changes. */
    ctx = iris_load_dir(argv[1]);
    if (!ctx) return 1;
    iris_set_reference_cache(ctx, 1);
    iris_image *im = iris_image_create(48, 32, 3);
    if (!im) { iris_free(ctx); return 1; }
    for (int i = 0; i < 48 * 32 * 3; i++) im->data[i] = (37 * i + 17) % 251;
    int h1 = 0, w1 = 0, h2 = 0, w2 = 0;
    float *z_tae = iris_encode_image(ctx, im, &h1, &w1);
    ok = z_tae && h1 == 2 && w1 == 3 &&
         iris_set_encoder(ctx, IRIS_ENCODER_ORIGINAL) == 0 &&
         !strcmp(iris_encoder_name(ctx), "original");
    float *z_orig = ok ? iris_encode_image(ctx, im, &h2, &w2) : NULL;
    ok = ok && z_orig && h2 == 2 && w2 == 3 &&
         memcmp(z_tae, z_orig, (size_t)h1 * w1 * IRIS_LATENT_CHANNELS * sizeof(float)) != 0 &&
         iris_set_encoder(ctx, IRIS_ENCODER_AUTO) == 0 &&
         !strcmp(iris_encoder_name(ctx), "taef2") &&
         check_encoder(ctx) && check_decoder(ctx);
    free(z_tae);
    free(z_orig);
    iris_image_free(im);
    iris_free(ctx);
    if (!ok) {
        fprintf(stderr, "Runtime encoder switching check failed\n");
        return 1;
    }
    puts("TAEF2 encoder and decoder selection and rectangular references passed");
    return 0;
}
