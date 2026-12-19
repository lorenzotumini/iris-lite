/* Test TAEF2 independently of the prompt encoder, denoiser and original VAE
 * reference PNGs. The rectangular input also exercises spatial unpacking. */
#include "iris.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int check(iris_ctx *ctx) {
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
    int ok = check(ctx);
    iris_free(ctx);
    if (!ok) return 1;
    ctx = iris_load_dir_with_decoder(argv[1], IRIS_DECODER_TAEF2);
    ok = check(ctx);
    iris_free(ctx);
    if (!ok) return 1;
    ctx = iris_load_dir_with_decoder(argv[1], IRIS_DECODER_ORIGINAL);
    ok = ctx && !strcmp(iris_decoder_name(ctx), "original");
    iris_free(ctx);
    if (!ok) return 1;
    puts("TAEF2 decoder selection and rectangular reference passed");
    return 0;
}
