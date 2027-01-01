/* Check each tap of the CPU im2col path and the VAE's shared scratch layout. */
#undef NDEBUG
#include <assert.h>
#include "../iris_vae.c"

static void check(int h, int w, int kernel, int stride, int pad, int use_bias) {
    enum { batch = 2, channels = 3 };
    int taps = channels * kernel * kernel;
    int oh = (h + 2 * pad - kernel) / stride + 1;
    int ow = (w + 2 * pad - kernel) / stride + 1;
    float *in = malloc(batch * channels * h * w * sizeof(float));
    float *out = malloc(batch * taps * oh * ow * sizeof(float));
    float *weights = calloc(taps * taps, sizeof(float));
    float *bias = malloc(taps * sizeof(float));
    assert(in && out && weights && bias);
    for (int i = 0; i < batch * channels * h * w; i++) in[i] = i + 1;
    for (int t = 0; t < taps; t++) {
        weights[t * taps + t] = 1;
        bias[t] = t + 1;
    }
    iris_conv2d(out, in, weights, use_bias ? bias : NULL, batch, channels, taps,
                h, w, kernel, kernel, stride, pad);
    for (int b = 0; b < batch; b++) {
        for (int t = 0; t < taps; t++) {
            int ch = b * channels + t / (kernel * kernel);
            for (int i = 0; i < oh * ow; i++) {
                int y = i / ow * stride + t / kernel % kernel - pad;
                int x = i % ow * stride + t % kernel - pad;
                float expected = use_bias ? bias[t] : 0;
                if (y >= 0 && y < h && x >= 0 && x < w)
                    expected += in[(ch * h + y) * w + x];
                assert(out[(b * taps + t) * oh * ow + i] == expected);
            }
        }
    }
    free(in);
    free(out);
    free(weights);
    free(bias);
}

static void check_scratch(float *out, const float *in, const float *weights, const float *bias,
                          int batch, int cin, int cout, int h, int w,
                          int kh, int kw, int stride, int pad) {
    /* The two 3x3 layers share one allocation. The skip uses separate buffers. */
    if (kh == 3) assert(out >= in + batch * cin * h * w);
    iris_conv2d(out, in, weights, bias, batch, cin, cout, h, w, kh, kw, stride, pad);
}

static void check_expansion(void) {
    float in[2 * 5 * 7] = {0}, out[4 * 5 * 7], work[8 * 5 * 7];
    float weights[4 * 4 * 9] = {0}, ones[4] = {1, 1, 1, 1}, zeros[4] = {0};
    vae_resblock_t block = {
        .in_channels = 2, .out_channels = 4, .skip_weight = weights,
        .conv1_weight = weights, .conv2_weight = weights,
        .norm1_weight = ones, .norm2_weight = ones,
        .norm1_bias = zeros, .norm2_bias = zeros
    };
    resblock_forward(out, in, &block, work, 1, 5, 7, 1, 1e-5f, check_scratch);
}

int main(void) {
    check(1, 1, 3, 1, 1, 0);
    check(13, 1, 3, 1, 1, 1);
    check(1, 17, 3, 1, 1, 0);
    check(203, 257, 3, 1, 1, 1);  /* crosses 4 MiB with a partial last tile */
    check(407, 515, 3, 2, 0, 0);  /* original VAE downsample */
    check(406, 514, 3, 2, 1, 1);  /* TAEF2 downsample */
    check(5, 11, 1, 1, 0, 0);
    check_expansion();
    puts("CPU convolution and VAE scratch checks passed");
    return 0;
}
