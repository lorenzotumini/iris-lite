/* Tiny AutoEncoder for FLUX.2. The normalized latent is already in the
 * decoder's input space. Only undo the transformer's 2x2 packing. */
#include "iris_taef2.h"
#include "iris_kernels.h"
#include "iris_safetensors.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* The published decoder has 35 spatial convolutions, six 1x1 projections
 * and three group norms. The encoder in the same file is never copied. */
#define TAE_WEIGHT_LIMIT (35 * (64 * 64 * 9 + 64) + 6 * 256 * 64 + 6 * 256)

static int tensor(iris_taef2 *net, const safetensors_file_t *sf, int layer,
                  const char *part, const char *suffix, int out, int in, int k) {
    char name[128];
    snprintf(name, sizeof(name), "decoder.layers.%d%s.%s", layer, part, suffix);
    const safetensor_t *t = safetensors_find(sf, name);
    int count = in ? out * in * k * k : out;
    if (!t || t->dtype != DTYPE_F32 || t->ndim != (in ? 4 : 1) ||
        t->shape[0] != out || t->data_size != count * sizeof(float) ||
        (in && (t->shape[1] != in || t->shape[2] != k || t->shape[3] != k)) ||
        count > TAE_WEIGHT_LIMIT - net->nweights) {
        fprintf(stderr, "Invalid TAEF2 tensor %s\n", name);
        return -1;
    }
    int offset = net->nweights;
    memcpy(net->weights + offset, safetensors_data(sf, t), t->data_size);
    net->nweights += count;
    return offset;
}

static int add_op(iris_taef2 *net, const safetensors_file_t *sf, int layer,
                  const char *part, iris_tae_op op, int bias) {
    if (net->count >= (int)(sizeof(net->ops) / sizeof(net->ops[0]))) return 0;
    if (op.kind != TAE_UP) {
        op.weight = tensor(net, sf, layer, part, "weight", op.out, op.in, op.kernel);
        op.bias = bias ? tensor(net, sf, layer, part, "bias", op.out, 0, 0) : -1;
        if (op.weight < 0 || (bias && op.bias < 0)) return 0;
    }
    net->ops[net->count++] = op;
    return 1;
}

static iris_tae_op conv(int src, int dst, int in, int out, int kernel, int skip, int relu) {
    return (iris_tae_op){.kind = TAE_CONV, .a = src, .b = dst, .in = in, .out = out,
                         .kernel = kernel, .skip = skip, .relu = relu};
}

/* Keep the residual alive while alternating between two scratch buffers.
 * The first three blocks also add a global feature normalization branch. */
static int build_decoder(iris_taef2 *net, const safetensors_file_t *sf) {
    int a = 1, b = 0, c = 2;
    if (!add_op(net, sf, 0, "", conv(b, a, 32, 64, 3, -1, 1), 1)) return 0;
    for (int layer = 2; layer <= 17; layer++) {
        if (layer == 5 || layer == 10 || layer == 15) {
            iris_tae_op up = {.kind = TAE_UP, .a = a, .b = b};
            if (!add_op(net, sf, layer, "", up, 0)) return 0;
            layer++;
            if (!add_op(net, sf, layer, "", conv(b, a, 64, 64, 3, -1, 0), 0)) return 0;
            continue;
        }
        if (layer <= 4) {
            iris_tae_op norm = {.kind = TAE_NORM, .a = b, .b = b, .out = 256};
            if (!add_op(net, sf, layer, ".pool.0", conv(a, b, 64, 256, 1, -1, 0), 0) ||
                !add_op(net, sf, layer, ".pool.1", norm, 1) ||
                !add_op(net, sf, layer, ".pool.3", conv(b, c, 256, 64, 1, a, 0), 0))
                return 0;
            int tmp = a; a = c; c = tmp;
        }
        if (!add_op(net, sf, layer, ".conv.0", conv(a, b, 64, 64, 3, -1, 1), 1) ||
            !add_op(net, sf, layer, ".conv.2", conv(b, c, 64, 64, 3, -1, 1), 1) ||
            !add_op(net, sf, layer, ".conv.4", conv(c, b, 64, 64, 3, a, 1), 1))
            return 0;
        int tmp = a; a = b; b = tmp;
    }
    return add_op(net, sf, 18, "", conv(a, b, 64, 3, 3, -1, 0), 1);
}

iris_taef2 *iris_taef2_load(const char *path) {
    safetensors_file_t *sf = safetensors_open(path);
    if (!sf) return NULL;
    iris_taef2 *net = calloc(1, sizeof(*net));
    if (net) net->weights = malloc(TAE_WEIGHT_LIMIT * sizeof(float));
    if (!net || !net->weights || !build_decoder(net, sf)) {
        iris_taef2_free(net);
        net = NULL;
    }
    safetensors_close(sf);
    return net;
}

void iris_taef2_free(iris_taef2 *net) {
    if (!net) return;
    free(net->weights);
    free(net);
}

static int decode_cpu(const iris_taef2 *net, const float *input, float *rgb, int h, int w) {
    size_t stride = (size_t)h * w * 8 * 8 * 64;
    float *memory = malloc(3 * stride * sizeof(float));
    if (!memory) return 0;
    float *buf[] = {memory, memory + stride, memory + 2 * stride};
    memcpy(buf[0], input, (size_t)h * w * 32 * sizeof(float));
    for (int i = 0; i < net->count; i++) {
        const iris_tae_op *op = net->ops + i;
        float *x = buf[op->a], *y = buf[op->b];
        const float *weight = net->weights + op->weight;
        const float *bias = op->bias >= 0 ? net->weights + op->bias : NULL;
        if (op->kind == TAE_UP) {
            iris_upsample_nearest(y, x, 1, 64, h, w, 2, 2);
            h *= 2;
            w *= 2;
        } else if (op->kind == TAE_NORM) {
            iris_group_norm(y, x, weight, bias, 1, 256, h, w, 4, 1e-5f);
            for (int j = 0; j < 256 * h * w; j++) y[j] = fmaxf(0, y[j]);
        } else {
            int k = op->kernel;
            iris_conv2d(y, x, weight, bias, 1, op->in, op->out, h, w, k, k, 1, k/2);
            if (op->skip >= 0 || op->relu) {
                for (int j = 0; j < op->out * h * w; j++) {
                    if (op->skip >= 0) y[j] += buf[op->skip][j];
                    if (op->relu) y[j] = fmaxf(0, y[j]);
                }
            }
        }
    }
    memcpy(rgb, buf[net->ops[net->count-1].b], (size_t)3 * h * w * sizeof(float));
    free(memory);
    return 1;
}

iris_image *iris_taef2_decode(const iris_taef2 *net, const float *latent, int h, int w) {
    if (!latent || h <= 0 || w <= 0 || h > IRIS_VAE_MAX_DIM/16 || w > IRIS_VAE_MAX_DIM/16)
        return NULL;
    int pixels = h * w * 256;
    float *input = malloc((size_t)h * w * 128 * sizeof(float));
    float *rgb = malloc((size_t)pixels * 3 * sizeof(float));
    iris_image *img = NULL;
    if (!input || !rgb) goto done;
    iris_unpatchify(input, latent, 1, 32, h, w, 2);
    for (int i = 0; i < h * w * 128; i++) input[i] = 3.f * tanhf(input[i] / 3.f);
    int ok = 0;
#ifdef USE_CUDA_OFFLOAD
    ok = iris_cuda_offload_taef2(net, input, rgb, h*2, w*2);
#endif
    if (!ok && !decode_cpu(net, input, rgb, h*2, w*2)) goto done;
    img = iris_image_create(w*16, h*16, 3);
    if (img) {
        for (int c = 0; c < 3; c++)
            for (int i = 0; i < pixels; i++)
                img->data[3*i+c] = (uint8_t)(255.f * fminf(1, fmaxf(0, rgb[c*pixels+i])) + 0.5f);
    }
done:
    free(input);
    free(rgb);
    return img;
}
