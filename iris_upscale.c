/* Real-ESRGAN x2plus. The CPU and hybrid CUDA paths share the RRDBNet graph. */
#include "iris_upscale.h"
#include "iris_kernels.h"
#ifdef IRIS_CUDA_UNIFIED
#include "iris_cuda_offload.h"
#endif
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int conv(const iris_x2_ops *ops, float *dst, const float *src, const float **cursor,
                int h, int w, int in, int out, int activate, float *columns) {
    const float *weight = *cursor;
    *cursor += (9 * in + 1) * out;
    return ops->conv(dst, src, weight, h, w, in, out, activate, columns);
}

int iris_x2_run(const iris_x2_ops *ops, float *buf, const float *weights,
                int h, int w, float *columns) {
    const float *p = weights;
    int area = h*w, count = 64*area;
    float *first = buf + 256*area, *skip = first + count;
    if (!conv(ops, first, buf, &p, h, w, 12, 64, 0, columns) ||
        !ops->copy(buf, first, count)) return 0;

    for (int block = 0; block < 23; block++) {
        if (!ops->copy(skip, buf, count)) return 0;
        for (int r = 0; r < 3; r++) {
            /* Concatenation is free when each output follows its inputs. */
            for (int k = 0; k < 5; k++) {
                int in = 64 + k*32;
                if (!conv(ops, buf + in*area, buf, &p, h, w, in, k == 4 ? 64 : 32,
                          k != 4, columns)) return 0;
            }
            if (!ops->add(buf, buf, buf + 192*area, 0.2f, count)) return 0;
        }
        if (!ops->add(buf, skip, buf, 0.2f, count)) return 0;
    }
    if (!conv(ops, skip, buf, &p, h, w, 64, 64, 0, columns) ||
        !ops->add(buf, first, skip, 1, count)) return 0;

    /* The second expansion and its three 3x3 convolutions have a finite
     * three-pixel radius. Process even-aligned strips with four extra rows
     * per internal edge, keeping all 23 RRDBs on the same input tile. */
    float *result = buf + 256*area;
    if (!ops->expand(result, buf, h, w, 0, 2*h) ||
        !conv(ops, buf, result, &p, 2*h, 2*w, 64, 64, 1, columns)) return 0;

    int rows = iris_x2_strip_rows(h), width = 4*w, height = 4*h;
    float *a = result + 48*area, *b = a + 64*rows*width;
    for (int y = 0; y < height; y += rows-8) {
        int start = y ? y-4 : 0;
        int end = y+rows-8 < height ? y+rows-8 : height;
        int n = (end+4 < height ? end+4 : height) - start;
        const float *tail = p;
        if (!ops->expand(a, buf, 2*h, 2*w, start, n) ||
            !conv(ops, b, a, &tail, n, width, 64, 64, 1, columns) ||
            !conv(ops, a, b, &tail, n, width, 64, 64, 1, columns) ||
            !conv(ops, b, a, &tail, n, width, 64, 3, 0, columns) ||
            tail != weights + IRIS_X2_WEIGHTS) return 0;
        for (int c = 0; c < 3; c++)
            if (!ops->copy(result + (c*height+y)*width,
                           b + (c*n+y-start)*width, (end-y)*width)) return 0;
    }
    return ops->copy(buf, result, 48*area);
}

static int cpu_conv(float *dst, const float *src, const float *weight,
                    int h, int w, int in, int out, int activate, float *columns) {
    (void)columns;
    iris_conv2d(dst, src, weight, weight + 9*in*out, 1, in, out, h, w, 3, 3, 1, 1);
    if (activate) {
        for (int i = 0; i < out*h*w; i++)
            if (dst[i] < 0) dst[i] *= 0.2f;
    }
    return 1;
}

static int cpu_copy(float *dst, const float *src, int count) {
    memcpy(dst, src, count * sizeof(float));
    return 1;
}

static int cpu_add(float *dst, const float *a, const float *b, float scale, int count) {
    for (int i = 0; i < count; i++) dst[i] = a[i] + scale*b[i];
    return 1;
}

static int cpu_expand(float *dst, const float *src, int h, int w, int start, int rows) {
    for (int y = 0; y < 64*rows; y++) {
        int sy = (y/rows)*h + (start+y%rows)/2;
        for (int x = 0; x < 2*w; x++)
            dst[y*2*w+x] = src[sy*w+x/2];
    }
    return 1;
}

static int min_int(int a, int b) { return a < b ? a : b; }

/* Distribute even-aligned cores evenly. Include additional context at
 * internal edges and reflect odd image boundaries before pixel unshuffle. */
static int core_size(int side, int limit, int pad) {
    if (side <= limit) return side;
    int core = limit - 2*pad;
    int tiles = (side + core-1)/core;
    return 2*((side/2 + tiles-1)/tiles);
}
static int render(const iris_image *im, iris_image *out, const float *weights) {
    static const iris_x2_ops cpu = {cpu_conv, cpu_copy, cpu_add, cpu_expand};
    int width = im->width + (im->width & 1), height = im->height + (im->height & 1);
    int limit = 0;
#ifdef IRIS_CUDA_UNIFIED
    limit = iris_cuda_x2_limit(height, width);
#endif
    int gpu = limit != 0;
    if (!gpu) limit = 256;
    if (iris_verbose)
        fprintf(stderr, "x2plus: %s, input tile limit %d px\n", gpu ? "CUDA" : "CPU", limit);
    int pad = min_int(128, limit/4);
    int sw = core_size(width, limit, pad), sh = core_size(height, limit, pad);
    int max_h = min_int(height, limit)/2, max_w = min_int(width, limit)/2;
    size_t elements = gpu ? (size_t)48*max_h*max_w : iris_x2_elements(max_h, max_w);
    float *buf = malloc(elements * sizeof(float));
    if (!buf) return 0;
    int ok = 0;
    for (int y = 0; y < height; y += sh) {
        int y0 = y ? y - pad : 0, y1 = min_int(y+sh, height);
        int h = (min_int(y1+pad, height) - y0)/2;
        for (int x = 0; x < width; x += sw) {
            int x0 = x ? x - pad : 0, x1 = min_int(x+sw, width);
            int w = (min_int(x1+pad, width) - x0)/2;
            for (int j = 0; j < 2*h; j++) {
                int sy = y0+j;
                if (sy == im->height) sy = sy > 1 ? sy-2 : 0;
                for (int i = 0; i < 2*w; i++) {
                    int sx = x0+i;
                    if (sx == im->width) sx = sx > 1 ? sx-2 : 0;
                    const uint8_t *pixel = im->data + (sy*im->width+sx)*im->channels;
                    for (int c = 0; c < 3; c++) {
                        int plane = 4*c + 2*(j%2) + i%2;
                        buf[plane*h*w + (j/2)*w+i/2] = pixel[im->channels < 3 ? 0 : c] / 255.f;
                    }
                }
            }
#ifdef IRIS_CUDA_UNIFIED
            if (gpu) {
                if (!iris_cuda_x2_tile(buf, weights, h, w)) goto done;
            } else
#endif
            if (!iris_x2_run(&cpu, buf, weights, h, w, NULL)) goto done;
            for (int j = 2*y; j < min_int(out->height, 2*y1); j++)
                for (int i = 2*x; i < min_int(out->width, 2*x1); i++)
                    for (int c = 0; c < 3; c++) {
                        float v = buf[(c*4*h+j-2*y0)*4*w+i-2*x0];
                        out->data[(j*out->width+i)*3+c] = v <= 0 ? 0 : v >= 1 ? 255 : (uint8_t)(v*255.f+0.5f);
                    }
        }
    }
    ok = 1;
done:
#ifdef IRIS_CUDA_UNIFIED
    if (gpu) iris_cuda_offload_trim();
#endif
    free(buf);
    return ok;
}

/* High-pass the difference in luma, then move all three channels together.
 * The soft limit preserves headroom near black, white and saturated colors. */
static int adjustment(float delta, const uint8_t *rgb) {
    int room = 255;
    for (int c = 0; c < 3; c++)
        room = min_int(room, delta > 0 ? 255 - rgb[c] : rgb[c]);
    if (room < 2) return 0;
    float v = fabsf(delta), half = 0.5f * room;
    if (v > half) v = room - half*half/v;
    int q = min_int((int)roundf(v), room-1);
    return delta < 0 ? -q : q;
}

static float luma_delta(const uint8_t *base, const uint8_t *detail, int channels) {
    return .2126f*(detail[0]-base[0]) +
           .7152f*(detail[1]-base[channels < 3 ? 0 : 1]) +
           .0722f*(detail[2]-base[channels < 3 ? 0 : 2]);
}

int iris_x2_combine(iris_image *base, const iris_image *detail) {
    int w = base->width, h = base->height, ch = base->channels;
    enum { R = 8, TAPS = 2*R+1 };
    float k[TAPS], sum = 0;
    for (int j = -R; j <= R; j++) {
        k[j+R] = expf(-.5f*j*j/(2.5f*2.5f));
        sum += k[j+R];
    }
    for (int j = 0; j < TAPS; j++) k[j] /= sum;

    /* Only the last 17 horizontal convolutions are needed for a vertical pass. */
    float *rows = malloc((size_t)(TAPS+1)*w*sizeof(float));
    if (!rows) return 0;
    float *tmp = rows + TAPS*w;
    int next = 0;
    for (int y = 0; y < h; y++) {
        while (next < h && next <= y+R) {
            float *row = rows + (next%TAPS)*w;
            for (int x = 0; x < w; x++) {
                int i = next*w+x;
                tmp[x] = luma_delta(base->data+i*ch, detail->data+3*i, ch);
                row[x] = 0;
            }
            for (int j = -R; j <= R; j++) {
                int lo = j < 0 ? min_int(-j,w) : 0, hi = j > 0 ? w-min_int(j,w) : w;
                for (int x = 0; x < lo; x++) row[x] += k[j+R]*tmp[0];
                for (int x = lo; x < hi; x++) row[x] += k[j+R]*tmp[x+j];
                for (int x = hi; x < w; x++) row[x] += k[j+R]*tmp[w-1];
            }
            next++;
        }
        memset(tmp, 0, w*sizeof(float));
        for (int j = -R; j <= R; j++) {
            int sy = y+j < 0 ? 0 : min_int(y+j,h-1);
            const float *row = rows + (sy%TAPS)*w;
            for (int x = 0; x < w; x++) tmp[x] += k[j+R]*row[x];
        }
        for (int x = 0; x < w; x++) {
            int i = y*w+x;
            uint8_t *a = base->data + i*ch;
            float delta = luma_delta(a, detail->data+3*i, ch) - tmp[x];
            if (ch < 3) {
                uint8_t gray[3] = {a[0], a[0], a[0]};
                a[0] += adjustment(delta, gray);
            } else {
                int q = adjustment(delta, a);
                for (int c = 0; c < 3; c++) a[c] += q;
            }
        }
    }
    free(rows);
    return 1;
}

iris_image *iris_upscale(const iris_image *im, iris_upscale_mode mode) {
    if (!im || !im->data || im->width < 1 || im->height < 1 ||
        im->channels < 1 || im->channels > 4 ||
        im->width > INT_MAX / 4 / im->height / 4 ||
        (mode != IRIS_UPSCALE_FAST && mode != IRIS_UPSCALE_QUALITY)) return NULL;
    int w = 2*im->width, h = 2*im->height;
    if (mode == IRIS_UPSCALE_FAST) return iris_image_resize(im, w, h);

    char path[4096];
    if (!iris_x2_path(path, sizeof(path))) return NULL;
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    float *weights = malloc(IRIS_X2_WEIGHTS*sizeof(float));
    int ok = weights && fread(weights, sizeof(float), IRIS_X2_WEIGHTS, f) == IRIS_X2_WEIGHTS;
    fclose(f);
    iris_image *detail = ok ? iris_image_create(w, h, 3) : NULL;
    ok = detail && render(im, detail, weights);
    free(weights);
    iris_image *out = ok ? iris_image_resize(im, w, h) : NULL;
    if (out && !iris_x2_combine(out, detail)) {
        iris_image_free(out);
        out = NULL;
    }
    iris_image_free(detail);
    return out;
}
