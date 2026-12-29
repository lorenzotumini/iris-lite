/* FP32 convolution and TAEF2 shared by the device and hybrid CUDA builds.
 * The caller supplies the stream, its cuBLAS handle and device workspace. */
#pragma once

#include "iris_taef2.h"
#include <cublas_v2.h>
#include <cuda_runtime.h>

/* One thread packs all nine taps for an output pixel in one input channel.
 * Adjacent threads write adjacent pixels in each row of the SGEMM input. */
__global__ static void vae_im2col(float *columns, const float *in,
                                  int h, int w, int start, int count, int out_w,
                                  int step, int pad) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int channel = blockIdx.y;
    int y = (start + i) / out_w * step - pad;
    int x = (start + i) % out_w * step - pad;
    const float *plane = in + (size_t)channel * h * w;
    float *dst = columns + (size_t)channel * 9 * count + i;
    for (int ky = 0; ky < 3; ky++) {
        int sy = y + ky;
        for (int kx = 0; kx < 3; kx++) {
            int sx = x + kx;
            bool valid = (unsigned)sy < (unsigned)h && (unsigned)sx < (unsigned)w;
            dst[(ky * 3 + kx) * count] = valid ? plane[sy * w + sx] : 0.0f;
        }
    }
}

/* Tiled 3x3 convolution shared by the original VAE, TAEF2 and x2plus. */
static bool vae_conv_device(cudaStream_t stream, cublasHandle_t blas,
                            float *out, const float *in, const float *weight,
                            int h, int w, int taps, int channels, float *columns, int tile,
                            int step = 1, int pad = 1) {
    const float one = 1.0f, zero = 0.0f;
    const int out_h = (h + 2 * pad - 3) / step + 1;
    const int out_w = (w + 2 * pad - 3) / step + 1;
    int pixels = out_h * out_w;
    for (int start = 0; start < pixels; start += tile) {
        int count = pixels - start < tile ? pixels - start : tile;
        dim3 grid((count + 127) / 128, taps / 9);
        vae_im2col<<<grid, 128, 0, stream>>>(columns, in, h, w, start, count, out_w, step, pad);
        if (cudaGetLastError() != cudaSuccess ||
            cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, count, channels, taps, &one,
                        columns, count, weight, taps, &zero, out + start,
                        pixels) != CUBLAS_STATUS_SUCCESS) return false;
    }
    return true;
}

__global__ static void tae_finish(float *x, const float *bias, const float *skip,
                                  int elements, int pixels, int relu) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= elements) return;
    float v = x[i] + (bias ? bias[i / pixels] : 0) + (skip ? skip[i] : 0);
    x[i] = relu ? fmaxf(v, 0.f) : v;
}

__global__ static void tae_upsample(float *out, const float *in, int w, int elements) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < elements) out[i] = in[(i / (2*w) / 2) * w + (i % (2*w)) / 2];
}

/* Four groups of 64 channels at the lowest spatial resolution. */
__global__ static void tae_group_norm(float *x, const float *gamma, const float *beta, int pixels) {
    __shared__ float buf[256];
    int lane = threadIdx.x;
    int start = blockIdx.x * 64 * pixels, end = start + 64 * pixels;
    float mean = 0.f;
    for (int pass = 0; pass < 2; pass++) {
        float sum = 0.f;
        for (int i = start + lane; i < end; i += 256) {
            float v = x[i] - mean;
            sum += pass ? v * v : v;
        }
        buf[lane] = sum;
        __syncthreads();
        for (int k = 128; k; k /= 2) {
            if (lane < k) buf[lane] += buf[lane + k];
            __syncthreads();
        }
        if (!pass) mean = buf[0] / (64 * pixels);
        __syncthreads();
    }
    float inv = rsqrtf(buf[0] / (64 * pixels) + 1.e-5f);
    for (int i = start + lane; i < end; i += 256)
        x[i] = fmaxf(0.f, (x[i] - mean) * inv * gamma[i / pixels] + beta[i / pixels]);
}

static int tae_layers(cudaStream_t stream, cublasHandle_t blas,
                      const iris_taef2 *net, int first, int end, int &h, int &w,
                      float **buf, float *columns, const float *weights, int tile) {
    for (int i = first; i < end; i++) {
        const iris_tae_op *op = net->ops + i;
        float *x = buf[op->a], *y = buf[op->b];
        const float *weight = weights + op->weight;
        const float *bias = op->bias >= 0 ? weights + op->bias : nullptr;
        int pixels = h * w, elements = pixels * op->out;
        if (op->kind == TAE_UP) {
            elements = pixels * 4 * 64;
            tae_upsample<<<(elements + 255)/256, 256, 0, stream>>>(y, x, w, elements);
            h *= 2;
            w *= 2;
        } else if (op->kind == TAE_NORM) {
            tae_group_norm<<<4, 256, 0, stream>>>(y, weight, bias, pixels);
        } else {
            if (op->kernel == 1) {
                const float one = 1.f, zero = 0.f;
                if (cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, pixels, op->out, op->in,
                                &one, x, pixels, weight, op->in, &zero, y, pixels) != CUBLAS_STATUS_SUCCESS)
                    return 0;
            } else {
                const int step = op->kind == TAE_DOWN ? 2 : 1;
                if (!vae_conv_device(stream, blas, y, x, weight, h, w, op->in * 9, op->out, columns, tile, step))
                    return 0;
                h /= step;
                w /= step;
                pixels = h * w;
                elements = pixels * op->out;
            }
            const float *skip = op->skip >= 0 ? buf[op->skip] : nullptr;
            if (bias || skip || op->relu)
                tae_finish<<<(elements + 255)/256, 256, 0, stream>>>(y, bias, skip, elements, pixels, op->relu);
        }
        if (cudaGetLastError() != cudaSuccess) return 0;
    }
    return 1;
}

struct TaeWorkspace {
    static constexpr int tile = 4096;
    // Five spatial convolutions touch full resolution. Round the halo
    // up to six rows to align the stride-2 boundary.
    static constexpr int strip = 128, halo = 6;
    size_t plane, band, bytes;

    TaeWorkspace(const iris_taef2 *net, int h, int w, size_t limit) {
        size_t stride = (size_t)h * w * (net->encoder ? 1 : 64) * 64;
        size_t extra = tile * 64 * 9 + net->nweights;
        int full_w = net->encoder ? w : w * 8;
        size_t strip_size = (size_t)(strip + 2 * halo) * full_w * 64;
        bool split = (3 * stride + extra) * sizeof(float) > limit &&
                     stride / 4 + strip_size < stride;
        plane = split ? stride / 4 : stride;
        band = split ? strip_size : 0;
        bytes = (3 * (plane + band) + extra) * sizeof(float);
    }

    int run(cudaStream_t stream, cublasHandle_t blas, float *base,
            const iris_taef2 *net, const float *input, float *output, int h, int w) const;
};

inline int TaeWorkspace::run(cudaStream_t stream, cublasHandle_t blas, float *base,
                             const iris_taef2 *net, const float *input, float *output,
                             int h, int w) const {
    float *buf[] = {base, base + plane, base + 2 * plane};
    float *columns = base + 3 * (plane + band);
    float *weights = columns + tile * 64 * 9;
    if (cudaMemcpyAsync(weights, net->weights, net->nweights * sizeof(float),
                        cudaMemcpyHostToDevice, stream) != cudaSuccess) return 0;
    const iris_tae_op *last = &net->ops[net->count-1];
    if (!band) {
        if (cudaMemcpyAsync(base, input, (size_t)h * w * net->ops[0].in * sizeof(float),
                            cudaMemcpyHostToDevice, stream) != cudaSuccess)
            return 0;
        if (!tae_layers(stream, blas, net, 0, net->count, h, w, buf, columns, weights, tile)) return 0;
        if (cudaMemcpyAsync(output, buf[last->b], (size_t)last->out * h * w * sizeof(float),
                            cudaMemcpyDeviceToHost, stream) != cudaSuccess) return 0;
    } else if (net->encoder) {
        // Run the full-resolution prefix through the first stride-2 downsample
        // in strips, assemble the half-resolution feature map, then run the rest.
        int stop = 0;
        while (stop < net->count && net->ops[stop].kind != TAE_DOWN) ++stop;
        if (stop >= net->count) return 0;
        const int next = stop + 1;
        const int dest = net->ops[stop].b;
        float *bands[] = {base + 3*plane, base + 3*plane + band, base + 3*plane + 2*band};
        const int half_h = h / 2, half_w = w / 2;
        for (int start = 0; start < h; start += strip) {
            const int end = start + strip < h ? start + strip : h;
            const int top = start > halo ? start - halo : 0;
            const int bottom = end + halo < h ? end + halo : h;
            int bh = bottom - top, bw = w;
            if (cudaMemcpy2DAsync(bands[0], (size_t)bh * w * sizeof(float),
                                  input + (size_t)top * w, (size_t)h * w * sizeof(float),
                                  (size_t)bh * w * sizeof(float), net->ops[0].in,
                                  cudaMemcpyHostToDevice, stream) != cudaSuccess)
                return 0;
            if (!tae_layers(stream, blas, net, 0, next, bh, bw, bands, columns, weights, tile)) return 0;
            const int keep = (end - start) / 2;
            const int skip_top = (start - top) / 2;
            if (cudaMemcpy2DAsync(buf[dest] + (size_t)(start / 2) * half_w,
                                  (size_t)half_h * half_w * sizeof(float),
                                  bands[dest] + (size_t)skip_top * bw,
                                  (size_t)bh * bw * sizeof(float),
                                  (size_t)keep * half_w * sizeof(float), 64,
                                  cudaMemcpyDeviceToDevice, stream) != cudaSuccess)
                return 0;
        }
        h = half_h;
        w = half_w;
        if (!tae_layers(stream, blas, net, next, net->count, h, w, buf, columns, weights, tile)) return 0;
        if (cudaMemcpyAsync(output, buf[last->b], (size_t)last->out * h * w * sizeof(float),
                            cudaMemcpyDeviceToHost, stream) != cudaSuccess) return 0;
    } else {
        if (cudaMemcpyAsync(base, input, (size_t)h * w * net->ops[0].in * sizeof(float),
                            cudaMemcpyHostToDevice, stream) != cudaSuccess)
            return 0;
        // Keep group normalization and all lower resolutions full-frame.
        int stop = net->count;
        while (stop && net->ops[stop-1].kind != TAE_UP) --stop;
        if (!stop) return 0;
        --stop;
        if (!tae_layers(stream, blas, net, 0, stop, h, w, buf, columns, weights, tile)) return 0;
        const int source = net->ops[stop].a;
        float *bands[] = {base + 3*plane, base + 3*plane + band, base + 3*plane + 2*band};
        const int height = 2*h, width = 2*w;
        for (int start = 0; start < height; start += strip) {
            const int end = start + strip < height ? start + strip : height;
            const int top = start > halo ? start - halo : 0;
            const int bottom = end + halo < height ? end + halo : height;
            int bh = (bottom - top)/2, bw = w;
            if (cudaMemcpy2DAsync(bands[source], bh*w*sizeof(float),
                                  buf[source]+(top/2)*w, h*w*sizeof(float), bh*w*sizeof(float),
                                  64, cudaMemcpyDeviceToDevice, stream) != cudaSuccess)
                return 0;
            if (!tae_layers(stream, blas, net, stop, net->count, bh, bw, bands, columns, weights, tile)) return 0;
            if (cudaMemcpy2DAsync(output+start*width, height*width*sizeof(float),
                                  bands[last->b]+(start-top)*width, bh*bw*sizeof(float),
                                  (end-start)*width*sizeof(float), last->out,
                                  cudaMemcpyDeviceToHost, stream) != cudaSuccess)
                return 0;
        }
    }
    return cudaStreamSynchronize(stream) == cudaSuccess;
}
