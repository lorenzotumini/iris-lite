/* CPU inference with selective FP32 CUDA projections and BF16 weight uploads. */
#include "iris_cuda_offload.h"
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern "C" int iris_verbose;

static const size_t mib = (size_t)1 << 20;
static const size_t staging_limit = 32 * mib;
static size_t workspace_limit = 640 * mib;
static cudaStream_t stream;
static cublasHandle_t blas;
static void *workspace;
static uint16_t *staging;
static size_t workspace_size, staging_size, peak_workspace;
static size_t projections;
static int initialized, available;

static void free_workspace(void) {
    if (workspace) cudaFree(workspace);
    workspace = NULL;
    workspace_size = 0;
}

static void cleanup(void) {
    if (iris_verbose && available)
        fprintf(stderr, "CUDA offload: %zu projections, %.1f MiB peak device workspace\n",
                projections, (double)peak_workspace / mib);
    free_workspace();
    if (staging) cudaFreeHost(staging);
    if (blas) cublasDestroy(blas);
    if (stream) cudaStreamDestroy(stream);
}

int iris_cuda_offload_available(void) {
    if (initialized) return available;
    initialized = 1;
    const char *enabled = getenv("IRIS_CUDA_OFFLOAD");
    if (enabled && !strcmp(enabled, "0")) return 0;
    const char *limit = getenv("IRIS_CUDA_OFFLOAD_MIB");
    if (limit) {
        char *end;
        unsigned long value = strtoul(limit, &end, 10);
        // Keep the workspace bounded even when a much larger GPU is available.
        if (!*limit || *end || value < 32 || value > 2048) {
            fputs("CUDA offload: IRIS_CUDA_OFFLOAD_MIB must be 32–2048, using OpenBLAS\n", stderr);
            return 0;
        }
        workspace_limit = value * mib;
    }
    int device;
    cudaDeviceProp properties;
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaGetDeviceProperties(&properties, device) != cudaSuccess ||
        cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess ||
        cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS ||
        cublasSetStream(blas, stream) != CUBLAS_STATUS_SUCCESS ||
        cublasSetMathMode(blas, CUBLAS_PEDANTIC_MATH) != CUBLAS_STATUS_SUCCESS) {
        fputs("CUDA offload unavailable, using OpenBLAS\n", stderr);
        cleanup();
        cudaGetLastError();
        return 0;
    }
    atexit(cleanup);
    available = 1;
    if (iris_verbose)
        fprintf(stderr, "CUDA offload: %s, %zu MiB device workspace limit\n",
                properties.name, workspace_limit / mib);
    return 1;
}

static int prepare(size_t device_bytes, size_t host_bytes) {
    if (device_bytes > workspace_size) {
        free_workspace();
        if (cudaMalloc(&workspace, device_bytes) != cudaSuccess) return 0;
        workspace_size = device_bytes;
        if (workspace_size > peak_workspace) peak_workspace = workspace_size;
    }
    if (host_bytes > staging_size) {
        if (staging) cudaFreeHost(staging);
        staging = NULL;
        staging_size = 0;
        if (cudaMallocHost(&staging, host_bytes) != cudaSuccess) return 0;
        staging_size = host_bytes;
    }
    return 1;
}

__global__ static void widen_cuda(float *dest, const uint16_t *src, size_t count) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) dest[i] = __uint_as_float((uint32_t)src[i] << 16);
}

static int upload_weights(float *dest, uint16_t *packed, const uint16_t *src,
                          size_t count, size_t chunk_bytes) {
    size_t capacity = chunk_bytes / sizeof(uint16_t);
    for (size_t offset = 0; offset < count; offset += capacity) {
        size_t length = count - offset < capacity ? count - offset : capacity;
        size_t bytes = length * sizeof(uint16_t);
        memcpy(staging, src + offset, bytes);
        if (cudaMemcpyAsync(packed, staging, bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess)
            return 0;
        widen_cuda<<<(unsigned)((length + 255) / 256), 256, 0, stream>>>(dest + offset,
                                                                       packed, length);
        if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(stream) != cudaSuccess)
            return 0;
    }
    return 1;
}

static size_t align_bytes(size_t bytes) {
    return (bytes + 255) & ~(size_t)255;
}

int iris_cuda_offload_linear(float *y, const float *x, const uint16_t *weights,
                             int rows, int in, int out) {
    // Keep latency-sensitive and low-arithmetic-intensity projections on CPU.
    if (rows < 256 || in <= 0 || out <= 0) return 0;
    size_t count = (size_t)in * out;
    if ((double)rows * count < 2147483648.0 || !iris_cuda_offload_available() ||
        count > workspace_limit / sizeof(float)) return 0;
    size_t x_bytes = (size_t)rows * in * sizeof(float);
    size_t y_bytes = (size_t)rows * out * sizeof(float);
    if (x_bytes > workspace_limit || y_bytes > workspace_limit) return 0;
    size_t w_bytes = count * sizeof(float);
    size_t packed_bytes = count * sizeof(uint16_t);
    if (packed_bytes > staging_limit) packed_bytes = staging_limit;
    size_t bytes = align_bytes(x_bytes) + align_bytes(y_bytes) +
                   align_bytes(w_bytes) + packed_bytes;
    if (bytes > workspace_limit) return 0;

    if (prepare(bytes, packed_bytes)) {
        char *base = (char *)workspace;
        float *dx = (float *)base;
        float *dy = (float *)(base + align_bytes(x_bytes));
        float *dw = (float *)((char *)dy + align_bytes(y_bytes));
        uint16_t *packed = (uint16_t *)((char *)dw + align_bytes(w_bytes));
        const float one = 1.0f, zero = 0.0f;
        if (cudaMemcpyAsync(dx, x, x_bytes, cudaMemcpyHostToDevice, stream) == cudaSuccess &&
            upload_weights(dw, packed, weights, count, packed_bytes) &&
            cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, out, rows, in, &one,
                        dw, in, dx, in, &zero, dy, out) == CUBLAS_STATUS_SUCCESS &&
            cudaMemcpyAsync(y, dy, y_bytes, cudaMemcpyDeviceToHost, stream) == cudaSuccess &&
            cudaStreamSynchronize(stream) == cudaSuccess) {
            projections++;
            return 1;
        }
    }
    // Complete any copies before the caller reuses its buffers on the CPU.
    cudaStreamSynchronize(stream);
    free_workspace();
    cudaGetLastError();
    static int warned;
    if (iris_verbose && !warned) {
        warned = 1;
        fputs("CUDA offload: GPU projection failed, using OpenBLAS for this operation\n", stderr);
    }
    return 0;
}
