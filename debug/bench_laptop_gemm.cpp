// OpenBLAS, CUDA, Iris CUDA offload and DirectML use identical matrices.
// See LAPTOP_BENCHMARKS.md for build commands.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(IRIS_BENCH_OFFLOAD)
extern "C" {
#include "../iris_kernels.h"
}
#elif defined(__CUDACC__)
#include <cublas_v2.h>
#include <cuda_runtime.h>
#elif defined(IRIS_BENCH_DIRECTML)
#define NOMINMAX
#include <cwchar>
#include <d3d12.h>
#include <directml.h>
#include <dxgi1_2.h>
#include <wrl/client.h>
#else
#include <cblas.h>
#endif

struct Shape {
    const char *name;
    int rows, in, out;
};

static const Shape shapes[] = {
    {"qwen3-gate", 512, 2560, 9728},
    {"flux2-single-in", 768, 3072, 27648},
    {"flux2-single-out", 768, 12288, 3072},
};

static float widen_bf16(uint16_t value) {
    uint32_t bits = static_cast<uint32_t>(value) << 16;
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

static void fill_weights(uint16_t *weights, size_t count) {
    uint32_t state = 1;
    for (size_t i = 0; i < count; i++) {
        state = state * 1664525u + 1013904223u;
        float value = (static_cast<int>(state >> 24) - 128) * 0.00025f;
        uint32_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        weights[i] = static_cast<uint16_t>(bits >> 16);
    }
}

static void verify(const Shape &s, const std::vector<float> &input,
                   const uint16_t *weights, const std::vector<float> &output) {
    for (int i = 0; i < 8; i++) {
        int row = (i * 113) % s.rows, col = (i * 3373) % s.out;
        double expected = 0;
        for (int k = 0; k < s.in; k++) {
            expected += static_cast<double>(input[static_cast<size_t>(row) * s.in + k]) *
                        widen_bf16(weights[static_cast<size_t>(col) * s.in + k]);
        }
        float actual = output[static_cast<size_t>(row) * s.out + col];
        if (!std::isfinite(actual) || std::abs(actual - expected) > 0.0001) {
            std::fprintf(stderr, "%s: invalid result at (%d, %d): %.8g vs %.8g\n",
                         s.name, row, col, actual, expected);
            std::exit(1);
        }
    }
}

template <typename Operation>
static void measure(const Shape &s, const char *mode, int repeats, Operation run) {
    run();
    std::vector<double> samples;
    for (int i = 0; i < repeats; i++) {
        auto begin = std::chrono::steady_clock::now();
        run();
        auto end = std::chrono::steady_clock::now();
        samples.push_back(std::chrono::duration<double, std::milli>(end - begin).count());
    }
    std::sort(samples.begin(), samples.end());
    double median = (samples[(repeats - 1) / 2] + samples[repeats / 2]) / 2;
    std::printf("%s,%d,%d,%d,%s,%.3f,%.3f,%.3f\n", s.name, s.rows, s.in, s.out,
                mode, median, samples.front(), samples.back());
    std::fflush(stdout);
}

#ifdef __CUDACC__
static void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

static void check(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "cuBLAS status %d\n", static_cast<int>(status));
        std::exit(1);
    }
}

__global__ static void widen_weights(float *dst, const uint16_t *src, size_t count) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) dst[i] = __uint_as_float(static_cast<uint32_t>(src[i]) << 16);
}
#endif

#ifdef IRIS_BENCH_DIRECTML
#include "bench_laptop_directml.h"
#endif

static void benchmark(const Shape &s, int repeats) {
    size_t x_count = static_cast<size_t>(s.rows) * s.in;
    size_t w_count = static_cast<size_t>(s.out) * s.in;
    size_t y_count = static_cast<size_t>(s.rows) * s.out;
    std::vector<float> input(x_count), output(y_count);
    for (size_t i = 0; i < x_count; i++)
        input[i] = (static_cast<int>(i % 251) - 125) * 0.0005f;

#ifdef IRIS_BENCH_OFFLOAD
    std::vector<uint16_t> weights(w_count);
    fill_weights(weights.data(), w_count);
    measure(s, "iris-bf16-projection", repeats, [&] {
        iris_linear_nobias_bf16(output.data(), input.data(), weights.data(), s.rows, s.in, s.out);
    });
    verify(s, input, weights.data(), output);
#elif defined(__CUDACC__)
    cudaStream_t stream;
    cublasHandle_t blas;
    check(cudaStreamCreate(&stream));
    check(cublasCreate(&blas));
    check(cublasSetStream(blas, stream));
    check(cublasSetMathMode(blas, CUBLAS_PEDANTIC_MATH));

    uint16_t *weights_bf16, *device_bf16;
    float *weights, *x, *w, *y;
    check(cudaMallocHost(&weights_bf16, w_count * sizeof(uint16_t)));
    check(cudaMallocHost(&weights, w_count * sizeof(float)));
    check(cudaMalloc(&device_bf16, w_count * sizeof(uint16_t)));
    check(cudaMalloc(&x, x_count * sizeof(float)));
    check(cudaMalloc(&w, w_count * sizeof(float)));
    check(cudaMalloc(&y, y_count * sizeof(float)));
    fill_weights(weights_bf16, w_count);
    for (size_t i = 0; i < w_count; i++) weights[i] = widen_bf16(weights_bf16[i]);

    check(cudaMemcpyAsync(x, input.data(), x_count * sizeof(float), cudaMemcpyHostToDevice, stream));
    check(cudaMemcpyAsync(w, weights, w_count * sizeof(float), cudaMemcpyHostToDevice, stream));
    check(cudaStreamSynchronize(stream));
    auto enqueue_gemm = [&] {
        const float one = 1.0f, zero = 0.0f;
        check(cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, s.out, s.rows, s.in,
                          &one, w, s.in, x, s.in, &zero, y, s.out));
    };
    auto gemm = [&] {
        enqueue_gemm();
        check(cudaStreamSynchronize(stream));
    };
    auto validate_device = [&] {
        check(cudaMemcpy(output.data(), y, y_count * sizeof(float), cudaMemcpyDeviceToHost));
        verify(s, input, weights_bf16, output);
    };

    measure(s, "cuda-fp32-resident", repeats, gemm);
    validate_device();
    measure(s, "cuda-fp32-upload", repeats, [&] {
        check(cudaMemcpyAsync(w, weights, w_count * sizeof(float), cudaMemcpyHostToDevice, stream));
        gemm();
    });
    validate_device();
    auto upload_bf16 = [&] {
        check(cudaMemcpyAsync(device_bf16, weights_bf16, w_count * sizeof(uint16_t),
                              cudaMemcpyHostToDevice, stream));
        widen_weights<<<static_cast<unsigned>((w_count + 255) / 256), 256, 0, stream>>>(
            w, device_bf16, w_count);
        check(cudaGetLastError());
    };
    measure(s, "cuda-bf16-upload-fp32-gemm", repeats, [&] {
        upload_bf16();
        gemm();
    });
    validate_device();
    measure(s, "cuda-bf16-upload-fp32-roundtrip", repeats, [&] {
        check(cudaMemcpyAsync(x, input.data(), x_count * sizeof(float), cudaMemcpyHostToDevice, stream));
        upload_bf16();
        enqueue_gemm();
        check(cudaMemcpyAsync(output.data(), y, y_count * sizeof(float), cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));
    });
    verify(s, input, weights_bf16, output);
    check(cudaFree(y));
    check(cudaFree(w));
    check(cudaFree(x));
    check(cudaFree(device_bf16));
    check(cudaFreeHost(weights));
    check(cudaFreeHost(weights_bf16));
    check(cublasDestroy(blas));
    check(cudaStreamDestroy(stream));
#elif defined(IRIS_BENCH_DIRECTML)
    benchmark_directml(s, repeats, input, output);
#else
    std::vector<uint16_t> weights_bf16(w_count);
    std::vector<float> weights(w_count);
    fill_weights(weights_bf16.data(), w_count);
    auto widen = [&] {
        for (size_t i = 0; i < w_count; i++) weights[i] = widen_bf16(weights_bf16[i]);
    };
    auto gemm = [&] {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, s.rows, s.out, s.in,
                    1.0f, input.data(), s.in, weights.data(), s.in,
                    0.0f, output.data(), s.out);
    };
    widen();
    measure(s, "openblas-fp32", repeats, gemm);
    verify(s, input, weights_bf16.data(), output);
    measure(s, "openblas-bf16-widen-fp32-gemm", repeats, [&] {
        widen();
        gemm();
    });
    verify(s, input, weights_bf16.data(), output);
#endif
}

int main(int argc, char **argv) {
    char *end = nullptr;
    long repeats = argc > 1 ? std::strtol(argv[1], &end, 10) : 5;
    if (argc > 2 || (end && *end) || repeats < 1 || repeats > 100) {
        std::fprintf(stderr, "Usage: %s [repeats: 1–100]\n", argv[0]);
        return 2;
    }
#ifdef IRIS_BENCH_OFFLOAD
    iris_verbose = 1;
#elif defined(__CUDACC__)
    cudaDeviceProp props;
    check(cudaGetDeviceProperties(&props, 0));
    size_t free_bytes, total_bytes;
    check(cudaMemGetInfo(&free_bytes, &total_bytes));
    std::fprintf(stderr, "%s (sm_%d%d), %zu MiB free of %zu MiB\n", props.name, props.major,
                 props.minor, free_bytes >> 20, total_bytes >> 20);
#elif !defined(IRIS_BENCH_DIRECTML)
    std::fprintf(stderr, "%s, %d threads\n", openblas_get_config(), openblas_get_num_threads());
#endif
    std::puts("shape,rows,in,out,mode,median_ms,min_ms,max_ms");
    for (const Shape &s : shapes) benchmark(s, static_cast<int>(repeats));
}
