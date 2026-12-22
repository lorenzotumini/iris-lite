// Standalone SM 6.1 regression test. No checkpoint is needed.
// nvcc -O3 -arch=sm_61 debug/test_int8_panels.cu -lcublas -o /tmp/test_int8_panels
#undef NDEBUG
#include <cublas_v2.h>
#include <cassert>
#include <vector>

// Reject a GEMM after two panels have already written to the accumulator.
static int reject_after;
#define cublasGemmEx(handle, ...) \
    (reject_after && --reject_after == 0 ? CUBLAS_STATUS_NOT_SUPPORTED : \
     cublasGemmEx(handle, __VA_ARGS__))
#include "../iris_cuda_offload.cu"
#undef cublasGemmEx

int iris_verbose = 1;

static void check(int rows, int in, int out, iris_cuda_int8_projection_t role, bool reject = false) {
    std::vector<float> input((size_t)rows * in), scales(out, 0.03125f);
    std::vector<int8_t> weights((size_t)out * in);
    std::vector<int32_t> reference((size_t)rows * out), result(reference.size());
    for (size_t i = 0; i < input.size(); i++)
        input[i] = (int((i * 71 + i / 27) % 751) - 375) * 0.0007f;
    for (size_t i = 0; i < weights.size(); i++)
        weights[i] = int((i * 137 + i / 523) % 255) - 127;

    const size_t input_bytes = input.size() * sizeof(float);
    assert(prepare(input_bytes + int8_projection_bytes(rows, in, out),
                   capped_staging_bytes(weights.size())));
    const auto b = int8_projection_buffers((char *)workspace + input_bytes, rows, in, out);
    assert(cudaMemcpyAsync(workspace, input.data(), input_bytes, cudaMemcpyHostToDevice, stream) == cudaSuccess);
    auto run = [&](std::vector<int32_t> &output) {
        const size_t bytes = output.size() * sizeof(int32_t);
        assert(cudaMemsetAsync(b.accum, 0x55, bytes, stream) == cudaSuccess);
        assert(project_int8_device((float *)workspace, weights.data(), scales.data(), rows, in, out, b, role));
        assert(cudaMemcpyAsync(output.data(), b.accum, bytes, cudaMemcpyDeviceToHost, stream) == cudaSuccess);
        assert(cudaStreamSynchronize(stream) == cudaSuccess);
    };
    const size_t before = int8_panel_calls;
    int8_panels_enabled = false;
    run(reference);
    int8_panels_enabled = true;
    if (reject) reject_after = 3;
    run(result);
    assert(result == reference && !reject_after);
    assert(int8_panel_calls == before + (rows >= 512 && !reject));
    assert(int8_panels_enabled == !reject);
    if (reject) {
        run(result);
        assert(result == reference && int8_panel_calls == before);
    }
    printf("%d rows, %d -> %d%s passed\n", rows, in, out, reject ? " (retry)" : "");
}

int main() {
    assert(iris_cuda_offload_available() && int8_panels_enabled && int8_upload_overlap_available());
    for (int rows : {511, 512, 1072, 1152, 2176}) {
        check(rows, 3072, 27648, IRIS_CUDA_INT8_SINGLE_INPUT);
        check(rows, 12288, 3072, IRIS_CUDA_INT8_SINGLE_OUTPUT);
    }
    for (int rows : {511, 512, 1024, 2048}) {
        check(rows, 3072, 9216, IRIS_CUDA_INT8_DOUBLE_MLP);
        check(rows, 9216, 3072, IRIS_CUDA_INT8_DOUBLE_MLP);
    }
    check(1152, 3072, 27648, IRIS_CUDA_INT8_SINGLE_INPUT, true);
    check(1024, 9216, 3072, IRIS_CUDA_INT8_DOUBLE_MLP, true);
}
