/* Check both Klein 4B single-block weight layouts without a checkpoint. */
#undef NDEBUG
#include <cassert>
#include <random>
#include <vector>
#include "../iris_cuda_offload.cu"

int iris_verbose = 0;
int iris_x2_run(const iris_x2_ops *, float *, const float *, int, int, float *) {
    abort();
}

static void check_projection(int in, int out) {
    constexpr int rows = 768;
    const size_t count = (size_t)in * out;
    std::vector<uint16_t> weights(count);
    std::vector<float> input(rows * in), original(rows * out), transposed(rows * out);
    // Small integers keep the dot products exact regardless of reduction order.
    std::minstd_rand rng(2731);
    for (auto &w : weights) {
        float value = int(rng() % 17) - 8;
        uint32_t bits;
        memcpy(&bits, &value, sizeof(bits));
        w = bits >> 16;
    }
    for (float &x : input) x = int(rng() % 17) - 8;

    assert(prepare((input.size() + original.size() + count) * sizeof(float) + staging_limit,
                   staging_limit));
    float *x = (float *)workspace, *y = x + input.size(), *w = y + original.size();
    assert(upload_f32(x, input.data(), input.size() * sizeof(float)));
    const size_t calls = transposed_bf16.calls;
    for (bool enabled : {false, true}) {
        transposed_bf16.enabled = enabled;
        // Poison the output so a skipped write cannot reuse the previous result.
        assert(cudaMemsetAsync(y, 0xff, original.size() * sizeof(float), stream) == cudaSuccess);
        assert(project_bf16_device(y, x, weights.data(), rows, in, out, w, staging_limit));
        assert(transposed_bf16.calls == calls + enabled);
        auto &result = enabled ? transposed : original;
        assert(cudaMemcpyAsync(result.data(), y, result.size() * sizeof(float),
                               cudaMemcpyDeviceToHost, stream) == cudaSuccess);
        assert(cudaStreamSynchronize(stream) == cudaSuccess);
    }
    assert(original == transposed);
}

int main() {
    assert(iris_cuda_offload_available() && transposed_bf16.enabled);
    check_projection(3072, 27648);
    check_projection(12288, 3072);
    check_projection(3072, 9216);
    check_projection(9216, 3072);
    puts("All four transposed BF16 projections matched the original layout");
}
