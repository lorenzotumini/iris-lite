/* Check the shared 3x3 convolution without loading any model weights. */
#undef NDEBUG
#include <cassert>
#include <vector>
#include "../iris_cuda_offload.cu"

int iris_verbose = 0;
int iris_x2_run(const iris_x2_ops *, float *, const float *, int, int, float *) {
    abort();
}

static void check(int h, int w, int step, int tile, int pad = 1) {
    // Each output channel selects one tap. Its value identifies the input
    // channel and pixel exactly, with zero reserved for padding.
    constexpr int channels = 3, taps = 9 * channels;
    const int oh = (h + 2 * pad - 3) / step + 1, ow = (w + 2 * pad - 3) / step + 1;
    std::vector<float> input(channels * h * w), weights(taps * taps), output(taps * oh * ow);
    for (size_t i = 0; i < input.size(); i++) input[i] = i + 1;
    for (int i = 0; i < taps; i++) weights[i * taps + i] = 1;

    size_t count = input.size() + weights.size() + output.size() + taps * tile;
    assert(prepare(count * sizeof(float), 0));
    float *x = (float *)workspace, *k = x + input.size(), *y = k + weights.size();
    assert(upload_f32(x, input.data(), input.size() * sizeof(float)));
    assert(upload_f32(k, weights.data(), weights.size() * sizeof(float)));
    assert(vae_conv_device(stream, blas, y, x, k, h, w, taps, taps, y + output.size(), tile, step, pad));
    assert(cudaMemcpyAsync(output.data(), y, output.size() * sizeof(float),
                           cudaMemcpyDeviceToHost, stream) == cudaSuccess);
    assert(cudaStreamSynchronize(stream) == cudaSuccess);

    for (int t = 0; t < taps; t++) {
        for (int i = 0; i < oh * ow; i++) {
            int row = i / ow * step + t % 9 / 3 - pad;
            int col = i % ow * step + t % 3 - pad;
            float expected = 0;
            if (row >= 0 && row < h && col >= 0 && col < w)
                expected = input[(t / 9 * h + row) * w + col];
            assert(output[t * oh * ow + i] == expected);
        }
    }
}

int main() {
    assert(iris_cuda_offload_available());
    check(1, 1, 1, 1);
    check(11, 17, 1, 37);
    check(65, 129, 1, 4096);
    check(130, 258, 2, 4096);
    check(131, 259, 2, 4096, 0);
    puts("CUDA 3x3 convolution passed for strides 1 and 2, padding 0 and 1, and partial tiles");
}
