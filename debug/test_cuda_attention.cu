/* Exercise long attention without model weights on a Pascal SM 6.1 GPU. */
#undef NDEBUG
#include <cassert>
#include <cmath>
#include <random>
#include <vector>
#include "../iris_cuda_offload.cu"

int iris_verbose = 0;
int iris_x2_run(const iris_x2_ops *, float *, const float *, int, int, float *) {
    abort();
}

int main() {
    if (!iris_cuda_offload_available() || !pack_attention_qk_enabled || !long_attention_enabled) {
        fprintf(stderr, "Requires SM 6.1 with both attention optimizations enabled.\n");
        return 1;
    }
    constexpr int heads = 24, dim = 128, hidden = heads * dim;
    const float scale = 1.f / sqrtf(dim);
    std::mt19937 rng(1735);
    std::normal_distribution<float> normal;
    for (int seq : {4097, 4608, 4609, 7168, 7169, 9728, 9729}) {
        const size_t row = (size_t)seq * heads * sizeof(float);
        const bool tuned = seq <= 9728;
        if (tuned) {
            assert(attention_tile(seq, heads, workspace_limit - 128 * row) == 128);
            assert(attention_tile(seq, heads, workspace_limit - 128 * row + 1) == 64);
            assert(attention_tile(seq, heads, workspace_limit - 64 * row) == 64);
            assert(attention_tile(seq, heads, workspace_limit - 8 * row) == 0);
            assert(attention_tile(seq, heads, workspace_limit - 8 * row, false) == 8);
        }
        const size_t count = (size_t)seq * hidden;
        std::vector<float> q(count), k(count), v(count), ref(count), out(count);
        for (auto *vec : {&q, &k, &v})
            for (float &f : *vec) f = normal(rng);

        pack_attention_qk_enabled = long_attention_enabled = false;
        assert(iris_cuda_offload_attention(ref.data(), q.data(), k.data(), v.data(),
                                           seq, heads, dim, scale));
        pack_attention_qk_enabled = long_attention_enabled = true;
        const size_t packed = packed_attention_calls, cached = cached_softmax_calls;
        const int text = 128, offset = text * hidden;
        assert(iris_cuda_offload_joint_attention(out.data(), out.data() + offset,
               q.data(), q.data() + offset, k.data(), v.data(), text, seq - text, heads, dim, scale));
        assert(packed_attention_calls == packed + tuned);
        assert(cached_softmax_calls == cached + tuned);
        float error = 0;
        for (size_t i = 0; i < count; ++i) {
            assert(std::isfinite(out[i]) && std::isfinite(ref[i]));
            error = fmaxf(error, fabsf(out[i] - ref[i]));
        }
        printf("%d tokens, max absolute error %.8g\n", seq, error);
        assert(error <= 2e-6f);
    }
}
