/* Compare the same two-block INT8 chain with and without row splitting.
 * The uneven sequence exercises the short final chunk without model files. */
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
    assert(iris_cuda_offload_available());
    assert(!adaptive_workspace && workspace_limit == 64 * mib);
    constexpr int heads = 8, dim = 128, hidden = heads * dim, mlp = 3 * hidden;
    constexpr int seq = 1031, fused = 3 * hidden + 2 * mlp;
    std::vector<float> input(seq * hidden), small(input.size()), full(input.size());
    std::vector<float> norm(dim, 1), cosine(seq * dim, 1), sine(seq * dim, 0);
    std::vector<float> mod(3 * hidden, .1f), scales(fused, .002f);
    std::vector<int8_t> in_weights(fused * hidden), out_weights((hidden + mlp) * hidden);
    std::mt19937 rng(1735);
    for (float &f : input) f = (int(rng() % 201) - 100) * .01f;
    for (auto *v : {&in_weights, &out_weights})
        for (auto &x : *v) x = int(rng() % 31) - 15;

    iris_cuda_single_chain_t chain = {mod.data(), 1, 0};
    iris_cuda_single_block_t b = {};
    b.input = input.data();
    b.norm_q = b.norm_k = norm.data();
    b.image_cos = cosine.data();
    b.image_sin = sine.data();
    b.input_int8 = in_weights.data();
    b.output_int8 = out_weights.data();
    b.input_scales = b.output_scales = scales.data();
    b.seq = seq;
    b.heads = heads;
    b.dim = dim;
    b.mlp = mlp;
    b.eps = 1e-6f;
    b.chain = &chain;

    assert(iris_cuda_offload_single_block(small.data(), &b));
    const size_t compact = workspace_size;
    assert(compact <= workspace_limit);
    // A refused resize must leave the live state intact.
    assert(!prepare(workspace_limit + 1, 0));
    assert(workspace_size == compact);
    // Simulate new headroom becoming available between blocks.
    workspace_limit = 128 * mib;
    chain = {mod.data(), 0, 1};
    assert(iris_cuda_offload_single_block(small.data(), &b));
    assert(workspace_size == compact);
    chain = {mod.data(), 1, 0};
    assert(iris_cuda_offload_single_block(full.data(), &b));
    chain = {mod.data(), 0, 1};
    assert(iris_cuda_offload_single_block(full.data(), &b));
    assert(workspace_size > 64 * mib);
    assert(small == full && small != input);
    for (float f : small) assert(std::isfinite(f));
    puts("INT8 chain preserved across a refused resize and a budget change");
}
