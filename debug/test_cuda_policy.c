#include "iris_cuda_policy.h"
#include <assert.h>
#include <stdio.h>

int main(void) {
    unsetenv("IRIS_CUDA_MODE");
    assert(iris_cuda_mode() == IRIS_CUDA_AUTO);
    assert(!iris_cuda_use_device(IRIS_CUDA_AUTO, 6));
    assert(!iris_cuda_use_device(IRIS_CUDA_DEVICE, 6));
    assert(iris_cuda_use_device(IRIS_CUDA_AUTO, 7));
    assert(iris_cuda_use_device(IRIS_CUDA_DEVICE, 7));
    assert(iris_cuda_use_device(IRIS_CUDA_STREAM, 7));
    assert(!iris_cuda_use_device(IRIS_CUDA_HYBRID, 7));
    assert(!iris_cuda_use_device(IRIS_CUDA_CPU, 7));
    assert(!iris_cuda_use_fp16(6));
    assert(iris_cuda_use_fp16(7));
    assert(!iris_cuda_use_fp16(8));
    assert(!iris_cuda_use_fp16(12));
    assert(iris_cuda_use_device(IRIS_CUDA_AUTO, 8));
    assert(iris_cuda_use_device(IRIS_CUDA_STREAM, 12));
    assert(!iris_cuda_use_device(IRIS_CUDA_HYBRID, 12));
    assert(!iris_cuda_use_device(IRIS_CUDA_CPU, 12));
    assert(!strcmp(iris_cuda_mode_name(iris_cuda_parse_mode("stream")), "stream"));
    assert(!strcmp(iris_cuda_mode_name(iris_cuda_parse_mode(NULL)), "auto"));
    setenv("IRIS_CUDA_MODE", "oops", 1);
    assert(iris_cuda_mode() == IRIS_CUDA_INVALID);
    assert(iris_cuda_should_evict_flux(IRIS_CUDA_AUTO, 0));
    assert(iris_cuda_should_evict_flux(IRIS_CUDA_AUTO, 5));
    assert(!iris_cuda_should_evict_flux(IRIS_CUDA_STREAM, 0));
    assert(!iris_cuda_should_evict_flux(IRIS_CUDA_DEVICE, 0));
    assert(iris_cuda_should_evict_flux(IRIS_CUDA_DEVICE, 3));

    const size_t mib = (size_t)1 << 20;
    size_t input = 128 * 7680;
    size_t prompt = iris_cuda_flux_activations(1024 + 128, input, 3072, 9216, 128, 128);
    size_t edit = iris_cuda_flux_activations(4096 + 2048 + 128, input, 3072, 9216, 128, 128);
    assert(prompt / mib == 127 && edit > prompt);
    size_t small = iris_cuda_flux_reserve(prompt, 234 * mib);
    size_t large = iris_cuda_flux_reserve(edit, 234 * mib);
    size_t shared = 512 * mib;
    assert(!iris_cuda_prefer_hybrid(IRIS_CUDA_AUTO, shared + small, shared, small));
    assert(iris_cuda_prefer_hybrid(IRIS_CUDA_AUTO, shared + small, shared, large));
    assert(iris_cuda_prefer_hybrid(IRIS_CUDA_AUTO, 0, shared, small));
    assert(!iris_cuda_prefer_hybrid(IRIS_CUDA_STREAM, 0, shared, small));
    assert(iris_cuda_weight_budget(IRIS_CUDA_STREAM, 8192 * mib, small) == 0);
    size_t tiny = iris_cuda_flux_cache_reserve(prompt, 234 * mib, 1024, 1);
    size_t original = iris_cuda_flux_cache_reserve(prompt, 234 * mib, 1024, 0);
    assert(tiny == small && original == 2048 * mib);
    assert(iris_cuda_flux_cache_reserve(edit, 234 * mib, 4096, 1) > large);
    assert(iris_cuda_weight_budget(IRIS_CUDA_AUTO, small - 1, tiny) == 0);
    assert(iris_cuda_weight_budget(IRIS_CUDA_AUTO, 3072 * mib, tiny) > 2400 * mib);
    assert(iris_cuda_weight_budget(IRIS_CUDA_AUTO, 4096 * mib, original) == 2048 * mib);
    assert(iris_cuda_weight_budget(IRIS_CUDA_AUTO, 4096 * mib, 0) == 2048 * mib);
    assert(iris_cuda_weight_budget(IRIS_CUDA_AUTO, 4096 * mib, 2304 * mib) == 1792 * mib);
    puts("CUDA placement policy checks passed");
    return 0;
}
