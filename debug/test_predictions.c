/* Run the six FLUX.2 Euler paths with deterministic velocities and no weights.
 * The nonuniform schedule distinguishes the clean estimate from the next state. */
#undef NDEBUG
#include <assert.h>
#define iris_transformer_forward_flux test_forward
#define iris_transformer_forward_refs_flux test_ref
#define iris_transformer_forward_multirefs_flux test_multi
#define iris_transformer_free_mmap_cache_flux test_release
#include "../iris_sample.c"

enum { H = 2, W = 3, C = IRIS_LATENT_CHANNELS, N = H * W * C };
static int forwards;

void test_release(iris_transformer_flux_t *tf) { (void)tf; }

float *test_forward(iris_transformer_flux_t *tf, const float *z, int h, int w,
                    const float *text, int len, float t) {
    (void)tf;
    assert(z && h == H && w == W && len == 1);
    forwards++;
    float *v = malloc(N * sizeof(float));
    assert(v);
    for (int i = 0; i < N; i++) v[i] = *text + t;
    return v;
}

float *test_ref(iris_transformer_flux_t *tf, const float *z, int h, int w,
                const float *ref, int rh, int rw, int offset,
                const float *text, int len, float t) {
    assert(ref && rh == H && rw == W && offset == 10);
    return test_forward(tf, z, h, w, text, len, t);
}

float *test_multi(iris_transformer_flux_t *tf, const float *z, int h, int w,
                  const iris_ref_t *refs, int count, const float *text, int len, float t) {
    assert(refs && count == 2);
    return test_forward(tf, z, h, w, text, len, t);
}

typedef struct {
    int calls;
    float saved[2][N];
} capture;

static void record(int step, int total, const float *latent, int h, int w, void *user) {
    capture *c = user;
    assert(step == c->calls + 1 && step < total && total == 3 && h == H && w == W);
    memcpy(c->saved[c->calls++], latent, N * sizeof(float));
}

static float *run(int refs, int cfg, const iris_prediction_sink *sink) {
    float z[N], cond = 2, uncond = 1, schedule[] = {1, 0.75f, 0.25f, 0};
    for (int i = 0; i < N; i++) z[i] = (float)i;
    iris_ref_t images[] = {{z, H, W, 10}, {z, H, W, 20}};
    forwards = 0;
    if (cfg) {
        if (refs == 2)
            return iris_sample_euler_cfg_multirefs_flux(NULL, sink, z, 1, C, H, W,
                        images, 2, &cond, 1, &uncond, 1, 3, schedule, 3, NULL);
        if (refs == 1)
            return iris_sample_euler_cfg_refs_flux(NULL, sink, z, 1, C, H, W,
                        z, H, W, 10, &cond, 1, &uncond, 1, 3, schedule, 3, NULL);
        return iris_sample_euler_cfg_flux(NULL, sink, z, 1, C, H, W,
                        &cond, 1, &uncond, 1, 3, schedule, 3, NULL);
    }
    if (refs == 2)
        return iris_sample_euler_multirefs_flux(NULL, sink, z, 1, C, H, W,
                    images, 2, &cond, 1, schedule, 3, NULL);
    if (refs == 1)
        return iris_sample_euler_refs_flux(NULL, sink, z, 1, C, H, W,
                    z, H, W, 10, &cond, 1, schedule, 3, NULL);
    return iris_sample_euler_flux(NULL, sink, z, 1, C, H, W, &cond, 1, schedule, 3, NULL);
}

int main(void) {
    for (int cfg = 0; cfg <= 1; cfg++) {
        for (int refs = 0; refs <= 2; refs++) {
            capture c = {0};
            iris_prediction_sink sink = {record, &c};
            float *baseline = run(refs, cfg, NULL);
            float *final = run(refs, cfg, &sink);
            assert(forwards == (cfg ? 6 : 3) && c.calls == 2);
            assert(!memcmp(final, baseline, N * sizeof(float)));
            for (int i = 0; i < N; i++) {
                float start = i - (cfg ? 4.0f : 2.0f);
                assert(c.saved[0][i] == start - 1.0f);
                assert(c.saved[1][i] == start - 0.8125f);
                assert(final[i] == start - 0.6875f);
            }
            free(final);
            free(baseline);
        }
    }
    puts("FLUX.2 prediction checks passed for all six Euler samplers");
    return 0;
}
