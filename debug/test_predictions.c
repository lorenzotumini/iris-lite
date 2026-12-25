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
static int progressive;
static int expected_refs;

static void check_size(int step, int h, int w) {
    /* Odd rectangular target. Both dimensions round to whole tokens. */
    if (step < 2) assert(h == 5 && w == 7);
    else if (step == 2 && progressive == IRIS_SCHEDULE_PROGRESSIVE_BALANCED)
        assert(h == 7 && w == 10);
    else assert(h == 9 && w == 13);
}

void test_release(iris_transformer_flux_t *tf) { (void)tf; }

float *test_forward(iris_transformer_flux_t *tf, const float *z, int h, int w,
                    const float *text, int len, float t) {
    (void)tf;
    assert(z && len == 1);
    if (progressive) check_size(forwards, h, w);
    else assert(h == H && w == W);
    forwards++;
    float *v = malloc(C * h * w * sizeof(float));
    assert(v);
    for (int i = 0; i < C * h * w; i++) v[i] = *text + t;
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
    assert(refs && count == expected_refs);
    for (int i = 0; i < count; i++) {
        assert(refs[i].latent && refs[i].h == H && refs[i].w == W);
        assert(refs[i].t_offset == (i + 1) * 10);
    }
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
    expected_refs = refs;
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
    return iris_sample_euler_flux(NULL, sink, z, 1, C, H, W, images, refs,
                                  &cond, 1, schedule, 3, IRIS_SCHEDULE_DEFAULT, NULL);
}

static void record_progressive(int step, int total, const float *z, int h, int w, void *user) {
    int *calls = user;
    assert(step == ++*calls && total == 4 && step < total);
    check_size(step - 1, h, w);
    for (int i = 0; i < C * h * w; i++) assert(isfinite(z[i]));
}

static int choose_finish(const float *z, int h, int w, void *user) {
    assert(forwards == 2);
    record_progressive(2, 4, z, h, w, user);
    /* With zero initial noise and v = 1+t, step 1 ends at -0.1. */
    for (int i = 0; i < C * h * w; i++)
        assert(fabsf(z[i] - (-0.1f - .95f * 1.95f)) < 1e-5f);
    return progressive;
}

static void check_progressive(int preset, int refs) {
    float text = 1, grid[] = {1, .95f, .8f, .7f, 0};
    float z[C * 5 * 7] = {0};
    iris_ref_t images[] = {{z, H, W, 10}, {z, H, W, 20}};
    int calls = 0;
    iris_prediction_sink sink = {record_progressive, &calls, choose_finish, &calls};
    float *result[3];
    progressive = preset;
    expected_refs = refs;
    for (int i = 0; i < 3; i++) {
        forwards = 0;
        calls = 0;
        iris_rng_seed(2731);
        result[i] = iris_sample_euler_flux(NULL, i ? &sink : NULL, z, 1, C, 9, 13,
                                          images, refs, &text, 1, grid, 4,
                                          i == 2 ? IRIS_SCHEDULE_PROGRESSIVE_PREVIEW : preset, NULL);
        assert(result[i] && forwards == 4);
        assert(calls == (i ? 3 : 0));
    }
    assert(!memcmp(result[0], result[1], C * 9 * 13 * sizeof(float)));
    assert(!memcmp(result[0], result[2], C * 9 * 13 * sizeof(float)));
    assert(result[0][0] != result[0][1]);
    free(result[0]);
    free(result[1]);
    free(result[2]);
    forwards = calls = 0;
    progressive = -1; /* An invalid choice must also stop before the resize. */
    assert(!iris_sample_euler_flux(NULL, &sink, z, 1, C, 9, 13, images, refs,
                                   &text, 1, grid, 4, IRIS_SCHEDULE_PROGRESSIVE_PREVIEW, NULL));
    assert(calls == 2 && forwards == 2);
    progressive = 0;
}

int main(void) {
    for (int cfg = 0; cfg <= 1; cfg++) {
        for (int refs = 0; refs <= 2; refs++) {
            capture c = {0};
            iris_prediction_sink sink = {.callback = record, .user = &c};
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
    for (int refs = 0; refs <= 2; refs++) {
        check_progressive(IRIS_SCHEDULE_PROGRESSIVE_BALANCED, refs);
        check_progressive(IRIS_SCHEDULE_PROGRESSIVE_REFINED, refs);
    }
    puts("FLUX.2 native and progressive predictions passed with zero, one and two references");
    return 0;
}
