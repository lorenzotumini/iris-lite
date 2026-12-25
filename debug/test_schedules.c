/* Test the shared FLUX.2 schedule selector without loading weights. */
#undef NDEBUG
#include <assert.h>
#include "../iris.c"

static int stop_preview(const float *z, int h, int w, void *user) {
    (void)z; (void)h; (void)w; (void)user;
    return 0;
}

static void check_grid(int tokens) {
    iris_params p = IRIS_PARAMS_DEFAULT;
    p.num_steps = 3;
    float *three = iris_selected_schedule(&p, tokens);
    float *four = iris_schedule_flux(4, tokens);
    p.schedule = IRIS_SCHEDULE_COMPOSITION;
    float *composition = iris_selected_schedule(&p, tokens);
    p.schedule = IRIS_SCHEDULE_DETAIL;
    float *detail = iris_selected_schedule(&p, tokens);

    for (int i = 0; i <= 3; i++) {
        assert(composition[i] == (i == 1 ? four[1] : three[i]));
        assert(detail[i] == (i == 2 ? four[3] : three[i]));
        if (i) {
            assert(composition[i-1] > composition[i]);
            assert(detail[i-1] > detail[i]);
        }
    }
    assert(three[0] == 1 && three[3] == 0);
    if (tokens == 1024) {
        /* 512x512 scratch runs. Allow for platform-specific math rounding. */
        assert(fabsf(composition[1] - 0.95808542f) < 1e-6f);
        assert(fabsf(composition[2] - 0.79325998f) < 1e-6f);
        assert(fabsf(detail[1] - 0.93883032f) < 1e-6f);
        assert(fabsf(detail[2] - 0.71749657f) < 1e-6f);
    }
    free(three);
    free(four);
    free(composition);
    free(detail);
}

int main(void) {
    check_grid(24 * 24);
    check_grid(32 * 32);
    check_grid(48 * 32);
    check_grid(80 * 64);

    iris_ctx ctx = { .is_quality = 1, .default_steps = 4 };
    iris_params p = IRIS_PARAMS_DEFAULT;
    assert(iris_validate_schedule(&ctx, NULL) == 0);
    assert(iris_validate_schedule(&ctx, &p) == 0);
    const int presets[] = {IRIS_SCHEDULE_COMPOSITION, IRIS_SCHEDULE_DETAIL};
    for (int i = 0; i < 2; i++) {
        p.schedule = presets[i];
        for (int n = 0; n <= 4; n++) {
            p.num_steps = n;
            assert((iris_validate_schedule(&ctx, &p) == 0) == (n == 3));
        }
        p.num_steps = 3;
        ctx.is_quality = 0;
        assert(iris_validate_schedule(&ctx, &p) != 0);
        ctx.is_quality = 1;
    }
    ctx = (iris_ctx){ .is_distilled = 1, .num_heads = 24, .text_dim = 7680, .default_steps = 4 };
    p.schedule = IRIS_SCHEDULE_PROGRESSIVE_PREVIEW;
    p.num_steps = 4;
    assert(iris_validate_schedule(&ctx, &p) != 0);
    iris_set_progressive_callback(&ctx, stop_preview, NULL);
    const int modes[] = {IRIS_SCHEDULE_PROGRESSIVE_BALANCED, IRIS_SCHEDULE_PROGRESSIVE_REFINED,
                         IRIS_SCHEDULE_PROGRESSIVE_PREVIEW};
    for (int i = 0; i < 3; i++) {
        p.schedule = modes[i];
        p.num_steps = 0;
        assert(iris_validate_schedule(&ctx, &p) == 0);
        p.num_steps = 3;
        assert(iris_validate_schedule(&ctx, &p) != 0);
        p.num_steps = 4;
        assert(iris_validate_schedule(&ctx, &p) == 0);
        ctx.is_rdm = 1;
        assert(iris_validate_schedule(&ctx, &p) != 0);
        ctx.is_rdm = 0;
        ctx.is_distilled = 0;
        assert(iris_validate_schedule(&ctx, &p) != 0);
        ctx.is_distilled = 1;
        float *grid = iris_selected_schedule(&p, 4096);
        float *expected = iris_schedule_flux(4, 4096);
        assert(!memcmp(grid, expected, 5 * sizeof(float)));
        free(grid);
        free(expected);
    }
    puts("Three-step and progressive schedule checks passed");
    return 0;
}
