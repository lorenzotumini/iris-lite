/*
 * Iris Interactive CLI Mode
 */

#ifndef IRIS_CLI_H
#define IRIS_CLI_H

#include "iris.h"

enum {
    IRIS_SHOW_STEPS = 1,
    IRIS_SAVE_STEPS = 2,
    IRIS_SHOW_PREDICTIONS = 4,
    IRIS_SAVE_PREDICTIONS = 8,
    IRIS_UPSCALE_PREVIEWS = 16
};

int iris_cli_progressive(const char *arg);
int iris_cli_choose_progressive(const float *latent, int h, int w, void *user);
const char *iris_cli_schedule_name(iris_ctx *ctx, int sched);
iris_upscale_mode iris_cli_upscale_mode(const char *arg);
int iris_cli_upscale_file(const char *src, const char *dst, iris_upscale_mode mode);
int iris_cli_check_previews(iris_ctx *ctx, int *flags);
void iris_cli_start_previews(iris_ctx *ctx, int flags, const char *output,
                             int64_t seed, int steps, int quiet);
/* Transfer a kept preview to output. Negative means discarded, positive error. */
int iris_cli_end_previews(iris_image **output);

/*
 * Run the interactive CLI. Called when iris is invoked without a prompt.
 * Returns 0 on success, non-zero on error.
 */
int iris_cli_run(iris_ctx *ctx, const char *model_dir, int previews, const iris_params *params);

#endif /* IRIS_CLI_H */
