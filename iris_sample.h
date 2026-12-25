/* Internal FLUX.2 sampler interface. */
#ifndef IRIS_SAMPLE_H
#define IRIS_SAMPLE_H

#include "iris.h"

typedef struct {
    iris_prediction_cb_t callback;
    void *user;
    iris_progressive_cb_t choose;
    void *choose_user;
} iris_prediction_sink;

typedef struct {
    const float *latent;  /* Latent data in NCHW format */
    int h, w;             /* Latent dimensions */
    int t_offset;         /* RoPE T coordinate (10, 20, 30, ...) */
} iris_ref_t;

static inline int iris_progressive_flux(int preset) {
    return preset == IRIS_SCHEDULE_PROGRESSIVE_BALANCED ||
           preset == IRIS_SCHEDULE_PROGRESSIVE_QUALITY ||
           preset == IRIS_SCHEDULE_PROGRESSIVE_PREVIEW;
}

/* Step is zero-based. Round to the nearest whole transformer token. */
static inline int iris_step_dim_flux(int target, int preset, int step) {
    if (!iris_progressive_flux(preset)) return target;
    if (step < 2) return (target + 1) / 2;
    if (step == 2 && preset == IRIS_SCHEDULE_PROGRESSIVE_BALANCED)
        return (3 * target + 2) / 4;
    return target;
}

/* z contains the first step's noise. h and w describe the final grid. */
float *iris_sample_euler_flux(void *transformer, const iris_prediction_sink *predictions,
                              const float *z, int batch, int channels, int h, int w,
                              const iris_ref_t *refs, int num_refs,
                              const float *text_emb, int text_seq,
                              const float *schedule, int num_steps, int preset,
                              void (*progress_callback)(int step, int total));

/* CFG sampling (for base model) */
float *iris_sample_euler_cfg_flux(void *transformer, const iris_prediction_sink *predictions,
                                     float *z, int batch, int channels, int h, int w,
                                     const float *text_emb_cond, int text_seq_cond,
                                     const float *text_emb_uncond, int text_seq_uncond,
                                     float guidance_scale,
                                     const float *schedule, int num_steps,
                                     void (*progress_callback)(int step, int total));
float *iris_sample_euler_cfg_refs_flux(void *transformer, const iris_prediction_sink *predictions,
                                               float *z, int batch, int channels, int h, int w,
                                               const float *ref_latent, int ref_h, int ref_w,
                                               int t_offset,
                                               const float *text_emb_cond, int text_seq_cond,
                                               const float *text_emb_uncond, int text_seq_uncond,
                                               float guidance_scale,
                                               const float *schedule, int num_steps,
                                               void (*progress_callback)(int step, int total));
float *iris_sample_euler_cfg_multirefs_flux(void *transformer, const iris_prediction_sink *predictions,
                                                     float *z, int batch, int channels, int h, int w,
                                                     const iris_ref_t *refs, int num_refs,
                                                     const float *text_emb_cond, int text_seq_cond,
                                                     const float *text_emb_uncond, int text_seq_uncond,
                                                     float guidance_scale,
                                                     const float *schedule, int num_steps,
                                                     void (*progress_callback)(int step, int total));

#endif
