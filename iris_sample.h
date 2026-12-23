/* Internal FLUX.2 sampler interface. */
#ifndef IRIS_SAMPLE_H
#define IRIS_SAMPLE_H

#include "iris.h"

typedef struct {
    iris_prediction_cb_t callback;
    void *user;
} iris_prediction_sink;

float *iris_sample_euler_flux(void *transformer, const iris_prediction_sink *predictions,
                                float *z, int batch, int channels, int h, int w,
                                const float *text_emb, int text_seq,
                                const float *schedule, int num_steps,
                                void (*progress_callback)(int step, int total));
float *iris_sample_euler_refs_flux(void *transformer, const iris_prediction_sink *predictions,
                                          float *z, int batch, int channels, int h, int w,
                                          const float *ref_latent, int ref_h, int ref_w,
                                          int t_offset,
                                          const float *text_emb, int text_seq,
                                          const float *schedule, int num_steps,
                                          void (*progress_callback)(int step, int total));

/* Forward declaration for multi-reference conditioning */
typedef struct {
    const float *latent;  /* Reference latent in NCHW format */
    int h, w;             /* Latent dimensions */
    int t_offset;         /* RoPE T coordinate (10, 20, 30, ...) */
} iris_ref_t;

float *iris_sample_euler_multirefs_flux(void *transformer, const iris_prediction_sink *predictions,
                                                float *z, int batch, int channels, int h, int w,
                                                const iris_ref_t *refs, int num_refs,
                                                const float *text_emb, int text_seq,
                                                const float *schedule, int num_steps,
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
