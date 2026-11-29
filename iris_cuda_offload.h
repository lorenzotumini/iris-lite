#ifndef IRIS_CUDA_OFFLOAD_H
#define IRIS_CUDA_OFFLOAD_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

int iris_cuda_offload_available(void);
/* Return 1 after writing the result. Return 0 to use the CPU projection. */
int iris_cuda_offload_linear(float *y, const float *x, const uint16_t *weights,
                             int rows, int in, int out);

#ifdef __cplusplus
}
#endif

#endif
