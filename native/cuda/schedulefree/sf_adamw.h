// Fused Schedule-Free AdamW update (single tensor, fp32).
#pragma once

#include <cuda_runtime.h>

#ifdef __cplusplus
extern "C" {
#endif

void sf_adamw_launch(float* p, const float* g, float* z, float* v, long long n,
                    float ckp1, float lr, float beta2, float one_minus_beta2,
                    float inv_bias_correction2, float weight_decay, float eps,
                    float alpha, cudaStream_t stream);

#ifdef __cplusplus
}
#endif
