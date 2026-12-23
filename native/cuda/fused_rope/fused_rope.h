// Fused RoPE CUDA kernelleri icin ABI (PyTorch basligi yok).
#pragma once

#include <cuda_runtime.h>

constexpr int kRopeDtypeFloat = 0;
constexpr int kRopeDtypeBFloat16 = 1;

// rows = B*H*T (diziler duzlestirilmis), seq = T, dim = D (cift).
// cos/sin: [1, 1, T, D], yarilari tekrarlanmis bicimde.
void fused_rope_forward_launch(const void* x, const void* cos, const void* sin, void* y,
                              int rows, int seq, int dim, int dtype_tag,
                              cudaStream_t stream);

void fused_rope_backward_launch(const void* dy, const void* cos, const void* sin, void* dx,
                               int rows, int seq, int dim, int dtype_tag,
                               cudaStream_t stream);
