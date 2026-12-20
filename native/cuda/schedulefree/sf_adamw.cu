// Fused Schedule-Free AdamW step.
//
// Tum guncelleme tek cekirdekte: ikinci moment, normalizasyon, weight decay
// (y noktasinda), y = (1-ckp1) y + ckp1 z ve z adimi. Boylece parametre
// basina ~8 ayri elementwise kernel yerine 1 kernel calisir ve `denom`
// gecici tensorsu hic olusmaz.
//
// Sayisal esitlik: PyTorch'un elementwise kernel'leri FMA kullanmaz; nvcc
// ise ifadeleri otomatik FMA'ya cevirir. Asagida __fmul_rn/__fadd_rn/...
// ile her islem ayri yuvarlanir ve PyTorch'un islem sirasi korunur; boylece
// sonuc saf PyTorch yoluyla bit duzeyinde aynidir (bench.py'de 600 adim).

#include "sf_adamw.h"

__global__ void sf_adamw_kernel(float* __restrict__ p,
                               const float* __restrict__ g,
                               float* __restrict__ z,
                               float* __restrict__ v,
                               long long n, float ckp1, float lr,
                               float beta2, float one_minus_beta2,
                               float inv_bias_correction2, float weight_decay,
                               float eps, float alpha) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const float gi = g[i];
    // ATen addcmul_/add_/lerp_ CUDA kernel'leri FMA kullanir (olculdu:
    // torch.add(v, g*g, alpha=val) addcmul ile bit duzeyinde ayni).
    float vi = __fmul_rn(v[i], beta2);
    const float gg = __fmul_rn(gi, gi);
    vi = fmaf(one_minus_beta2, gg, vi);
    v[i] = vi;
    // ATen'in skaler bolmesi karsilikli carpmayla ayni yuvarlanir.
    float denom = __fmul_rn(vi, inv_bias_correction2);
    denom = sqrtf(denom);
    denom = __fadd_rn(denom, eps);
    float gn = __fdiv_rn(gi, denom);
    float pi = p[i];
    if (weight_decay != 0.0f) {
        gn = fmaf(weight_decay, pi, gn);
    }
    const float zi = z[i];
    pi = fmaf(ckp1, __fsub_rn(zi, pi), pi);
    pi = fmaf(alpha, gn, pi);
    p[i] = pi;
    z[i] = fmaf(-lr, gn, zi);
}

void sf_adamw_launch(float* p, const float* g, float* z, float* v, long long n,
                    float ckp1, float lr, float beta2, float one_minus_beta2,
                    float inv_bias_correction2, float weight_decay, float eps,
                    float alpha, cudaStream_t stream) {
    const int threads = 256;
    const long long blocks = (n + threads - 1) / threads;
    sf_adamw_kernel<<<(unsigned int)blocks, threads, 0, stream>>>(
        p, g, z, v, n, ckp1, lr, beta2, one_minus_beta2, inv_bias_correction2,
        weight_decay, eps, alpha);
}
