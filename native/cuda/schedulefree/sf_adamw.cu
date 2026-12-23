// Fused Schedule-Free AdamW step.
//
// Tum guncelleme tek cekirdekte: ikinci moment, normalizasyon, weight decay
// (y noktasinda), y = (1-ckp1) y + ckp1 z ve z adimi. Boylece parametre
// basina ~8 ayri elementwise kernel yerine 1 kernel calisir ve `denom`
// gecici tensorsu hic olusmaz.
//
// Sayisal esitlik: PyTorch'un elementwise kernel'leri FMA kullanmaz; nvcc
// ise ifadeleri otomatik FMA'ya cevirir. Asagida __fmul_rn/__fadd_rn/... ile
// her islem ayri yuvarlanir ve PyTorch'un islem sirasi korunur; boylece sonuc
// saf PyTorch yoluyla bit duzeyinde aynidir (bench.py'de 600 adim).
//
// Hiz: eleman basina 28 B trafik (4 okuma + 3 yazma, fp32) - tamamen bellek
// sinirli. Bu yuzden ana yol float4 (128-bit) yukler: ayni islem sayisi,
// 4x daha az bellek islemi. Eleman matematigi birebir ayni kaldigindan
// bit-duzeyi esitlik vektor yolda da korunur.

#include "sf_adamw.h"

// Tek elemanin SF AdamW adimi - sayisal sirasi PyTorch referansiyla ayni.
__device__ __forceinline__ void sf_step_one(float gi, float& pi, float& zi,
                                           float& vi, float ckp1, float lr,
                                           float beta2, float one_minus_beta2,
                                           float inv_bias_correction2,
                                           float weight_decay, float eps,
                                           float alpha) {
    // ATen addcmul_/add_/lerp_ CUDA kernel'leri FMA kullanir (olculdu:
    // torch.add(v, g*g, alpha=val) addcmul ile bit duzeyinde ayni).
    vi = __fmul_rn(vi, beta2);
    const float gg = __fmul_rn(gi, gi);
    vi = fmaf(one_minus_beta2, gg, vi);
    // ATen'in skaler bolmesi karsilikli carpmayla ayni yuvarlanir.
    float denom = __fmul_rn(vi, inv_bias_correction2);
    denom = sqrtf(denom);
    denom = __fadd_rn(denom, eps);
    float gn = __fdiv_rn(gi, denom);
    if (weight_decay != 0.0f) {
        gn = fmaf(weight_decay, pi, gn);
    }
    pi = fmaf(ckp1, __fsub_rn(zi, pi), pi);
    pi = fmaf(alpha, gn, pi);
    zi = fmaf(-lr, gn, zi);
}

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
    float gi = g[i], pi = p[i], zi = z[i], vi = v[i];
    sf_step_one(gi, pi, zi, vi, ckp1, lr, beta2, one_minus_beta2,
                inv_bias_correction2, weight_decay, eps, alpha);
    p[i] = pi;
    z[i] = zi;
    v[i] = vi;
}

// float4 yolu: her thread 4 ardisik eleman isler (128-bit yukle/yaz).
__global__ void sf_adamw_kernel_v4(float* __restrict__ p,
                                  const float* __restrict__ g,
                                  float* __restrict__ z,
                                  float* __restrict__ v,
                                  long long n, float ckp1, float lr,
                                  float beta2, float one_minus_beta2,
                                  float inv_bias_correction2, float weight_decay,
                                  float eps, float alpha) {
    const long long i = ((long long)blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i + 4 <= n) {
        float4 gp = *reinterpret_cast<const float4*>(g + i);
        float4 pp = *reinterpret_cast<float4*>(p + i);
        float4 zz = *reinterpret_cast<float4*>(z + i);
        float4 vv = *reinterpret_cast<float4*>(v + i);
        float g4[4] = {gp.x, gp.y, gp.z, gp.w};
        float p4[4] = {pp.x, pp.y, pp.z, pp.w};
        float z4[4] = {zz.x, zz.y, zz.z, zz.w};
        float v4[4] = {vv.x, vv.y, vv.z, vv.w};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            sf_step_one(g4[k], p4[k], z4[k], v4[k], ckp1, lr, beta2,
                        one_minus_beta2, inv_bias_correction2, weight_decay,
                        eps, alpha);
        }
        *reinterpret_cast<float4*>(p + i) = make_float4(p4[0], p4[1], p4[2], p4[3]);
        *reinterpret_cast<float4*>(z + i) = make_float4(z4[0], z4[1], z4[2], z4[3]);
        *reinterpret_cast<float4*>(v + i) = make_float4(v4[0], v4[1], v4[2], v4[3]);
    } else {
        // kuyruk (n % 4) - yalniz son thread'lere duser
        for (long long j = i; j < n; ++j) {
            float gi = g[j], pi = p[j], zi = z[j], vi = v[j];
            sf_step_one(gi, pi, zi, vi, ckp1, lr, beta2, one_minus_beta2,
                        inv_bias_correction2, weight_decay, eps, alpha);
            p[j] = pi;
            z[j] = zi;
            v[j] = vi;
        }
    }
}

static inline bool aligned16(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0;
}

void sf_adamw_launch(float* p, const float* g, float* z, float* v, long long n,
                    float ckp1, float lr, float beta2, float one_minus_beta2,
                    float inv_bias_correction2, float weight_decay, float eps,
                    float alpha, cudaStream_t stream) {
    const int threads = 256;
    if (n >= 4 && aligned16(p) && aligned16(g) && aligned16(z) && aligned16(v)) {
        const long long n4 = (n + 3) / 4;  // kuyrugu da kapsa
        const long long blocks = (n4 + threads - 1) / threads;
        sf_adamw_kernel_v4<<<(unsigned int)blocks, threads, 0, stream>>>(
            p, g, z, v, n, ckp1, lr, beta2, one_minus_beta2,
            inv_bias_correction2, weight_decay, eps, alpha);
        return;
    }
    const long long blocks = (n + threads - 1) / threads;
    sf_adamw_kernel<<<(unsigned int)blocks, threads, 0, stream>>>(
        p, g, z, v, n, ckp1, lr, beta2, one_minus_beta2, inv_bias_correction2,
        weight_decay, eps, alpha);
}
