//! Fused AdamW adimi (CPU dilimleri uzerinde).
//!
//! Formul PyTorch `torch.optim.AdamW` (tek tensor, amsgrad kapali) ile
//! birebir ayni semantiktir:
//!
//! ```text
//! p  <- p * (1 - lr * weight_decay)                 (decoupled weight decay)
//! m  <- m + (1 - beta1) * (g - m)                   (lerp)
//! v  <- v * beta2 + (1 - beta2) * g^2
//! m^ <- m / (1 - beta1^t),  v^ <- v / (1 - beta2^t)  (bias correction)
//! p  <- p - lr * m^ / (sqrt(v^) + eps)
//! ```
//!
//! Dikkat: weight decay L2 gradyana eklenmez; parametreye ayri uygulanir.
//! Ayni algoritma GPU'da (fused kernel) kosacak; burada CPU dilimleri uzerinde
//! tek gecisde (m, v ve p birlikte) dogrulanir.

use crate::checkpoint::{Checkpoint, Tensor};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AdamWConfig {
    pub lr: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub eps: f64,
    pub weight_decay: f64,
}

impl Default for AdamWConfig {
    fn default() -> Self {
        Self {
            lr: 3e-4,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.01,
        }
    }
}

impl AdamWConfig {
    pub fn validate(&self) -> Result<(), String> {
        if !self.lr.is_finite() || self.lr < 0.0 {
            return Err(format!("lr sonlu ve negatif olmamali: {}", self.lr));
        }
        if !(0.0..1.0).contains(&self.beta1) {
            return Err(format!("beta1 [0, 1) araliginda olmali: {}", self.beta1));
        }
        if !(0.0..1.0).contains(&self.beta2) {
            return Err(format!("beta2 [0, 1) araliginda olmali: {}", self.beta2));
        }
        if !self.eps.is_finite() || self.eps <= 0.0 {
            return Err(format!("eps pozitif ve sonlu olmali: {}", self.eps));
        }
        if !self.weight_decay.is_finite() || self.weight_decay < 0.0 {
            return Err(format!(
                "weight_decay negatif olamaz: {}",
                self.weight_decay
            ));
        }
        Ok(())
    }
}

/// Optimizer anlik durumu: adim sayaci + birinci/ikinci momentler.
#[derive(Clone, Debug, PartialEq)]
pub struct AdamWState {
    pub step: u64,
    pub exp_avg: Vec<f32>,
    pub exp_avg_sq: Vec<f32>,
}

impl AdamWState {
    pub fn zeros(len: usize) -> Self {
        Self {
            step: 0,
            exp_avg: vec![0.0; len],
            exp_avg_sq: vec![0.0; len],
        }
    }

    pub fn len(&self) -> usize {
        self.exp_avg.len()
    }

    pub fn is_empty(&self) -> bool {
        self.exp_avg.is_empty()
    }

    /// Optimizer durumunu checkpoint'e yazar (`<prefix>.step`, momentler).
    pub fn save(&self, checkpoint: &mut Checkpoint, prefix: &str) -> Result<(), String> {
        checkpoint.set_u64_meta(&format!("{prefix}.step"), self.step);
        checkpoint.insert_tensor(
            format!("{prefix}.exp_avg"),
            Tensor::f32(&[self.exp_avg.len()], self.exp_avg.clone())?,
        );
        checkpoint.insert_tensor(
            format!("{prefix}.exp_avg_sq"),
            Tensor::f32(&[self.exp_avg_sq.len()], self.exp_avg_sq.clone())?,
        );
        Ok(())
    }

    /// Checkpoint'ten optimizer durumunu okur; boyutlar tutarli olmali.
    pub fn load(checkpoint: &Checkpoint, prefix: &str) -> Result<Self, String> {
        let step = checkpoint.u64_meta(&format!("{prefix}.step"))?;
        let exp_avg = checkpoint
            .tensor(&format!("{prefix}.exp_avg"))
            .and_then(Tensor::as_f32)
            .ok_or_else(|| format!("{prefix}.exp_avg (F32) yok"))?
            .to_vec();
        let exp_avg_sq = checkpoint
            .tensor(&format!("{prefix}.exp_avg_sq"))
            .and_then(Tensor::as_f32)
            .ok_or_else(|| format!("{prefix}.exp_avg_sq (F32) yok"))?
            .to_vec();
        if exp_avg.len() != exp_avg_sq.len() {
            return Err(format!(
                "moment boyutlari uyusmuyor: {} / {}",
                exp_avg.len(),
                exp_avg_sq.len()
            ));
        }
        Ok(Self {
            step,
            exp_avg,
            exp_avg_sq,
        })
    }
}

/// Tek gecisde AdamW: momentler ve parametre ayni dongude guncellenir.
///
/// `param` yerinde guncellenir; `grad` ve moment dilimleri ayni uzunlukta
/// olmalidir. PyTorch ile ayni islem sirasi korunur (f32 eleman aritmetigi,
/// f64 skalerler f32'ye cevrilir).
pub fn adamw_step(
    param: &mut [f32],
    grad: &[f32],
    state: &mut AdamWState,
    config: &AdamWConfig,
) -> Result<(), String> {
    config.validate()?;
    if param.len() != grad.len()
        || param.len() != state.exp_avg.len()
        || param.len() != state.exp_avg_sq.len()
    {
        return Err(format!(
            "uzunluk uyusmuyor: param {}, grad {}, m {}, v {}",
            param.len(),
            grad.len(),
            state.exp_avg.len(),
            state.exp_avg_sq.len()
        ));
    }
    state.step += 1;
    let t = state.step.min(i32::MAX as u64) as i32;
    let bias_correction1 = 1.0 - config.beta1.powi(t);
    let bias_correction2 = 1.0 - config.beta2.powi(t);
    let step_size = (config.lr / bias_correction1) as f32;
    let bias_correction2_sqrt = bias_correction2.sqrt() as f32;

    let beta1 = config.beta1 as f32;
    let beta2 = config.beta2 as f32;
    let one_minus_beta1 = 1.0 - beta1;
    let one_minus_beta2 = 1.0 - beta2;
    let eps = config.eps as f32;
    let decay = (1.0 - config.lr * config.weight_decay) as f32;

    for index in 0..param.len() {
        let g = grad[index];
        let m = &mut state.exp_avg[index];
        let v = &mut state.exp_avg_sq[index];
        *m += one_minus_beta1 * (g - *m);
        *v = *v * beta2 + one_minus_beta2 * g * g;
        let denom = v.sqrt() / bias_correction2_sqrt + eps;
        param[index] = param[index] * decay - step_size * (*m / denom);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::TempDir;

    /// `torch.optim.AdamW` (CPU, f32) ile uretilmis referans degerler:
    /// lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01.
    const TORCH_CONFIG: AdamWConfig = AdamWConfig {
        lr: 1e-3,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        weight_decay: 0.01,
    };
    const PARAM_START: [f32; 6] = [0.5, -1.25, 2.0, 0.125, -0.75, 1.5];
    const GRAD_STEP1: [f32; 6] = [0.1, -0.2, 0.3, -0.4, 0.5, -0.6];
    const GRAD_STEP2: [f32; 6] = [-0.05, 0.15, -0.25, 0.35, -0.45, 0.55];
    const TORCH_PARAM_STEP1: [f32; 6] = [
        0.49899500608444214,
        -1.2489874362945557,
        1.998979926109314,
        0.12599875032901764,
        -0.750992476940155,
        1.500985026359558,
    ];
    const TORCH_EXP_AVG_STEP1: [f32; 6] = [
        0.010000000707805157,
        -0.020000001415610313,
        0.030000001192092896,
        -0.04000000283122063,
        0.05000000074505806,
        -0.06000000238418579,
    ];
    const TORCH_EXP_AVG_SQ_STEP1: [f32; 6] = [
        1.0000000656873453e-05,
        4.0000002627493814e-05,
        9.000000864034519e-05,
        0.00016000001050997525,
        0.0002500000118743628,
        0.00036000003456138074,
    ];
    const TORCH_PARAM_STEP2: [f32; 6] = [
        0.4987236559391022,
        -1.2488856315612793,
        1.9989217519760132,
        0.12601149082183838,
        -0.7509849667549133,
        1.5009608268737793,
    ];
    const TORCH_EXP_AVG_STEP2: [f32; 6] = [
        0.004000000189989805,
        -0.0030000004917383194,
        0.0020000003278255463,
        -0.0010000020265579224,
        0.0,
        0.000999998301267624,
    ];
    const TORCH_EXP_AVG_SQ_STEP2: [f32; 6] = [
        1.2490000699472148e-05,
        6.246000702958554e-05,
        0.00015241000801324844,
        0.0002823400136549026,
        0.0004522500094026327,
        0.0006621400825679302,
    ];

    fn assert_close(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());
        for (index, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
            let scale = e.abs().max(1.0);
            let diff = (a - e).abs();
            assert!(
                diff <= 1e-6 * scale,
                "eleman {index}: {a} != {e} (fark {diff})"
            );
        }
    }

    #[test]
    fn matches_pytorch_adamw_two_steps() {
        let mut param = PARAM_START.to_vec();
        let mut state = AdamWState::zeros(param.len());

        adamw_step(&mut param, &GRAD_STEP1, &mut state, &TORCH_CONFIG).unwrap();
        assert_eq!(state.step, 1);
        assert_close(&param, &TORCH_PARAM_STEP1);
        assert_close(&state.exp_avg, &TORCH_EXP_AVG_STEP1);
        assert_close(&state.exp_avg_sq, &TORCH_EXP_AVG_SQ_STEP1);

        adamw_step(&mut param, &GRAD_STEP2, &mut state, &TORCH_CONFIG).unwrap();
        assert_eq!(state.step, 2);
        assert_close(&param, &TORCH_PARAM_STEP2);
        assert_close(&state.exp_avg, &TORCH_EXP_AVG_STEP2);
        assert_close(&state.exp_avg_sq, &TORCH_EXP_AVG_SQ_STEP2);
    }

    #[test]
    fn weight_decay_is_decoupled_from_gradient() {
        // wd=0 iken guncelleme yalnizca m^ / (sqrt(v^) + eps) ile olceklenir.
        let config = AdamWConfig {
            weight_decay: 0.0,
            ..TORCH_CONFIG
        };
        let mut param = [1.0f32];
        let mut state = AdamWState::zeros(1);
        adamw_step(&mut param, &[0.0], &mut state, &config).unwrap();
        // Sifir gradyan: momentler sifir, payda eps -> parametre degismez.
        assert_eq!(param, [1.0]);

        let mut param = [1.0f32];
        let mut state = AdamWState::zeros(1);
        adamw_step(&mut param, &[1.0], &mut state, &config).unwrap();
        // lr * 1 / (1 + eps) ~= lr
        assert!((param[0] - (1.0 - 1e-3)).abs() < 1e-6);
    }

    #[test]
    fn invalid_inputs_are_rejected() {
        let mut state = AdamWState::zeros(2);
        let mut param = [1.0f32, 2.0];
        assert!(adamw_step(&mut param, &[0.0], &mut state, &TORCH_CONFIG).is_err());
        let bad = AdamWConfig {
            beta1: 1.0,
            ..TORCH_CONFIG
        };
        assert!(adamw_step(&mut param, &[0.0, 0.0], &mut state, &bad).is_err());
        let bad = AdamWConfig {
            eps: 0.0,
            ..TORCH_CONFIG
        };
        assert!(adamw_step(&mut param, &[0.0, 0.0], &mut state, &bad).is_err());
    }

    #[test]
    fn state_roundtrips_through_checkpoint() {
        let dir = TempDir::new("adamw-state");
        let path = dir.path().join("optimizer.safetensors");
        let mut state = AdamWState::zeros(4);
        let mut param = [0.5f32, -1.0, 2.0, 0.25];
        adamw_step(&mut param, &[0.1, -0.2, 0.3, -0.4], &mut state, &TORCH_CONFIG).unwrap();

        let mut checkpoint = Checkpoint::new();
        state.save(&mut checkpoint, "optimizer").unwrap();
        checkpoint.save(&path).unwrap();

        let loaded = Checkpoint::load(&path).unwrap();
        let restored = AdamWState::load(&loaded, "optimizer").unwrap();
        assert_eq!(restored, state);
        assert!(AdamWState::load(&loaded, "yok").is_err());
    }
}
