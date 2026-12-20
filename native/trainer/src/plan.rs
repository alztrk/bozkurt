//! Statik yurutme plani: katman listesi, tensor sekilleri ve bellek ihtiyaci.
//!
//! Bu modul GPU calistirmaz; saf Rust veri yapisidir. Amac, egitim dongusunun
//! ihtiyac duydugu tensorleri ve bellegi onceden (kosu baslamadan) hesaplamak:
//!
//! - Parametre tensorleri: gomme, dikkat (fused QKV + cikis), SwiGLU FFN,
//!   RMSNorm agirliklari. LM basligi gomme ile paylasilir (tied).
//! - Aktivasyon tensorleri: ileri gecis ara tamponlari; omur cizelgesiyle
//!   [`crate::workspace`] yerlesimine beslenir.
//! - Bellek muhasebesi: parametre baytlari, aktivasyon toplami ve workspace
//!   tepe degeri (omur tabanli yeniden kullanimdan sonra).
//!
//! Omur modeli bilincli olarak basitlestirilmistir: kaydedilen bir aktivasyon
//! ileri adimindan kendi geri adimina kadar canlidir; geri gecis karalamasi tek
//! adimliktir. Gercek cekirdek yerlestirmesi bu plani referans alir.

use crate::workspace::{Request, WorkspaceLayout, DEFAULT_ALIGNMENT};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType {
    F32,
    Bf16,
}

impl DType {
    pub fn bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::Bf16 => 2,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::Bf16 => "bf16",
        }
    }
}

/// Plandaki tek bir tensor: ad, sekil ve tip.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorSpec {
    pub name: String,
    pub shape: Vec<usize>,
    pub dtype: DType,
}

impl TensorSpec {
    pub fn new(name: impl Into<String>, shape: &[usize], dtype: DType) -> Self {
        Self {
            name: name.into(),
            shape: shape.to_vec(),
            dtype,
        }
    }

    pub fn elements(&self) -> usize {
        self.shape.iter().product()
    }

    pub fn bytes(&self) -> usize {
        self.elements() * self.dtype.bytes()
    }
}

/// Katman cesidi; pencere/global ayrimi dikkat katmaninda tasinir.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerKind {
    Embedding,
    Attention { global: bool, window: Option<usize> },
    FeedForward,
    FinalNorm,
    LmHead,
}

/// Plandaki tek bir yurutme katmani.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayerPlan {
    pub index: usize,
    pub name: String,
    pub kind: LayerKind,
    pub params: Vec<TensorSpec>,
    pub activations: Vec<TensorSpec>,
}

impl LayerPlan {
    pub fn param_bytes(&self) -> usize {
        self.params.iter().map(TensorSpec::bytes).sum()
    }

    pub fn activation_bytes(&self) -> usize {
        self.activations.iter().map(TensorSpec::bytes).sum()
    }
}

/// Plan girdisi; varsayilanlar `config.py` ailesiyle ayni olcek kuralini izler.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlanConfig {
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub ffn_dim: usize,
    pub vocab_size: usize,
    pub seq_len: usize,
    pub batch_size: usize,
    pub param_dtype: DType,
    pub act_dtype: DType,
    /// Yerel katman penceresi; `None` = tum katmanlar tam dikkat.
    pub window_size: Option<usize>,
    /// Her N katmanda bir global (tam dikkat) katman; pencere varken anlamli.
    pub global_layer_interval: Option<usize>,
}

impl PlanConfig {
    pub fn preset_50m() -> Self {
        Self {
            d_model: 512,
            n_layers: 13,
            n_heads: 8,
            n_kv_heads: 8,
            ffn_dim: 1408,
            vocab_size: 16_384,
            seq_len: 2_048,
            batch_size: 8,
            param_dtype: DType::F32,
            act_dtype: DType::Bf16,
            window_size: None,
            global_layer_interval: None,
        }
    }

    pub fn preset_150m() -> Self {
        Self {
            d_model: 768,
            n_layers: 19,
            n_heads: 12,
            n_kv_heads: 12,
            ffn_dim: 2_112,
            vocab_size: 16_384,
            seq_len: 2_048,
            batch_size: 8,
            param_dtype: DType::F32,
            act_dtype: DType::Bf16,
            window_size: None,
            global_layer_interval: None,
        }
    }

    pub fn head_dim(&self) -> usize {
        self.d_model / self.n_heads.max(1)
    }

    /// Fused QKV cikis genisligi: (n_heads + 2 * n_kv_heads) * head_dim.
    pub fn qkv_dim(&self) -> usize {
        (self.n_heads + 2 * self.n_kv_heads) * self.head_dim()
    }

    pub fn is_global(&self, layer_index: usize) -> bool {
        if self.window_size.is_none() {
            return true;
        }
        match self.global_layer_interval {
            Some(interval) => (layer_index + 1) % interval == 0,
            None => false,
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.d_model == 0 || self.n_heads == 0 || self.n_layers == 0 || self.ffn_dim == 0 {
            return Err("d_model/n_heads/n_layers/ffn_dim pozitif olmali".to_string());
        }
        if self.d_model % self.n_heads != 0 {
            return Err(format!(
                "d_model ({}) n_heads ({}) ile bolunmeli",
                self.d_model, self.n_heads
            ));
        }
        if self.head_dim() % 2 != 0 {
            return Err("RoPE icin head_dim cift olmali".to_string());
        }
        if self.n_kv_heads == 0 || self.n_heads % self.n_kv_heads != 0 {
            return Err("n_kv_heads, n_heads'i bolebilmelidir".to_string());
        }
        if self.vocab_size < 260 {
            return Err("vocab_size en az 260 olmali (bayt + ozel kimlikler)".to_string());
        }
        if self.seq_len == 0 || self.batch_size == 0 {
            return Err("seq_len/batch_size pozitif olmali".to_string());
        }
        if let Some(window) = self.window_size {
            if window == 0 || window > self.seq_len {
                return Err(format!("window_size (1..=seq_len) araliginda olmali: {window}"));
            }
        }
        if let Some(interval) = self.global_layer_interval {
            if interval < 2 {
                return Err("global_layer_interval en az 2 olmali".to_string());
            }
        }
        Ok(())
    }
}

/// Tam statik plan: katmanlar + workspace yerlesimi.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExecutionPlan {
    config: PlanConfig,
    layers: Vec<LayerPlan>,
    workspace: WorkspaceLayout,
}

impl ExecutionPlan {
    pub fn build(config: PlanConfig) -> Result<Self, String> {
        config.validate()?;
        let d = config.d_model;
        let batch = config.batch_size;
        let seq = config.seq_len;
        let head_dim = config.head_dim();
        let qkv_dim = config.qkv_dim();
        let ffn = config.ffn_dim;
        let param = config.param_dtype;
        let act = config.act_dtype;

        let mut layers: Vec<LayerPlan> = Vec::with_capacity(2 * config.n_layers + 3);
        layers.push(LayerPlan {
            index: 0,
            name: "embedding".to_string(),
            kind: LayerKind::Embedding,
            params: vec![TensorSpec::new(
                "token_embedding.weight",
                &[config.vocab_size, d],
                param,
            )],
            activations: vec![TensorSpec::new("hidden", &[batch, seq, d], act)],
        });

        for layer in 0..config.n_layers {
            let global = config.is_global(layer);
            let window = if global { None } else { config.window_size };
            layers.push(LayerPlan {
                index: layers.len(),
                name: format!("blocks.{layer}.attention"),
                kind: LayerKind::Attention { global, window },
                params: vec![
                    TensorSpec::new(format!("blocks.{layer}.attention_norm.weight"), &[d], param),
                    TensorSpec::new(
                        format!("blocks.{layer}.attention.qkv_proj.weight"),
                        &[qkv_dim, d],
                        param,
                    ),
                    TensorSpec::new(
                        format!("blocks.{layer}.attention.out_proj.weight"),
                        &[d, config.n_heads * head_dim],
                        param,
                    ),
                ],
                activations: vec![
                    TensorSpec::new(format!("blocks.{layer}.attn.normed"), &[batch, seq, d], act),
                    TensorSpec::new(format!("blocks.{layer}.attn.qkv"), &[batch, seq, qkv_dim], act),
                    TensorSpec::new(format!("blocks.{layer}.attn.out"), &[batch, seq, d], act),
                ],
            });
            layers.push(LayerPlan {
                index: layers.len(),
                name: format!("blocks.{layer}.feed_forward"),
                kind: LayerKind::FeedForward,
                params: vec![
                    TensorSpec::new(format!("blocks.{layer}.feed_forward_norm.weight"), &[d], param),
                    TensorSpec::new(
                        format!("blocks.{layer}.feed_forward.gate_up_proj.weight"),
                        &[2 * ffn, d],
                        param,
                    ),
                    TensorSpec::new(
                        format!("blocks.{layer}.feed_forward.down_proj.weight"),
                        &[d, ffn],
                        param,
                    ),
                ],
                activations: vec![
                    TensorSpec::new(format!("blocks.{layer}.ffn.normed"), &[batch, seq, d], act),
                    TensorSpec::new(format!("blocks.{layer}.ffn.gate_up"), &[batch, seq, 2 * ffn], act),
                    TensorSpec::new(format!("blocks.{layer}.ffn.out"), &[batch, seq, d], act),
                ],
            });
        }

        layers.push(LayerPlan {
            index: layers.len(),
            name: "final_norm".to_string(),
            kind: LayerKind::FinalNorm,
            params: vec![TensorSpec::new("final_norm.weight", &[d], param)],
            activations: vec![TensorSpec::new("final_norm.out", &[batch, seq, d], act)],
        });
        layers.push(LayerPlan {
            index: layers.len(),
            name: "lm_head".to_string(),
            kind: LayerKind::LmHead,
            // Gomme agirligi paylasilir (tied): ayri parametre yok.
            params: Vec::new(),
            // Parcali CE: tam logit matrisi yerine 4096 tokenlik f32 parca.
            activations: vec![TensorSpec::new("lm_head.ce_chunk", &[4096, config.vocab_size], DType::F32)],
        });

        let mut plan = Self {
            config,
            layers,
            workspace: WorkspaceLayout::build(&[], DEFAULT_ALIGNMENT)
                .expect("bos yerlesim gecerlidir"),
        };
        let requests = plan.activation_requests();
        plan.workspace = WorkspaceLayout::build(&requests, DEFAULT_ALIGNMENT)?;
        Ok(plan)
    }

    pub fn config(&self) -> &PlanConfig {
        &self.config
    }

    pub fn layers(&self) -> &[LayerPlan] {
        &self.layers
    }

    pub fn workspace(&self) -> &WorkspaceLayout {
        &self.workspace
    }

    pub fn parameter_count(&self) -> usize {
        self.layers
            .iter()
            .flat_map(|layer| layer.params.iter())
            .map(TensorSpec::elements)
            .sum()
    }

    pub fn parameter_bytes(&self) -> usize {
        self.layers.iter().map(LayerPlan::param_bytes).sum()
    }

    /// Yeniden kullanim ONCESI toplam aktivasyon baytlari.
    pub fn activation_bytes(&self) -> usize {
        self.layers.iter().map(LayerPlan::activation_bytes).sum()
    }

    /// Omur tabanli yeniden kullanim SONRASI tepe workspace baytlari.
    pub fn workspace_peak_bytes(&self) -> usize {
        self.workspace.peak_bytes()
    }

    /// Basitlestirilmis omur modeli:
    /// - Kaydedilen aktivasyon `i`: ileri adimi `i`, geri adimi `2L - i`.
    /// - Kisa omurlu karalama (norm cikislari, CE parcasi): yalniz kendi adimi.
    /// - Geri gecis karalamasi: `2L - i` adiminda tek adimlik (gradyan tamponu).
    pub fn activation_requests(&self) -> Vec<Request> {
        let total = self.layers.len();
        let mut requests = Vec::new();
        for (step, layer) in self.layers.iter().enumerate() {
            let forward = step as u32;
            let backward = (2 * total - step) as u32;
            for tensor in &layer.activations {
                let scratch = matches!(layer.kind, LayerKind::LmHead)
                    || tensor.name.ends_with("normed")
                    || tensor.name == "final_norm.out";
                let last = if scratch { forward } else { backward };
                requests.push(Request::new(
                    tensor.name.clone(),
                    tensor.bytes(),
                    forward,
                    last,
                ));
            }
            if !matches!(layer.kind, LayerKind::Embedding | LayerKind::LmHead) {
                requests.push(Request::new(
                    format!("{}.backward.scratch", layer.name),
                    self.config.d_model * self.config.act_dtype.bytes(),
                    backward,
                    backward,
                ));
            }
        }
        requests
    }

    /// Insan okunur ozet (rapor/log icin).
    pub fn summary(&self) -> String {
        format!(
            "plan: {} katman, {} parametre ({:.2} MiB), aktivasyon toplami {:.2} MiB, \
             workspace tepe {:.2} MiB ({} dilim yeniden kullanildi)",
            self.layers.len(),
            self.parameter_count(),
            self.parameter_bytes() as f64 / (1024.0 * 1024.0),
            self.activation_bytes() as f64 / (1024.0 * 1024.0),
            self.workspace_peak_bytes() as f64 / (1024.0 * 1024.0),
            self.workspace.reused_slots(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fifty_million_plan_matches_analytic_parameter_count() {
        // config.py ModelConfig.parameter_count("50m") = 50_148_864.
        let plan = ExecutionPlan::build(PlanConfig::preset_50m()).unwrap();
        assert_eq!(plan.parameter_count(), 50_148_864);
        assert_eq!(plan.parameter_bytes(), 50_148_864 * 4);
        // 1 gomme + 2 * 13 blok + final norm + lm head.
        assert_eq!(plan.layers().len(), 1 + 2 * 13 + 2);
    }

    #[test]
    fn hundred_fifty_million_plan_matches_analytic_parameter_count() {
        // config.py ModelConfig.parameter_count("150m") = 149_894_400.
        let plan = ExecutionPlan::build(PlanConfig::preset_150m()).unwrap();
        assert_eq!(plan.parameter_count(), 149_894_400);
        assert_eq!(plan.layers().len(), 1 + 2 * 19 + 2);
    }

    #[test]
    fn tensor_shapes_follow_the_architecture() {
        let plan = ExecutionPlan::build(PlanConfig::preset_50m()).unwrap();
        let attention = &plan.layers()[1];
        let qkv = attention
            .params
            .iter()
            .find(|tensor| tensor.name.ends_with("qkv_proj.weight"))
            .unwrap();
        // (8 + 2*8) * 64 = 1536 cikis, 512 giris.
        assert_eq!(qkv.shape, vec![1536, 512]);
        let out = attention
            .params
            .iter()
            .find(|tensor| tensor.name.ends_with("out_proj.weight"))
            .unwrap();
        assert_eq!(out.shape, vec![512, 512]);

        let ffn = &plan.layers()[2];
        let gate_up = ffn
            .params
            .iter()
            .find(|tensor| tensor.name.ends_with("gate_up_proj.weight"))
            .unwrap();
        assert_eq!(gate_up.shape, vec![2816, 512]);
        let down = ffn
            .params
            .iter()
            .find(|tensor| tensor.name.ends_with("down_proj.weight"))
            .unwrap();
        assert_eq!(down.shape, vec![512, 1408]);

        // Tied LM basligi: ayri parametre yok.
        assert!(plan.layers().last().unwrap().params.is_empty());
    }

    #[test]
    fn workspace_reuse_lowers_peak_below_sum() {
        let plan = ExecutionPlan::build(PlanConfig::preset_50m()).unwrap();
        assert!(plan.workspace_peak_bytes() > 0);
        assert!(
            plan.workspace_peak_bytes() < plan.activation_bytes(),
            "tepe {} toplam {} olmali",
            plan.workspace_peak_bytes(),
            plan.activation_bytes()
        );
        assert!(plan.workspace().reused_slots() > 0);
        plan.workspace().verify_no_overlap().unwrap();
        // Her aktivasyon tensoru bir istek uretir (+ katman basina geri karalama).
        let requests = plan.activation_requests();
        let activation_tensors: usize = plan.layers().iter().map(|l| l.activations.len()).sum();
        assert!(requests.len() > activation_tensors);
    }

    #[test]
    fn window_and_global_layers_are_classified() {
        let mut config = PlanConfig::preset_50m();
        config.window_size = Some(512);
        config.global_layer_interval = Some(3);
        assert!(!config.is_global(0));
        assert!(!config.is_global(1));
        assert!(config.is_global(2)); // (2 + 1) % 3 == 0
        let plan = ExecutionPlan::build(config).unwrap();
        match plan.layers()[1].kind {
            LayerKind::Attention { global, window } => {
                assert!(!global);
                assert_eq!(window, Some(512));
            }
            other => panic!("beklenen Attention, gelen {other:?}"),
        }
        match plan.layers()[1 + 2 * 2].kind {
            LayerKind::Attention { global, window } => {
                assert!(global);
                assert_eq!(window, None);
            }
            other => panic!("beklenen Attention, gelen {other:?}"),
        }
    }

    #[test]
    fn invalid_configs_are_rejected() {
        let mut config = PlanConfig::preset_50m();
        config.n_heads = 3; // 512 % 3 != 0
        assert!(ExecutionPlan::build(config).is_err());

        let mut config = PlanConfig::preset_50m();
        config.n_kv_heads = 3; // 8 % 3 != 0
        assert!(ExecutionPlan::build(config).is_err());

        let mut config = PlanConfig::preset_50m();
        config.n_layers = 0;
        assert!(ExecutionPlan::build(config).is_err());

        let mut config = PlanConfig::preset_50m();
        config.vocab_size = 100;
        assert!(ExecutionPlan::build(config).is_err());

        let mut config = PlanConfig::preset_50m();
        config.window_size = Some(4096); // seq_len 2048
        assert!(ExecutionPlan::build(config).is_err());
    }

    #[test]
    fn summary_reports_memory() {
        let plan = ExecutionPlan::build(PlanConfig::preset_50m()).unwrap();
        let summary = plan.summary();
        assert!(summary.contains("50148864"), "{summary}");
        assert!(summary.contains("workspace"), "{summary}");
    }
}
