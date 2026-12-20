//! Safetensors checkpoint yaz/oku + egitim metadata'si.
//!
//! Bicim (https://github.com/huggingface/safetensors sozlesmesi):
//!
//! ```text
//! [8 bayt]  baslik uzunlugu N (u64 little-endian)
//! [N bayt]  JSON baslik: tensor adi -> {"dtype", "shape", "data_offsets"}
//!           (opsiyonel "__metadata__": {anahtar: dize})
//! [veri]    tensor govdeleri, basliktaki data_offsets ile bitisik
//! ```
//!
//! Baslik 8'in kati olacak sekilde boslukla doldurulur; boylece veri bolumu 8
//! bayt hizali baslar. Tensorler ad sirasiyla (BTreeMap) yazilir; ayni girdi
//! ayni baytlari uretir (deterministik).
//!
//! Egitim durumu (adim, seed, scheduler, veri konumu) [`TrainState`] ile
//! metadata'ya yazilir; f64 degerler bit-tam hex olarak saklanir. Boylece
//! resume ayni veri konumundan ve ayni optimizer durumundan birebir devam eder.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde_json::{json, Map, Value};

/// Metadata anahtarinda tensor adi olarak kullanilamaz.
const METADATA_KEY: &str = "__metadata__";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType {
    F32,
    U8,
    I64,
}

impl DType {
    pub fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::U8 => "U8",
            Self::I64 => "I64",
        }
    }

    pub fn size(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::U8 => 1,
            Self::I64 => 8,
        }
    }

    pub fn from_name(name: &str) -> Result<Self, String> {
        match name {
            "F32" => Ok(Self::F32),
            "U8" => Ok(Self::U8),
            "I64" => Ok(Self::I64),
            other => Err(format!("desteklenmeyen tensor tipi: {other}")),
        }
    }
}

/// Tensor govdesi; tipi tasir.
#[derive(Clone, Debug, PartialEq)]
pub enum TensorData {
    F32(Vec<f32>),
    U8(Vec<u8>),
    I64(Vec<i64>),
}

impl TensorData {
    pub fn dtype(&self) -> DType {
        match self {
            Self::F32(_) => DType::F32,
            Self::U8(_) => DType::U8,
            Self::I64(_) => DType::I64,
        }
    }

    pub fn len(&self) -> usize {
        match self {
            Self::F32(values) => values.len(),
            Self::U8(values) => values.len(),
            Self::I64(values) => values.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn bytes_len(&self) -> usize {
        self.len() * self.dtype().size()
    }

    pub fn to_le_bytes(&self) -> Vec<u8> {
        match self {
            Self::F32(values) => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
            Self::U8(values) => values.clone(),
            Self::I64(values) => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        }
    }

    pub fn from_le_bytes(dtype: DType, bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() % dtype.size() != 0 {
            return Err(format!(
                "{} govdesi {} bayt: tip boyutu {} ile bolunmuyor",
                dtype.name(),
                bytes.len(),
                dtype.size()
            ));
        }
        Ok(match dtype {
            DType::F32 => Self::F32(
                bytes
                    .chunks_exact(4)
                    .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
                    .collect(),
            ),
            DType::U8 => Self::U8(bytes.to_vec()),
            DType::I64 => Self::I64(
                bytes
                    .chunks_exact(8)
                    .map(|chunk| i64::from_le_bytes(chunk.try_into().unwrap()))
                    .collect(),
            ),
        })
    }
}

/// Sekil + govde; sekil carpimi govde uzunluguna esit olmak zorunda.
#[derive(Clone, Debug, PartialEq)]
pub struct Tensor {
    pub shape: Vec<usize>,
    pub data: TensorData,
}

impl Tensor {
    pub fn new(shape: Vec<usize>, data: TensorData) -> Result<Self, String> {
        let expected: usize = shape.iter().product();
        if expected != data.len() {
            return Err(format!(
                "sekil {:?} = {} eleman, govde {} eleman",
                shape,
                expected,
                data.len()
            ));
        }
        Ok(Self { shape, data })
    }

    pub fn f32(shape: &[usize], values: Vec<f32>) -> Result<Self, String> {
        Self::new(shape.to_vec(), TensorData::F32(values))
    }

    pub fn u8(shape: &[usize], values: Vec<u8>) -> Result<Self, String> {
        Self::new(shape.to_vec(), TensorData::U8(values))
    }

    pub fn i64(shape: &[usize], values: Vec<i64>) -> Result<Self, String> {
        Self::new(shape.to_vec(), TensorData::I64(values))
    }

    pub fn numel(&self) -> usize {
        self.data.len()
    }

    pub fn as_f32(&self) -> Option<&[f32]> {
        match &self.data {
            TensorData::F32(values) => Some(values),
            _ => None,
        }
    }

    pub fn as_u8(&self) -> Option<&[u8]> {
        match &self.data {
            TensorData::U8(values) => Some(values),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<&[i64]> {
        match &self.data {
            TensorData::I64(values) => Some(values),
            _ => None,
        }
    }
}

/// Safetensors govdesi + metadata.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Checkpoint {
    tensors: BTreeMap<String, Tensor>,
    metadata: BTreeMap<String, String>,
}

impl Checkpoint {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert_tensor(&mut self, name: impl Into<String>, tensor: Tensor) -> Option<Tensor> {
        self.tensors.insert(name.into(), tensor)
    }

    pub fn tensor(&self, name: &str) -> Option<&Tensor> {
        self.tensors.get(name)
    }

    pub fn tensors(&self) -> &BTreeMap<String, Tensor> {
        &self.tensors
    }

    pub fn set_meta(&mut self, key: impl Into<String>, value: impl Into<String>) -> Option<String> {
        self.metadata.insert(key.into(), value.into())
    }

    pub fn meta(&self, key: &str) -> Option<&str> {
        self.metadata.get(key).map(String::as_str)
    }

    pub fn metadata(&self) -> &BTreeMap<String, String> {
        &self.metadata
    }

    pub fn set_u64_meta(&mut self, key: &str, value: u64) {
        self.set_meta(key, value.to_string());
    }

    pub fn u64_meta(&self, key: &str) -> Result<u64, String> {
        self.meta(key)
            .ok_or_else(|| format!("metadata anahtari yok: {key}"))?
            .parse()
            .map_err(|error| format!("metadata {key} u64 degil: {error}"))
    }

    /// f64 bit-tam saklanir (hex): resume'da ayni deger birebir geri doner.
    pub fn set_f64_meta(&mut self, key: &str, value: f64) {
        self.set_meta(key, format!("{:016x}", value.to_bits()));
    }

    pub fn f64_meta(&self, key: &str) -> Result<f64, String> {
        let raw = self
            .meta(key)
            .ok_or_else(|| format!("metadata anahtari yok: {key}"))?;
        let bits = u64::from_str_radix(raw, 16)
            .map_err(|error| format!("metadata {key} hex f64 degil: {error}"))?;
        Ok(f64::from_bits(bits))
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        save(path, self)
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        load(path)
    }
}

/// Checkpoint'i atomik olarak (`<ad>.tmp` + rename) yazar.
pub fn save(path: &Path, checkpoint: &Checkpoint) -> Result<(), String> {
    let mut header = Map::new();
    if !checkpoint.metadata.is_empty() {
        let mut metadata = Map::new();
        for (key, value) in &checkpoint.metadata {
            metadata.insert(key.clone(), Value::String(value.clone()));
        }
        header.insert(METADATA_KEY.to_string(), Value::Object(metadata));
    }

    let mut data: Vec<u8> = Vec::new();
    for (name, tensor) in &checkpoint.tensors {
        if name == METADATA_KEY {
            return Err(format!("tensor adi '{METADATA_KEY}' olamaz"));
        }
        let begin = data.len();
        data.extend_from_slice(&tensor.data.to_le_bytes());
        header.insert(
            name.clone(),
            json!({
                "dtype": tensor.data.dtype().name(),
                "shape": tensor.shape,
                "data_offsets": [begin, data.len()],
            }),
        );
    }

    let mut header_bytes =
        serde_json::to_vec(&Value::Object(header)).map_err(|e| format!("baslik: {e}"))?;
    // 8 bayt hizali veri bolumu icin bosluk dolgu.
    while header_bytes.len() % 8 != 0 {
        header_bytes.push(b' ');
    }

    let mut file = Vec::with_capacity(8 + header_bytes.len() + data.len());
    file.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    file.extend_from_slice(&header_bytes);
    file.extend_from_slice(&data);

    let temporary = temporary_path(path);
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("dizin: {e}"))?;
        }
    }
    fs::write(&temporary, &file).map_err(|e| format!("{}: {e}", temporary.display()))?;
    fs::rename(&temporary, path).map_err(|e| {
        let _ = fs::remove_file(&temporary);
        format!("{} -> {}: {e}", temporary.display(), path.display())
    })
}

/// Checkpoint'i dogrulayarak okur: baslik, araliklar ve tam kapsama denetlenir.
pub fn load(path: &Path) -> Result<Checkpoint, String> {
    let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if bytes.len() < 8 {
        return Err(format!("checkpoint cok kisa: {}", path.display()));
    }
    let header_len = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
    if header_len > bytes.len() - 8 {
        return Err(format!("baslik dosyayi asiyor: {}", path.display()));
    }
    let header: Value = serde_json::from_slice(&bytes[8..8 + header_len])
        .map_err(|e| format!("baslik JSON: {e}"))?;
    let object = header
        .as_object()
        .ok_or_else(|| "baslik JSON nesnesi degil".to_string())?;
    let data = &bytes[8 + header_len..];

    let mut metadata = BTreeMap::new();
    if let Some(meta) = object.get(METADATA_KEY) {
        let meta = meta
            .as_object()
            .ok_or_else(|| format!("{METADATA_KEY} nesne degil"))?;
        for (key, value) in meta {
            let value = value
                .as_str()
                .ok_or_else(|| format!("metadata degeri dize degil: {key}"))?;
            metadata.insert(key.clone(), value.to_string());
        }
    }

    struct Entry {
        name: String,
        dtype: DType,
        shape: Vec<usize>,
        begin: usize,
        end: usize,
    }

    let mut entries: Vec<Entry> = Vec::new();
    for (name, spec) in object {
        if name == METADATA_KEY {
            continue;
        }
        let spec = spec
            .as_object()
            .ok_or_else(|| format!("tensor tanimi nesne degil: {name}"))?;
        let dtype = DType::from_name(
            spec.get("dtype")
                .and_then(Value::as_str)
                .ok_or_else(|| format!("tensor tipi yok: {name}"))?,
        )?;
        let shape: Vec<usize> = spec
            .get("shape")
            .and_then(Value::as_array)
            .ok_or_else(|| format!("tensor sekli yok: {name}"))?
            .iter()
            .map(|dim| {
                dim.as_u64()
                    .map(|value| value as usize)
                    .ok_or_else(|| format!("sekil boyutu sayi degil: {name}"))
            })
            .collect::<Result<_, _>>()?;
        let offsets = spec
            .get("data_offsets")
            .and_then(Value::as_array)
            .ok_or_else(|| format!("data_offsets yok: {name}"))?;
        if offsets.len() != 2 {
            return Err(format!("data_offsets iki eleman olmali: {name}"));
        }
        let begin = offsets[0]
            .as_u64()
            .ok_or_else(|| format!("baslangic ofseti sayi degil: {name}"))? as usize;
        let end = offsets[1]
            .as_u64()
            .ok_or_else(|| format!("bitis ofseti sayi degil: {name}"))? as usize;
        if begin > end || end > data.len() {
            return Err(format!("gecersiz veri araligi: {name} [{begin}, {end})"));
        }
        entries.push(Entry {
            name: name.clone(),
            dtype,
            shape,
            begin,
            end,
        });
    }

    // Sozlesme: veri bolumu bosluksuz ve ust uste binmeden tamamen kaplanir.
    entries.sort_by_key(|entry| entry.begin);
    let mut covered = 0usize;
    for entry in &entries {
        if entry.begin != covered {
            return Err(format!(
                "veri araliklari bitisik degil: {} [{}, {}) beklenen {}",
                entry.name, entry.begin, entry.end, covered
            ));
        }
        covered = entry.end;
    }
    if covered != data.len() {
        return Err(format!(
            "veri bolumu tam kaplanmiyor: {} / {} bayt",
            covered,
            data.len()
        ));
    }

    let mut tensors = BTreeMap::new();
    for entry in entries {
        let data = TensorData::from_le_bytes(entry.dtype, &data[entry.begin..entry.end])?;
        let tensor = Tensor::new(entry.shape, data)?;
        tensors.insert(entry.name, tensor);
    }
    Ok(Checkpoint { tensors, metadata })
}

fn temporary_path(path: &Path) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(".tmp");
    PathBuf::from(name)
}

/// Bir egitim kosusunun checkpoint'lanan konumu.
///
/// `shard_index` + `token_offset` batcher imlecini, `scheduler_lr` ogrenme
/// oranini, `step`/`seed`/`tokens_seen` ise kosu kimligini tasir. Ayni degerler
/// resume'da birebir geri okunur (f64 bit-tam).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TrainState {
    pub step: u64,
    pub tokens_seen: u64,
    pub seed: u64,
    pub scheduler_lr: f64,
    pub shard_index: u64,
    pub token_offset: u64,
    pub rows_emitted: u64,
}

impl TrainState {
    pub fn write_metadata(&self, checkpoint: &mut Checkpoint) {
        checkpoint.set_u64_meta("train.step", self.step);
        checkpoint.set_u64_meta("train.tokens_seen", self.tokens_seen);
        checkpoint.set_u64_meta("train.seed", self.seed);
        checkpoint.set_f64_meta("scheduler.lr", self.scheduler_lr);
        checkpoint.set_u64_meta("data.shard", self.shard_index);
        checkpoint.set_u64_meta("data.token", self.token_offset);
        checkpoint.set_u64_meta("batcher.rows", self.rows_emitted);
    }

    pub fn read_metadata(checkpoint: &Checkpoint) -> Result<Self, String> {
        Ok(Self {
            step: checkpoint.u64_meta("train.step")?,
            tokens_seen: checkpoint.u64_meta("train.tokens_seen")?,
            seed: checkpoint.u64_meta("train.seed")?,
            scheduler_lr: checkpoint.f64_meta("scheduler.lr")?,
            shard_index: checkpoint.u64_meta("data.shard")?,
            token_offset: checkpoint.u64_meta("data.token")?,
            rows_emitted: checkpoint.u64_meta("batcher.rows")?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::optimizer::{adamw_step, AdamWConfig, AdamWState};
    use crate::test_support::TempDir;

    fn sample_checkpoint() -> Checkpoint {
        let mut checkpoint = Checkpoint::new();
        checkpoint.insert_tensor(
            "model.embedding.weight",
            Tensor::f32(&[2, 3], vec![0.5, -1.0, 2.25, 0.0, 1e-8, -3.5]).unwrap(),
        );
        checkpoint.insert_tensor(
            "optimizer.exp_avg",
            Tensor::f32(&[6], vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6]).unwrap(),
        );
        checkpoint.insert_tensor(
            "batcher.mask",
            Tensor::u8(&[4], vec![1, 0, 1, 1]).unwrap(),
        );
        checkpoint.insert_tensor(
            "batcher.cursor",
            Tensor::i64(&[2], vec![3, 128]).unwrap(),
        );
        checkpoint.set_meta("model", "bozkurt-50m");
        checkpoint.set_meta("not", "turkce: ğüşiöç + \"quote\"");
        checkpoint
    }

    #[test]
    fn safetensors_roundtrip() {
        let dir = TempDir::new("ckpt-roundtrip");
        let path = dir.path().join("checkpoint.safetensors");
        let original = sample_checkpoint();
        save(&path, &original).unwrap();
        let loaded = load(&path).unwrap();
        assert_eq!(loaded, original);
        assert_eq!(loaded.tensor("model.embedding.weight").unwrap().shape, vec![2, 3]);
        assert_eq!(
            loaded.meta("not"),
            Some("turkce: ğüşiöç + \"quote\"")
        );
    }

    #[test]
    fn saved_file_is_spec_conformant() {
        let dir = TempDir::new("ckpt-layout");
        let path = dir.path().join("checkpoint.safetensors");
        let checkpoint = sample_checkpoint();
        save(&path, &checkpoint).unwrap();

        let bytes = fs::read(&path).unwrap();
        let header_len = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
        assert_eq!(header_len % 8, 0, "veri bolumu 8 bayt hizali baslamali");
        let header: Value = serde_json::from_slice(&bytes[8..8 + header_len]).unwrap();
        let data = &bytes[8 + header_len..];

        let total: usize = checkpoint
            .tensors()
            .values()
            .map(|tensor| tensor.data.bytes_len())
            .sum();
        assert_eq!(data.len(), total);

        let object = header.as_object().unwrap();
        assert!(object.contains_key(METADATA_KEY));
        // Tensor adlari basliktadir ve ofsetler ad sirasiyla bitisiktir.
        let entry = object.get("optimizer.exp_avg").unwrap();
        let offsets = entry.get("data_offsets").unwrap().as_array().unwrap();
        let mut expected_begin = 0;
        for (name, tensor) in checkpoint.tensors() {
            if name == "optimizer.exp_avg" {
                break;
            }
            expected_begin += tensor.data.bytes_len();
        }
        assert_eq!(offsets[0].as_u64().unwrap(), expected_begin as u64);
        assert_eq!(offsets[1].as_u64().unwrap(), (expected_begin + 24) as u64);
        assert_eq!(entry.get("dtype").unwrap().as_str(), Some("F32"));
    }

    #[test]
    fn empty_checkpoint_roundtrips() {
        let dir = TempDir::new("ckpt-empty");
        let path = dir.path().join("empty.safetensors");
        let checkpoint = Checkpoint::new();
        save(&path, &checkpoint).unwrap();
        assert_eq!(load(&path).unwrap(), checkpoint);
    }

    fn write_raw(path: &Path, header: &str, data: &[u8]) {
        let mut header_bytes = header.as_bytes().to_vec();
        while header_bytes.len() % 8 != 0 {
            header_bytes.push(b' ');
        }
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&header_bytes);
        bytes.extend_from_slice(data);
        fs::write(path, bytes).unwrap();
    }

    #[test]
    fn corrupt_files_are_rejected() {
        let dir = TempDir::new("ckpt-corrupt");

        let truncated = dir.path().join("truncated.safetensors");
        fs::write(&truncated, [0u8; 4]).unwrap();
        assert!(load(&truncated).is_err());

        let bad_json = dir.path().join("bad-json.safetensors");
        write_raw(&bad_json, "{\"a\":", &[]);
        assert!(load(&bad_json).is_err());

        let out_of_range = dir.path().join("out-of-range.safetensors");
        write_raw(
            &out_of_range,
            r#"{"a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 100]}}"#,
            &[0u8; 4],
        );
        assert!(load(&out_of_range).is_err());

        let hole = dir.path().join("hole.safetensors");
        write_raw(
            &hole,
            r#"{"a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}"#,
            &[0u8; 8],
        );
        assert!(load(&hole).is_err());

        let overlap = dir.path().join("overlap.safetensors");
        write_raw(
            &overlap,
            concat!(
                r#"{"a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},"#,
                r#" "b": {"dtype": "F32", "shape": [1], "data_offsets": [2, 6]}}"#
            ),
            &[0u8; 6],
        );
        assert!(load(&overlap).is_err());

        let bad_shape = dir.path().join("bad-shape.safetensors");
        write_raw(
            &bad_shape,
            r#"{"a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 4]}}"#,
            &[0u8; 4],
        );
        assert!(load(&bad_shape).is_err());
    }

    #[test]
    fn train_state_roundtrips_exactly() {
        let dir = TempDir::new("ckpt-train-state");
        let path = dir.path().join("state.safetensors");
        let state = TrainState {
            step: 1234,
            tokens_seen: 1_048_576,
            seed: 17,
            scheduler_lr: 3e-4,
            shard_index: 7,
            token_offset: 98_765,
            rows_emitted: 512,
        };
        let mut checkpoint = Checkpoint::new();
        state.write_metadata(&mut checkpoint);
        save(&path, &checkpoint).unwrap();
        let loaded = load(&path).unwrap();
        let restored = TrainState::read_metadata(&loaded).unwrap();
        assert_eq!(restored, state);
        assert_eq!(restored.scheduler_lr.to_bits(), state.scheduler_lr.to_bits());
    }

    #[test]
    fn resume_from_checkpoint_matches_uninterrupted_run() {
        let dir = TempDir::new("ckpt-resume");
        let path = dir.path().join("resume.safetensors");
        let config = AdamWConfig {
            lr: 1e-3,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.01,
        };
        let gradients: Vec<Vec<f32>> = vec![
            vec![0.1, -0.2, 0.3, -0.4],
            vec![-0.05, 0.15, -0.25, 0.35],
            vec![0.2, 0.1, -0.1, -0.2],
            vec![-0.3, 0.25, 0.05, 0.15],
        ];

        // Kesintisiz kosu.
        let mut parameter = vec![0.5f32, -1.25, 2.0, 0.125];
        let mut state = AdamWState::zeros(parameter.len());
        for gradient in &gradients[..2] {
            adamw_step(&mut parameter, gradient, &mut state, &config).unwrap();
        }
        // Yarida checkpoint.
        let mut checkpoint = Checkpoint::new();
        checkpoint.insert_tensor("model.weight", Tensor::f32(&[4], parameter.clone()).unwrap());
        state.save(&mut checkpoint, "optimizer").unwrap();
        let position = TrainState {
            step: 2,
            tokens_seen: 2048,
            seed: 17,
            scheduler_lr: 2.5e-4,
            shard_index: 1,
            token_offset: 4096,
            rows_emitted: 8,
        };
        position.write_metadata(&mut checkpoint);
        save(&path, &checkpoint).unwrap();
        for gradient in &gradients[2..] {
            adamw_step(&mut parameter, gradient, &mut state, &config).unwrap();
        }

        // Checkpoint'tan devam.
        let loaded = load(&path).unwrap();
        let mut resumed_parameter = loaded
            .tensor("model.weight")
            .unwrap()
            .as_f32()
            .unwrap()
            .to_vec();
        let mut resumed_state = AdamWState::load(&loaded, "optimizer").unwrap();
        let restored_position = TrainState::read_metadata(&loaded).unwrap();
        assert_eq!(restored_position, position);
        for gradient in &gradients[2..] {
            adamw_step(
                &mut resumed_parameter,
                gradient,
                &mut resumed_state,
                &config,
            )
            .unwrap();
        }
        assert_eq!(resumed_parameter, parameter, "resume birebir ayni sonucu vermeli");
        assert_eq!(resumed_state, state);
    }
}
