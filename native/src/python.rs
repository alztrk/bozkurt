//! PyO3 koprusu: veri hatti cekirdegini Python'a acar.
//!
//! Derleme: `cargo build --release --features python`
//! Cikti `bozkurt_tools.dll` Python uzantisi olarak `bozkurt_native.pyd`
//! adiyla site-packages'e kopyalanir.
//!
//! `NativeVocab` sozlugu BIR KEZ yukler; her cagrida diskten okumak
//! (ilk pilot) FFI maliyetinden kat kat pahaliydi - olculdu ve duzeltildi.

use std::path::{Path, PathBuf};

use numpy::{IntoPyArray, PyArray2};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::batcher::{Batcher, BatcherConfig, BatcherState, Mode};
use crate::{read_vocab, Vocab};

/// Python tarafinda tutulan, bir kez yuklenmis sozluk.
#[pyclass]
struct NativeVocab {
    vocab: Vocab,
    fingerprint: u64,
    path: String,
}

#[pymethods]
impl NativeVocab {
    #[new]
    fn new(path: &str) -> PyResult<Self> {
        let vocab = read_vocab(Path::new(path))
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e))?;
        let fingerprint = crate::vocab_fingerprint(Path::new(path))
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e))?;
        Ok(Self { vocab, fingerprint, path: path.to_string() })
    }

    /// BOS/EOS dahil token sayisi.
    fn count_tokens(&self, text: &str) -> usize {
        self.vocab.encode_document(text).len()
    }

    /// BOS/EOS olmadan token kimlikleri.
    fn encode(&self, text: &str) -> Vec<u16> {
        self.vocab.encode(text)
    }

    fn decode(&self, tokens: Vec<u16>) -> Vec<u8> {
        self.vocab.decode(&tokens)
    }

    fn fingerprint(&self) -> u64 {
        self.fingerprint
    }

    fn total_size(&self) -> usize {
        self.vocab.total_size()
    }

    fn path(&self) -> &str {
        &self.path
    }

    fn __repr__(&self) -> String {
        format!("NativeVocab(path={:?}, total_size={})", self.path, self.vocab.total_size())
    }
}

/// Manifest tabanli mantiksal subset indeksi (fiziksel kopya olmadan).
///
/// `subset_view ... index <dir>` ciktisini okur: index.bin (N x u32 uclusu) +
/// index_manifest.json. Span'lar (baslangic, bitis) olarak dondurulur.
#[pyclass]
struct NativeSubsetIndex {
    records: Vec<(u32, u32, u32)>, // shard_id, start, length
    shards: Vec<String>,
    documents: usize,
}

#[pymethods]
impl NativeSubsetIndex {
    #[new]
    fn new(directory: &str) -> PyResult<Self> {
        let dir = Path::new(directory);
        let meta_path = if dir.join("index_manifest.json").exists() {
            dir.join("index_manifest.json")
        } else {
            dir.join("manifest.json")
        };
        let meta: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(&meta_path)
                .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        let raw = std::fs::read(dir.join("index.bin"))
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        if raw.len() % 12 != 0 {
            return Err(pyo3::exceptions::PyValueError::new_err("index.bin 12'nin kati degil"));
        }
        let records: Vec<(u32, u32, u32)> = raw.chunks_exact(12)
            .map(|c| (u32::from_le_bytes(c[0..4].try_into().unwrap()),
                      u32::from_le_bytes(c[4..8].try_into().unwrap()),
                      u32::from_le_bytes(c[8..12].try_into().unwrap())))
            .collect();
        let documents = meta.get("documents").and_then(|v| v.as_u64()).unwrap_or(records.len() as u64) as usize;
        if documents != records.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "manifest {documents} dokuman diyor, indekste {}", records.len())));
        }
        let shards = meta.get("shards").and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect())
            .unwrap_or_default();
        Ok(Self { records, shards, documents })
    }

    fn spans_for_shard(&self, shard_id: u32) -> Vec<(u32, u32)> {
        self.records.iter()
            .filter(|(s, _, _)| *s == shard_id)
            .map(|(_, start, len)| (*start, start + len))
            .collect()
    }

    fn shard_tokens(&self) -> std::collections::BTreeMap<u32, u64> {
        let mut out = std::collections::BTreeMap::new();
        for (shard, _, len) in &self.records {
            *out.entry(*shard).or_insert(0) += *len as u64;
        }
        out
    }

    fn shard_count(&self) -> usize {
        self.shards.len()
    }

    fn __len__(&self) -> usize {
        self.documents
    }

    fn __repr__(&self) -> String {
        format!("NativeSubsetIndex(documents={}, shards={})", self.documents, self.shards.len())
    }
}

/// Rust veri motorunun Python koprusu: on-bellegeli pencere ornekleyici.
///
/// Ornekleme (mmap okuma + tampon doldurma) GIL serbestken calisir; donen
/// numpy dizileri Rust tamponlarinin sahipligini devralir (ekstra kopya yok).
#[pyclass]
struct NativeBatcher {
    batcher: Batcher<i32>,
}

#[pymethods]
impl NativeBatcher {
    #[new]
    #[pyo3(signature = (shard_paths, seq_len, batch_size, mode = "stream", seed = 0, prefetch = 0))]
    fn new(
        shard_paths: Vec<String>,
        seq_len: usize,
        batch_size: usize,
        mode: &str,
        seed: u64,
        prefetch: usize,
    ) -> PyResult<Self> {
        let config = BatcherConfig {
            shard_paths: shard_paths.into_iter().map(PathBuf::from).collect(),
            seq_len,
            batch_size,
            mode: Mode::parse(mode).map_err(pyo3::exceptions::PyValueError::new_err)?,
            seed,
            prefetch,
        };
        let batcher =
            Batcher::<i32>::new(config).map_err(pyo3::exceptions::PyValueError::new_err)?;
        Ok(Self { batcher })
    }

    /// (inputs, targets): her biri numpy int32 (B, T).
    fn next_batch<'py>(
        &mut self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyArray2<i32>>, Bound<'py, PyArray2<i32>>)> {
        // Ornekleme boyunca GIL serbest birakilir.
        let batch = py
            .detach(|| self.batcher.next_batch())
            .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;
        let (rows, cols) = (batch.rows(), batch.seq_len());
        let (inputs, targets, _, _) = batch.into_parts();
        let inputs = ndarray::Array2::from_shape_vec((rows, cols), inputs)
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?
            .into_pyarray(py);
        let targets = ndarray::Array2::from_shape_vec((rows, cols), targets)
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?
            .into_pyarray(py);
        Ok((inputs, targets))
    }

    /// RNG durumu + sayaclar (kaydetmeye hazir Python sozlugu).
    fn state_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let state = self.batcher.state();
        let dict = PyDict::new(py);
        dict.set_item("rng_state", state.rng_state)?;
        dict.set_item("rng_inc", state.rng_inc)?;
        dict.set_item("epoch", state.epoch)?;
        dict.set_item("batches_consumed", state.batches_consumed)?;
        dict.set_item("weights_version", state.weights_version)?;
        Ok(dict)
    }

    fn load_state_dict(&mut self, state: &Bound<'_, PyDict>) -> PyResult<()> {
        let get = |key: &str| -> PyResult<u64> {
            state
                .get_item(key)?
                .ok_or_else(|| {
                    pyo3::exceptions::PyValueError::new_err(format!(
                        "state_dict '{key}' anahtari eksik"
                    ))
                })?
                .extract()
        };
        let restored = BatcherState {
            rng_state: get("rng_state")?,
            rng_inc: get("rng_inc")?,
            epoch: get("epoch")?,
            batches_consumed: get("batches_consumed")?,
            weights_version: get("weights_version")?,
        };
        self.batcher
            .restore(&restored)
            .map_err(pyo3::exceptions::PyValueError::new_err)
    }

    fn weights_version(&self) -> u64 {
        self.batcher.weights_version()
    }

    fn batches_consumed(&self) -> u64 {
        self.batcher.batches_consumed()
    }

    fn batches_per_epoch(&self) -> u64 {
        self.batcher.batches_per_epoch()
    }

    fn epoch(&self) -> u64 {
        self.batcher.epoch()
    }

    fn __repr__(&self) -> String {
        format!(
            "NativeBatcher(batches_consumed={}, epoch={}, weights_version={})",
            self.batcher.batches_consumed(),
            self.batcher.epoch(),
            self.batcher.weights_version()
        )
    }
}

/// Normalize edilmiş metnin SHA-256 hex ozeti (Python `norm_hash` ile ayni).
#[pyfunction]
fn record_hash(text: &str) -> String {
    crate::hashing::record_hash(text)
}

#[pyfunction]
fn native_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

#[pymodule]
fn bozkurt_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<NativeVocab>()?;
    m.add_class::<NativeSubsetIndex>()?;
    m.add_class::<NativeBatcher>()?;
    m.add_function(wrap_pyfunction!(record_hash, m)?)?;
    m.add_function(wrap_pyfunction!(native_version, m)?)?;
    m.add("__doc__", "Bozkurt veri hatti native cekirdegi (PyO3/abi3)")?;
    Ok(())
}

