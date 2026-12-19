//! PyO3 koprusu: veri hatti cekirdegini Python'a acar.
//!
//! Derleme: `cargo build --release --features python`
//! Cikti `bozkurt_tools.dll` Python uzantisi olarak `bozkurt_native.pyd`
//! adiyla site-packages'e kopyalanir.
//!
//! `NativeVocab` sozlugu BIR KEZ yukler; her cagrida diskten okumak
//! (ilk pilot) FFI maliyetinden kat kat pahaliydi - olculdu ve duzeltildi.

use std::path::Path;

use pyo3::prelude::*;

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
    m.add_function(wrap_pyfunction!(record_hash, m)?)?;
    m.add_function(wrap_pyfunction!(native_version, m)?)?;
    m.add("__doc__", "Bozkurt veri hatti native cekirdegi (PyO3/abi3)")?;
    Ok(())
}

