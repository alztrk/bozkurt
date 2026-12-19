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
    m.add_function(wrap_pyfunction!(record_hash, m)?)?;
    m.add_function(wrap_pyfunction!(native_version, m)?)?;
    m.add("__doc__", "Bozkurt veri hatti native cekirdegi (PyO3/abi3)")?;
    Ok(())
}
