//! Normalizasyon ve hash yardimcilari.
//!
//! Python `dataset_expansion.pack.norm_hash` ile birebir uyumludur:
//! `re.sub(r"\s+", " ", text.lower()).strip()` ardindan SHA-256 hex.
//! Boylece Rust tarafinda uretilen hash kumeleri mevcut manifest/meta
//! dosyalarindaki degerlerle dogrudan karsilastirilabilir.

use sha2::{Digest, Sha256};

/// Python `re.sub(r"\s+", " ", text.lower()).strip()` karsiligi.
pub fn normalize_for_hash(text: &str) -> String {
    let lower = text.to_lowercase();
    let mut out = String::with_capacity(lower.len());
    let mut pending_space = false;
    for ch in lower.chars() {
        if ch.is_whitespace() {
            pending_space = !out.is_empty();
        } else {
            if pending_space {
                out.push(' ');
                pending_space = false;
            }
            out.push(ch);
        }
    }
    out
}

pub fn sha256_hex(data: &[u8]) -> String {
    let digest = Sha256::digest(data);
    let mut out = String::with_capacity(64);
    for byte in digest {
        out.push_str(&format!("{byte:02x}"));
    }
    out
}

/// Bir kaydin normalize edilmiş SHA-256 hex özeti (Python norm_hash ile aynı).
pub fn record_hash(text: &str) -> String {
    sha256_hex(normalize_for_hash(text).as_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalization_matches_python_semantics() {
        assert_eq!(normalize_for_hash("  Merhaba   Dünya\nIyi\t"), "merhaba dünya iyi");
        assert_eq!(normalize_for_hash("A\u{00a0}B"), "a b");
        assert_eq!(normalize_for_hash(""), "");
    }

    #[test]
    fn sha256_known_vector() {
        assert_eq!(sha256_hex(b"abc"),
                   "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    }
}
