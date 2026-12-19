//! Dedup hash yardimcilari.
//!
//! `doc_hash`, bir dokumanin token dizisini 128-bit anahtara indirir:
//! iki bagimsiz FNV-1a 64 varyanti birlestirilir. Ayni token dizisi ayni
//! anahtari verir; 62M dokumanda cakisma olasiligi ihmal edilebilir.
//! Hem `dedup_stats` (BTID taramasi) hem `global_dedup` (streaming staging)
//! ayni fonksiyonu kullanir; boylece hash uzayi ortaktir.

/// Token dizisinin 128-bit dedup anahtari.
pub fn doc_hash(tokens: &[u16]) -> u128 {
    let mut a: u64 = 14695981039346656037;
    let mut b: u64 = 0xcbf29ce484222325;
    for &t in tokens {
        for byte in t.to_le_bytes() {
            a ^= byte as u64;
            a = a.wrapping_mul(1099511628211);
            b ^= (byte as u64).wrapping_add(0x9e3779b97f4a7c15);
            b = b.wrapping_mul(0x100000001b3);
        }
    }
    ((a as u128) << 64) | b as u128
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identical_docs_hash_equal() {
        let a = [256u16, 10, 20, 30, 257];
        let b = [256u16, 10, 20, 30, 257];
        assert_eq!(doc_hash(&a), doc_hash(&b));
    }

    #[test]
    fn order_matters() {
        assert_ne!(doc_hash(&[1, 2, 3]), doc_hash(&[3, 2, 1]));
    }

    #[test]
    fn different_lengths_differ() {
        assert_ne!(doc_hash(&[1, 2, 3]), doc_hash(&[1, 2, 3, 0]));
    }
}
