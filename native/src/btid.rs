//! Zero-copy BTID shard gorunumu (mmap).
//!
//! `read_btok` tum token govdesini `Vec<u16>`'ye kopyalar; bu tur egitim
//! yukleyicisi ve subset araclari icin gereksiz kopya ve bellek tepesi
//! yaratabilir. `BtokMap` dosyayi bellege haritalar ve tokenlara dilim olarak
//! erisir. Baslik dogrulamasi `btid` format sozlesmesine uyar.

use std::fs::File;
use std::path::Path;

use memmap2::Mmap;

pub const HEADER_SIZE: usize = 20;
pub const MAGIC: &[u8; 4] = b"BTID";
pub const VERSION: u16 = 2;

pub struct BtokMap {
    _map: Mmap,
    vocab_size: usize,
    fingerprint: u64,
    count: usize,
}

impl BtokMap {
    pub fn open(path: &Path) -> Result<Self, String> {
        let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let map = unsafe { Mmap::map(&file) }.map_err(|e| format!("{}: {e}", path.display()))?;
        if map.len() < HEADER_SIZE || &map[0..4] != MAGIC {
            return Err(format!("BTID magic gecersiz: {}", path.display()));
        }
        let version = u16::from_le_bytes(map[4..6].try_into().unwrap());
        if version != VERSION {
            return Err(format!("desteklenmeyen BTID surumu {version}: {}", path.display()));
        }
        let vocab_size = u32::from_le_bytes(map[8..12].try_into().unwrap()) as usize;
        let fingerprint = u64::from_le_bytes(map[12..20].try_into().unwrap());
        if (map.len() - HEADER_SIZE) % 2 != 0 {
            return Err(format!("BTID token alani tek baytli (kesik): {}", path.display()));
        }
        let count = (map.len() - HEADER_SIZE) / 2;
        Ok(Self { _map: map, vocab_size, fingerprint, count })
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn fingerprint(&self) -> u64 {
        self.fingerprint
    }

    pub fn len(&self) -> usize {
        self.count
    }

    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Tokenlara zero-copy dilim (baslik 20 bayt, 2 hizali).
    pub fn tokens(&self) -> &[u16] {
        let bytes = &self._map[HEADER_SIZE..];
        debug_assert_eq!(bytes.as_ptr() as usize % 2, 0);
        unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const u16, self.count) }
    }

    /// BOS..EOS araliklari: [(baslangic, EOS sonrasi)].
    pub fn document_spans(&self) -> Result<Vec<(usize, usize)>, String> {
        const BOS: u16 = 256;
        const EOS: u16 = 257;
        let tokens = self.tokens();
        let mut spans = Vec::new();
        let mut start: Option<usize> = None;
        let mut bos = 0usize;
        let mut eos = 0usize;
        for (i, &t) in tokens.iter().enumerate() {
            if t == BOS {
                bos += 1;
                if start.is_none() {
                    start = Some(i);
                }
            } else if t == EOS {
                eos += 1;
                if let Some(s) = start.take() {
                    spans.push((s, i + 1));
                }
            }
        }
        if bos != eos {
            return Err(format!("BOS/EOS sayisi uyumsuz: {bos}/{eos}"));
        }
        Ok(spans)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_constants_match_format() {
        assert_eq!(HEADER_SIZE, 20);
        assert_eq!(MAGIC, b"BTID");
        assert_eq!(VERSION, 2);
    }
}
