//! Sequence packing: dokumanlari EOS ile ayirip sabit uzunlukta (T,) dizilere
//! yazar; sinirlari korur, PAD dolgusu ve mask uretir.
//!
//! Kurallar:
//! - Her dokumanin sonuna EOS eklenir (dokuman zaten EOS ile bitiyorsa tekrar
//!   eklenmez).
//! - Bir dokuman yeni bir sequence'e sigiyorsa asla ikiye bolunmez: mevcut
//!   sequence'de yer kalmadiysa once o doldurulur, dokuman sonrakine baslar.
//! - `seq_len`'den uzun dokumanlar zorunlu olarak bolunur (her parca mask'te
//!   gercek token olarak isaretlenir).
//! - `mask[i] = true` gercek token (EOS dahil), `false` PAD.

use crate::{EOS_ID, PAD_ID};

/// Kuyrukta kalan yarim sequence icin dolgu politikasi.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PaddingPolicy {
    /// PAD ile `seq_len`'e tamamla.
    Pad,
    /// Tam olmayan kuyrugu at.
    Drop,
}

/// Paketlenmis tek sequence.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackedSequence {
    /// Uzunluk her zaman `seq_len`.
    pub tokens: Vec<u16>,
    /// Gercek token maskesi (PAD = false).
    pub mask: Vec<bool>,
    /// Yeni dokumanlarin basladigi konumlar (artan sirada).
    pub document_starts: Vec<usize>,
}

impl PackedSequence {
    /// Gercek (PAD olmayan) token sayisi.
    pub fn valid_tokens(&self) -> usize {
        self.mask.iter().filter(|valid| **valid).count()
    }
}

struct Packer {
    seq_len: usize,
    policy: PaddingPolicy,
    tokens: Vec<u16>,
    mask: Vec<bool>,
    starts: Vec<usize>,
    out: Vec<PackedSequence>,
}

impl Packer {
    fn new(seq_len: usize, policy: PaddingPolicy) -> Self {
        Self {
            seq_len,
            policy,
            tokens: Vec::with_capacity(seq_len),
            mask: Vec::with_capacity(seq_len),
            starts: Vec::new(),
            out: Vec::new(),
        }
    }

    fn push_token(&mut self, token: u16) {
        if self.tokens.len() == self.seq_len {
            self.flush();
        }
        self.tokens.push(token);
        self.mask.push(true);
        if self.tokens.len() == self.seq_len {
            self.flush();
        }
    }

    fn push_document(&mut self, document: &[u16]) {
        if document.is_empty() {
            return;
        }
        let needs_eos = document.last() != Some(&EOS_ID);
        let total = document.len() + usize::from(needs_eos);
        // Sinir koruma: dokuman tamamen sigacaksa ama su an sigmiyorsa yeni
        // sequence'e gec (dokumani ikiye bolme).
        if total <= self.seq_len && self.tokens.len() + total > self.seq_len {
            self.flush();
        }
        self.starts.push(self.tokens.len());
        for &token in document {
            self.push_token(token);
        }
        if needs_eos {
            self.push_token(EOS_ID);
        }
    }

    fn flush(&mut self) {
        if self.tokens.is_empty() {
            return;
        }
        if self.tokens.len() < self.seq_len {
            match self.policy {
                PaddingPolicy::Pad => {
                    let filler = self.seq_len - self.tokens.len();
                    self.tokens.extend(std::iter::repeat_n(PAD_ID, filler));
                    self.mask.extend(std::iter::repeat_n(false, filler));
                }
                PaddingPolicy::Drop => {
                    self.tokens.clear();
                    self.mask.clear();
                    self.starts.clear();
                    return;
                }
            }
        }
        let tokens = std::mem::replace(&mut self.tokens, Vec::with_capacity(self.seq_len));
        let mask = std::mem::replace(&mut self.mask, Vec::with_capacity(self.seq_len));
        let document_starts = std::mem::take(&mut self.starts);
        self.out.push(PackedSequence {
            tokens,
            mask,
            document_starts,
        });
    }
}

/// Dokumanlari `seq_len` uzunlugunda sequence'lere paketler.
///
/// `documents` her oge `AsRef<[u16]>` olan bir dizi (token id'leri). Bos
/// dokumanlar atlanir.
pub fn pack_documents<I, D>(
    documents: I,
    seq_len: usize,
    policy: PaddingPolicy,
) -> Vec<PackedSequence>
where
    I: IntoIterator<Item = D>,
    D: AsRef<[u16]>,
{
    assert!(seq_len > 0, "seq_len pozitif olmali");
    let mut packer = Packer::new(seq_len, policy);
    for document in documents {
        packer.push_document(document.as_ref());
    }
    packer.flush();
    packer.out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_documents_fill_exactly_without_padding() {
        let packed = pack_documents([vec![1u16, 2, 3], vec![4, 5]], 7, PaddingPolicy::Pad);
        assert_eq!(packed.len(), 1);
        assert_eq!(packed[0].tokens, vec![1, 2, 3, EOS_ID, 4, 5, EOS_ID]);
        assert!(packed[0].mask.iter().all(|valid| *valid));
        assert_eq!(packed[0].document_starts, vec![0, 4]);
        assert_eq!(packed[0].valid_tokens(), 7);
    }

    #[test]
    fn boundary_is_preserved_with_padding() {
        let packed = pack_documents([vec![1u16, 2, 3], vec![4, 5, 6]], 5, PaddingPolicy::Pad);
        assert_eq!(packed.len(), 2);
        assert_eq!(packed[0].tokens, vec![1, 2, 3, EOS_ID, PAD_ID]);
        assert_eq!(packed[0].mask, vec![true, true, true, true, false]);
        assert_eq!(packed[1].tokens, vec![4, 5, 6, EOS_ID, PAD_ID]);
        assert_eq!(packed[1].document_starts, vec![0]);
    }

    #[test]
    fn long_document_is_split() {
        let packed = pack_documents([vec![1u16, 2, 3, 4, 5, 6]], 4, PaddingPolicy::Pad);
        assert_eq!(packed.len(), 2);
        assert_eq!(packed[0].tokens, vec![1, 2, 3, 4]);
        assert_eq!(packed[1].tokens, vec![5, 6, EOS_ID, PAD_ID]);
        assert_eq!(packed[1].mask, vec![true, true, true, false]);
        assert_eq!(packed[0].document_starts, vec![0]);
        // Devam parçasi ayni dokumandir: yeni baslangic isaretlenmez.
        assert!(packed[1].document_starts.is_empty());
    }

    #[test]
    fn existing_eos_is_not_duplicated() {
        let packed = pack_documents([vec![1u16, EOS_ID]], 3, PaddingPolicy::Pad);
        assert_eq!(packed[0].tokens, vec![1, EOS_ID, PAD_ID]);
    }

    #[test]
    fn drop_policy_discards_partial_tail() {
        let packed = pack_documents(
            [vec![1u16, 2, 3], vec![4]],
            4,
            PaddingPolicy::Drop,
        );
        // Ilk dokuman + EOS tam dolar; [4,EOS] yarim kalir ve atilir.
        assert_eq!(packed.len(), 1);
        assert_eq!(packed[0].tokens, vec![1, 2, 3, EOS_ID]);
        assert!(packed[0].mask.iter().all(|valid| *valid));
        // Ayni girdi PAD politikasinda yarim kuyrugu dolguyla yazar.
        let padded = pack_documents(
            [vec![1u16, 2, 3], vec![4]],
            4,
            PaddingPolicy::Pad,
        );
        assert_eq!(padded.len(), 2);
        assert_eq!(padded[1].tokens, vec![4, EOS_ID, PAD_ID, PAD_ID]);
        assert_eq!(padded[1].mask, vec![true, true, false, false]);
    }

    #[test]
    fn drop_policy_keeps_full_sequences() {
        let packed = pack_documents(
            [vec![1u16, 2, 3], vec![4, 5]],
            3,
            PaddingPolicy::Drop,
        );
        assert_eq!(packed.len(), 2);
        assert_eq!(packed[0].tokens, vec![1, 2, 3]);
        assert_eq!(packed[1].tokens, vec![4, 5, EOS_ID]);
    }

    #[test]
    fn empty_documents_are_skipped() {
        let packed = pack_documents([Vec::<u16>::new(), vec![1u16]], 2, PaddingPolicy::Pad);
        assert_eq!(packed.len(), 1);
        assert_eq!(packed[0].tokens, vec![1, EOS_ID]);
    }

    #[test]
    fn starts_are_tracked_across_sequences() {
        let packed = pack_documents(
            [vec![1u16, 2], vec![3, 4], vec![5, 6]],
            5,
            PaddingPolicy::Pad,
        );
        // Her dokuman 3 token (2 + EOS); sinir korunur, ikinci dokuman bolunmez.
        assert_eq!(packed.len(), 3);
        assert_eq!(packed[0].document_starts, vec![0]);
        assert_eq!(packed[0].tokens, vec![1, 2, EOS_ID, PAD_ID, PAD_ID]);
        assert_eq!(packed[1].document_starts, vec![0]);
        assert_eq!(packed[1].tokens, vec![3, 4, EOS_ID, PAD_ID, PAD_ID]);
        assert_eq!(packed[2].tokens, vec![5, 6, EOS_ID, PAD_ID, PAD_ID]);
    }
}
