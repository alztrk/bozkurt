//! Greedy longest-match ile referans BPE (merge-rank) karsilastirmasi.
//!
//! Referans BPE: sembolleri baytlardan baslat, her adimda en dusuk merge
//! rank'ine sahip komsu cifti birlestir. Bagli liste (prev/next) ile birlestirme
//! sonrasi komsular dogru guncellenir; heap tembel gecersizlestirme kullanir.
//! Greedy encoder ise her konumda en uzun sozluk parcasini secer; ikisi
//! genelde ayni segmentasyonu vermez.
//!
//! Kullanim: bpe_compare <vocab> <metin_dizini> [dosya_sayisi]

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::path::Path;

use bozkurt_tools::{collect_txt_files, read_vocab, split_records};

/// Referans BPE: merge-rank sirasina gore segmentasyon.
pub fn reference_bpe(rank: &HashMap<Vec<u8>, u32>, text: &str) -> Vec<u16> {
    let bytes = text.as_bytes();
    let n = bytes.len();
    if n == 0 {
        return Vec::new();
    }
    let mut symbols: Vec<Vec<u8>> = bytes.iter().map(|b| vec![*b]).collect();
    let mut alive = vec![true; n];
    let mut prev: Vec<isize> = (0..n).map(|i| i as isize - 1).collect();
    let mut next: Vec<isize> = (0..n)
        .map(|i| if i + 1 < n { i as isize + 1 } else { -1 })
        .collect();
    let mut version = vec![0u32; n];
    // (rank, sol pozisyon, sol surum, sag surum)
    let mut heap: BinaryHeap<Reverse<(u32, usize, u32, u32)>> = BinaryHeap::new();

    fn push(
        heap: &mut BinaryHeap<Reverse<(u32, usize, u32, u32)>>,
        rank: &HashMap<Vec<u8>, u32>,
        symbols: &[Vec<u8>],
        alive: &[bool],
        next: &[isize],
        version: &[u32],
        i: usize,
    ) {
        if !alive[i] {
            return;
        }
        let j = next[i];
        if j < 0 {
            return;
        }
        let j = j as usize;
        if !alive[j] {
            return;
        }
        let mut key = symbols[i].clone();
        key.extend_from_slice(&symbols[j]);
        if let Some(&r) = rank.get(&key) {
            heap.push(Reverse((r, i, version[i], version[j])));
        }
    }

    for i in 0..n {
        push(&mut heap, rank, &symbols, &alive, &next, &version, i);
    }
    while let Some(Reverse((_r, i, v1, v2))) = heap.pop() {
        let j = next[i];
        if !alive[i] || j < 0 {
            continue;
        }
        let j = j as usize;
        if !alive[j] || version[i] != v1 || version[j] != v2 {
            continue;
        }
        let right = std::mem::take(&mut symbols[j]);
        symbols[i].extend_from_slice(&right);
        alive[j] = false;
        next[i] = next[j];
        if next[j] >= 0 {
            prev[next[j] as usize] = i as isize;
        }
        version[i] += 1;
        if prev[i] >= 0 {
            push(&mut heap, rank, &symbols, &alive, &next, &version, prev[i] as usize);
        }
        push(&mut heap, rank, &symbols, &alive, &next, &version, i);
    }
    (0..n)
        .filter(|&i| alive[i])
        .map(|i| {
            if symbols[i].len() == 1 {
                symbols[i][0] as u16
            } else {
                (260 + rank[&symbols[i]]) as u16
            }
        })
        .collect()
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 2 {
        return Err("kullanim: bpe_compare <vocab> <metin_dizini> [dosya_sayisi]".into());
    }
    let vocab = read_vocab(Path::new(&args[0]))?;
    let limit: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(5);
    let rank: HashMap<Vec<u8>, u32> = vocab
        .entries
        .iter()
        .enumerate()
        .map(|(i, e)| (e.clone(), i as u32))
        .collect();
    let mut files = collect_txt_files(Path::new(&args[1]))?;
    files.truncate(limit);
    let (mut docs, mut differ, mut greedy_tokens, mut ref_tokens) = (0usize, 0usize, 0usize, 0usize);
    let started = std::time::Instant::now();
    for path in &files {
        let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
        for record in split_records(&text).into_iter().take(50) {
            let g = vocab.encode(&record);
            let r = reference_bpe(&rank, &record);
            docs += 1;
            greedy_tokens += g.len();
            ref_tokens += r.len();
            if g != r {
                differ += 1;
            }
        }
    }
    let secs = started.elapsed().as_secs_f64();
    println!("{docs} dokuman | greedy {greedy_tokens} token | referans BPE {ref_tokens} token");
    println!(
        "farkli segmentasyon: {differ}/{docs} ({:.1}%) | referans/greedy uzunluk orani {:.3}",
        100.0 * differ as f64 / docs.max(1) as f64,
        ref_tokens as f64 / greedy_tokens.max(1) as f64
    );
    println!(
        "sure {secs:.2} s | {:.0} dokuman/s (referans BPE + greedy birlikte)",
        docs as f64 / secs.max(1e-9)
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reference_bpe_merges_by_rank() {
        let mut rank = HashMap::new();
        // b' ', b'm', b'e', b'r' ... temel baytlar sozlukte yok sayilir.
        rank.insert(b"me".to_vec(), 0);
        rank.insert(b"er".to_vec(), 1);
        rank.insert(b"mer".to_vec(), 2);
        // "mer": once "me" (rank 0), sonra "er" ile "mer" (rank 2)
        let ids = reference_bpe(&rank, "mer");
        assert_eq!(ids, vec![(260 + 2) as u16]);
    }

    #[test]
    fn reference_bpe_respects_rank_order_not_longest_match() {
        let mut rank = HashMap::new();
        rank.insert(b"ab".to_vec(), 0);
        rank.insert(b"bc".to_vec(), 1);
        // "abc": en dusuk rank "ab" -> [ab, c]; greedy ise "abc" varsa onu secerdi.
        let ids = reference_bpe(&rank, "abc");
        assert_eq!(ids, vec![260, b'c' as u16]);
    }
}
