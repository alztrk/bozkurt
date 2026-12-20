//! V6 holdout dokuman kimliklerini corpus pozisyonlarina esler.
//!
//! Corpus ve holdout ayni tokenizer'da oldugu icin dokuman kimligi token
//! dizisinin hash'i ile eslesir. Holdout dokumanlari corpus sirasindan
//! bagimsiz olarak (katman shard'larina dagilmis) okunur; corpus bir kez
//! taranip her dokumanin global indeksi kaydedilir. Boylece tokenizer
//! degisse bile ayni dokumanlar (ayni pozisyonlar) korunur.
//!
//! Kullanim:
//!   holdout_map --corpus <btid dizini> --holdout <btid dizini> --out <pozisyon.tsv>
//!
//! Cikti: her satir `<shard yolu>\t<shard ici dokuman indeksi>`.

use std::collections::HashMap;
use std::fs;
use std::io::{BufWriter, Write};
use std::path::Path;

use rayon::prelude::*;

use bozkurt_tools::btid::BtokMap;
use bozkurt_tools::collect_btok_files;

const HASH_LEN: usize = 8;
const SKETCH_BATCH: usize = 8192;

/// Token dizisinin 8 baytlik blake2b ozeti (holdout/corpus icin ayni).
fn doc_hash(tokens: &[u16]) -> u64 {
    let mut state = blake2b_simd::Params::new().hash_length(HASH_LEN).to_state();
    let mut buf = [0u8; 4096];
    for chunk in tokens.chunks(2048) {
        for (i, t) in chunk.iter().enumerate() {
            buf[i * 2] = *t as u8;
            buf[i * 2 + 1] = (*t >> 8) as u8;
        }
        state.update(&buf[..chunk.len() * 2]);
    }
    let digest = state.finalize();
    u64::from_le_bytes(digest.as_bytes().try_into().unwrap())
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let get = |flag: &str| args.iter().position(|a| a == flag).map(|i| args[i + 1].clone());
    let corpus_dir = get("--corpus").ok_or("--corpus gerekli")?;
    let holdout_dir = get("--holdout").ok_or("--holdout gerekli")?;
    let out_path = get("--out").ok_or("--out gerekli")?;

    // 1) Holdout dokumanlari: hash -> (token uzunlugu, sira). Holdout icinde
    //    tam kopyalar olabilir (farkli shard'lara dagilmis); benzersiz kimlik
    //    kumesi esas alinir ve kopyalar ayrica sayilir.
    let mut holdout: HashMap<u64, (u32, u32)> = HashMap::new();
    let mut lengths: Vec<u32> = Vec::new();
    let mut holdout_tokens: u64 = 0;
    let mut holdout_raw_docs: u64 = 0;
    let mut holdout_copy_tokens: u64 = 0;
    for path in &collect_btok_files(Path::new(&holdout_dir))? {
        let shard = BtokMap::open(path)?;
        let tokens = shard.tokens();
        for (start, end) in shard.document_spans()? {
            let doc = &tokens[start..end];
            let h = doc_hash(doc);
            holdout_raw_docs += 1;
            if holdout.contains_key(&h) {
                holdout_copy_tokens += doc.len() as u64;
                continue;
            }
            let idx = lengths.len() as u32;
            holdout.insert(h, (doc.len() as u32, idx));
            lengths.push(doc.len() as u32);
            holdout_tokens += doc.len() as u64;
        }
    }
    println!(
        "holdout: {holdout_raw_docs} dokuman (kopya dahil) | {} benzersiz | {} benzersiz token | {} kopya token",
        lengths.len(), holdout_tokens, holdout_copy_tokens
    );

    // 2) Corpus taramasi: eslesen dokumanlarin (shard, yerel indeks) konumu.
    //    Global indeks yerine yol yazilir; boylece siralama varsayimina
    //    dayanmadan Python tarafi ayni shard'i dogrudan bulur.
    let mut positions: Vec<(String, u32)> = Vec::with_capacity(holdout.len());
    let mut matched_tokens: u64 = 0;
    let mut copy_tokens: u64 = 0;
    let mut matched_hashes: HashMap<u64, u32> = HashMap::new();
    let corpus_root = Path::new(&corpus_dir);
    for path in &collect_btok_files(corpus_root)? {
        let shard = BtokMap::open(path)?;
        let tokens = shard.tokens();
        let spans = shard.document_spans()?;
        let rel = path
            .strip_prefix(corpus_root)
            .map_err(|e| e.to_string())?
            .to_string_lossy()
            .replace('\\', "/");
        let mut idx = 0;
        while idx < spans.len() {
            let group = &spans[idx..(idx + SKETCH_BATCH).min(spans.len())];
            let hashes: Vec<u64> = group
                .par_iter()
                .map(|&(start, end)| doc_hash(&tokens[start..end]))
                .collect();
            for (offset, h) in hashes.into_iter().enumerate() {
                if let Some(&(len, hidx)) = holdout.get(&h) {
                    let span = group[offset];
                    if (span.1 - span.0) as u32 != len {
                        return Err(format!("hash eslesti ama uzunluk farkli: {h}"));
                    }
                    if matched_hashes.insert(h, hidx).is_none() {
                        matched_tokens += len as u64;
                    } else {
                        copy_tokens += len as u64;
                    }
                    positions.push((rel.clone(), (idx + offset) as u32));
                }
            }
            idx += group.len();
        }
    }
    println!(
        "corpus: {} shard | benzersiz holdout eslesen: {}/{} | benzersiz token: {} | corpus kopya token: {} | toplam pozisyon: {}",
        collect_btok_files(corpus_root)?.len(),
        matched_hashes.len(),
        holdout.len(),
        matched_tokens,
        copy_tokens,
        positions.len()
    );
    if matched_hashes.len() != holdout.len() {
        return Err("holdout dokumanlarinin tamami corpus icinde bulunamadi".into());
    }
    if matched_tokens != holdout_tokens {
        return Err(format!(
            "token muhasebesi tutmuyor: eslesen {matched_tokens}, holdout {holdout_tokens}"
        ));
    }

    // 3) Pozisyonlari yaz (shard yolu + yerel dokuman indeksi).
    let mut w = BufWriter::new(fs::File::create(&out_path).map_err(|e| e.to_string())?);
    for (rel, local) in &positions {
        writeln!(w, "{rel}\t{local}").map_err(|e| e.to_string())?;
    }
    w.flush().map_err(|e| e.to_string())?;
    println!("pozisyonlar yazildi: {out_path} ({} kayit)", positions.len());
    Ok(())
}
