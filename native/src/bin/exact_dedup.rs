//! Exact-dedup indeksi: ilk gorulen dokuman tekil, sonrakiler kopya.
//!
//! Dokuman kimligi token dizisinin 128-bit FNV-1a ozetidir. Holdout
//! pozisyonlari (holdout_map ciktisi) tabandan once dislanir; boylece holdout
//! kayitlari ne tekil indekse ne de kopya sayimina girer.
//!
//! Cikti (V6 ile ayni sema):
//!   index.bin          : shard_id u32, start u32, len u32 (tekil dokumanlar)
//!   index_manifest.json: sayimlar, shard listesi, kural
//!
//! Kullanim:
//!   exact_dedup --corpus <btid dizini> [--exclude <pozisyon.tsv>] --out <dizin>

use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::{BufWriter, Write};
use std::path::Path;

use rayon::prelude::*;

use bozkurt_tools::btid::BtokMap;
use bozkurt_tools::collect_btok_files;

const FNV_OFFSET: u128 = 0x6c62272e07bb014262b821756295c58d;
const FNV_PRIME: u128 = 0x0000000001000000000000000000013B;
const SKETCH_BATCH: usize = 8192;

fn fnv128(tokens: &[u16]) -> u128 {
    let mut h = FNV_OFFSET;
    for &t in tokens {
        for b in t.to_le_bytes() {
            h ^= b as u128;
            h = h.wrapping_mul(FNV_PRIME);
        }
    }
    h
}

/// shard yolu -> dislanacak yerel dokuman indeksleri.
fn read_positions(path: &Path) -> Result<HashMap<String, HashSet<u32>>, String> {
    let text = fs::read_to_string(path).map_err(|e| e.to_string())?;
    let mut out: HashMap<String, HashSet<u32>> = HashMap::new();
    for line in text.lines() {
        if line.trim().is_empty() {
            continue;
        }
        let (rel, local) = line.rsplit_once('\t').ok_or("bozuk pozisyon satiri")?;
        out.entry(rel.to_string())
            .or_default()
            .insert(local.parse().map_err(|e| format!("yerel indeks: {e}"))?);
    }
    Ok(out)
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let get = |flag: &str| args.iter().position(|a| a == flag).map(|i| args[i + 1].clone());
    let corpus_dir = get("--corpus").ok_or("--corpus gerekli")?;
    let out_dir = Path::new(&get("--out").ok_or("--out gerekli")?).to_path_buf();
    let excluded = match get("--exclude") {
        Some(p) => read_positions(Path::new(&p))?,
        None => HashMap::new(),
    };
    let doc_id_out = get("--doc-ids");
    fs::create_dir_all(&out_dir).map_err(|e| e.to_string())?;

    let files = collect_btok_files(Path::new(&corpus_dir))?;
    let shards: Vec<String> = files
        .iter()
        .map(|p| {
            p.strip_prefix(Path::new(&corpus_dir))
                .map(|r| r.to_string_lossy().replace('\\', "/"))
                .unwrap_or_else(|_| p.to_string_lossy().into_owned())
        })
        .collect();

    let mut seen: HashSet<u128> = HashSet::new();
    let mut index_writer = BufWriter::new(
        fs::File::create(out_dir.join("index.bin")).map_err(|e| e.to_string())?,
    );
    let mut doc_id_writer = match &doc_id_out {
        Some(path) => Some(BufWriter::new(
            fs::File::create(path).map_err(|e| format!("{path}: {e}"))?,
        )),
        None => None,
    };
    let mut unique_docs: u64 = 0;
    let mut removed_docs: u64 = 0;
    let mut removed_tokens: u64 = 0;
    let mut excluded_docs: u64 = 0;
    let mut total_docs: u64 = 0;
    let mut total_tokens: u64 = 0;

    for (shard_id, path) in files.iter().enumerate() {
        let shard = BtokMap::open(path)?;
        let tokens = shard.tokens();
        let spans = shard.document_spans()?;
        let skip = excluded.get(&shards[shard_id]);
        let mut idx = 0;
        while idx < spans.len() {
            let group = &spans[idx..(idx + SKETCH_BATCH).min(spans.len())];
            let hashes: Vec<u128> = group
                .par_iter()
                .map(|&(start, end)| fnv128(&tokens[start..end]))
                .collect();
            for (offset, h) in hashes.into_iter().enumerate() {
                let local = (idx + offset) as u32;
                let (start, end) = group[offset];
                let len = (end - start) as u32;
                total_docs += 1;
                total_tokens += len as u64;
                if skip.is_some_and(|s| s.contains(&local)) {
                    excluded_docs += 1;
                    continue;
                }
                if seen.insert(h) {
                    for v in [shard_id as u32, start as u32, len] {
                        index_writer.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())?;
                    }
                    if let Some(w) = doc_id_writer.as_mut() {
                        let doc_id = (total_docs - 1) as u32;
                        w.write_all(&doc_id.to_le_bytes()).map_err(|e| e.to_string())?;
                    }
                    unique_docs += 1;
                } else {
                    removed_docs += 1;
                    removed_tokens += len as u64;
                }
            }
            idx += group.len();
        }
    }
    index_writer.flush().map_err(|e| e.to_string())?;
    if let Some(mut w) = doc_id_writer {
        w.flush().map_err(|e| e.to_string())?;
    }

    let manifest = serde_json::json!({
        "schema": "bozkurt.dedup.index/1",
        "master": corpus_dir,
        "record_layout": "shard_id u32 LE, start u32 LE, len u32 LE",
        "rule": "ilk gorulen dokuman tekil; 128-bit FNV-1a (token u16 LE baytlari)",
        "exclude_positions_applied": !excluded.is_empty(),
        "shards": shards,
        "total_documents": total_docs,
        "total_tokens": total_tokens,
        "excluded_documents": excluded_docs,
        "documents": unique_docs,
        "removed_documents": removed_docs,
        "removed_tokens": removed_tokens,
        "index_file": "index.bin",
        "partition_check": {
            "total_minus_excluded": total_docs - excluded_docs,
            "equals_unique_plus_removed": (total_docs - excluded_docs) == unique_docs + removed_docs,
        },
    });
    fs::write(
        out_dir.join("index_manifest.json"),
        serde_json::to_string_pretty(&manifest).unwrap(),
    )
    .map_err(|e| e.to_string())?;
    println!(
        "toplam {} dokuman / {} token | holdout dislanan {} | tekil {} | kopya {} ({} token)",
        total_docs, total_tokens, excluded_docs, unique_docs, removed_docs, removed_tokens
    );
    println!("indeks: {}", out_dir.join("index.bin").display());
    Ok(())
}
