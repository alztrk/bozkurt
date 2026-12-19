//! BTID uzerinde exact dedup istatistigi ve mantiksal tekil indeks.
//!
//! Her dokuman (BOS..EOS) 128-bit hash'e indirgenir (iki bagimsiz FNV-1a
//! varyanti; 62M dokumanda cakisma olasiligi ihmal edilebilir). Ayni hash'in
//! ilk goruldugu aralik "tekil" sayilir; istege bagli olarak mantiksal egitim
//! indeksine (shard_id, start, len) yazilir. Fiziksel kopya olusturmaz.
//!
//! Kullanim:
//!   dedup_stats <btid_dizini> [--index <cikti_dizini>]

use std::collections::HashMap;
use std::fs;
use std::io::{BufWriter, Write};
use std::path::PathBuf;

use bozkurt_tools::btid::BtokMap;
use bozkurt_tools::{collect_btok_files, hash_permille};

fn doc_hash(tokens: &[u16]) -> u128 {
    // Iki farkli offset basisli FNV-1a 64 -> 128-bit.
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

fn group(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    out
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        return Err("kullanim: dedup_stats <btid_dizini> [--index <cikti_dizini>]".into());
    }
    let root = PathBuf::from(&args[0]);
    let exclude_holdout = args.iter().any(|a| a == "--exclude-holdout");
    let seed: u64 = args.iter().position(|a| a == "--seed")
        .and_then(|i| args.get(i + 1)).and_then(|s| s.parse().ok()).unwrap_or(0);
    let index_dir = args.iter().position(|a| a == "--index")
        .map(|i| PathBuf::from(&args[i + 1]));
    let files = collect_btok_files(&root)?;
    if files.is_empty() {
        return Err("btok yok".into());
    }
    let mut seen: HashMap<u128, u32> = HashMap::new();
    let mut index_writer = match &index_dir {
        Some(dir) => {
            fs::create_dir_all(dir).map_err(|e| e.to_string())?;
            Some(BufWriter::new(fs::File::create(dir.join("index.bin")).map_err(|e| e.to_string())?))
        }
        None => None,
    };
    let mut kept_index: Vec<(u32, u32, u32)> = Vec::new();
    let (mut total_docs, mut total_tokens, mut unique_tokens) = (0u64, 0u64, 0u64);
    let mut holdout_skipped = 0u64;
    let mut per_lang: HashMap<String, (u64, u64)> = HashMap::new();
    let (mut vocab_size, mut fingerprint) = (0usize, 0u64);
    for (shard_id, path) in files.iter().enumerate() {
        let shard = BtokMap::open(path)?;
        if vocab_size == 0 {
            vocab_size = shard.vocab_size();
            fingerprint = shard.fingerprint();
        }
        let rel = path.strip_prefix(&root).unwrap_or(path);
        let parts: Vec<String> = rel.components()
            .map(|c| c.as_os_str().to_string_lossy().into_owned()).collect();
        let lang = if parts.len() >= 3 { parts[0].clone() } else { "und".to_string() };
        let tokens = shard.tokens();
        let cat = if parts.len() >= 3 { parts[1].clone() } else { "general".to_string() };
        let salt = format!("{seed}:{lang}/{cat}");
        for (start, end) in shard.document_spans()? {
            if exclude_holdout
                && (hash_permille(&tokens[start..end], &salt) as f64 / 10000.0) < 0.05
            {
                holdout_skipped += 1;
                continue;
            }
            let len = (end - start) as u32;
            total_docs += 1;
            total_tokens += len as u64;
            let h = doc_hash(&tokens[start..end]);
            match seen.get(&h) {
                Some(_) => {}
                None => {
                    seen.insert(h, len);
                    unique_tokens += len as u64;
                    let entry = per_lang.entry(lang.clone()).or_insert((0, 0));
                    entry.0 += 1;
                    entry.1 += len as u64;
                    if index_writer.is_some() {
                        kept_index.push((shard_id as u32, start as u32, len));
                    }
                }
            }
        }
    }
    let unique_docs = seen.len() as u64;
    let dup_docs = total_docs - unique_docs;
    let dup_tokens = total_tokens - unique_tokens;
    if exclude_holdout {
        println!("holdout haric tutuldu: {holdout_skipped} dokuman");
    }
    println!("dokuman: toplam {} | tekil {} | yinelenen {}",
             group(total_docs), group(unique_docs), group(dup_docs));
    println!("token: toplam {} | tekil {} | yinelenen {} ({:.2}%)",
             group(total_tokens), group(unique_tokens), group(dup_tokens),
             100.0 * dup_tokens as f64 / total_tokens.max(1) as f64);
    println!("dil bazinda tekil (dokuman, token): {per_lang:?}");
    if let Some(mut writer) = index_writer.take() {
        for (shard, start, len) in &kept_index {
            writer.write_all(&shard.to_le_bytes()).map_err(|e| e.to_string())?;
            writer.write_all(&start.to_le_bytes()).map_err(|e| e.to_string())?;
            writer.write_all(&len.to_le_bytes()).map_err(|e| e.to_string())?;
        }
        writer.flush().map_err(|e| e.to_string())?;
        let shard_names: Vec<String> = files.iter()
            .map(|p| p.strip_prefix(&root).unwrap_or(p).to_string_lossy().replace('\\', "/"))
            .collect();
        let manifest = serde_json::json!({
            "schema": "bozkurt.dedup.index/1",
            "master": root.to_string_lossy(),
            "rule": "ilk gorulen dokuman tekil; 128-bit FNV tabanli hash",
            "documents": kept_index.len(),
            "tokens": unique_tokens,
            "removed_documents": dup_docs,
            "removed_tokens": dup_tokens,
            "vocab_size": vocab_size,
            "vocab_fingerprint": fingerprint,
            "shards": shard_names,
            "record_layout": "shard_id u32 LE, start u32 LE, len u32 LE",
            "index_file": "index.bin",
        });
        let dir = index_dir.unwrap();
        fs::write(dir.join("index_manifest.json"),
                  serde_json::to_string_pretty(&manifest).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
        println!("mantiksal indeks: {} dokuman, {} token -> {}",
                 kept_index.len(), unique_tokens, dir.display());
    }
    Ok(())
}


