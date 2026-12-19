//! Global exact dedup: ana BTID corpus'un token-hash kumesi ile staging
//! metnini streaming tokenize ederek karsilastirir. Fiziksel BTID kopyasi
//! olusturmaz.
//!
//! Kullanim:
//!   global_dedup --main <btid_dizini> --vocab <vocab> --staging <dizin>... \
//!       [--workers N] [--include-eval] [--out <json>]

use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use bozkurt_tools::btid::BtokMap;
use bozkurt_tools::dedup::doc_hash;
use bozkurt_tools::{collect_btok_files, hash_permille, read_vocab, split_records};

#[derive(Default, Clone, Copy)]
struct Stats {
    docs: u64,
    tokens: u64,
    dup_main_docs: u64,
    dup_main_tokens: u64,
    dup_holdout_docs: u64,
    dup_holdout_tokens: u64,
    dup_staging_docs: u64,
    dup_staging_tokens: u64,
}

fn get_value(args: &[String], flag: &str) -> Option<String> {
    args.iter().position(|a| a == flag).map(|i| args[i + 1].clone())
}

fn walk_data(dir: &Path, include_eval: bool, out: &mut Vec<PathBuf>) -> Result<(), String> {
    for entry in fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))? {
        let path = entry.map_err(|e| e.to_string())?.path();
        if path.is_dir() {
            if path.file_name().map(|n| n == "eval_text").unwrap_or(false) && !include_eval {
                continue;
            }
            walk_data(&path, include_eval, out)?;
        } else if matches!(path.extension().and_then(|e| e.to_str()), Some("bin") | Some("txt")) {
            let parts: Vec<String> = path.components()
                .map(|c| c.as_os_str().to_string_lossy().into_owned()).collect();
            if parts.iter().any(|p| p == "text" || p == "eval_text" || p == "eval") {
                out.push(path);
            }
        }
    }
    Ok(())
}

fn lang_of(path: &Path) -> String {
    let parts: Vec<String> = path.components()
        .map(|c| c.as_os_str().to_string_lossy().into_owned()).collect();
    for marker in ["text", "eval_text", "eval"] {
        if let Some(i) = parts.iter().position(|p| p == marker) {
            if i + 1 < parts.len() {
                return parts[i + 1].clone();
            }
        }
    }
    "und".to_string()
}

/// Bir dosyadaki kayitlari (metin) gezer: .bin uzunluk-onekli, .txt bos satir ayrik.
fn for_each_record(path: &Path, mut f: impl FnMut(&str) -> Result<(), String>) -> Result<(), String> {
    if path.extension().and_then(|e| e.to_str()) == Some("bin") {
        let data = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut pos = 0usize;
        while pos + 4 <= data.len() {
            let len = u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
            pos += 4;
            if pos + len > data.len() {
                return Err(format!("{}: kesik kayit", path.display()));
            }
            let text = std::str::from_utf8(&data[pos..pos + len]).map_err(|e| e.to_string())?;
            pos += len;
            f(text)?;
        }
    } else {
        let text = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        for record in split_records(&text) {
            f(&record)?;
        }
    }
    Ok(())
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let get = |flag: &str| args.iter().position(|a| a == flag).map(|i| args[i + 1].clone());
    let main_dir = get("--main").ok_or("--main gerekli")?;
    let vocab_path = get("--vocab").ok_or("--vocab gerekli")?;
    let workers: usize = get("--workers").and_then(|s| s.parse().ok()).unwrap_or(8);
    let include_eval = args.iter().any(|a| a == "--include-eval");
    let out_json = get("--out");
    let staging: Vec<PathBuf> = {
        let mut dirs = Vec::new();
        let mut i = 0;
        while i < args.len() {
            if args[i] == "--staging" {
                i += 1;
                while i < args.len() && !args[i].starts_with("--") {
                    dirs.push(PathBuf::from(&args[i]));
                    i += 1;
                }
            } else {
                i += 1;
            }
        }
        dirs
    };
    if staging.is_empty() {
        return Err("--staging en az bir dizin gerekli".into());
    }

    // 1) Ana corpus hash kumesi.
    let exclude_holdout = args.iter().any(|a| a == "--exclude-holdout");
    let seed: u64 = get_value(&args, "--seed").and_then(|s| s.parse().ok()).unwrap_or(0);
    let holdout_dir = get_value(&args, "--holdout");
    let mut main_set: HashSet<u128> = HashSet::new();
    let mut main_tokens = 0u64;
    let mut main_unique_tokens = 0u64;
    let mut main_holdout_docs = 0u64;
    let mut main_holdout_tokens = 0u64;
    let main_root = Path::new(&main_dir);
    for path in collect_btok_files(main_root)? {
        let shard = BtokMap::open(&path)?;
        let tokens = shard.tokens();
        let rel = path.strip_prefix(main_root).unwrap_or(&path);
        let parts: Vec<String> = rel.components()
            .map(|c| c.as_os_str().to_string_lossy().into_owned()).collect();
        let (lang, cat) = if parts.len() >= 3 {
            (parts[0].clone(), parts[1].clone())
        } else {
            ("und".to_string(), "general".to_string())
        };
        let salt = format!("{seed}:{lang}/{cat}");
        for (start, end) in shard.document_spans()? {
            main_tokens += (end - start) as u64;
            if exclude_holdout
                && (hash_permille(&tokens[start..end], &salt) as f64 / 10000.0) < 0.05
            {
                main_holdout_docs += 1;
                main_holdout_tokens += (end - start) as u64;
                continue;
            }
            if main_set.insert(doc_hash(&tokens[start..end])) {
                main_unique_tokens += (end - start) as u64;
            }
        }
    }
    // Holdout kumesi (varsa): staging'in holdout ile kesisimini ayri say.
    let mut holdout_set: HashSet<u128> = HashSet::new();
    if let Some(dir) = &holdout_dir {
        for path in collect_btok_files(Path::new(dir))? {
            let shard = BtokMap::open(&path)?;
            let tokens = shard.tokens();
            for (start, end) in shard.document_spans()? {
                holdout_set.insert(doc_hash(&tokens[start..end]));
            }
        }
        println!("holdout: {} tekil dokuman", holdout_set.len());
    }
    let main_unique = main_set.len();
    println!("ana corpus: {main_unique} tekil dokuman, {main_unique_tokens} tekil token (toplam {main_tokens}) \\
              (tahmini RAM {} MB)", main_unique * 48 / 1_000_000);

    let vocab = read_vocab(Path::new(&vocab_path))?;
    let mut files = Vec::new();
    for dir in &staging {
        walk_data(dir, include_eval, &mut files)?;
    }
    files.sort();
    println!("staging dosyasi: {}", files.len());

    let next = AtomicUsize::new(0);
    let results: Mutex<HashMap<String, Stats>> = Mutex::new(HashMap::new());
    let staging_seen: Vec<Mutex<HashSet<u128>>> =
        (0..16).map(|_| Mutex::new(HashSet::new())).collect();
    let set_ref = &main_set;
    let holdout_ref = &holdout_set;
    let staging_ref = &staging_seen;
    let vocab_ref = &vocab;
    std::thread::scope(|scope| -> Result<(), String> {
        let mut handles = Vec::new();
        for _ in 0..workers.max(1) {
            let next = &next;
            let files = &files;
            let results = &results;
            handles.push(scope.spawn(move || -> Result<(), String> {
                let mut local: HashMap<String, Stats> = HashMap::new();
                let mut tokbuf: Vec<u16> = Vec::new();
                loop {
                    let i = next.fetch_add(1, Ordering::SeqCst);
                    if i >= files.len() {
                        break;
                    }
                    let path = &files[i];
                    let lang = lang_of(path);
                    let entry = local.entry(lang).or_default();
                    for_each_record(path, |record| {
                        tokbuf.clear();
                        vocab_ref.encode_document_into(record, &mut tokbuf);
                        let len = tokbuf.len() as u64;
                        entry.docs += 1;
                        entry.tokens += len;
                        let h = doc_hash(&tokbuf);
                        if set_ref.contains(&h) {
                            entry.dup_main_docs += 1;
                            entry.dup_main_tokens += len;
                        } else if holdout_ref.contains(&h) {
                            entry.dup_holdout_docs += 1;
                            entry.dup_holdout_tokens += len;
                        } else {
                            // Staging in kendi icindeki kopyalar: 16 parcali kilit.
                            let shard = &staging_ref[(h % 16) as usize];
                            let mut set = shard.lock().unwrap();
                            if !set.insert(h) {
                                entry.dup_staging_docs += 1;
                                entry.dup_staging_tokens += len;
                            }
                        }
                        Ok(())
                    })?;
                }
                let mut guard = results.lock().unwrap();
                for (lang, stats) in local {
                    let e = guard.entry(lang).or_default();
                    e.docs += stats.docs;
                    e.tokens += stats.tokens;
                    e.dup_main_docs += stats.dup_main_docs;
                    e.dup_main_tokens += stats.dup_main_tokens;
                    e.dup_staging_docs += stats.dup_staging_docs;
                    e.dup_staging_tokens += stats.dup_staging_tokens;
                    e.dup_holdout_docs += stats.dup_holdout_docs;
                    e.dup_holdout_tokens += stats.dup_holdout_tokens;
                }
                Ok(())
            }));
        }
        for handle in handles {
            handle.join().map_err(|_| "is parcacigi panikledi".to_string())??;
        }
        Ok(())
    })?;

    let results = results.into_inner().unwrap();
    let staging_set: HashSet<u128> = staging_seen.into_iter()
        .flat_map(|m| m.into_inner().unwrap()).collect();
    let mut total = Stats::default();
    for (lang, s) in &results {
        println!("{lang}: staging dokuman {} token {} | ana corpus kesisimi {} dokuman {} token | \
                  holdout kesisimi {} dokuman {} token | staging ici kopya {} dokuman {} token",
                 s.docs, s.tokens, s.dup_main_docs, s.dup_main_tokens,
                 s.dup_holdout_docs, s.dup_holdout_tokens,
                 s.dup_staging_docs, s.dup_staging_tokens);
        total.docs += s.docs;
        total.tokens += s.tokens;
        total.dup_main_docs += s.dup_main_docs;
        total.dup_main_tokens += s.dup_main_tokens;
        total.dup_holdout_docs += s.dup_holdout_docs;
        total.dup_holdout_tokens += s.dup_holdout_tokens;
        total.dup_staging_docs += s.dup_staging_docs;
        total.dup_staging_tokens += s.dup_staging_tokens;
    }
    // Ana corpus train kumesi (holdout haric) + staging'de yalniz tek kopya kalanlar.
    let global_unique_tokens = main_unique_tokens
        + (total.tokens - total.dup_main_tokens - total.dup_staging_tokens
           - total.dup_holdout_tokens);
    println!("TOPLAM: staging {} dokuman {} token | ana corpus kesisimi {} dokuman {} token | \
              holdout kesisimi {} dokuman {} token | staging ici kopya {} dokuman {} token | \
              global tekil {} token",
             total.docs, total.tokens, total.dup_main_docs, total.dup_main_tokens,
             total.dup_holdout_docs, total.dup_holdout_tokens,
             total.dup_staging_docs, total.dup_staging_tokens, global_unique_tokens);
    println!("ana corpus: train tekil {} token, holdout {} dokuman {} token",
             main_unique_tokens, main_holdout_docs, main_holdout_tokens);
    println!("staging tekil hash: {}", staging_set.len());
    if let Some(path) = out_json {
        let by_lang: serde_json::Value = serde_json::json!(
            results.iter().map(|(k, v)| (k.clone(), serde_json::json!({
                "docs": v.docs, "tokens": v.tokens,
                "dup_main_docs": v.dup_main_docs, "dup_main_tokens": v.dup_main_tokens,
                "dup_staging_docs": v.dup_staging_docs,
                "dup_staging_tokens": v.dup_staging_tokens,
                "dup_holdout_docs": v.dup_holdout_docs,
                "dup_holdout_tokens": v.dup_holdout_tokens}))).collect::<HashMap<_, _>>());
        let report = serde_json::json!({
            "main_unique_docs": main_unique,
            "main_tokens": main_tokens,
            "main_unique_tokens": main_unique_tokens,
            "main_holdout_docs": main_holdout_docs,
            "main_holdout_tokens": main_holdout_tokens,
            "main_train_unique_tokens": main_unique_tokens,
            "staging_docs": total.docs,
            "staging_tokens": total.tokens,
            "staging_unique_hashes": staging_set.len(),
            "overlap_main_docs": total.dup_main_docs,
            "overlap_main_tokens": total.dup_main_tokens,
            "dup_within_staging_docs": total.dup_staging_docs,
            "dup_within_staging_tokens": total.dup_staging_tokens,
            "overlap_holdout_docs": total.dup_holdout_docs,
            "overlap_holdout_tokens": total.dup_holdout_tokens,
            "global_unique_tokens": global_unique_tokens,
            "global_unique_tokens_note": "main train-only unique + staging unique; holdout ve kopyalar dusuldu, kategoriler birbirini tekrar saymaz",
            "by_lang": by_lang,
            "hash": "128-bit (two independent FNV-1a variants)",
            "tokenizer_fingerprint": bozkurt_tools::vocab_fingerprint(Path::new(&vocab_path))?,
        });
        let mut file = fs::File::create(&path).map_err(|e| e.to_string())?;
        file.write_all(serde_json::to_string_pretty(&report).unwrap().as_bytes())
            .map_err(|e| e.to_string())?;
        println!("rapor: {path}");
    }
    Ok(())
}




