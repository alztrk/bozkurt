//! Staging metnini nihai vocab ile streaming tokenize eder ve ana corpus
//! train hash kumesi (holdout bandi haric) ile holdout hash kumesine karsi
//! karsilastirir. Fiziksel BTID/metin kopyasi olusturmaz: yalnizca tutulacak
//! kayitlarin (file_id, record_no) listesini ve bir manifest yazar.
//!
//! Kullanım:
//!   staging_keep --vocab <vocab> --main-index <dedup_dizini> \
//!       --holdout <btid_dizini> --staging <dizin>... --out-dir <dizin> \
//!       [--workers N] [--include-eval] [--batch N] [--max-files N]
//!
//! Alternatif olarak --main <btid_dizini> (holdout bandi taramasi ile) verilebilir.
//!
//! Karar sirasi: ana corpus train -> holdout -> staging ici kopya -> tut.
//! Kategoriler ayriktir: bir kayit yalnizca ilk uyan kategoriye girer.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use bozkurt_tools::btid::BtokMap;
use bozkurt_tools::dedup::doc_hash;
use bozkurt_tools::{collect_btok_files, hash_permille, read_vocab, split_records, vocab_fingerprint};

#[derive(Default, Clone, Copy)]
struct Counts {
    docs: u64,
    tokens: u64,
    kept: u64,
    kept_tokens: u64,
    dup_main: u64,
    dup_main_tokens: u64,
    dup_holdout: u64,
    dup_holdout_tokens: u64,
    dup_staging: u64,
    dup_staging_tokens: u64,
    invalid_utf8: u64,
}

impl Counts {
    fn add(&mut self, other: &Counts) {
        self.docs += other.docs;
        self.tokens += other.tokens;
        self.kept += other.kept;
        self.kept_tokens += other.kept_tokens;
        self.dup_main += other.dup_main;
        self.dup_main_tokens += other.dup_main_tokens;
        self.dup_holdout += other.dup_holdout;
        self.dup_holdout_tokens += other.dup_holdout_tokens;
        self.dup_staging += other.dup_staging;
        self.dup_staging_tokens += other.dup_staging_tokens;
        self.invalid_utf8 += other.invalid_utf8;
    }
}

struct FileEntry {
    root: usize,
    path: PathBuf,
    rel: String,
    lang: String,
    category: String,
    eval: bool,
}

/// Staging agacini gezer: yalnizca text/eval_text/eval kollarindaki .bin/.txt.
fn walk_staging(
    root: &Path,
    root_id: usize,
    include_eval: bool,
    out: &mut Vec<FileEntry>,
) -> Result<(), String> {
    let mut stack = vec![root.to_path_buf()];
    while let Some(current) = stack.pop() {
        for entry in fs::read_dir(&current).map_err(|e| format!("{}: {e}", current.display()))? {
            let path = entry.map_err(|e| e.to_string())?.path();
            if path.is_dir() {
                stack.push(path);
                continue;
            }
            let ext_ok = path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("bin") || e.eq_ignore_ascii_case("txt"));
            if !ext_ok {
                continue;
            }
            let rel = path
                .strip_prefix(root)
                .unwrap_or(&path)
                .to_string_lossy()
                .replace('\\', "/");
            let parts: Vec<&str> = rel.split('/').collect();
            let marker = parts.iter().position(|p| matches!(*p, "text" | "eval_text" | "eval"));
            let Some(marker) = marker else { continue };
            let eval = parts[marker] != "text";
            if eval && !include_eval {
                continue;
            }
            let lang = parts.get(marker + 1).copied().unwrap_or("und").to_string();
            let category = parts.get(marker + 2).copied().unwrap_or("general").to_string();
            out.push(FileEntry { root: root_id, path, rel, lang, category, eval });
        }
    }
    Ok(())
}

/// Bir dosyadaki kayitlari gezer. Kayit numarasi 0 tabanlidir ve fiziksel
/// kayit sirasini izler (gecersiz UTF-8 kayitlar da numara tuketir).
fn for_each_record(
    path: &Path,
    mut f: impl FnMut(u32, Option<&str>) -> Result<(), String>,
) -> Result<(), String> {
    if path.extension().and_then(|e| e.to_str()) == Some("bin") {
        let data = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut pos = 0usize;
        let mut no: u32 = 0;
        while pos + 4 <= data.len() {
            let len = u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
            pos += 4;
            if pos + len > data.len() {
                return Err(format!("{}: kesik kayit (no {no})", path.display()));
            }
            let slice = &data[pos..pos + len];
            pos += len;
            match std::str::from_utf8(slice) {
                Ok(text) => f(no, Some(text))?,
                Err(_) => f(no, None)?,
            }
            no = no.checked_add(1).ok_or("kayit numarasi tasdi")?;
        }
        if pos != data.len() {
            return Err(format!("{}: sonunda artik bayt var", path.display()));
        }
    } else {
        let text = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        for (no, record) in split_records(&text).into_iter().enumerate() {
            f(no as u32, Some(&record))?;
        }
    }
    Ok(())
}

/// Ana corpus train hash kumesi: mevcut mantiksal indeksten (holdout haric).
fn main_set_from_index(
    index_dir: &Path,
) -> Result<(HashSet<u128>, u64, usize), String> {
    let manifest_text = fs::read_to_string(index_dir.join("index_manifest.json"))
        .map_err(|e| format!("index_manifest.json: {e}"))?;
    let manifest: serde_json::Value =
        serde_json::from_str(&manifest_text).map_err(|e| format!("index manifest JSON: {e}"))?;
    let root = PathBuf::from(
        manifest["master"].as_str().ok_or("manifest: master yok")?,
    );
    let shards: Vec<String> = manifest["shards"]
        .as_array()
        .ok_or("manifest: shards yok")?
        .iter()
        .filter_map(|v| v.as_str().map(str::to_string))
        .collect();
    let index_file = manifest["index_file"].as_str().unwrap_or("index.bin");
    let data = fs::read(index_dir.join(index_file)).map_err(|e| format!("index.bin: {e}"))?;
    if data.len() % 12 != 0 {
        return Err("index.bin 12 baytlik kayitlara bolunmuyor".into());
    }
    let mut set: HashSet<u128> = HashSet::with_capacity(data.len() / 12);
    let mut tokens = 0u64;
    // Indeks shard sirali yazilir; yine de shard degisimini akisli ele aliyoruz.
    let mut current: Option<u32> = None;
    let mut shard: Option<BtokMap> = None;
    let mut entries: Vec<(u32, u32)> = Vec::new();
    let flush = |shard: &Option<BtokMap>,
                 entries: &mut Vec<(u32, u32)>,
                 set: &mut HashSet<u128>,
                 tokens: &mut u64|
     -> Result<(), String> {
        let Some(map) = shard else { return Ok(()) };
        let all = map.tokens();
        for &(start, len) in entries.iter() {
            let end = start as usize + len as usize;
            if end > all.len() {
                return Err(format!("indeks araligi shard disinda: {start}+{len}"));
            }
            set.insert(doc_hash(&all[start as usize..end]));
            *tokens += len as u64;
        }
        entries.clear();
        Ok(())
    };
    let total_entries = data.len() / 12;
    for (entry_no, chunk) in data.chunks_exact(12).enumerate() {
        if entry_no % 5_000_000 == 0 {
            eprintln!(
                "  indeks: {entry_no}/{total_entries} kayit, {} tekil hash, {} shard",
                set.len(),
                current.map(|c| c as usize + 1).unwrap_or(0)
            );
        }
        let shard_id = u32::from_le_bytes(chunk[0..4].try_into().unwrap());
        let start = u32::from_le_bytes(chunk[4..8].try_into().unwrap());
        let len = u32::from_le_bytes(chunk[8..12].try_into().unwrap());
        if current != Some(shard_id) {
            flush(&shard, &mut entries, &mut set, &mut tokens)?;
            let name = shards
                .get(shard_id as usize)
                .ok_or_else(|| format!("shard_id {shard_id} manifest disinda"))?;
            shard = Some(BtokMap::open(&root.join(name))?);
            current = Some(shard_id);
        }
        entries.push((start, len));
    }
    flush(&shard, &mut entries, &mut set, &mut tokens)?;
    Ok((set, tokens, shards.len()))
}

/// Ana corpusu dogrudan tarayarak train hash kumesi (holdout bandi haric).
fn main_set_from_scan(
    root: &Path,
    seed: u64,
) -> Result<(HashSet<u128>, u64, u64, u64), String> {
    let mut set: HashSet<u128> = HashSet::new();
    let mut tokens = 0u64;
    let mut unique_tokens = 0u64;
    let mut holdout_tokens = 0u64;
    for path in collect_btok_files(root)? {
        let shard = BtokMap::open(&path)?;
        let all = shard.tokens();
        let rel = path.strip_prefix(root).unwrap_or(&path);
        let parts: Vec<String> = rel
            .components()
            .map(|c| c.as_os_str().to_string_lossy().into_owned())
            .collect();
        let (lang, cat) = if parts.len() >= 3 {
            (parts[0].clone(), parts[1].clone())
        } else {
            ("und".to_string(), "general".to_string())
        };
        let salt = format!("{seed}:{lang}/{cat}");
        for (start, end) in shard.document_spans()? {
            tokens += (end - start) as u64;
            if (hash_permille(&all[start..end], &salt) as f64 / 10000.0) < 0.05 {
                holdout_tokens += (end - start) as u64;
                continue;
            }
            if set.insert(doc_hash(&all[start..end])) {
                unique_tokens += (end - start) as u64;
            }
        }
    }
    Ok((set, tokens, unique_tokens, holdout_tokens))
}

fn holdout_set(root: &Path) -> Result<HashSet<u128>, String> {
    let mut set = HashSet::new();
    for path in collect_btok_files(root)? {
        let shard = BtokMap::open(&path)?;
        let all = shard.tokens();
        for (start, end) in shard.document_spans()? {
            set.insert(doc_hash(&all[start..end]));
        }
    }
    Ok(set)
}

fn group(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    out
}

fn get(args: &[String], flag: &str) -> Option<String> {
    args.iter()
        .position(|a| a == flag)
        .map(|i| args[i + 1].clone())
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let vocab_path = get(&args, "--vocab").ok_or("--vocab gerekli")?;
    let out_dir = PathBuf::from(get(&args, "--out-dir").ok_or("--out-dir gerekli")?);
    let workers: usize = get(&args, "--workers")
        .and_then(|s| s.parse().ok())
        .unwrap_or(8)
        .max(1);
    let batch: usize = get(&args, "--batch")
        .and_then(|s| s.parse().ok())
        .unwrap_or(64)
        .max(1);
    let max_files: Option<usize> = get(&args, "--max-files").and_then(|s| s.parse().ok());
    let include_eval = args.iter().any(|a| a == "--include-eval");
    let seed: u64 = get(&args, "--seed")
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);

    let main_index = get(&args, "--main-index");
    let main_dir = get(&args, "--main");
    if main_index.is_none() && main_dir.is_none() {
        return Err("--main-index ya da --main gerekli".into());
    }
    let holdout_dir = get(&args, "--holdout");

    let mut staging: Vec<PathBuf> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--staging" {
            i += 1;
            while i < args.len() && !args[i].starts_with("--") {
                staging.push(PathBuf::from(&args[i]));
                i += 1;
            }
        } else {
            i += 1;
        }
    }
    if staging.is_empty() {
        return Err("--staging en az bir dizin gerekli".into());
    }
    staging.sort();
    staging.dedup();

    let vocab = read_vocab(Path::new(&vocab_path))?;
    let fingerprint = vocab_fingerprint(Path::new(&vocab_path))?;

    // 1) Ana corpus train hash kumesi.
    let (main_set, main_tokens, main_unique_tokens, main_holdout_tokens) =
        if let Some(index_dir) = &main_index {
            let (set, unique_tokens, shard_count) = main_set_from_index(Path::new(index_dir))?;
            println!(
                "ana corpus indeksi: {} tekil dokuman, {} tekil token, {} shard",
                group(set.len() as u64),
                group(unique_tokens),
                shard_count
            );
            (set, 0u64, unique_tokens, 0u64)
        } else {
            let (set, tokens, unique_tokens, holdout_tokens) =
                main_set_from_scan(Path::new(main_dir.as_ref().unwrap()), seed)?;
            println!(
                "ana corpus taramasi: {} tekil dokuman, {} tekil token / {} toplam (holdout {})",
                group(set.len() as u64),
                group(unique_tokens),
                group(tokens),
                group(holdout_tokens)
            );
            (set, tokens, unique_tokens, holdout_tokens)
        };

    // 2) Holdout hash kumesi.
    let holdout = match &holdout_dir {
        Some(dir) => {
            let set = holdout_set(Path::new(dir))?;
            println!("holdout: {} tekil dokuman", group(set.len() as u64));
            set
        }
        None => HashSet::new(),
    };

    // 3) Staging dosya listesi.
    let mut files: Vec<FileEntry> = Vec::new();
    for (root_id, root) in staging.iter().enumerate() {
        walk_staging(root, root_id, include_eval, &mut files)?;
    }
    files.sort_by(|a, b| (a.root, &a.rel).cmp(&(b.root, &b.rel)));
    if let Some(limit) = max_files {
        files.truncate(limit);
    }
    println!("staging dosyasi: {}", files.len());

    fs::create_dir_all(&out_dir).map_err(|e| e.to_string())?;
    let keep_path = out_dir.join("staging_keep.bin");
    let mut keep_out = BufWriter::with_capacity(
        1 << 20,
        fs::File::create(&keep_path).map_err(|e| format!("{}: {e}", keep_path.display()))?,
    );

    let mut seen: HashSet<u128> = HashSet::new();
    let mut total = Counts::default();
    let mut by_lang: HashMap<String, Counts> = HashMap::new();
    let mut by_collection: HashMap<String, Counts> = HashMap::new();
    let mut file_rows: Vec<serde_json::Value> = Vec::with_capacity(files.len());

    let mut offset = 0usize;
    while offset < files.len() {
        let end = (offset + batch).min(files.len());
        let chunk = &files[offset..end];
        let next = AtomicUsize::new(0);
        let vocab_ref = &vocab;
        let chunk_ref = chunk;
        let results: Vec<(usize, Vec<u128>, Vec<u32>, Vec<u8>)> =
            std::thread::scope(|scope| {
                let mut handles = Vec::new();
                for _ in 0..workers.min(chunk_ref.len()) {
                    let next = &next;
                    handles.push(scope.spawn(move || -> Result<Vec<(usize, Vec<u128>, Vec<u32>, Vec<u8>)>, String> {
                        let mut local_out = Vec::new();
                        loop {
                            let local = next.fetch_add(1, Ordering::SeqCst);
                            if local >= chunk_ref.len() {
                                break;
                            }
                            let entry = &chunk_ref[local];
                            let mut hashes: Vec<u128> = Vec::new();
                            let mut lens: Vec<u32> = Vec::new();
                            let mut valid: Vec<u8> = Vec::new();
                            let mut tokbuf: Vec<u16> = Vec::new();
                            for_each_record(&entry.path, |_no, text| {
                                match text {
                                    Some(text) => {
                                        tokbuf.clear();
                                        vocab_ref.encode_document_into(text, &mut tokbuf);
                                        hashes.push(doc_hash(&tokbuf));
                                        lens.push(tokbuf.len() as u32);
                                        valid.push(1);
                                    }
                                    None => {
                                        hashes.push(0);
                                        lens.push(0);
                                        valid.push(0);
                                    }
                                }
                                Ok(())
                            })?;
                            local_out.push((local, hashes, lens, valid));
                        }
                        Ok(local_out)
                    }));
                }
                let mut slots: Vec<Option<(usize, Vec<u128>, Vec<u32>, Vec<u8>)>> =
                    (0..chunk_ref.len()).map(|_| None).collect();
                for handle in handles {
                    match handle.join() {
                        Ok(Ok(partial)) => {
                            for (local, hashes, lens, valid) in partial {
                                slots[local] = Some((local, hashes, lens, valid));
                            }
                        }
                        Ok(Err(message)) => return Err(message),
                        Err(_) => return Err("is parcacigi panikledi".to_string()),
                    }
                }
                Ok(slots
                    .into_iter()
                    .map(|s| s.ok_or_else(|| "eksik sonuc".to_string()))
                    .collect::<Result<Vec<_>, String>>()?)
            })?;

        // Deterministik karar: dosya sirasi, kayit sirasi.
        for (local, hashes, lens, valid) in results {
            let file_id = (offset + local) as u32;
            let entry = &chunk[local];
            let mut counts = Counts::default();
            let collection = staging[entry.root]
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| "unknown".to_string());
            for (record_no, ((hash, len), valid)) in
                hashes.into_iter().zip(lens).zip(valid).enumerate()
            {
                if valid == 0 {
                    counts.invalid_utf8 += 1;
                    continue;
                }
                let len = len as u64;
                counts.docs += 1;
                counts.tokens += len;
                if main_set.contains(&hash) {
                    counts.dup_main += 1;
                    counts.dup_main_tokens += len;
                } else if holdout.contains(&hash) {
                    counts.dup_holdout += 1;
                    counts.dup_holdout_tokens += len;
                } else if !seen.insert(hash) {
                    counts.dup_staging += 1;
                    counts.dup_staging_tokens += len;
                } else {
                    counts.kept += 1;
                    counts.kept_tokens += len;
                    keep_out
                        .write_all(&file_id.to_le_bytes())
                        .and_then(|_| keep_out.write_all(&(record_no as u32).to_le_bytes()))
                        .map_err(|e| format!("keep-list yazilamadi: {e}"))?;
                }
            }
            total.add(&counts);
            by_lang.entry(entry.lang.clone()).or_default().add(&counts);
            by_collection.entry(collection.clone()).or_default().add(&counts);
            file_rows.push(serde_json::json!({
                "id": file_id,
                "root": staging[entry.root].to_string_lossy(),
                "path": entry.rel,
                "lang": entry.lang,
                "category": entry.category,
                "eval": entry.eval,
                "docs": counts.docs,
                "tokens": counts.tokens,
                "kept": counts.kept,
                "kept_tokens": counts.kept_tokens,
                "dup_main": counts.dup_main,
                "dup_main_tokens": counts.dup_main_tokens,
                "dup_holdout": counts.dup_holdout,
                "dup_holdout_tokens": counts.dup_holdout_tokens,
                "dup_staging": counts.dup_staging,
                "dup_staging_tokens": counts.dup_staging_tokens,
                "invalid_utf8": counts.invalid_utf8,
            }));
        }
        offset = end;
        println!(
            "  {}/{} dosya | tutulan {} kayit {} token",
            offset,
            files.len(),
            group(total.kept),
            group(total.kept_tokens)
        );
    }
    keep_out.flush().map_err(|e| e.to_string())?;

    let to_json = |c: &Counts| {
        serde_json::json!({
            "docs": c.docs, "tokens": c.tokens,
            "kept": c.kept, "kept_tokens": c.kept_tokens,
            "dup_main": c.dup_main, "dup_main_tokens": c.dup_main_tokens,
            "dup_holdout": c.dup_holdout, "dup_holdout_tokens": c.dup_holdout_tokens,
            "dup_staging": c.dup_staging, "dup_staging_tokens": c.dup_staging_tokens,
            "invalid_utf8": c.invalid_utf8,
        })
    };
    let by_lang_json: serde_json::Map<String, serde_json::Value> = {
        let mut map = serde_json::Map::new();
        let mut keys: Vec<&String> = by_lang.keys().collect();
        keys.sort();
        for k in keys {
            map.insert(k.clone(), to_json(&by_lang[k]));
        }
        map
    };
    let by_collection_json: serde_json::Map<String, serde_json::Value> = {
        let mut map = serde_json::Map::new();
        let mut keys: Vec<&String> = by_collection.keys().collect();
        keys.sort();
        for k in keys {
            map.insert(k.clone(), to_json(&by_collection[k]));
        }
        map
    };
    let manifest = serde_json::json!({
        "schema": "bozkurt.staging_keep/1",
        "vocab": vocab_path,
        "vocab_size": vocab.total_size(),
        "vocab_fingerprint": fingerprint,
        "hash": "128-bit iki bagimsiz FNV-1a (bozkurt_tools::dedup::doc_hash)",
        "record_numbering": "file icinde 0 tabanli fiziksel kayit numarasi",
        "keep_list": {
            "file": "staging_keep.bin",
            "record_layout": "file_id u32 LE, record_no u32 LE",
            "file_id_note": "files[] dizisindeki id",
        },
        "sources": {
            "main_index": main_index,
            "main_dir": main_dir,
            "main_tokens": main_tokens,
            "main_unique_tokens": main_unique_tokens,
            "main_holdout_tokens": main_holdout_tokens,
            "holdout": holdout_dir,
            "holdout_unique_docs": holdout.len() as u64,
            "staging_roots": staging.iter().map(|p| p.to_string_lossy()).collect::<Vec<_>>(),
            "include_eval": include_eval,
        },
        "decision_order": ["main_train", "holdout", "staging_seen", "keep"],
        "totals": to_json(&total),
        "by_lang": by_lang_json,
        "by_collection": by_collection_json,
        "files": file_rows,
    });
    let manifest_path = out_dir.join("staging_keep_manifest.json");
    let tmp = manifest_path.with_extension("json.tmp");
    fs::write(
        &tmp,
        serde_json::to_string_pretty(&manifest).map_err(|e| e.to_string())?,
    )
    .map_err(|e| format!("{}: {e}", tmp.display()))?;
    fs::rename(&tmp, &manifest_path).map_err(|e| e.to_string())?;

    println!(
        "TOPLAM: {} kayit {} token | tutulan {} kayit {} token | ana {} | holdout {} | staging-ici {}",
        group(total.docs),
        group(total.tokens),
        group(total.kept),
        group(total.kept_tokens),
        group(total.dup_main),
        group(total.dup_holdout),
        group(total.dup_staging)
    );
    println!(
        "kategoriler ayrik: {} (toplam) = {} (tutulan) + {} (ana) + {} (holdout) + {} (staging-ici)",
        group(total.tokens),
        group(total.kept_tokens),
        group(total.dup_main_tokens),
        group(total.dup_holdout_tokens),
        group(total.dup_staging_tokens)
    );
    println!("cikti: {}", out_dir.display());
    Ok(())
}
