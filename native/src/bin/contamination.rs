//! Benchmark kontaminasyon tarayicisi (token uzayinda).
//!
//! Benchmark metni (uzunluk-onekli .bin) nihai tokenizer ile kodlanir; corpus
//! BTID dokumanlari taranir. Uc kontrol:
//! - exact: dokuman token dizisi birebir ayni (128-bit hash)
//! - normalize-exact: kucuk harf/bosluk normalize edilmis metnin tokenlari ayni
//! - 13-gram: kayan pencere (rolling polynomial hash) ortak parca sayisi;
//!   `--strong` esigini asan dokumanlar isaretlenir
//!
//! Kullanim:
//!   contamination --benchmarks <_text dizini> --corpus <btid dizini>
//!       --vocab <vocab> [--ngram 13] [--strong 10] [--max-docs N] [--out json]

use std::collections::HashMap;
use std::fs;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;

use bozkurt_tools::btid::BtokMap;
use bozkurt_tools::dedup::doc_hash;
use bozkurt_tools::{collect_btok_files, read_vocab};

const BASE: u64 = 1_000_003;

fn parse_bin_records(path: &Path) -> Result<Vec<Vec<u8>>, String> {
    let data = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos + 4 <= data.len() {
        let len = u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;
        if pos + len > data.len() {
            return Err(format!("{}: kesik kayit", path.display()));
        }
        out.push(data[pos..pos + len].to_vec());
        pos += len;
    }
    Ok(out)
}

fn normalize(text: &str) -> String {
    text.to_lowercase().split_whitespace().collect::<Vec<_>>().join(" ")
}

fn shingle_hashes(tokens: &[u16], k: usize) -> Vec<u64> {
    if tokens.len() < k {
        return Vec::new();
    }
    let mut pow = 1u64;
    for _ in 0..k - 1 {
        pow = pow.wrapping_mul(BASE);
    }
    let mut h: u64 = 0;
    for &t in &tokens[..k] {
        h = h.wrapping_mul(BASE).wrapping_add(t as u64);
    }
    let mut out = Vec::with_capacity(tokens.len() - k + 1);
    out.push(h);
    for i in k..tokens.len() {
        h = h.wrapping_sub((tokens[i - k] as u64).wrapping_mul(pow));
        h = h.wrapping_mul(BASE).wrapping_add(tokens[i] as u64);
        out.push(h);
    }
    out
}

#[derive(Default, Clone)]
struct BenchStats {
    exact_docs: u64,
    norm_docs: u64,
    ngram_docs: u64,
    strong_docs: u64,
    strong_tokens: u64,
    ngram_hits: u64,
    max_hits: u64,
    max_coverage: f64,
    max_run: u32,
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let get = |flag: &str| args.iter().position(|a| a == flag).map(|i| args[i + 1].clone());
    let bench_dir = get("--benchmarks").ok_or("--benchmarks gerekli")?;
    let corpus_dir = get("--corpus").ok_or("--corpus gerekli")?;
    let vocab_path = get("--vocab").ok_or("--vocab gerekli")?;
    let k: usize = get("--ngram").and_then(|s| s.parse().ok()).unwrap_or(13);
    let strong: u64 = get("--strong").and_then(|s| s.parse().ok()).unwrap_or(10);
    let min_coverage: f64 = get("--min-coverage").and_then(|s| s.parse().ok()).unwrap_or(0.2);
    let min_run: u32 = get("--min-run").and_then(|s| s.parse().ok()).unwrap_or(10);
    let max_docs: usize = get("--max-docs").and_then(|s| s.parse().ok()).unwrap_or(0);
    let out_json = get("--out");
    let exclude_index = get("--exclude-index").map(std::path::PathBuf::from);
    let workers: usize = get("--workers").and_then(|s| s.parse().ok()).unwrap_or(8);

    let vocab = read_vocab(Path::new(&vocab_path))?;
    let mut names: Vec<String> = Vec::new();
    let mut exact: HashMap<u128, usize> = HashMap::new();
    let mut norm_map: HashMap<u128, usize> = HashMap::new();
    // shingle -> (benchmark id, benchmark dokuman id); doc_sizes[kok id] = o dokumanin shingle sayisi
    let mut shingles: HashMap<u64, (u8, u32)> = HashMap::new();
    let mut doc_sizes: Vec<u32> = Vec::new();
    for entry in fs::read_dir(&bench_dir).map_err(|e| e.to_string())? {
        let path = entry.map_err(|e| e.to_string())?.path();
        if path.extension().and_then(|e| e.to_str()) != Some("bin") {
            continue;
        }
        let id = names.len() as u8;
        names.push(path.file_stem().unwrap().to_string_lossy().into_owned());
        for raw in parse_bin_records(&path)? {
            let text = String::from_utf8_lossy(&raw);
            let tokens = vocab.encode(&text);
            exact.entry(doc_hash(&tokens)).or_insert(id as usize);
            let norm_tokens = vocab.encode(&normalize(&text));
            norm_map.entry(doc_hash(&norm_tokens)).or_insert(id as usize);
            let doc_id = doc_sizes.len() as u32;
            let doc_shingles = shingle_hashes(&tokens, k);
            doc_sizes.push(doc_shingles.len() as u32);
            for h in doc_shingles {
                shingles.entry(h).or_insert((id, doc_id));
            }
        }
    }
    println!("benchmark: {} set | exact {} | normalize {} | {k}-gram {}",
             names.len(), exact.len(), norm_map.len(), shingles.len());

    let n_bench = names.len();
    let files = collect_btok_files(Path::new(&corpus_dir))?;
    let results: Mutex<Vec<BenchStats>> = Mutex::new(vec![BenchStats::default(); names.len()]);
    let exclusion: Option<Mutex<BufWriter<fs::File>>> = match &exclude_index {
        Some(path) => Some(Mutex::new(BufWriter::new(
            fs::File::create(path).map_err(|e| format!("dislama indeksi: {e}"))?))),
        None => None,
    };
    let next = AtomicUsize::new(0);
    let docs_done = AtomicU64::new(0);
    let tokens_done = AtomicU64::new(0);
    std::thread::scope(|scope| -> Result<(), String> {
        let doc_sizes = &doc_sizes;
        let exclusion_ref = &exclusion;
        let mut handles = Vec::new();
        for _ in 0..workers.max(1) {
            let next = &next;
            let files = &files;
            let vocab = &vocab;
            let exact = &exact;
            let norm_map = &norm_map;
            let shingles = &shingles;
            let results = &results;
            let docs_done = &docs_done;
            let tokens_done = &tokens_done;
            handles.push(scope.spawn(move || -> Result<(), String> {
                let mut local = vec![BenchStats::default(); n_bench];
                loop {
                    let i = next.fetch_add(1, Ordering::SeqCst);
                    if i >= files.len() {
                        break;
                    }
                    let shard = BtokMap::open(&files[i])?;
                    if max_docs > 0 && docs_done.load(Ordering::Relaxed) as usize >= max_docs {
                        break;
                    }
                    let tokens = shard.tokens();
                    for (start, end) in shard.document_spans()? {
                        let inner = &tokens[start + 1..end - 1];
                        docs_done.fetch_add(1, Ordering::Relaxed);
                        tokens_done.fetch_add(inner.len() as u64, Ordering::Relaxed);
                        let h = doc_hash(inner);
                        if let Some(&id) = exact.get(&h) {
                            local[id].exact_docs += 1;
                        }
                        if let Some(&id) = norm_map.get(&h) {
                            local[id].norm_docs += 1;
                        }
                        // (bench, doc) -> (toplam eslesme, en uzun bitisik seri)
                        let mut hits: HashMap<(u8, u32), (u64, u32)> = HashMap::new();
                        let mut last: Option<(u8, u32)> = None;
                        let mut run: u32 = 0;
                        for sh in shingle_hashes(inner, k) {
                            match shingles.get(&sh) {
                                Some(&pair) => {
                                    run = if last == Some(pair) { run + 1 } else { 1 };
                                    last = Some(pair);
                                    let e = hits.entry(pair).or_insert((0, 0));
                                    e.0 += 1;
                                    if run > e.1 { e.1 = run; }
                                }
                                None => { last = None; run = 0; }
                            }
                        }
                        for ((b, d), (n, max_run)) in hits {
                            let size = doc_sizes[d as usize].max(1) as f64;
                            let coverage = n as f64 / size;
                            let id = b as usize;
                            local[id].ngram_docs += 1;
                            local[id].ngram_hits += n;
                            local[id].max_hits = local[id].max_hits.max(n);
                            local[id].max_run = local[id].max_run.max(max_run);
                            if coverage > local[id].max_coverage {
                                local[id].max_coverage = coverage;
                            }
                            if max_run >= min_run && n >= strong && coverage >= min_coverage {
                                local[id].strong_docs += 1;
                                local[id].strong_tokens += inner.len() as u64;
                                if let Some(w) = exclusion_ref {
                                    let mut guard = w.lock().unwrap();
                                    guard.write_all(&(i as u32).to_le_bytes()).map_err(|e| e.to_string())?;
                                    guard.write_all(&(start as u32).to_le_bytes()).map_err(|e| e.to_string())?;
                                    guard.write_all(&((end - start) as u32).to_le_bytes()).map_err(|e| e.to_string())?;
                                }
                            }
                        }
                    }
                }
                let mut guard = results.lock().unwrap();
                for (id, stats) in local.iter().enumerate() {
                    guard[id].exact_docs += stats.exact_docs;
                    guard[id].norm_docs += stats.norm_docs;
                    guard[id].ngram_docs += stats.ngram_docs;
                    guard[id].strong_docs += stats.strong_docs;
                    guard[id].strong_tokens += stats.strong_tokens;
                    guard[id].ngram_hits += stats.ngram_hits;
                    guard[id].max_hits = guard[id].max_hits.max(stats.max_hits);
                    if stats.max_coverage > guard[id].max_coverage {
                        guard[id].max_coverage = stats.max_coverage;
                    }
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
    let mut report = Vec::new();
    for (id, name) in names.iter().enumerate() {
        let s = &results[id];
        if s.exact_docs + s.norm_docs + s.ngram_docs > 0 {
            println!("{name:16} exact {} normalize {} {k}-gram {} dokuman (guclu {}), \
                      toplam eslesen {k}-gram {}, en fazla {}",
                     s.exact_docs, s.norm_docs, s.ngram_docs, s.strong_docs,
                     s.ngram_hits, s.max_hits);
        }
        report.push(serde_json::json!({
            "benchmark": name,
            "exact_docs": s.exact_docs,
            "normalize_exact_docs": s.norm_docs,
            "ngram_docs": s.ngram_docs,
            "strong_ngram_docs": s.strong_docs,
            "strong_tokens": s.strong_tokens,
            "ngram_hits": s.ngram_hits,
            "max_hits_per_doc": s.max_hits,
            "max_coverage": (s.max_coverage * 10000.0).round() / 10000.0,
            "max_consecutive_run": s.max_run,
        }));
    }
    println!("taranan corpus dokuman: {} | token: {}",
             docs_done.load(Ordering::Relaxed), tokens_done.load(Ordering::Relaxed));
    if let Some(path) = out_json {
        let payload = serde_json::json!({
            "corpus": corpus_dir,
            "vocab_fingerprint": bozkurt_tools::vocab_fingerprint(Path::new(&vocab_path))?,
            "ngram": k,
            "strong_threshold": strong,
            "docs_scanned": docs_done.load(Ordering::Relaxed),
            "tokens_scanned": tokens_done.load(Ordering::Relaxed),
            "benchmarks": report,
        });
        fs::write(&path, serde_json::to_string_pretty(&payload).unwrap())
            .map_err(|e| e.to_string())?;
        println!("rapor: {path}");
    }
    Ok(())
}








