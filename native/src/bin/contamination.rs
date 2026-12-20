//! Benchmark kontaminasyon tarayicisi (token uzayinda).
//!
//! Benchmark metni (uzunluk-onekli .bin) nihai tokenizer ile kodlanir; corpus
//! BTID dokumanlari ya da staging metni (.bin uzunluk-onekli / .txt bos-satir
//! ayrik) taranir. Uc kontrol:
//! - exact: dokuman token dizisi birebir ayni (128-bit hash)
//! - normalize-exact: kucuk harf/bosluk normalize edilmis metnin tokenlari ayni
//! - 13-gram: kayan pencere (rolling polynomial hash) ortak parca sayisi;
//!   `--strong` esigini asan dokumanlar isaretlenir
//!
//! `--containment` acilirsa benchmark dokumani corpus dokumanindan kisa olsa
//! bile, benchmark token dizisi corpus dokumaninin icinde bitisik alt dizi
//! olarak geciyorsa eslesme sayilir (KMP). Kisa sorularin uzun dokumanlara
//! gomulmesini yakalar.
//!
//! Kullanim:
//!   contamination --benchmarks <_text dizini> --corpus <btid dizini>
//!       --vocab <vocab> [--ngram 13] [--strong 10] [--max-docs N] [--out json]
//!   contamination --benchmarks <_text dizini> --text-corpus <staging dizini>
//!       --vocab <vocab> [--include-eval] [--containment] ...

use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;

use bozkurt_tools::btid::BtokMap;
use bozkurt_tools::dedup::doc_hash;
use bozkurt_tools::{collect_btok_files, read_vocab, split_records};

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

/// Kayan pencere shingle hash'lerini tek geciste uretir (tahsis yok).
fn for_each_shingle(tokens: &[u16], k: usize, mut f: impl FnMut(u64)) {
    if k == 0 || tokens.len() < k {
        return;
    }
    let mut pow = 1u64;
    for _ in 0..k - 1 {
        pow = pow.wrapping_mul(BASE);
    }
    let mut h: u64 = 0;
    for &t in &tokens[..k] {
        h = h.wrapping_mul(BASE).wrapping_add(t as u64);
    }
    f(h);
    for i in k..tokens.len() {
        h = h.wrapping_sub((tokens[i - k] as u64).wrapping_mul(pow));
        h = h.wrapping_mul(BASE).wrapping_add(tokens[i] as u64);
        f(h);
    }
}

#[cfg(test)]
fn shingle_hashes(tokens: &[u16], k: usize) -> Vec<u64> {
    let mut out = Vec::new();
    for_each_shingle(tokens, k, |h| out.push(h));
    out
}

/// KMP icin en uzun proper prefix-suffix tablosu.
fn build_lps(needle: &[u16]) -> Vec<u32> {
    let mut lps = vec![0u32; needle.len()];
    let mut len = 0usize;
    let mut i = 1usize;
    while i < needle.len() {
        if needle[i] == needle[len] {
            len += 1;
            lps[i] = len as u32;
            i += 1;
        } else if len != 0 {
            len = lps[len - 1] as usize;
        } else {
            lps[i] = 0;
            i += 1;
        }
    }
    lps
}

/// `needle` (onceden hesaplanmis lps ile) `haystack` icinde bitisik alt dizi mi?
fn kmp_contains(haystack: &[u16], needle: &[u16], lps: &[u32]) -> bool {
    if needle.is_empty() {
        return true;
    }
    if needle.len() > haystack.len() {
        return false;
    }
    let mut j = 0usize;
    for &x in haystack {
        while j > 0 && x != needle[j] {
            j = lps[j - 1] as usize;
        }
        if x == needle[j] {
            j += 1;
            if j == needle.len() {
                return true;
            }
        }
    }
    false
}

/// Staging metin dosyalarini gezer: yalnizca text / eval_text / eval altindaki
/// .bin ve .txt dosyalari (global_dedup ile ayni kural).
fn walk_text_files(dir: &Path, include_eval: bool, out: &mut Vec<PathBuf>) -> Result<(), String> {
    for entry in fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))? {
        let path = entry.map_err(|e| e.to_string())?.path();
        if path.is_dir() {
            if path.file_name().map(|n| n == "eval_text").unwrap_or(false) && !include_eval {
                continue;
            }
            walk_text_files(&path, include_eval, out)?;
        } else if matches!(path.extension().and_then(|e| e.to_str()), Some("bin") | Some("txt")) {
            let parts: Vec<String> = path
                .components()
                .map(|c| c.as_os_str().to_string_lossy().into_owned())
                .collect();
            if parts.iter().any(|p| p == "text" || p == "eval_text" || p == "eval") {
                out.push(path);
            }
        }
    }
    Ok(())
}

/// Bir metin dosyasindaki kayitlari gezer: .bin uzunluk-onekli, .txt bos satir
/// ayrik. Gecersiz UTF-8 kayipli donusturulur (kayit atilmaz).
/// `f` `false` dondururse okuma erken durur (ornekleme siniri icin).
fn for_each_record(
    path: &Path,
    mut f: impl FnMut(&str) -> Result<bool, String>,
) -> Result<(), String> {
    if path.extension().and_then(|e| e.to_str()) == Some("bin") {
        let file = fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut reader = BufReader::with_capacity(1 << 20, file);
        let mut len_buf = [0u8; 4];
        let mut buf: Vec<u8> = Vec::new();
        loop {
            match reader.read_exact(&mut len_buf) {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
                Err(e) => return Err(format!("{}: {e}", path.display())),
            }
            let len = u32::from_le_bytes(len_buf) as usize;
            buf.resize(len, 0);
            reader
                .read_exact(&mut buf)
                .map_err(|e| format!("{}: kesik kayit: {e}", path.display()))?;
            let text = String::from_utf8_lossy(&buf);
            if !f(&text)? {
                break;
            }
        }
    } else {
        let data = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let text = String::from_utf8_lossy(&data);
        for record in split_records(&text) {
            if !f(&record)? {
                break;
            }
        }
    }
    Ok(())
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
    containment_docs: u64,
    containment_hits: u64,
}

/// --containment icin benchmark dokumani (tokenlar + KMP tablosu).
struct BenchDoc {
    tokens: Vec<u16>,
    lps: Vec<u32>,
    set_id: u8,
}

struct ScanCtx<'a> {
    exact: &'a HashMap<u128, usize>,
    norm_map: &'a HashMap<u128, usize>,
    shingles: &'a HashMap<u64, (u8, u32)>,
    doc_sizes: &'a [u32],
    bench_docs: &'a [BenchDoc],
    short_docs: &'a HashMap<u16, Vec<u32>>,
    k: usize,
    strong: u64,
    min_run: u32,
    min_coverage: f64,
    containment: bool,
    exclusion: Option<&'a Mutex<BufWriter<fs::File>>>,
}

/// Tek bir corpus dokumanini (BOS/EOS disi tokenlar) tarar.
fn process_document(
    inner: &[u16],
    ctx: &ScanCtx<'_>,
    local: &mut [BenchStats],
    contained: &mut HashSet<u32>,
    exclusion_info: Option<(u32, u32, u32)>,
) -> Result<(), String> {
    let h = doc_hash(inner);
    if let Some(&id) = ctx.exact.get(&h) {
        local[id].exact_docs += 1;
    }
    if let Some(&id) = ctx.norm_map.get(&h) {
        local[id].norm_docs += 1;
    }
    // (bench, doc) -> (toplam eslesme, en uzun bitisik seri)
    let mut hits: HashMap<(u8, u32), (u64, u32)> = HashMap::new();
    let mut last: Option<(u8, u32)> = None;
    let mut run: u32 = 0;
    for_each_shingle(inner, ctx.k, |sh| match ctx.shingles.get(&sh) {
        Some(&pair) => {
            run = if last == Some(pair) { run + 1 } else { 1 };
            last = Some(pair);
            let e = hits.entry(pair).or_insert((0, 0));
            e.0 += 1;
            if run > e.1 {
                e.1 = run;
            }
        }
        None => {
            last = None;
            run = 0;
        }
    });
    let doc_len = inner.len() as u64;
    for ((b, d), (n, max_run)) in hits {
        let size = ctx.doc_sizes[d as usize].max(1) as f64;
        let coverage = n as f64 / size;
        let id = b as usize;
        local[id].ngram_docs += 1;
        local[id].ngram_hits += n;
        local[id].max_hits = local[id].max_hits.max(n);
        local[id].max_run = local[id].max_run.max(max_run);
        if coverage > local[id].max_coverage {
            local[id].max_coverage = coverage;
        }
        if max_run >= ctx.min_run && n >= ctx.strong && coverage >= ctx.min_coverage {
            local[id].strong_docs += 1;
            local[id].strong_tokens += doc_len;
            if let (Some(w), Some((file_id, start, len))) = (ctx.exclusion, exclusion_info) {
                let mut guard = w.lock().unwrap();
                guard
                    .write_all(&file_id.to_le_bytes())
                    .map_err(|e| e.to_string())?;
                guard
                    .write_all(&start.to_le_bytes())
                    .map_err(|e| e.to_string())?;
                guard
                    .write_all(&len.to_le_bytes())
                    .map_err(|e| e.to_string())?;
            }
        }
    }

    if ctx.containment {
        let mut hit_sets: HashSet<u8> = HashSet::new();
        // Uzun benchmark dokumanlari: k-gram capraz; tam diziyi KMP ile dogrula.
        if !ctx.bench_docs.is_empty() && inner.len() >= ctx.k {
            let mut candidates: Vec<u32> = Vec::new();
            for_each_shingle(inner, ctx.k, |sh| {
                if let Some(&(_, d)) = ctx.shingles.get(&sh) {
                    candidates.push(d);
                }
            });
            candidates.sort_unstable();
            candidates.dedup();
            for d in candidates {
                let bd = &ctx.bench_docs[d as usize];
                if bd.tokens.len() <= inner.len() && kmp_contains(inner, &bd.tokens, &bd.lps) {
                    local[bd.set_id as usize].containment_hits += 1;
                    hit_sets.insert(bd.set_id);
                    contained.insert(d);
                }
            }
        }
        // k'dan kisa benchmark dokumanlari: ilk token indeksi + dogrudan karsilastirma.
        if !ctx.short_docs.is_empty() {
            for (pos, &t) in inner.iter().enumerate() {
                if let Some(list) = ctx.short_docs.get(&t) {
                    for &d in list {
                        let bd = &ctx.bench_docs[d as usize];
                        if inner[pos..].starts_with(&bd.tokens) {
                            local[bd.set_id as usize].containment_hits += 1;
                            hit_sets.insert(bd.set_id);
                            contained.insert(d);
                        }
                    }
                }
            }
        }
        for sid in hit_sets {
            local[sid as usize].containment_docs += 1;
        }
    }
    Ok(())
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let get = |flag: &str| args.iter().position(|a| a == flag).map(|i| args[i + 1].clone());
    let bench_dir = get("--benchmarks").ok_or("--benchmarks gerekli")?;
    let corpus_dir = get("--corpus");
    let text_corpus_dir = get("--text-corpus");
    if corpus_dir.is_some() == text_corpus_dir.is_some() {
        return Err("--corpus ya da --text-corpus (yalniz biri) gerekli".into());
    }
    let vocab_path = get("--vocab").ok_or("--vocab gerekli")?;
    let k: usize = get("--ngram").and_then(|s| s.parse().ok()).unwrap_or(13);
    let strong: u64 = get("--strong").and_then(|s| s.parse().ok()).unwrap_or(10);
    let min_coverage: f64 = get("--min-coverage").and_then(|s| s.parse().ok()).unwrap_or(0.2);
    let min_run: u32 = get("--min-run").and_then(|s| s.parse().ok()).unwrap_or(10);
    let max_docs: usize = get("--max-docs").and_then(|s| s.parse().ok()).unwrap_or(0);
    let out_json = get("--out");
    let exclude_index = get("--exclude-index").map(PathBuf::from);
    let workers: usize = get("--workers").and_then(|s| s.parse().ok()).unwrap_or(8);
    let containment = args.iter().any(|a| a == "--containment");
    let include_eval = args.iter().any(|a| a == "--include-eval");
    if exclude_index.is_some() && text_corpus_dir.is_none() && corpus_dir.is_none() {
        return Err("--exclude-index icin --corpus ya da --text-corpus gerekli".into());
    }

    let vocab = read_vocab(Path::new(&vocab_path))?;
    let mut names: Vec<String> = Vec::new();
    let mut exact: HashMap<u128, usize> = HashMap::new();
    let mut norm_map: HashMap<u128, usize> = HashMap::new();
    // shingle -> (benchmark id, benchmark dokuman id); doc_sizes[kok id] = shingle sayisi
    let mut shingles: HashMap<u64, (u8, u32)> = HashMap::new();
    let mut doc_sizes: Vec<u32> = Vec::new();
    let mut bench_docs: Vec<BenchDoc> = Vec::new();
    let mut short_docs: HashMap<u16, Vec<u32>> = HashMap::new();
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
            let mut shingle_count = 0u32;
            for_each_shingle(&tokens, k, |h| {
                shingle_count += 1;
                shingles.entry(h).or_insert((id, doc_id));
            });
            doc_sizes.push(shingle_count);
            if containment {
                if tokens.len() < k {
                    if let Some(&first) = tokens.first() {
                        short_docs.entry(first).or_default().push(doc_id);
                    }
                }
                let lps = build_lps(&tokens);
                bench_docs.push(BenchDoc { tokens, lps, set_id: id });
            }
        }
    }
    println!(
        "benchmark: {} set | exact {} | normalize {} | {k}-gram {} | dokuman {}{}",
        names.len(),
        exact.len(),
        norm_map.len(),
        shingles.len(),
        doc_sizes.len(),
        if containment { format!(" | containment acik ({} kisa)", short_docs.values().map(|v| v.len()).sum::<usize>()) } else { String::new() }
    );

    let n_bench = names.len();
    let results: Mutex<Vec<BenchStats>> = Mutex::new(vec![BenchStats::default(); names.len()]);
    let contained_docs: Mutex<HashSet<u32>> = Mutex::new(HashSet::new());
    let exclusion: Option<Mutex<BufWriter<fs::File>>> = match &exclude_index {
        Some(path) => Some(Mutex::new(BufWriter::new(
            fs::File::create(path).map_err(|e| format!("dislama indeksi: {e}"))?,
        ))),
        None => None,
    };
    let next = AtomicUsize::new(0);
    let docs_done = AtomicU64::new(0);
    let tokens_done = AtomicU64::new(0);

    // Metin modunda dosya listesi.
    let text_files: Vec<PathBuf> = match &text_corpus_dir {
        Some(dir) => {
            let mut files = Vec::new();
            walk_text_files(Path::new(dir), include_eval, &mut files)?;
            files.sort();
            if let Some(path) = get("--dump-files") {
                let mut w = BufWriter::new(
                    fs::File::create(&path).map_err(|e| format!("dosya listesi: {e}"))?,
                );
                for (i, p) in files.iter().enumerate() {
                    let rel = p.strip_prefix(Path::new(dir)).unwrap_or(p);
                    writeln!(w, "{i}\t{}", rel.to_string_lossy().replace('\\', "/"))
                        .map_err(|e| e.to_string())?;
                }
                w.flush().map_err(|e| e.to_string())?;
            }
            println!("staging metin dosyasi: {}", files.len());
            files
        }
        None => Vec::new(),
    };
    let btok_files: Vec<PathBuf> = match &corpus_dir {
        Some(dir) => collect_btok_files(Path::new(dir))?,
        None => Vec::new(),
    };
    let n_files = if text_corpus_dir.is_some() { text_files.len() } else { btok_files.len() };

    let btid_mode = corpus_dir.is_some();
    let vocab_ref = &vocab;
    let ctx = ScanCtx {
        exact: &exact,
        norm_map: &norm_map,
        shingles: &shingles,
        doc_sizes: &doc_sizes,
        bench_docs: &bench_docs,
        short_docs: &short_docs,
        k,
        strong,
        min_run,
        min_coverage,
        containment,
        exclusion: exclusion.as_ref(),
    };
    std::thread::scope(|scope| -> Result<(), String> {
        let ctx = &ctx;
        let text_files = &text_files;
        let btok_files = &btok_files;
        let results = &results;
        let contained_docs = &contained_docs;
        let docs_done = &docs_done;
        let tokens_done = &tokens_done;
        let next = &next;
        let mut handles = Vec::new();
        for _ in 0..workers.max(1) {
            handles.push(scope.spawn(move || -> Result<(), String> {
                let mut local = vec![BenchStats::default(); n_bench];
                let mut contained: HashSet<u32> = HashSet::new();
                let mut tokbuf: Vec<u16> = Vec::new();
                loop {
                    let i = next.fetch_add(1, Ordering::SeqCst);
                    if i >= n_files {
                        break;
                    }
                    if max_docs > 0 && docs_done.load(Ordering::Relaxed) as usize >= max_docs {
                        break;
                    }
                    if btid_mode {
                        let shard = BtokMap::open(&btok_files[i])?;
                        let tokens = shard.tokens();
                        for (start, end) in shard.document_spans()? {
                            if max_docs > 0 && docs_done.load(Ordering::Relaxed) as usize >= max_docs {
                                break;
                            }
                            let inner = &tokens[start + 1..end - 1];
                            docs_done.fetch_add(1, Ordering::Relaxed);
                            tokens_done.fetch_add(inner.len() as u64, Ordering::Relaxed);
                            process_document(
                                inner,
                                ctx,
                                &mut local,
                                &mut contained,
                                Some((i as u32, start as u32, (end - start) as u32)),
                            )?;
                        }
                    } else {
                        let mut record_no: u32 = 0;
                        for_each_record(&text_files[i], |record| {
                            if max_docs > 0 && docs_done.load(Ordering::Relaxed) as usize >= max_docs {
                                return Ok(false);
                            }
                            tokbuf.clear();
                            vocab_ref.encode_into(record, &mut tokbuf);
                            docs_done.fetch_add(1, Ordering::Relaxed);
                            tokens_done.fetch_add(tokbuf.len() as u64, Ordering::Relaxed);
                            process_document(
                                &tokbuf,
                                ctx,
                                &mut local,
                                &mut contained,
                                Some((i as u32, record_no, tokbuf.len() as u32)),
                            )?;
                            record_no = record_no.saturating_add(1);
                            Ok(true)
                        })?;
                    }
                }
                {
                    let mut guard = results.lock().unwrap();
                    for (id, stats) in local.iter().enumerate() {
                        guard[id].exact_docs += stats.exact_docs;
                        guard[id].norm_docs += stats.norm_docs;
                        guard[id].ngram_docs += stats.ngram_docs;
                        guard[id].strong_docs += stats.strong_docs;
                        guard[id].strong_tokens += stats.strong_tokens;
                        guard[id].ngram_hits += stats.ngram_hits;
                        guard[id].containment_docs += stats.containment_docs;
                        guard[id].containment_hits += stats.containment_hits;
                        guard[id].max_hits = guard[id].max_hits.max(stats.max_hits);
                        guard[id].max_run = guard[id].max_run.max(stats.max_run);
                        if stats.max_coverage > guard[id].max_coverage {
                            guard[id].max_coverage = stats.max_coverage;
                        }
                    }
                }
                if !contained.is_empty() {
                    contained_docs.lock().unwrap().extend(contained);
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
    let contained_unique = contained_docs.into_inner().unwrap().len();
    let mut report = Vec::new();
    for (id, name) in names.iter().enumerate() {
        let s = &results[id];
        if s.exact_docs + s.norm_docs + s.ngram_docs + s.containment_docs > 0 {
            println!(
                "{name:16} exact {} normalize {} {k}-gram {} dokuman (guclu {}), \
                 toplam eslesen {k}-gram {}, en fazla {} | containment {} dokuman {} eslesme",
                s.exact_docs, s.norm_docs, s.ngram_docs, s.strong_docs,
                s.ngram_hits, s.max_hits, s.containment_docs, s.containment_hits
            );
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
            "containment_docs": s.containment_docs,
            "containment_hits": s.containment_hits,
        }));
    }
    let docs = docs_done.load(Ordering::Relaxed);
    let toks = tokens_done.load(Ordering::Relaxed);
    println!("taranan corpus dokuman: {docs} | token: {toks} | containment ile yakalanan tekil benchmark dokuman: {contained_unique}");
    if let Some(path) = out_json {
        let payload = serde_json::json!({
            "corpus": corpus_dir.clone().unwrap_or_default(),
            "text_corpus": text_corpus_dir.clone().unwrap_or_default(),
            "mode": if text_corpus_dir.is_some() { "text" } else { "btid" },
            "containment": containment,
            "include_eval": include_eval,
            "vocab_fingerprint": bozkurt_tools::vocab_fingerprint(Path::new(&vocab_path))?,
            "ngram": k,
            "strong_threshold": strong,
            "min_run": min_run,
            "min_coverage": min_coverage,
            "docs_scanned": docs,
            "tokens_scanned": toks,
            "benchmark_docs_contained_unique": contained_unique,
            "benchmarks": report,
        });
        fs::write(&path, serde_json::to_string_pretty(&payload).unwrap())
            .map_err(|e| e.to_string())?;
        println!("rapor: {path}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rolling_shingle_matches_naive() {
        let tokens: Vec<u16> = vec![5, 9, 300, 7, 11, 2, 400, 3];
        let k = 4;
        let got = shingle_hashes(&tokens, k);
        let mut want = Vec::new();
        for w in tokens.windows(k) {
            let mut h = 0u64;
            for &t in w {
                h = h.wrapping_mul(BASE).wrapping_add(t as u64);
            }
            want.push(h);
        }
        assert_eq!(got, want);
        assert_eq!(got.len(), tokens.len() - k + 1);
    }

    #[test]
    fn kmp_finds_embedded_needle() {
        let hay: Vec<u16> = vec![1, 2, 3, 4, 5, 6, 7];
        let needle: Vec<u16> = vec![3, 4, 5];
        let lps = build_lps(&needle);
        assert!(kmp_contains(&hay, &needle, &lps));
        let missing: Vec<u16> = vec![4, 3, 5];
        assert!(!kmp_contains(&hay, &missing, &build_lps(&missing)));
        assert!(kmp_contains(&hay, &[], &[]));
        assert!(!kmp_contains(&[1, 2], &needle, &lps));
    }

    #[test]
    fn normalize_collapses_case_and_space() {
        assert_eq!(normalize("  Merhaba\tDUNYA \n"), "merhaba dunya");
    }
}
