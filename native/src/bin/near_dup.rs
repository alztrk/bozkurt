//! BTID-native MinHash + LSH yakin-kopya tarayicisi.
//!
//! Tasarim:
//! - Dokuman basina k=5 token shingle'larindan 32 MinHash degeri tek geciste
//!   hesaplanir: h_i(x) = splitmix64(x ^ seed_i), sketch[i] = min h_i(x).
//! - LSH: 8 bant x 4 satir. Bant anahtarlari diske yazilir, harici siralama
//!   (parca-parca sirala + k-yonlu birlestir) ile gruplanir; ayni kovadaki
//!   dokumanlardan aday ciftler uretilir.
//! - Bellek siniri: sketch'ler ve aday ciftler de diske yazilir; dogrulama
//!   sketch dosyasindan rastgele erisimle okur. `--max-docs` ile ornekleme.
//! - Dogrulama: imza kumesi Jaccard >= 0,8 ise cift onaylanir.
//! - Fiziksel dokuman kopyasi yazilmaz; yalnizca sayim/rapor uretilir.
//!
//! Kullanim:
//!   near_dup --corpus <btid dizini> [--max-docs N] [--out json]
//!       [--work-dir <gecici>] [--k 5] [--bucket-cap 256]

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::fs;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use memmap2::Mmap;
use rayon::prelude::*;

use bozkurt_tools::btid::BtokMap;
use bozkurt_tools::collect_btok_files;

const K: usize = 5;
const HASHES: usize = 32;
const BANDS: usize = 8;
const ROWS: usize = 4;
const BASE: u64 = 1_000_003;

fn splitmix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn seed(i: usize) -> u64 {
    splitmix64(0x5DEE_CE66_D000_0001u64.wrapping_add(i as u64))
}

fn update_sketch(sketch: &mut [u64; HASHES], x: u64) {
    for (i, slot) in sketch.iter_mut().enumerate() {
        let v = splitmix64(x ^ seed(i));
        if v < *slot {
            *slot = v;
        }
    }
}

/// Tek gecis: shingle hash'lerinden 32 MinHash degeri.
fn sketch(tokens: &[u16]) -> Option<[u64; HASHES]> {
    if tokens.len() < K {
        return None;
    }
    let mut sketch = [u64::MAX; HASHES];
    let mut h: u64 = 0;
    for &t in &tokens[..K] {
        h = h.wrapping_mul(BASE).wrapping_add(t as u64);
    }
    let mut pow = 1u64;
    for _ in 0..K - 1 {
        pow = pow.wrapping_mul(BASE);
    }
    update_sketch(&mut sketch, h);
    for i in K..tokens.len() {
        h = h.wrapping_sub((tokens[i - K] as u64).wrapping_mul(pow));
        h = h.wrapping_mul(BASE).wrapping_add(tokens[i] as u64);
        update_sketch(&mut sketch, h);
    }
    Some(sketch)
}

/// 4 satirlik bantin anahtari (bant numarasi da karisima girer).
fn band_key(sketch: &[u64; HASHES], band: usize) -> u64 {
    let mut key = splitmix64(0x9E37_79B9_7F4A_7C15 ^ band as u64);
    for r in 0..ROWS {
        key = splitmix64(key ^ sketch[band * ROWS + r]);
    }
    key
}

/// Iki imza kumesinin Jaccard'i (32 deger, tekrarlar ihmal edilebilir).
fn signature_jaccard(a: &[u64; HASHES], b: &[u64; HASHES]) -> f64 {
    let mut inter = 0usize;
    for &x in a {
        if b.contains(&x) {
            inter += 1;
        }
    }
    let union = 2 * HASHES - inter;
    inter as f64 / union as f64
}

fn write_u128(w: &mut impl Write, v: u128) -> Result<(), String> {
    w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())
}

fn read_u128(r: &mut impl Read) -> Result<Option<u128>, String> {
    let mut buf = [0u8; 16];
    match r.read_exact(&mut buf) {
        Ok(()) => Ok(Some(u128::from_le_bytes(buf))),
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => Ok(None),
        Err(e) => Err(e.to_string()),
    }
}

/// Sabit 16 baytlik kayitlari harici olarak siralar (kucukse bellek icinde).
fn external_sort(input: &Path, output: &Path, work: &Path, chunk: usize) -> Result<u64, String> {
    let chunk = chunk.max(1);
    let total = fs::metadata(input).map_err(|e| e.to_string())?.len() / 16;
    if total as usize <= chunk {
        let mut r = BufReader::new(fs::File::open(input).map_err(|e| e.to_string())?);
        let mut values = Vec::with_capacity(total as usize);
        while let Some(v) = read_u128(&mut r)? {
            values.push(v);
        }
        values.par_sort_unstable();
        let mut w = BufWriter::new(fs::File::create(output).map_err(|e| e.to_string())?);
        for v in &values {
            write_u128(&mut w, *v)?;
        }
        w.flush().map_err(|e| e.to_string())?;
        return Ok(total);
    }

    // 1) Parca-parca sirala, calisma dosyalari yaz.
    let mut runs: Vec<PathBuf> = Vec::new();
    let mut r = BufReader::new(fs::File::open(input).map_err(|e| e.to_string())?);
    loop {
        let mut values = Vec::with_capacity(chunk);
        while values.len() < chunk {
            match read_u128(&mut r)? {
                Some(v) => values.push(v),
                None => break,
            }
        }
        if values.is_empty() {
            break;
        }
        values.par_sort_unstable();
        let path = work.join(format!("run_{:05}.bin", runs.len()));
        let mut w = BufWriter::new(fs::File::create(&path).map_err(|e| e.to_string())?);
        for v in &values {
            write_u128(&mut w, *v)?;
        }
        w.flush().map_err(|e| e.to_string())?;
        runs.push(path);
    }

    // 2) k-yonlu birlestir.
    let mut readers: Vec<BufReader<fs::File>> = Vec::with_capacity(runs.len());
    let mut heap: BinaryHeap<Reverse<(u128, usize)>> = BinaryHeap::new();
    for (idx, path) in runs.iter().enumerate() {
        let mut rd = BufReader::new(fs::File::open(path).map_err(|e| e.to_string())?);
        if let Some(v) = read_u128(&mut rd)? {
            heap.push(Reverse((v, idx)));
        }
        readers.push(rd);
    }
    let mut w = BufWriter::new(fs::File::create(output).map_err(|e| e.to_string())?);
    while let Some(Reverse((v, idx))) = heap.pop() {
        write_u128(&mut w, v)?;
        if let Some(next) = read_u128(&mut readers[idx])? {
            heap.push(Reverse((next, idx)));
        }
    }
    w.flush().map_err(|e| e.to_string())?;
    for path in &runs {
        let _ = fs::remove_file(path);
    }
    Ok(total)
}

/// mmap uzerinden tek sketch (32 x u64) okur.
fn sketch_at(map: &[u8], id: u32) -> [u64; HASHES] {
    let base = id as usize * HASHES * 8;
    let mut out = [0u64; HASHES];
    for (i, v) in out.iter_mut().enumerate() {
        *v = u64::from_le_bytes(map[base + i * 8..base + i * 8 + 8].try_into().unwrap());
    }
    out
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let get = |flag: &str| args.iter().position(|a| a == flag).map(|i| args[i + 1].clone());
    let corpus_dir = get("--corpus").ok_or("--corpus gerekli")?;
    let max_docs: usize = get("--max-docs").and_then(|s| s.parse().ok()).unwrap_or(0);
    let bucket_cap: usize = get("--bucket-cap").and_then(|s| s.parse().ok()).unwrap_or(256);
    let sort_chunk: usize = get("--sort-chunk").and_then(|s| s.parse().ok()).unwrap_or(2_000_000);
    let out_json = get("--out");
    let pairs_out = get("--pairs-out");
    let work_dir = PathBuf::from(
        get("--work-dir")
            .unwrap_or_else(|| std::env::temp_dir().join("bozkurt_near_dup").to_string_lossy().into_owned()),
    );
    let keep_work = args.iter().any(|a| a == "--keep-work");
    fs::create_dir_all(&work_dir).map_err(|e| e.to_string())?;

    let files = collect_btok_files(Path::new(&corpus_dir))?;
    let sketches_path = work_dir.join("sketches.bin");
    let bands_path = work_dir.join("bands_unsorted.bin");
    let bands_sorted = work_dir.join("bands_sorted.bin");
    let pairs_unsorted = work_dir.join("pairs_unsorted.bin");
    let pairs_sorted = work_dir.join("pairs_sorted.bin");

    // 1) Sketch + bant kayitlari (dokuman sketch'leri paralel hesaplanir;
    //    yazim dokuman sirasini korur, cunku doc_id sketch dosyasini indeksler).
    let mut sketch_writer = BufWriter::new(fs::File::create(&sketches_path).map_err(|e| e.to_string())?);
    let mut band_writer = BufWriter::new(fs::File::create(&bands_path).map_err(|e| e.to_string())?);
    let mut scanned: u64 = 0;
    let mut sketched: u32 = 0;
    let mut band_records: u64 = 0;
    const SKETCH_BATCH: usize = 8192;
    'outer: for path in &files {
        let shard = BtokMap::open(path)?;
        let tokens = shard.tokens();
        let spans = shard.document_spans()?;
        let mut idx = 0;
        while idx < spans.len() {
            if max_docs > 0 && scanned as usize >= max_docs {
                break 'outer;
            }
            let room = if max_docs > 0 {
                (max_docs - scanned as usize).min(SKETCH_BATCH)
            } else {
                SKETCH_BATCH
            };
            let group = &spans[idx..(idx + room).min(spans.len())];
            let results: Vec<Option<[u64; HASHES]>> = group
                .par_iter()
                .map(|&(start, end)| sketch(&tokens[start + 1..end - 1]))
                .collect();
            let mut sketch_buf = Vec::with_capacity(results.len() * HASHES * 8);
            let mut band_buf = Vec::with_capacity(results.len() * BANDS * 16);
            for sk in results {
                scanned += 1;
                let Some(sk) = sk else { continue };
                for v in &sk {
                    sketch_buf.extend_from_slice(&v.to_le_bytes());
                }
                for band in 0..BANDS {
                    let key = band_key(&sk, band);
                    band_buf.extend_from_slice(&(((key as u128) << 32) | sketched as u128).to_le_bytes());
                    band_records += 1;
                }
                sketched += 1;
            }
            sketch_writer.write_all(&sketch_buf).map_err(|e| e.to_string())?;
            band_writer.write_all(&band_buf).map_err(|e| e.to_string())?;
            idx += group.len();
        }
    }
    sketch_writer.flush().map_err(|e| e.to_string())?;
    band_writer.flush().map_err(|e| e.to_string())?;
    println!("taranan dokuman: {scanned} | sketch uretilen: {sketched} | bant kaydi: {band_records}");

    // 2) Bantlari sirala, kovalardan aday ciftleri uret.
    external_sort(&bands_path, &bands_sorted, &work_dir, sort_chunk)?;
    let mut pair_writer = BufWriter::new(fs::File::create(&pairs_unsorted).map_err(|e| e.to_string())?);
    let mut reader = BufReader::new(fs::File::open(&bands_sorted).map_err(|e| e.to_string())?);
    let mut current_key: Option<u64> = None;
    let mut bucket: Vec<u32> = Vec::new();
    let mut capped_buckets: u64 = 0;
    let mut max_bucket: usize = 0;
    let flush = |bucket: &mut Vec<u32>, capped: &mut u64, pairs: &mut BufWriter<fs::File>| -> Result<(), String> {
        if bucket.len() < 2 {
            return Ok(());
        }
        if bucket.len() <= bucket_cap {
            for i in 0..bucket.len() {
                for j in i + 1..bucket.len() {
                    let (a, b) = (bucket[i].min(bucket[j]), bucket[i].max(bucket[j]));
                    write_u128(pairs, ((a as u128) << 32) | b as u128)?;
                }
            }
        } else {
            // Asiri buyuk kova: bellegi korumak icin yalniz komsu ciftler.
            *capped += 1;
            for w in bucket.windows(2) {
                let (a, b) = (w[0].min(w[1]), w[0].max(w[1]));
                write_u128(pairs, ((a as u128) << 32) | b as u128)?;
            }
        }
        Ok(())
    };
    while let Some(rec) = read_u128(&mut reader)? {
        let key = (rec >> 32) as u64;
        let doc = rec as u32;
        if current_key != Some(key) {
            if let Some(_k) = current_key {
                max_bucket = max_bucket.max(bucket.len());
                flush(&mut bucket, &mut capped_buckets, &mut pair_writer)?;
                bucket.clear();
            }
            current_key = Some(key);
        }
        bucket.push(doc);
    }
    if current_key.is_some() {
        max_bucket = max_bucket.max(bucket.len());
        flush(&mut bucket, &mut capped_buckets, &mut pair_writer)?;
    }
    pair_writer.flush().map_err(|e| e.to_string())?;

    // 3) Aday ciftleri sirala ve tekille, dogrula. Sketch dosyasi mmap ile
    //    acilir; dogrulama blok blok paraleldir (rastgele okumalar es zamanli).
    external_sort(&pairs_unsorted, &pairs_sorted, &work_dir, sort_chunk)?;
    let mut pair_reader = BufReader::new(fs::File::open(&pairs_sorted).map_err(|e| e.to_string())?);
    let sketch_file = fs::File::open(&sketches_path).map_err(|e| e.to_string())?;
    // SAHTE: mmap yalnizca okuma icin; dosya bu sure boyunca degismez.
    let sketches_map = unsafe { Mmap::map(&sketch_file) }.map_err(|e| e.to_string())?;
    let n_sketches = sketches_map.len() / (HASHES * 8);
    let mut candidate_pairs: u64 = 0;
    let mut confirmed_pairs: u64 = 0;
    let mut last: Option<u128> = None;
    let mut pairs_writer = match &pairs_out {
        Some(path) => Some(BufWriter::new(
            fs::File::create(path).map_err(|e| format!("{path}: {e}"))?,
        )),
        None => None,
    };
    const VERIFY_BATCH: usize = 1 << 18;
    let mut block: Vec<u128> = Vec::with_capacity(VERIFY_BATCH);
    loop {
        block.clear();
        while block.len() < VERIFY_BATCH {
            match read_u128(&mut pair_reader)? {
                Some(v) => block.push(v),
                None => break,
            }
        }
        if block.is_empty() {
            break;
        }
        block.dedup();
        if let Some(&first) = block.first() {
            if last == Some(first) {
                block.drain(..1);
            }
        }
        if block.is_empty() {
            continue;
        }
        last = block.last().copied();
        candidate_pairs += block.len() as u64;
        let confirmed: Result<Vec<bool>, String> = block
            .par_iter()
            .map(|&rec| {
                let a = (rec >> 32) as u32;
                let b = rec as u32;
                if a as usize >= n_sketches || b as usize >= n_sketches {
                    return Err(format!("sketch id aralik disi: {a},{b} (n={n_sketches})"));
                }
                let sa = sketch_at(&sketches_map, a);
                let sb = sketch_at(&sketches_map, b);
                Ok(signature_jaccard(&sa, &sb) >= 0.8)
            })
            .collect();
        let confirmed = confirmed?;
        confirmed_pairs += confirmed.iter().filter(|&&x| x).count() as u64;
        if let Some(w) = pairs_writer.as_mut() {
            for (rec, ok) in block.iter().zip(confirmed.iter()) {
                if *ok {
                    write_u128(w, *rec)?;
                }
            }
        }
    }
    if let Some(mut w) = pairs_writer {
        w.flush().map_err(|e| e.to_string())?;
    }

    println!(
        "aday cift: {candidate_pairs} | dogrulanmis (imza Jaccard >= 0.8): {confirmed_pairs} | \
         en buyuk kova: {max_bucket} | sinirlanan kova: {capped_buckets}"
    );

    if let Some(path) = out_json {
        let payload = serde_json::json!({
            "corpus": corpus_dir,
            "max_docs": max_docs,
            "scanned_docs": scanned,
            "docs_with_sketch": sketched,
            "k": K,
            "hashes": HASHES,
            "bands": BANDS,
            "rows": ROWS,
            "band_records": band_records,
            "candidate_pairs": candidate_pairs,
            "confirmed_pairs": confirmed_pairs,
            "jaccard_threshold": 0.8,
            "max_bucket": max_bucket,
            "bucket_cap": bucket_cap,
            "capped_buckets": capped_buckets,
            "physical_copy_written": false,
            "note": "Aday ciftler bant kovalarindan; dogrulama 32 degerli imza Jaccard'i ile. Fiziksel dokuman kopyasi yazilmadi."
        });
        fs::write(&path, serde_json::to_string_pretty(&payload).unwrap())
            .map_err(|e| e.to_string())?;
        println!("rapor: {path}");
    }

    if !keep_work {
        for p in [&sketches_path, &bands_path, &bands_sorted, &pairs_unsorted, &pairs_sorted] {
            let _ = fs::remove_file(p);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splitmix_is_deterministic_and_seeded_differently() {
        assert_eq!(splitmix64(42), splitmix64(42));
        assert_ne!(splitmix64(42), splitmix64(43));
        assert_ne!(seed(0), seed(1));
    }

    #[test]
    fn identical_documents_have_identical_sketch() {
        let tokens: Vec<u16> = (0..500).map(|i| (i * 7 % 1000) as u16).collect();
        assert_eq!(sketch(&tokens), sketch(&tokens));
        assert!(sketch(&tokens[..4]).is_none());
    }

    #[test]
    fn similar_documents_score_above_duplicates() {
        let a: Vec<u16> = (0..800).map(|i| (i * 13 % 2000) as u16).collect();
        let mut b = a.clone();
        for x in b.iter_mut().take(20) {
            *x = x.wrapping_add(1);
        }
        let c: Vec<u16> = (0..800).map(|i| (i * 11 % 1999 + 3) as u16).collect();
        let (sa, sb, sc) = (sketch(&a).unwrap(), sketch(&b).unwrap(), sketch(&c).unwrap());
        assert!(signature_jaccard(&sa, &sb) > signature_jaccard(&sa, &sc));
        assert_eq!(band_key(&sa, 0), band_key(&sa, 0));
        assert_ne!(band_key(&sa, 0), band_key(&sa, 1));
    }

    #[test]
    fn external_sort_roundtrip() {
        let dir = std::env::temp_dir().join(format!("bozkurt_near_dup_test_{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let input = dir.join("in.bin");
        let output = dir.join("out.bin");
        let values: Vec<u128> = (0..50_000u128).map(|i| splitmix64(i as u64) as u128).collect();
        {
            let mut w = BufWriter::new(fs::File::create(&input).unwrap());
            for v in &values {
                write_u128(&mut w, *v).unwrap();
            }
            w.flush().unwrap();
        }
        external_sort(&input, &output, &dir, 4096).unwrap();
        let mut r = BufReader::new(fs::File::open(&output).unwrap());
        let mut got = Vec::new();
        while let Some(v) = read_u128(&mut r).unwrap() {
            got.push(v);
        }
        let mut want = values.clone();
        want.sort_unstable();
        assert_eq!(got, want);
        let _ = fs::remove_dir_all(&dir);
    }
}
