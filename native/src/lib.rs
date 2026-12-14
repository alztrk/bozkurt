//! Bozkurt veri hatti ortak kutuphanesi.
//!
//! Format sozlesmesi: docs/btid-format.md (BTID v2).

use std::collections::{HashMap, HashSet};
use std::fs;
use std::hash::Hasher;
use std::io::{BufWriter, Write as _};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

pub const MAX_RECORD_BYTES: usize = 1024 * 1024;
pub const MIN_RECORD_BYTES: usize = 200;
pub const MIN_WORDS: usize = 30;
pub const MIN_LETTER_RATIO: f64 = 0.55;
pub const MAX_CONTROL_RATIO: f64 = 0.01;
pub const MAX_REPEATED_RATIO: f64 = 0.45;

/// Bos satirla (satir bosluk/tab icerebilir) ayrilmis kayitlari dondurur.
/// CRLF satir sonlari LF'e normalize edilir.
pub fn split_records(text: &str) -> Vec<String> {
    let mut records = Vec::new();
    let mut current: Vec<&str> = Vec::new();
    for line in text.split('\n') {
        let line = line.strip_suffix('\r').unwrap_or(line);
        if line.trim().is_empty() {
            if !current.is_empty() {
                records.push(current.join("\n"));
                current.clear();
            }
        } else {
            current.push(line);
        }
    }
    if !current.is_empty() {
        records.push(current.join("\n"));
    }
    records
}

fn is_cjk(ch: char) -> bool {
    let c = ch as u32;
    (0x3400..=0x4DBF).contains(&c)
        || (0x4E00..=0x9FFF).contains(&c)
        || (0xF900..=0xFAFF).contains(&c)
        || (0x3040..=0x30FF).contains(&c) // Hiragana + Katakana
        || (0xAC00..=0xD7AF).contains(&c) // Hangul heceler
        || (0x0E00..=0x0E7F).contains(&c) // Thai
}

/// Dil tespiti: TR/EN ayriminda etiket (`tr`/`en`/`other`/`und`) ve guven dondurur.
/// Hizli yol: Turkce'ye ozgu harfler (g-breve, s-cedilla, dotless i) gorulurse
/// whatlang'a gitmeden `tr` donulur (bu harfler baska buyuk dillerde yok).
pub fn detect_language(text: &str) -> (&'static str, f64) {
    if text.chars().any(|ch| matches!(ch, 'ğ' | 'Ğ' | 'ş' | 'Ş' | 'ı' | 'İ')) {
        return ("tr", 0.99);
    }
    match whatlang::detect(text) {
        Some(info) => {
            let code = match info.lang() {
                whatlang::Lang::Tur => "tr",
                whatlang::Lang::Eng => "en",
                _ => "other",
            };
            (code, info.confidence() as f64)
        }
        None => ("und", 0.0),
    }
}

/// Kopya anahtari: kucuk harf + tek bosluklara indirgenmis metin.
pub fn normalize_for_dedup(text: &str) -> String {
    text.split_whitespace()
        .map(|word| word.to_lowercase())
        .collect::<Vec<_>>()
        .join(" ")
}

/// Tek kaydin reddedilme nedeni; None = kabul. (Tek gecis: sira, harf, kontrol,
/// tekrar ve kelime sayimi ayni dongude; ASCII harfler diziyle sayilir.)
pub fn rejection_reason(text: &str) -> Option<&'static str> {
    let bytes = text.len();
    if bytes > MAX_RECORD_BYTES {
        return Some("too_large");
    }
    if bytes < MIN_RECORD_BYTES {
        return Some("too_short");
    }
    let mut visible = 0usize;
    let mut alphanumeric = 0usize;
    let mut controls = 0usize;
    let mut whitespace_words = 0usize;
    let mut cjk_chars = 0usize;
    let mut in_word = false;
    let mut ascii_counts = [0u32; 128];
    let mut other_counts: HashMap<char, u32> = HashMap::new();
    let mut max_repeat = 0u32;
    for ch in text.chars() {
        if ch.is_control() && ch != '\n' && ch != '\t' && ch != '\r' {
            controls += 1;
            continue;
        }
        if ch.is_whitespace() {
            in_word = false;
            continue;
        }
        visible += 1;
        if !in_word {
            whitespace_words += 1;
            in_word = true;
        }
        if is_cjk(ch) {
            cjk_chars += 1;
        }
        if ch.is_alphanumeric() {
            alphanumeric += 1;
        }
        let code = ch as u32;
        let count = if code < 128 {
            let slot = &mut ascii_counts[code as usize];
            *slot += 1;
            *slot
        } else {
            let slot = other_counts.entry(ch).or_insert(0);
            *slot += 1;
            *slot
        };
        if count > max_repeat {
            max_repeat = count;
        }
    }
    if visible == 0 {
        return Some("too_short");
    }
    if controls as f64 / visible as f64 > MAX_CONTROL_RATIO {
        return Some("control_noise");
    }
    if whitespace_words + cjk_chars < MIN_WORDS {
        return Some("too_few_words");
    }
    if (alphanumeric as f64) / (visible as f64) < MIN_LETTER_RATIO {
        return Some("low_letter_ratio");
    }
    if max_repeat as f64 / visible as f64 > MAX_REPEATED_RATIO {
        return Some("repeated_char");
    }
    None
}

/// Normalize edilmis metnin hash'i (tam metni saklamadan dedup).
/// `buf` cagrilar arasi yeniden kullanilmak uzere verilir (tek write ile hashlenir).
pub fn normalized_hash_into(text: &str, buf: &mut Vec<u8>) -> u64 {
    buf.clear();
    let mut tmp = [0u8; 4];
    for word in text.split_whitespace() {
        for ch in word.chars() {
            for lower in ch.to_lowercase() {
                buf.extend_from_slice(lower.encode_utf8(&mut tmp).as_bytes());
            }
        }
        buf.push(0xFF);
    }
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    hasher.write(buf);
    hasher.finish()
}

pub fn normalized_hash(text: &str) -> u64 {
    normalized_hash_into(text, &mut Vec::new())
}

#[derive(Default)]
pub struct FilterReport {
    pub accepted: usize,
    pub rejected: HashMap<&'static str, usize>,
    pub rows: Vec<(String, usize, String)>,
    /// Kabul edilen kayitlarin dil etiketi satirlari: (shard, record, lang, confidence)
    pub language_rows: Vec<(String, usize, String, f64)>,
}

const DEDUP_PARTITIONS: usize = 256;

fn partition_of_hash(hash: u64) -> usize {
    (hash % DEDUP_PARTITIONS as u64) as usize
}

/// `shard_00042.txt` benzeri bir addaki sayiyi `start_index` kadar kaydirir.
/// Sayi bulunamazsa hata: cakismayi onlemek icin adlandirma kurali zorunlu.
pub fn offset_shard_name(name: &str, start_index: usize) -> Result<String, String> {
    let dot = name.rfind('.').unwrap_or(name.len());
    let stem = &name[..dot];
    let digits_start = stem
        .rfind(|c: char| !c.is_ascii_digit())
        .map(|i| i + 1)
        .unwrap_or(0);
    let digits = &stem[digits_start..];
    if digits.is_empty() {
        return Err(format!(
            "shard adinda sayi yok ({name}); start_index icin 'name_00000.txt' bicimi gerekli"
        ));
    }
    let number: usize = digits
        .parse()
        .map_err(|e| format!("shard numarasi okunamadi ({name}): {e}"))?;
    Ok(format!(
        "{}{:0width$}{}",
        &name[..digits_start],
        start_index + number,
        &name[dot..],
        width = digits.len(),
    ))
}

fn process_shard(
    shard: &Path,
    output: &Path,
    seen: &[Mutex<HashSet<u64>>],
    start_index: usize,
) -> Result<(usize, Vec<(String, usize, String)>, Vec<(String, usize, String, f64)>), String> {
    let input_name = shard
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let shard_name = offset_shard_name(&input_name, start_index)?;
    let bytes = fs::read(shard).map_err(|e| e.to_string())?;
    let spans = split_raw_spans(&bytes);
    let mut out = BufWriter::with_capacity(
        256 * 1024,
        fs::File::create(output.join(&shard_name))
            .map_err(|e| format!("cikti shard olusturulamadi: {e}"))?,
    );
    let mut accepted = 0usize;
    let mut rows: Vec<(String, usize, String)> = Vec::new();
    let mut language_rows: Vec<(String, usize, String, f64)> = Vec::new();
    let mut hash_buf: Vec<u8> = Vec::new();
    for (index, &(start, end)) in spans.iter().enumerate() {
        let record_number = index + 1;
        let text = match std::str::from_utf8(&bytes[start..end]) {
            Ok(t) => t,
            Err(_) => {
                rows.push((shard_name.clone(), record_number, "invalid_utf8".into()));
                continue;
            }
        };
        if let Some(reason) = rejection_reason(text) {
            rows.push((shard_name.clone(), record_number, reason.to_string()));
            continue;
        }
        let hash = normalized_hash_into(text, &mut hash_buf);
        let partition = &seen[partition_of_hash(hash)];
        let mut guard = partition.lock().unwrap_or_else(|e| e.into_inner());
        if !guard.insert(hash) {
            rows.push((shard_name.clone(), record_number, "duplicate".into()));
            continue;
        }
        drop(guard);
        accepted += 1;
        let (lang, confidence) = detect_language(&text);
        // Manifest kayit numarasi cikti shard'indaki accepted sirayi gosterir
        // (tokenizer filtrelenmis shard'i okurken hizalanmasi icin).
        language_rows.push((shard_name.clone(), accepted, lang.to_string(), confidence));
        writeln!(out, "{text}\n").map_err(|e| e.to_string())?;
    }
    out.flush().map_err(|e| e.to_string())?;
    Ok((accepted, rows, language_rows))
}

/// Castirici adim: input dir altindaki .txt shard'lari `workers` is parcacigiyla
/// filtreler. Cikti dizini yeni ya da bos olmalidir; girdi dosyalarina dokunulmaz.
/// Not: paralel kopya elemede hangi shard'in ilk kopyayi tutacagi is parcacigi
/// zamanlamasina baglidir (toplam kabul/duplikasyon sayisi deterministiktir).
pub fn run_filter(
    input: &Path,
    output: &Path,
    workers: usize,
    start_index: usize,
) -> Result<FilterReport, String> {
    let workers = workers.max(1);
    if !input.is_dir() {
        return Err(format!("girdi dizini yok: {}", input.display()));
    }
    let input_abs = fs::canonicalize(input)
        .map_err(|e| format!("girdi cozümlenemedi: {e}"))?;
    if output.exists() {
        if !output.is_dir() {
            return Err(format!("cikti bir dizin degil: {}", output.display()));
        }
        if fs::read_dir(output).map_err(|e| e.to_string())?.next().is_some() {
            return Err(format!("cikti dizini bos olmali: {}", output.display()));
        }
        let output_abs = fs::canonicalize(output)
            .map_err(|e| format!("cikti cozümlenemedi: {e}"))?;
        if output_abs == input_abs {
            return Err("cikti dizini girdi ile ayni olamaz".to_string());
        }
    } else {
        fs::create_dir_all(output).map_err(|e| format!("cikti olusturulamadi: {e}"))?;
    }

    let mut shards: Vec<PathBuf> = Vec::new();
    for entry in fs::read_dir(input).map_err(|e| e.to_string())? {
        let path = entry.map_err(|e| e.to_string())?.path();
        let is_txt = path
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("txt"));
        if path.is_file() && is_txt {
            shards.push(path);
        }
    }
    shards.sort();

    let seen: Vec<Mutex<HashSet<u64>>> = (0..DEDUP_PARTITIONS)
        .map(|_| Mutex::new(HashSet::new()))
        .collect();
    let next_shard = AtomicUsize::new(0);
    let shard_refs: Vec<&Path> = shards.iter().map(PathBuf::as_path).collect();

    let partials: Vec<FilterReport> = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for _ in 0..workers {
            let seen_ref = &seen;
            let next_ref = &next_shard;
            let shards_ref = &shard_refs;
            let output_ref = output;
            handles.push(scope.spawn(move || {
                let mut local = FilterReport::default();
                loop {
                    let index = next_ref.fetch_add(1, Ordering::SeqCst);
                    if index >= shards_ref.len() {
                        break;
                    }
                    let (accepted, rows, language_rows) =
                        process_shard(shards_ref[index], output_ref, seen_ref, start_index)?;
                    local.accepted += accepted;
                    local.language_rows.extend(language_rows);
                    for (shard, number, reason) in rows {
                        *local
                            .rejected
                            .entry(match reason.as_str() {
                                "invalid_utf8" => "invalid_utf8",
                                "duplicate" => "duplicate",
                                "control_noise" => "control_noise",
                                "low_letter_ratio" => "low_letter_ratio",
                                "repeated_char" => "repeated_char",
                                "too_few_words" => "too_few_words",
                                "too_large" => "too_large",
                                _ => "too_short",
                            })
                            .or_insert(0) += 1;
                        local.rows.push((shard, number, reason));
                    }
                }
                Ok::<FilterReport, String>(local)
            }));
        }
        let mut results = Vec::new();
        for handle in handles {
            match handle.join() {
                Ok(Ok(partial)) => results.push(partial),
                Ok(Err(message)) => return Err(message),
                Err(_) => return Err("is parcacigi panikledi".to_string()),
            }
        }
        Ok::<Vec<FilterReport>, String>(results)
    })?;

    let mut report = FilterReport::default();
    for partial in partials {
        report.accepted += partial.accepted;
        for (reason, count) in partial.rejected {
            *report.rejected.entry(reason).or_insert(0) += count;
        }
        report.rows.extend(partial.rows);
        report.language_rows.extend(partial.language_rows);
    }
    report.rows.sort();
    report
        .language_rows
        .sort_by(|a, b| (a.0.as_str(), a.1).cmp(&(b.0.as_str(), b.1)));

    let mut csv = String::from("shard,record,reason\n");
    for (shard, number, reason) in &report.rows {
        csv.push_str(&format!("{shard},{number},{reason}\n"));
    }
    fs::write(output.join("filter_report.csv"), csv)
        .map_err(|e| format!("rapor yazilamadi: {e}"))?;

    let mut manifest = String::from("shard,record,lang,confidence\n");
    for (shard, number, lang, confidence) in &report.language_rows {
        manifest.push_str(&format!("{shard},{number},{lang},{confidence:.4}\n"));
    }
    fs::write(output.join("language_manifest.csv"), manifest)
        .map_err(|e| format!("dil manifesti yazilamadi: {e}"))?;
    Ok(report)
}

/// Ham baytlarda bos satirla ayrilmis kayit araliklari (kopyasiz dilimler).
fn split_raw_spans(bytes: &[u8]) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let mut record_start: Option<usize> = None;
    let mut index = 0usize;
    while index < bytes.len() {
        let line_end = bytes[index..]
            .iter()
            .position(|b| *b == b'\n')
            .map(|p| index + p)
            .unwrap_or(bytes.len());
        let line = &bytes[index..line_end];
        let blank = line
            .iter()
            .all(|b| *b == b' ' || *b == b'\t' || *b == b'\r');
        if blank {
            if let Some(start) = record_start.take() {
                spans.push((start, index));
            }
        } else if record_start.is_none() {
            record_start = Some(index);
        }
        index = line_end + 1;
    }
    if let Some(start) = record_start {
        spans.push((start, bytes.len()));
    }
    spans
}

// ---------------------------------------------------------------------------
// Tokenizer (bkz. docs/btid-format.md)
// ---------------------------------------------------------------------------

pub const BOS_ID: u16 = 256;
pub const EOS_ID: u16 = 257;
pub const PAD_ID: u16 = 258;
pub const UNK_ID: u16 = 259;
pub const FIRST_LEARNED_ID: u16 = 260;

pub fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 14695981039346656037;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(1099511628211);
    }
    hash
}

pub struct Vocab {
    pub entries: Vec<Vec<u8>>,
    index: HashMap<Vec<u8>, u16>,
}

impl Vocab {
    pub fn new(entries: Vec<Vec<u8>>) -> Self {
        let mut index = HashMap::new();
        for (offset, entry) in entries.iter().enumerate() {
            index.insert(entry.clone(), FIRST_LEARNED_ID + offset as u16);
        }
        Self { entries, index }
    }

    pub fn total_size(&self) -> usize {
        FIRST_LEARNED_ID as usize + self.entries.len()
    }

    fn longest_match(&self, bytes: &[u8], pos: usize) -> Option<(u16, usize)> {
        let max_len = 8.min(bytes.len() - pos);
        for len in (2..=max_len).rev() {
            if let Some(&id) = self.index.get(&bytes[pos..pos + len]) {
                return Some((id, len));
            }
        }
        None
    }

    pub fn encode(&self, text: &str) -> Vec<u16> {
        let bytes = text.as_bytes();
        let mut tokens = Vec::new();
        let mut pos = 0;
        while pos < bytes.len() {
            match self.longest_match(bytes, pos) {
                Some((id, len)) => {
                    tokens.push(id);
                    pos += len;
                }
                None => {
                    tokens.push(bytes[pos] as u16);
                    pos += 1;
                }
            }
        }
        tokens
    }

    pub fn encode_document(&self, text: &str) -> Vec<u16> {
        let mut tokens = vec![BOS_ID];
        tokens.extend(self.encode(text));
        tokens.push(EOS_ID);
        tokens
    }

    pub fn decode(&self, tokens: &[u16]) -> Vec<u8> {
        let mut out = Vec::new();
        for &token in tokens {
            match token {
                0..=255 => out.push(token as u8),
                BOS_ID => {}
                EOS_ID => out.extend_from_slice(b"\n\n"),
                PAD_ID => {}
                UNK_ID => out.push(b'?'),
                _ => {
                    let index = (token - FIRST_LEARNED_ID) as usize;
                    if let Some(entry) = self.entries.get(index) {
                        out.extend_from_slice(entry);
                    }
                }
            }
        }
        out
    }
}

pub fn write_vocab(path: &Path, entries: &[Vec<u8>]) -> Result<(), String> {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"BVOC");
    bytes.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    for entry in entries {
        if entry.is_empty() || entry.len() > 255 {
            return Err("sozluk girdisi bos ya da cok uzun".to_string());
        }
        bytes.push(entry.len() as u8);
        bytes.extend_from_slice(entry);
    }
    fs::write(path, bytes).map_err(|e| format!("sozluk yazilamadi: {e}"))
}

pub fn read_vocab(path: &Path) -> Result<Vocab, String> {
    let bytes = fs::read(path).map_err(|e| format!("sozluk okunamadi: {e}"))?;
    if bytes.len() < 8 || &bytes[0..4] != b"BVOC" {
        return Err("sozluk bicimi gecersiz (magic BVOC bekleniyor)".to_string());
    }
    let count = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
    let mut entries = Vec::with_capacity(count);
    let mut pos = 8;
    for _ in 0..count {
        if pos >= bytes.len() {
            return Err("sozluk kesik: girdi yok".to_string());
        }
        let len = bytes[pos] as usize;
        pos += 1;
        if pos + len > bytes.len() {
            return Err("sozluk kesik: girdi tasdi".to_string());
        }
        entries.push(bytes[pos..pos + len].to_vec());
        pos += len;
    }
    if pos != bytes.len() {
        return Err("sozluk sonunda fazladan bayt var".to_string());
    }
    Ok(Vocab::new(entries))
}

pub fn vocab_fingerprint(path: &Path) -> Result<u64, String> {
    let bytes = fs::read(path).map_err(|e| format!("sozluk okunamadi: {e}"))?;
    Ok(fnv1a64(&bytes))
}

fn trim_to_utf8(slice: &[u8]) -> &[u8] {
    let mut start = 0;
    let mut end = slice.len();
    loop {
        match std::str::from_utf8(&slice[start..end]) {
            Ok(_) => return &slice[start..end],
            Err(e) => {
                if e.valid_up_to() > 0 && start == 0 {
                    start = e.valid_up_to();
                } else if end > start {
                    end -= e.error_len().unwrap_or(1);
                    if e.error_len().is_none() {
                        end = slice.len() - (slice.len() - start) % 4;
                        // Son karakter sinirini bulmak icin geriye dogru daralt.
                        while end > start
                            && std::str::from_utf8(&slice[start..end]).is_err()
                        {
                            end -= 1;
                        }
                        return &slice[start..end];
                    }
                } else {
                    return &[];
                }
            }
        }
    }
}

fn count_substrings<'a>(texts: &'a [String], counts: &mut HashMap<&'a [u8], u64>) {
    for text in texts {
        let bytes = text.as_bytes();
        let boundaries: Vec<usize> = text
            .char_indices()
            .map(|(i, _)| i)
            .chain(std::iter::once(bytes.len()))
            .collect();
        for (char_index, &start) in boundaries.iter().enumerate() {
            for char_len in 2..=8usize {
                let Some(&end) = boundaries.get(char_index + char_len) else {
                    break;
                };
                *counts.entry(&bytes[start..end]).or_insert(0) += 1;
            }
        }
    }
}

fn select_entries(
    counts: &HashMap<&[u8], u64>,
    wanted: usize,
) -> Vec<Vec<u8>> {
    let mut scored: Vec<(&&[u8], u64)> = counts.iter().map(|(k, &v)| (k, v)).collect();
    scored.sort_by(|a, b| {
        let score_a = b.1 * (b.0.len() as u64 - 1);
        let score_b = a.1 * (a.0.len() as u64 - 1);
        score_a
            .cmp(&score_b)
            .then(b.0.len().cmp(&a.0.len()))
            .then(a.0.cmp(b.0))
    });
    scored.into_iter().take(wanted).map(|(k, _)| k.to_vec()).collect()
}

/// Sozluk egitimi: shard basina deterministik ornekleme + siklik*uzunluk siralamasi.
pub fn train_vocab(
    shards: &[PathBuf],
    vocab_size: usize,
    sample_bytes_per_shard: usize,
) -> Result<Vec<Vec<u8>>, String> {
    if !(260..=65535).contains(&vocab_size) {
        return Err("vocab_size 260..=65535 araliginda olmali (u16 token siniri)".to_string());
    }
    let mut texts: Vec<String> = Vec::new();
    for shard in shards {
        let bytes = fs::read(shard).map_err(|e| e.to_string())?;
        if bytes.is_empty() {
            continue;
        }
        let sample: &[u8] = if bytes.len() <= sample_bytes_per_shard {
            &bytes
        } else {
            let file_name = shard
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            let offset = (fnv1a64(file_name.as_bytes()) % bytes.len() as u64) as usize;
            let end = (offset + sample_bytes_per_shard).min(bytes.len());
            &bytes[offset..end]
        };
        let trimmed = trim_to_utf8(sample);
        if let Ok(text) = std::str::from_utf8(trimmed) {
            texts.push(text.to_string());
        }
    }
    let mut counts = HashMap::new();
    count_substrings(&texts, &mut counts);
    Ok(select_entries(&counts, vocab_size - 260))
}

/// Dil manifestinden dengeli ornekleme: her dil ayni bayt butcesini alir.
/// `root` manifest'teki goreceli yollarin kokudur (or. "tr/general/shard_00000.txt").
pub fn train_vocab_balanced(
    shards: &[PathBuf],
    manifest_path: &Path,
    vocab_size: usize,
    sample_bytes_per_shard: usize,
    root: Option<&Path>,
) -> Result<Vec<Vec<u8>>, String> {
    if !(260..=65535).contains(&vocab_size) {
        return Err("vocab_size 260..=65535 araliginda olmali (u16 token siniri)".to_string());
    }
    // (shard adi, kayit no) -> dil
    let manifest_text =
        fs::read_to_string(manifest_path).map_err(|e| format!("manifest okunamadi: {e}"))?;
    let mut lang_of: HashMap<(String, usize), String> = HashMap::new();
    for line in manifest_text.lines().skip(1) {
        let parts: Vec<&str> = line.split(',').collect();
        if parts.len() >= 3 {
            if let Ok(record) = parts[1].parse::<usize>() {
                lang_of.insert((parts[0].to_string(), record), parts[2].to_string());
                // Dosya adi ile de erisilebilir yap (tek dizinli kosularda uyumluluk).
                let base = parts[0].rsplit('/').next().unwrap_or(parts[0]);
                lang_of.insert((base.to_string(), record), parts[2].to_string());
            }
        }
    }
    let mut by_lang: HashMap<String, Vec<String>> = HashMap::new();
    for shard in shards {
        let shard_name = shard
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let parent_name = shard
            .parent()
            .and_then(|p| p.file_name())
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let relative_name = format!("{parent_name}/{shard_name}");
        let root_relative_name = match root {
            Some(root_path) => shard
                .strip_prefix(root_path)
                .map(|p| p.to_string_lossy().replace('\\', "/"))
                .unwrap_or_else(|_| relative_name.clone()),
            None => relative_name.clone(),
        };
        let text = fs::read_to_string(shard).map_err(|e| e.to_string())?;
        for (index, record) in split_records(&text).iter().enumerate() {
            let lang = lang_of
                .get(&(root_relative_name.clone(), index + 1))
                .or_else(|| lang_of.get(&(relative_name.clone(), index + 1)))
                .or_else(|| lang_of.get(&(shard_name.clone(), index + 1)))
                .cloned()
                .unwrap_or_else(|| "other".to_string());
            by_lang.entry(lang).or_default().push(record.clone());
        }
    }
    // TR ve EN ikisi de varsa diger etiketleri (other/und) orneklem disina al:
    // amac iki dilde esit butce; kod kayitlari byte fallback ile yine kodlanir.
    let mut languages: Vec<String> = by_lang.keys().cloned().collect();
    if languages.iter().any(|l| l == "tr") && languages.iter().any(|l| l == "en") {
        languages.retain(|l| l == "tr" || l == "en");
    }
    if languages.is_empty() {
        return Err("manifestte dil bulunamadi".to_string());
    }
    let total_budget = sample_bytes_per_shard * shards.len();
    let per_lang_budget = total_budget / languages.len();
    let mut texts: Vec<String> = Vec::new();
    for lang in &languages {
        let records = &by_lang[lang];
        let mut used = 0usize;
        let mut index = 0usize;
        while used < per_lang_budget && !records.is_empty() {
            let record = &records[index % records.len()];
            texts.push(record.clone());
            used += record.len();
            index += 1;
            if index >= records.len() * 4 {
                break;
            }
        }
    }
    let mut counts = HashMap::new();
    count_substrings(&texts, &mut counts);
    Ok(select_entries(&counts, vocab_size - 260))
}

pub fn write_btok(
    path: &Path,
    tokens: &[u16],
    vocab_size: usize,
    fingerprint: u64,
) -> Result<(), String> {
    let mut bytes = Vec::with_capacity(20 + tokens.len() * 2);
    bytes.extend_from_slice(b"BTID");
    bytes.extend_from_slice(&2u16.to_le_bytes());
    bytes.extend_from_slice(&0u16.to_le_bytes());
    bytes.extend_from_slice(&(vocab_size as u32).to_le_bytes());
    bytes.extend_from_slice(&fingerprint.to_le_bytes());
    for token in tokens {
        bytes.extend_from_slice(&token.to_le_bytes());
    }
    fs::write(path, bytes).map_err(|e| format!("btok yazilamadi: {e}"))
}

pub fn read_btok(path: &Path) -> Result<(usize, u64, Vec<u16>), String> {
    let bytes = fs::read(path).map_err(|e| format!("btok okunamadi: {e}"))?;
    if bytes.len() < 20 || &bytes[0..4] != b"BTID" {
        return Err("BTID magic gecersiz".to_string());
    }
    let version = u16::from_le_bytes(bytes[4..6].try_into().unwrap());
    if version != 2 {
        return Err(format!("desteklenmeyen BTID surumu: {version}"));
    }
    let vocab_size = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
    let fingerprint = u64::from_le_bytes(bytes[12..20].try_into().unwrap());
    if (bytes.len() - 20) % 2 != 0 {
        return Err("BTID token alani tek baytli (kesik)".to_string());
    }
    let mut tokens = Vec::with_capacity((bytes.len() - 20) / 2);
    for chunk in bytes[20..].chunks_exact(2) {
        tokens.push(u16::from_le_bytes(chunk.try_into().unwrap()));
    }
    Ok((vocab_size, fingerprint, tokens))
}

/// Dizin agacindaki tum .txt dosyalarini sirali dondurur (recursive).
pub fn collect_txt_files(dir: &Path) -> Result<Vec<PathBuf>, String> {
    let mut files = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(current) = stack.pop() {
        for entry in fs::read_dir(&current).map_err(|e| e.to_string())? {
            let path = entry.map_err(|e| e.to_string())?.path();
            if path.is_dir() {
                stack.push(path);
            } else if path
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("txt"))
            {
                files.push(path);
            }
        }
    }
    files.sort();
    Ok(files)
}

pub fn encode_doc_dir(
    vocab_path: &Path,
    input: &Path,
    output: &Path,
    workers: usize,
    start_index: usize,
) -> Result<usize, String> {
    let vocab = read_vocab(vocab_path)?;
    let fingerprint = vocab_fingerprint(vocab_path)?;
    if !input.is_dir() {
        return Err(format!("girdi dizini yok: {}", input.display()));
    }
    if output.exists()
        && output.is_dir()
        && fs::read_dir(output).map_err(|e| e.to_string())?.next().is_some()
    {
        return Err(format!("cikti dizini bos olmali: {}", output.display()));
    }
    fs::create_dir_all(output).map_err(|e| e.to_string())?;
    let shards = collect_txt_files(input)?;
    let workers = workers.max(1);
    let next_shard = std::sync::atomic::AtomicUsize::new(0);
    let vocab_ref = &vocab;
    let shards_ref = &shards;
    let input_ref = input;
    let output_ref = output;
    let written = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for _ in 0..workers {
            let next_ref = &next_shard;
            handles.push(scope.spawn(move || -> Result<usize, String> {
                let mut count = 0usize;
                loop {
                    let index = next_ref.fetch_add(1, Ordering::SeqCst);
                    if index >= shards_ref.len() {
                        break;
                    }
                    let shard = shards_ref[index].as_path();
                    let text = fs::read_to_string(shard).map_err(|e| e.to_string())?;
                    let mut tokens = Vec::new();
                    for record in split_records(&text) {
                        tokens.extend(vocab_ref.encode_document(&record));
                    }
                    let relative = shard.strip_prefix(input_ref).unwrap_or(shard);
                    let out_path = match relative.file_name().map(|n| n.to_string_lossy()) {
                        Some(name) if start_index > 0 => {
                            let shifted = offset_shard_name(&name, start_index)?;
                            output_ref
                                .join(relative.parent().unwrap_or(Path::new("")))
                                .join(shifted)
                                .with_extension("btok")
                        }
                        _ => output_ref.join(relative).with_extension("btok"),
                    };
                    if let Some(parent) = out_path.parent() {
                        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
                    }
                    write_btok(&out_path, &tokens, vocab_ref.total_size(), fingerprint)?;
                    count += 1;
                }
                Ok(count)
            }));
        }
        let mut total = 0usize;
        for handle in handles {
            match handle.join() {
                Ok(Ok(count)) => total += count,
                Ok(Err(message)) => return Err(message),
                Err(_) => return Err("is parcacigi panikledi".to_string()),
            }
        }
        Ok::<usize, String>(total)
    })?;
    Ok(written)
}

pub fn decode_btok(
    vocab_path: &Path,
    btok_path: &Path,
    out_path: &Path,
) -> Result<(), String> {
    let vocab = read_vocab(vocab_path)?;
    let expected_fingerprint = vocab_fingerprint(vocab_path)?;
    let (vocab_size, fingerprint, tokens) = read_btok(btok_path)?;
    if vocab_size != vocab.total_size() || fingerprint != expected_fingerprint {
        return Err("sozluk boyutu/parmak izi uyusmazligi".to_string());
    }
    let decoded = vocab.decode(&tokens);
    fs::write(out_path, decoded).map_err(|e| format!("cikti yazilamadi: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn long_text(_fill: char, words: usize) -> String {
        // >=200 bayt, kelime sayisi yeterli, cesitli harfli ornek metin
        let mut text = (0..words)
            .map(|i| format!("soz{i:03}"))
            .collect::<Vec<_>>()
            .join(" ");
        let mut extra = 0;
        while text.len() < 220 {
            text.push_str(&format!(" eksoz{extra}"));
            extra += 1;
        }
        text
    }

    #[test]
    fn splits_on_blank_lines_with_crlf_and_spaces() {
        let text = "bir\niki\r\n \t\nuc\r\ndort\n\n\nbes";
        assert_eq!(split_records(text), vec!["bir\niki", "uc\ndort", "bes"]);
    }

    #[test]
    fn accepts_normal_record() {
        assert_eq!(rejection_reason(&long_text('a', 40)), None);
    }

    #[test]
    fn rejects_short() {
        assert_eq!(rejection_reason("kisa metin"), Some("too_short"));
    }

    #[test]
    fn rejects_too_few_words() {
        let text = "a".repeat(300);
        assert_eq!(rejection_reason(&text), Some("too_few_words"));
    }

    #[test]
    fn rejects_low_letter_ratio() {
        let text = "!".repeat(300) + " " + &"kelime ".repeat(35);
        // gorunur karakterlerin cogu noktalama
        assert_eq!(rejection_reason(&text), Some("low_letter_ratio"));
    }

    #[test]
    fn rejects_repeated_char() {
        let mut text = "a".repeat(500);
        text.push_str(&" b".repeat(35));
        assert_eq!(rejection_reason(&text), Some("repeated_char"));
    }

    #[test]
    fn rejects_control_noise() {
        let mut text = long_text('b', 40);
        text.push('\u{1}');
        text.push('\u{2}');
        text.push('\u{7}');
        assert_eq!(rejection_reason(&text), Some("control_noise"));
    }

    #[test]
    fn dedup_normalizes_case_and_whitespace() {
        let a = normalize_for_dedup("Merhaba  Dunya\nIyi");
        let b = normalize_for_dedup("merhaba dunya iyi");
        assert_eq!(a, b);
    }

    #[test]
    fn detects_turkish_and_english() {
        let (tr, _) = detect_language(
            "Türkiye Cumhuriyeti'nin başkenti Ankara'dır ve şehir İç Anadolu'da yer alır. \
             Ulaşım ağı metro ve otobüs hatlarıyla oldukça geniştir.",
        );
        assert_eq!(tr, "tr");
        let (en, _) = detect_language(
            "Machine learning models learn patterns from large amounts of text data \
             by adjusting billions of parameters during training over many epochs.",
        );
        assert_eq!(en, "en");
    }

    #[test]
    fn offset_shard_name_shifts_number() {
        assert_eq!(offset_shard_name("shard_00042.txt", 476).unwrap(), "shard_00518.txt");
        assert_eq!(offset_shard_name("shard_00000.txt", 0).unwrap(), "shard_00000.txt");
        assert_eq!(offset_shard_name("s7.txt", 3).unwrap(), "s10.txt");
        assert!(offset_shard_name("shard.txt", 1).is_err());
    }

    fn run_filter_end_to_end() {
        let base = std::env::temp_dir().join(format!(
            "bozkurt-filter-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let input = base.join("in");
        let output = base.join("out");
        fs::create_dir_all(&input).unwrap();
        let good = long_text('g', 40);
        let dup = good.to_uppercase();
        let invalid: &[u8] = b"\xff\xfe bozuk \xff";
        let mut shard = String::new();
        shard.push_str(&good);
        shard.push_str("\n\n");
        shard.push_str(&dup);
        shard.push_str("\n\n");
        shard.push_str("kisa\n");
        let mut bytes = shard.into_bytes();
        bytes.extend_from_slice(b"\n\n");
        bytes.extend_from_slice(invalid);
        bytes.push(b'\n');
        fs::write(input.join("shard_00000.txt"), &bytes).unwrap();

        let report = run_filter(&input, &output, 1, 0).unwrap();
        assert_eq!(report.accepted, 1);
        assert_eq!(report.rejected.get("duplicate"), Some(&1));
        assert_eq!(report.rejected.get("too_short"), Some(&1));
        assert_eq!(report.rejected.get("invalid_utf8"), Some(&1));
        let kept = fs::read_to_string(output.join("shard_00000.txt")).unwrap();
        assert!(kept.contains(&good));
        assert!(output.join("filter_report.csv").exists());
        let manifest = fs::read_to_string(output.join("language_manifest.csv")).unwrap();
        assert!(manifest.contains("shard_00000.txt,1,"), "{manifest}");
        fs::remove_dir_all(&base).unwrap();
    }

    #[test]
    fn run_filter_parallel_dedup() {
        let base = std::env::temp_dir().join(format!(
            "bozkurt-filter-test3-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let input = base.join("in");
        let output = base.join("out");
        fs::create_dir_all(&input).unwrap();
        let shared = long_text('s', 40);
        for shard_index in 0..4 {
            let unique = (0..40)
                .map(|i| format!("hece{shard_index}{i:02}"))
                .collect::<Vec<_>>()
                .join(" ");
            let mut body = unique;
            while body.len() < 220 {
                body.push_str(" ekhece");
            }
            fs::write(
                input.join(format!("shard_{shard_index:05}.txt")),
                format!("{body}\n\n{shared}\n"),
            )
            .unwrap();
        }
        let report = run_filter(&input, &output, 4, 0).unwrap();
        assert_eq!(report.accepted, 5);
        assert_eq!(report.rejected.get("duplicate"), Some(&3));
        assert_eq!(report.rows.len(), 3);
        fs::remove_dir_all(&base).unwrap();
    }

    #[test]
    fn tokenizer_train_encode_decode_roundtrip() {
        let base = std::env::temp_dir().join(format!(
            "bozkurt-tok-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let filtered = base.join("filtered");
        let tokenized = base.join("tokenized");
        fs::create_dir_all(&filtered).unwrap();
        let tr = "Türkiye Cumhuriyeti'nin başkenti Ankara'dır. Ankara İç Anadolu Bölgesi'nde yer alır ve ülkenin siyasi merkezidir. ";
        let en = "Machine learning models learn patterns from large amounts of text data by adjusting parameters during training epochs. ";
        let record_tr = tr.repeat(8);
        let record_en = en.repeat(8);
        fs::write(
            filtered.join("shard_00000.txt"),
            format!("{record_tr}\n\n{record_en}\n"),
        )
        .unwrap();

        let shards = vec![filtered.join("shard_00000.txt")];
        let entries = train_vocab(&shards, 512, 65536).unwrap();
        assert_eq!(entries.len(), 512 - 260);
        let vocab_path = base.join("test.vocab");
        write_vocab(&vocab_path, &entries).unwrap();
        let vocab = read_vocab(&vocab_path).unwrap();
        assert_eq!(vocab.entries, entries);
        assert_eq!(vocab.total_size(), 512);

        let doc = vocab.encode_document("Ankara");
        assert_eq!(doc.first(), Some(&BOS_ID));
        assert_eq!(doc.last(), Some(&EOS_ID));

        let written = encode_doc_dir(&vocab_path, &filtered, &tokenized, 2, 0).unwrap();
        assert_eq!(written, 1);
        let (vocab_size, fingerprint, tokens) = read_btok(&tokenized.join("shard_00000.btok")).unwrap();
        assert_eq!(vocab_size, 512);
        assert_eq!(fingerprint, vocab_fingerprint(&vocab_path).unwrap());
        assert_eq!(tokens.iter().filter(|&&t| t == BOS_ID).count(), 2);
        assert_eq!(tokens.iter().filter(|&&t| t == EOS_ID).count(), 2);

        let out_txt = base.join("roundtrip.txt");
        decode_btok(&vocab_path, &tokenized.join("shard_00000.btok"), &out_txt).unwrap();
        let decoded = fs::read_to_string(&out_txt).unwrap();
        assert!(decoded.contains("Ankara'dır"));
        assert!(decoded.contains("Machine learning"));
        fs::remove_dir_all(&base).unwrap();
    }

    #[test]
    fn tokenizer_balanced_training_uses_both_languages() {
        let base = std::env::temp_dir().join(format!(
            "bozkurt-tok-test2-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let filtered = base.join("filtered");
        fs::create_dir_all(&filtered).unwrap();
        let tr = "Ankara Türkiye'nin başkentidir ve İç Anadolu'da bulunur. ".repeat(30);
        let en = "Machine learning models learn patterns from text data during training. ".repeat(30);
        fs::write(
            filtered.join("shard_00000.txt"),
            format!("{tr}\n\n{en}\n"),
        )
        .unwrap();
        let manifest = base.join("language_manifest.csv");
        fs::write(
            &manifest,
            "shard,record,lang,confidence\nshard_00000.txt,1,tr,1.0\nshard_00000.txt,2,en,1.0\n",
        )
        .unwrap();
        let shards = vec![filtered.join("shard_00000.txt")];
        let entries = train_vocab_balanced(&shards, &manifest, 512, 8192, None).unwrap();
        let has_tr = entries.iter().any(|e| e.windows(6).any(|w| w == b"Ankara"));
        let has_en = entries.iter().any(|e| e.windows(7).any(|w| w == b"Machine"));
        assert!(has_tr && has_en, "iki dilden de alt diziler bekleniyor");
        fs::remove_dir_all(&base).unwrap();
    }

    #[test]
    fn run_filter_rejects_nonempty_output() {
        let base = std::env::temp_dir().join(format!(
            "bozkurt-filter-test2-{}",
            std::process::id()
        ));
        let input = base.join("in");
        let output = base.join("out");
        fs::create_dir_all(&input).unwrap();
        fs::create_dir_all(&output).unwrap();
        fs::write(output.join("x.txt"), "x").unwrap();
        assert!(run_filter(&input, &output, 1, 0).is_err());
        fs::remove_dir_all(&base).unwrap();
    }
}
