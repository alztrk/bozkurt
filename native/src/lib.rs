//! Bozkurt veri hatti ortak kutuphanesi.
//!
//! Format sozlesmesi: archive/docs/btid-format.md (BTID v2).

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::fs;
use std::hash::Hasher;
use std::io::{BufWriter, Write as _};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

pub mod hashing;

pub const MAX_RECORD_BYTES: usize = 1024 * 1024;
pub const MIN_RECORD_BYTES: usize = 200;
pub const MIN_WORDS: usize = 30;
pub const MIN_LETTER_RATIO: f64 = 0.55;
pub const MAX_CONTROL_RATIO: f64 = 0.01;
pub const MAX_REPEATED_RATIO: f64 = 0.45;

pub mod arith;
pub mod batcher;
pub mod dedup;
pub mod btid;
pub mod packer;
#[cfg(feature = "python")]
pub mod python;
pub mod text;
pub use text::split_records;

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

#[derive(Clone, Copy)]
struct RecordVerdict {
    hash: u64,
    conf: f32,
    lang: u8,
    reason: u8, // 0 = aday; 1 invalid_utf8, 2 too_short, 3 too_few_words, 4 control_noise, 5 low_letter_ratio, 6 repeated_char, 7 too_large
}

fn reason_str(code: u8) -> &'static str {
    match code {
        1 => "invalid_utf8",
        2 => "too_short",
        3 => "too_few_words",
        4 => "control_noise",
        5 => "low_letter_ratio",
        6 => "repeated_char",
        7 => "too_large",
        _ => "duplicate",
    }
}

fn reason_code(reason: &str) -> u8 {
    match reason {
        "invalid_utf8" => 1,
        "too_short" => 2,
        "too_few_words" => 3,
        "control_noise" => 4,
        "low_letter_ratio" => 5,
        "repeated_char" => 6,
        _ => 7,
    }
}

fn lang_code(lang: &str) -> u8 {
    match lang {
        "tr" => 1,
        "en" => 2,
        "und" => 3,
        _ => 0,
    }
}

fn lang_str(code: u8) -> &'static str {
    match code {
        1 => "tr",
        2 => "en",
        3 => "und",
        _ => "other",
    }
}

/// Faz 1: shard'i kalite+hash yonunden inceler (yazmaz, dedup karari vermez).
fn analyze_shard(
    shard: &Path,
    start_index: usize,
) -> Result<(String, Vec<RecordVerdict>), String> {
    let input_name = shard
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let shard_name = offset_shard_name(&input_name, start_index)?;
    let bytes = fs::read(shard).map_err(|e| e.to_string())?;
    let spans = split_raw_spans(&bytes);
    let mut verdicts = Vec::with_capacity(spans.len());
    let mut hash_buf: Vec<u8> = Vec::new();
    for &(start, end) in &spans {
        let text = match std::str::from_utf8(&bytes[start..end]) {
            Ok(t) => t,
            Err(_) => {
                verdicts.push(RecordVerdict { hash: 0, conf: 0.0, lang: 0, reason: 1 });
                continue;
            }
        };
        if let Some(reason) = rejection_reason(text) {
            verdicts.push(RecordVerdict {
                hash: 0,
                conf: 0.0,
                lang: 0,
                reason: reason_code(reason),
            });
            continue;
        }
        let hash = normalized_hash_into(text, &mut hash_buf);
        let (lang, confidence) = detect_language(text);
        verdicts.push(RecordVerdict {
            hash,
            conf: confidence as f32,
            lang: lang_code(lang),
            reason: 0,
        });
    }
    Ok((shard_name, verdicts))
}

/// Faz 2: deterministik dedup karariyla (accept) shard'i yazar.
fn write_filtered_shard(
    shard: &Path,
    output: &Path,
    shard_name: &str,
    verdicts: &[RecordVerdict],
    accept: &[bool],
) -> Result<(usize, Vec<(String, usize, String)>, Vec<(String, usize, String, f64)>), String> {
    let bytes = fs::read(shard).map_err(|e| e.to_string())?;
    let spans = split_raw_spans(&bytes);
    let mut out = BufWriter::with_capacity(
        256 * 1024,
        fs::File::create(output.join(shard_name))
            .map_err(|e| format!("cikti shard olusturulamadi: {e}"))?,
    );
    let mut accepted = 0usize;
    let mut rows: Vec<(String, usize, String)> = Vec::new();
    let mut language_rows: Vec<(String, usize, String, f64)> = Vec::new();
    for (index, &(start, end)) in spans.iter().enumerate() {
        let record_number = index + 1;
        let verdict = &verdicts[index];
        if verdict.reason != 0 {
            rows.push((shard_name.to_string(), record_number, reason_str(verdict.reason).into()));
            continue;
        }
        if !accept[index] {
            rows.push((shard_name.to_string(), record_number, "duplicate".into()));
            continue;
        }
        let text = std::str::from_utf8(&bytes[start..end]).unwrap_or("");
        accepted += 1;
        // Manifest kayit numarasi cikti shard'indaki accepted sirayi gosterir.
        language_rows.push((
            shard_name.to_string(),
            accepted,
            lang_str(verdict.lang).to_string(),
            verdict.conf as f64,
        ));
        writeln!(out, "{text}\n").map_err(|e| e.to_string())?;
    }
    out.flush().map_err(|e| e.to_string())?;
    Ok((accepted, rows, language_rows))
}

/// Castirici adim: input dir altindaki .txt shard'lari `workers` is parcacigiyla
/// filtreler. Cikti dizini yeni ya da bos olmalidir; girdi dosyalarina dokunulmaz.
/// Dedup deterministiktir: inceleme paralel, kabul karari shard sirasiyla
/// tek parcacikta verilir (ilk kopya her zaman tutulur).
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

    let shard_refs: Vec<&Path> = shards.iter().map(PathBuf::as_path).collect();

    // Faz 1 (paralel): kalite + hash incelemesi, yazma yok.
    let next_shard = AtomicUsize::new(0);
    let analyzed: Vec<Vec<RecordVerdict>> = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for _ in 0..workers {
            let next_ref = &next_shard;
            let shards_ref = &shard_refs;
            handles.push(scope.spawn(move || {
                let mut local: Vec<(usize, Vec<RecordVerdict>)> = Vec::new();
                loop {
                    let index = next_ref.fetch_add(1, Ordering::SeqCst);
                    if index >= shards_ref.len() {
                        break;
                    }
                    let (_name, verdicts) = analyze_shard(shards_ref[index], start_index)?;
                    local.push((index, verdicts));
                }
                Ok::<Vec<(usize, Vec<RecordVerdict>)>, String>(local)
            }));
        }
        let mut slots: Vec<Option<Vec<RecordVerdict>>> =
            (0..shard_refs.len()).map(|_| None).collect();
        for handle in handles {
            match handle.join() {
                Ok(Ok(partial)) => {
                    for (index, verdicts) in partial {
                        slots[index] = Some(verdicts);
                    }
                }
                Ok(Err(message)) => return Err(message),
                Err(_) => return Err("is parcacigi panikledi".to_string()),
            }
        }
        Ok::<Vec<Vec<RecordVerdict>>, String>(
            slots.into_iter().map(|s| s.unwrap_or_default()).collect(),
        )
    })?;

    // Deterministik dedup: shard sirasiyla ilk kopya tutulur.
    let mut seen: HashSet<u64> = HashSet::new();
    let accepts: Vec<Vec<bool>> = analyzed
        .iter()
        .map(|verdicts| {
            verdicts
                .iter()
                .map(|v| v.reason == 0 && seen.insert(v.hash))
                .collect()
        })
        .collect();

    // Faz 2 (paralel): kararlara gore yazma.
    let next_shard = AtomicUsize::new(0);
    let partials: Vec<FilterReport> = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for _ in 0..workers {
            let next_ref = &next_shard;
            let shards_ref = &shard_refs;
            let analyzed_ref = &analyzed;
            let accepts_ref = &accepts;
            let output_ref = output;
            handles.push(scope.spawn(move || {
                let mut local = FilterReport::default();
                loop {
                    let index = next_ref.fetch_add(1, Ordering::SeqCst);
                    if index >= shards_ref.len() {
                        break;
                    }
                    let shard = shards_ref[index];
                    let input_name = shard
                        .file_name()
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_default();
                    let shard_name = offset_shard_name(&input_name, start_index)?;
                    let (accepted, rows, language_rows) = write_filtered_shard(
                        shard,
                        output_ref,
                        &shard_name,
                        &analyzed_ref[index],
                        &accepts_ref[index],
                    )?;
                    local.accepted += accepted;
                    local.language_rows.extend(language_rows);
                    for (shard_name, number, reason) in rows {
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
                        local.rows.push((shard_name, number, reason));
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
// Tokenizer (bkz. archive/docs/btid-format.md)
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

const NO_EDGE: u32 = u32::MAX;

/// Trie dugumu: bitis token'i (varsa) ve duz kenar dizisindeki araligi.
#[derive(Clone, Copy)]
struct TrieNode {
    token: Option<u16>,
    first: u32,
    count: u16,
}

/// Trie kenari (bayt -> cocuk dugum); her dugumun kenarlari bayta gore sirali.
#[derive(Clone, Copy)]
struct TrieEdge {
    byte: u8,
    child: u32,
}

pub struct Vocab {
    pub entries: Vec<Vec<u8>>,
    nodes: Vec<TrieNode>,
    edges: Vec<TrieEdge>,
    /// Kok dugumun ilk bayt -> cocuk tablosu (sicak yolda O(1)).
    root: [u32; 256],
}

impl Vocab {
    pub fn new(entries: Vec<Vec<u8>>) -> Self {
        // 1) Gecici komsuluk listeleriyle trie'yi kur.
        let mut adj: Vec<Vec<(u8, u32)>> = vec![Vec::new()];
        let mut tokens: Vec<Option<u16>> = vec![None];
        for (offset, entry) in entries.iter().enumerate() {
            let token = FIRST_LEARNED_ID + offset as u16;
            let mut node = 0usize;
            for &byte in entry {
                let child = match adj[node].iter().find(|(b, _)| *b == byte) {
                    Some((_, child)) => *child as usize,
                    None => {
                        let child = adj.len() as u32;
                        adj.push(Vec::new());
                        tokens.push(None);
                        adj[node].push((byte, child));
                        child as usize
                    }
                };
                node = child;
            }
            tokens[node] = Some(token);
        }
        // 2) Duz, sirali kenar dizisine indir.
        let mut nodes = Vec::with_capacity(adj.len());
        let mut edges = Vec::new();
        for (node_edges, token) in adj.iter().zip(tokens.iter()) {
            let mut sorted = node_edges.clone();
            sorted.sort_unstable_by_key(|(b, _)| *b);
            let first = edges.len() as u32;
            let count = sorted.len() as u16;
            for (byte, child) in sorted {
                edges.push(TrieEdge { byte, child });
            }
            nodes.push(TrieNode { token: *token, first, count });
        }
        // 3) Kok icin yogun tablo.
        let mut root = [NO_EDGE; 256];
        let r = nodes[0];
        for e in &edges[r.first as usize..(r.first + r.count as u32) as usize] {
            root[e.byte as usize] = e.child;
        }
        Self {
            entries,
            nodes,
            edges,
            root,
        }
    }

    pub fn total_size(&self) -> usize {
        FIRST_LEARNED_ID as usize + self.entries.len()
    }

    #[inline]
    fn child(&self, node: u32, byte: u8) -> Option<u32> {
        if node == 0 {
            let child = self.root[byte as usize];
            return (child != NO_EDGE).then_some(child);
        }
        let n = &self.nodes[node as usize];
        let slice = &self.edges[n.first as usize..(n.first + n.count as u32) as usize];
        slice
            .binary_search_by_key(&byte, |e| e.byte)
            .ok()
            .map(|i| slice[i].child)
    }

    fn longest_match(&self, bytes: &[u8], pos: usize) -> Option<(u16, usize)> {
        let mut node = 0u32;
        let mut best: Option<(u16, usize)> = None;
        for (i, &byte) in bytes[pos..].iter().enumerate() {
            match self.child(node, byte) {
                Some(child) => {
                    node = child;
                    // Tek baytlik ogrenilmis girdi eski davranista eslesmiyordu.
                    if i + 1 >= 2 {
                        if let Some(token) = self.nodes[node as usize].token {
                            best = Some((token, i + 1));
                        }
                    }
                }
                None => break,
            }
        }
        best
    }

    pub fn encode_into(&self, text: &str, tokens: &mut Vec<u16>) {
        let bytes = text.as_bytes();
        // Her bayt en az bir token uretir; ust sinir bayt sayisidir.
        tokens.reserve(bytes.len());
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
    }

    pub fn encode(&self, text: &str) -> Vec<u16> {
        let mut tokens = Vec::new();
        self.encode_into(text, &mut tokens);
        tokens
    }

    pub fn encode_document_into(&self, text: &str, tokens: &mut Vec<u16>) {
        tokens.push(BOS_ID);
        self.encode_into(text, tokens);
        tokens.push(EOS_ID);
    }

    pub fn encode_document(&self, text: &str) -> Vec<u16> {
        let mut tokens = Vec::with_capacity(text.len() + 2);
        self.encode_document_into(text, &mut tokens);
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
                    let entry = self
                        .entries
                        .get(index)
                        .unwrap_or_else(|| panic!("gecersiz token kimligi: {token}"));
                    out.extend_from_slice(entry);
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

fn count_substrings(texts: &[String], counts: &mut HashMap<Vec<u8>, u64>) {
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
                *counts.entry(bytes[start..end].to_vec()).or_insert(0) += 1;
            }
        }
    }
}

fn select_entries(
    counts: &HashMap<Vec<u8>, u64>,
    wanted: usize,
) -> Vec<Vec<u8>> {
    let mut scored: Vec<(&Vec<u8>, u64)> = counts.iter().map(|(k, &v)| (k, v)).collect();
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
    // Akisli sayim: ornek metinlerin tamami bellekte tutulmaz.
    let mut counts = HashMap::new();
    for shard in shards {
        let bytes = fs::read(shard).map_err(|e| e.to_string())?;
        if bytes.is_empty() {
            continue;
        }
        let sample: &[u8] = if bytes.len() <= sample_bytes_per_shard {
            &bytes
        } else {
            let offset =
                (fnv1a64(shard.to_string_lossy().as_bytes()) % bytes.len() as u64) as usize;
            let end = (offset + sample_bytes_per_shard).min(bytes.len());
            &bytes[offset..end]
        };
        let trimmed = trim_to_utf8(sample);
        if let Ok(text) = std::str::from_utf8(trimmed) {
            count_substrings(std::slice::from_ref(&text.to_string()), &mut counts);
        }
    }
    Ok(select_entries(&counts, vocab_size - 260))
}

fn pair_multiset(word: &[u32]) -> HashMap<(u32, u32), u32> {
    let mut counts = HashMap::new();
    for pair in word.windows(2) {
        *counts.entry((pair[0], pair[1])).or_insert(0) += 1;
    }
    counts
}

/// Gercek byte-level BPE: kelime frekanslari uzerinde iteratif birlesmeler.
///
/// Ornek metinler beyaz bosluga gore kelimelere ayrilir (her kelime basta bir
/// bosluk bayti tasir); her kelime sembol dizisidir. En sik cift birlesir,
/// yalniz o cifti iceren kelimeler guncellenir (artimli sayim + tembel heap).
pub fn train_vocab_bpe(
    shards: &[PathBuf],
    vocab_size: usize,
    sample_bytes_per_shard: usize,
) -> Result<Vec<Vec<u8>>, String> {
    if !(260..=65535).contains(&vocab_size) {
        return Err("vocab_size 260..=65535 araliginda olmali (u16 token siniri)".to_string());
    }
    let mut word_freq: HashMap<Vec<u8>, u64> = HashMap::new();
    for shard in shards {
        let bytes = fs::read(shard).map_err(|e| e.to_string())?;
        if bytes.is_empty() {
            continue;
        }
        let sample: &[u8] = if bytes.len() <= sample_bytes_per_shard {
            &bytes
        } else {
            let offset =
                (fnv1a64(shard.to_string_lossy().as_bytes()) % bytes.len() as u64) as usize;
            let end = (offset + sample_bytes_per_shard).min(bytes.len());
            &bytes[offset..end]
        };
        let trimmed = trim_to_utf8(sample);
        if let Ok(text) = std::str::from_utf8(trimmed) {
            for word in text.split_whitespace() {
                let mut key = Vec::with_capacity(word.len() + 1);
                key.push(b' ');
                key.extend_from_slice(word.as_bytes());
                *word_freq.entry(key).or_insert(0) += 1;
            }
        }
    }
    if word_freq.is_empty() {
        return Err("ornek metin bulunamadi".to_string());
    }

    let mut words: Vec<Vec<u32>> = Vec::with_capacity(word_freq.len());
    let mut freqs: Vec<u64> = Vec::with_capacity(word_freq.len());
    for (word, freq) in word_freq {
        words.push(word.iter().map(|&b| b as u32).collect());
        freqs.push(freq);
    }

    let mut pair_counts: HashMap<(u32, u32), u64> = HashMap::new();
    let mut pair_words: HashMap<(u32, u32), HashSet<u32>> = HashMap::new();
    for (index, word) in words.iter().enumerate() {
        for pair in word.windows(2) {
            let key = (pair[0], pair[1]);
            *pair_counts.entry(key).or_insert(0) += freqs[index];
            pair_words.entry(key).or_default().insert(index as u32);
        }
    }
    let mut heap: std::collections::BinaryHeap<(u64, u32, u32)> =
        pair_counts.iter().map(|(&(a, b), &c)| (c, a, b)).collect();

    let mut symbols: Vec<Vec<u8>> = (0..256u32).map(|b| vec![b as u8]).collect();
    let target = vocab_size - 260;
    let mut merges = 0usize;
    while merges < target {
        // Tembel heap: guncel olmayan girdiler atilir.
        let (count, a, b) = loop {
            let Some((count, a, b)) = heap.pop() else {
                return Ok(symbols[256..].to_vec());
            };
            if count < 2 {
                return Ok(symbols[256..].to_vec());
            }
            if pair_counts.get(&(a, b)).copied().unwrap_or(0) == count {
                break (count, a, b);
            }
        };
        let _ = count;
        // Sembol kimligi = sembol vektorundeki indeks (0..255 bayt, 256+ birlesim).
        let new_id = symbols.len() as u32;
        let mut merged = symbols[a as usize].clone();
        merged.extend_from_slice(&symbols[b as usize]);
        symbols.push(merged);
        merges += 1;

        let affected: Vec<u32> = pair_words
            .remove(&(a, b))
            .map(|set| set.into_iter().collect())
            .unwrap_or_default();
        pair_counts.remove(&(a, b));
        for word_index in affected {
            let freq = freqs[word_index as usize];
            let old_pairs = pair_multiset(&words[word_index as usize]);
            let mut out = Vec::with_capacity(words[word_index as usize].len());
            {
                let word = &words[word_index as usize];
                let mut i = 0;
                while i < word.len() {
                    if i + 1 < word.len() && word[i] == a && word[i + 1] == b {
                        out.push(new_id);
                        i += 2;
                    } else {
                        out.push(word[i]);
                        i += 1;
                    }
                }
            }
            words[word_index as usize] = out;
            let new_pairs = pair_multiset(&words[word_index as usize]);
            let mut keys: HashSet<(u32, u32)> = old_pairs.keys().copied().collect();
            keys.extend(new_pairs.keys().copied());
            for key in keys {
                let old = old_pairs.get(&key).copied().unwrap_or(0) as i64;
                let new = new_pairs.get(&key).copied().unwrap_or(0) as i64;
                if old == new {
                    continue;
                }
                let delta = (new - old) * freq as i64;
                let entry = pair_counts.entry(key).or_insert(0);
                if delta >= 0 {
                    *entry += delta as u64;
                } else {
                    *entry = entry.saturating_sub((-delta) as u64);
                }
                let current = *entry;
                if new > 0 {
                    pair_words.entry(key).or_default().insert(word_index);
                } else if let Some(set) = pair_words.get_mut(&key) {
                    set.remove(&word_index);
                }
                if current > 0 {
                    heap.push((current, key.0, key.1));
                } else {
                    pair_counts.remove(&key);
                }
            }
        }
    }
    Ok(symbols[256..].to_vec())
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
    // Akisli iki gecis: kayitlar bellekte biriktirilmez.
    // Gecis 1: dil bayt toplamlari; Gecis 2..5: butce dolana dek sayac.
    let lang_of_ref = &lang_of;
    let record_lang = |shard: &Path, index: usize| -> String {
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
        lang_of_ref
            .get(&(root_relative_name, index + 1))
            .or_else(|| lang_of_ref.get(&(relative_name, index + 1)))
            .or_else(|| lang_of_ref.get(&(shard_name, index + 1)))
            .cloned()
            .unwrap_or_else(|| "other".to_string())
    };
    let mut lang_bytes: HashMap<String, usize> = HashMap::new();
    for shard in shards {
        let text = fs::read_to_string(shard).map_err(|e| e.to_string())?;
        for (index, record) in split_records(&text).into_iter().enumerate() {
            *lang_bytes.entry(record_lang(shard, index)).or_insert(0) += record.len();
        }
    }
    // TR ve EN ikisi de varsa diger etiketleri (other/und) orneklem disina al:
    // amac iki dilde esit butce; kod kayitlari byte fallback ile yine kodlanir.
    let mut languages: Vec<String> = lang_bytes.keys().cloned().collect();
    if languages.iter().any(|l| l == "tr") && languages.iter().any(|l| l == "en") {
        languages.retain(|l| l == "tr" || l == "en");
    }
    if languages.is_empty() {
        return Err("manifestte dil bulunamadi".to_string());
    }
    let total_budget = sample_bytes_per_shard * shards.len();
    let per_lang_budget = total_budget / languages.len();
    let mut counts = HashMap::new();
    let mut taken: HashMap<String, usize> = HashMap::new();
    for _cycle in 0..4 {
        if languages.iter().all(|l| taken.get(l).copied().unwrap_or(0) >= per_lang_budget) {
            break;
        }
        for shard in shards {
            let text = fs::read_to_string(shard).map_err(|e| e.to_string())?;
            for (index, record) in split_records(&text).into_iter().enumerate() {
                let lang = record_lang(shard, index);
                if !languages.contains(&lang) {
                    continue;
                }
                let used = taken.entry(lang.clone()).or_insert(0);
                if *used >= per_lang_budget {
                    continue;
                }
                count_substrings(std::slice::from_ref(&record), &mut counts);
                *used += record.len();
            }
        }
    }
    Ok(select_entries(&counts, vocab_size - 260))
}

pub fn write_btok(
    path: &Path,
    tokens: &[u16],
    vocab_size: usize,
    fingerprint: u64,
) -> Result<(), String> {
    // Kopyasiz yazim: baslik + token baytlari dogrudan dosyaya.
    let mut header = [0u8; 20];
    header[0..4].copy_from_slice(b"BTID");
    header[4..6].copy_from_slice(&2u16.to_le_bytes());
    header[8..12].copy_from_slice(&(vocab_size as u32).to_le_bytes());
    header[12..20].copy_from_slice(&fingerprint.to_le_bytes());
    let mut file = fs::File::create(path).map_err(|e| format!("btok yazilamadi: {e}"))?;
    file.write_all(&header).map_err(|e| format!("btok yazilamadi: {e}"))?;
    if cfg!(target_endian = "little") {
        let raw = unsafe {
            std::slice::from_raw_parts(tokens.as_ptr() as *const u8, tokens.len() * 2)
        };
        file.write_all(raw).map_err(|e| format!("btok yazilamadi: {e}"))?;
    } else {
        for token in tokens {
            file.write_all(&token.to_le_bytes()).map_err(|e| format!("btok yazilamadi: {e}"))?;
        }
    }
    Ok(())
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
    let count = (bytes.len() - 20) / 2;
    let mut tokens = vec![0u16; count];
    let src = unsafe { bytes.as_ptr().add(20) };
    if cfg!(target_endian = "little") && (src as usize) % 2 == 0 {
        unsafe {
            std::ptr::copy_nonoverlapping(src as *const u16, tokens.as_mut_ptr(), count);
        }
    } else {
        for (dst, chunk) in tokens.iter_mut().zip(bytes[20..].chunks_exact(2)) {
            *dst = u16::from_le_bytes(chunk.try_into().unwrap());
        }
    }
    if tokens.iter().any(|&t| (t as u32) >= vocab_size as u32) {
        return Err(format!("shard token degeri sozluk disinda: {}", path.display()));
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
                // Tek buffer shard'lar arasi yeniden kullanilir (tahsis tekrarini onler).
                let mut tokens = Vec::new();
                loop {
                    let index = next_ref.fetch_add(1, Ordering::SeqCst);
                    if index >= shards_ref.len() {
                        break;
                    }
                    let shard = shards_ref[index].as_path();
                    let text = fs::read_to_string(shard).map_err(|e| e.to_string())?;
                    tokens.clear();
                    for record in split_records(&text) {
                        vocab_ref.encode_document_into(&record, &mut tokens);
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

/// Metin dizinindeki kayitlari kodlar ama YAZMAZ; toplam token sayisini doner.
pub fn count_doc_dir(vocab_path: &Path, input: &Path, workers: usize) -> Result<usize, String> {
    let vocab = read_vocab(vocab_path)?;
    let shards = collect_txt_files(input)?;
    let workers = workers.max(1);
    let next_shard = AtomicUsize::new(0);
    let vocab_ref = &vocab;
    let shards_ref = &shards;
    let partials: Vec<usize> = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for _ in 0..workers {
            let next_ref = &next_shard;
            handles.push(scope.spawn(move || -> Result<usize, String> {
                let mut total = 0usize;
                let mut tokens = Vec::new();
                loop {
                    let index = next_ref.fetch_add(1, Ordering::SeqCst);
                    if index >= shards_ref.len() {
                        break;
                    }
                    let text = fs::read_to_string(&shards_ref[index])
                        .map_err(|e| format!("{}: {e}", shards_ref[index].display()))?;
                    tokens.clear();
                    for record in split_records(&text) {
                        vocab_ref.encode_document_into(&record, &mut tokens);
                    }
                    total += tokens.len();
                }
                Ok(total)
            }));
        }
        let mut results = Vec::new();
        for handle in handles {
            match handle.join() {
                Ok(Ok(n)) => results.push(n),
                Ok(Err(e)) => return Err(e),
                Err(_) => return Err("is parcacigi panikledi".to_string()),
            }
        }
        Ok::<Vec<usize>, String>(results)
    })?;
    Ok(partials.into_iter().sum())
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

// ---------------------------------------------------------------------------
// Alt kume secimi (Python bozkurt.dataset.subset ile birebir ayni semantik:
// blake2b-8(salt + tokenlar) % 10000 ile dokuman secimi, %5 holdout.
// ---------------------------------------------------------------------------

pub struct SubsetReport {
    pub unique_tokens: u64,
    pub pool_tokens: u64,
    pub holdout_tokens: u64,
    pub epochs: u64,
    pub manifest_path: PathBuf,
}

/// Dokuman hash kesri binde biri: blake2b(digest_size=8) % 10000.
pub fn hash_permille(tokens: &[u16], salt: &str) -> u16 {
    let mut params = blake2b_simd::Params::new();
    params.hash_length(8);
    let mut state = params.to_state();
    state.update(salt.as_bytes());
    if cfg!(target_endian = "little") {
        let bytes = unsafe {
            std::slice::from_raw_parts(tokens.as_ptr() as *const u8, tokens.len() * 2)
        };
        state.update(bytes);
    } else {
        for token in tokens {
            state.update(&token.to_le_bytes());
        }
    }
    let out = state.finalize();
    let mut digest = [0u8; 8];
    digest.copy_from_slice(&out.as_bytes()[..8]);
    (u64::from_le_bytes(digest) % 10000) as u16
}

fn subset_fraction(size_name: &str) -> Result<f64, String> {
    match size_name {
        "50m" => Ok(0.50),
        "150m" => Ok(0.75),
        "300m" | "500m" | "750m" | "1b" => Ok(1.00),
        _ => Err(format!("bilinmeyen boyut: {size_name}")),
    }
}

fn nominal_params(size_name: &str) -> Result<u64, String> {
    // Python ModelConfig.parameter_count (baz preset) degerleri.
    match size_name {
        "50m" => Ok(50_148_864),
        "150m" => Ok(149_894_400),
        "300m" => Ok(299_414_528),
        "500m" => Ok(502_723_840),
        "750m" => Ok(747_778_560),
        "1b" => Ok(1_009_858_560),
        _ => Err(format!("bilinmeyen boyut: {size_name}")),
    }
}

fn category_share(category: &str) -> f64 {
    match category {
        "general" => 0.40,
        "culture" => 0.20,
        "history" => 0.15,
        "code" => 0.15,
        "math" => 0.10,
        _ => 0.40,
    }
}

pub fn doc_spans(tokens: &[u16], path: &Path) -> Result<Vec<(usize, usize)>, String> {
    let starts: Vec<usize> = tokens
        .iter()
        .enumerate()
        .filter_map(|(i, &t)| if t == BOS_ID { Some(i) } else { None })
        .collect();
    let ends: Vec<usize> = tokens
        .iter()
        .enumerate()
        .filter_map(|(i, &t)| if t == EOS_ID { Some(i) } else { None })
        .collect();
    if starts.len() != ends.len() {
        return Err(format!(
            "BOS/EOS sayisi uyusmuyor: {}",
            path.display()
        ));
    }
    Ok(starts.into_iter().zip(ends).map(|(s, e)| (s, e + 1)).collect())
}

pub fn collect_btok_files(dir: &Path) -> Result<Vec<PathBuf>, String> {
    let mut files = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(current) = stack.pop() {
        for entry in fs::read_dir(&current).map_err(|e| e.to_string())? {
            let path = entry.map_err(|e| e.to_string())?.path();
            if path.is_dir() {
                stack.push(path);
            } else if path
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("btok"))
            {
                files.push(path);
            }
        }
    }
    files.sort();
    Ok(files)
}

fn stratum_of(path: &Path, master: &Path) -> (String, String) {
    let relative = path.strip_prefix(master).unwrap_or(path);
    let parts: Vec<String> = relative
        .components()
        .map(|c| c.as_os_str().to_string_lossy().into_owned())
        .collect();
    if parts.len() >= 3 {
        (parts[0].clone(), parts[1].clone())
    } else {
        ("und".to_string(), "general".to_string())
    }
}

struct ShardInfo {
    path: PathBuf,
    stratum: (String, String),
    hashes: Vec<u16>,
    lens: Vec<u32>,
}

struct BufferWriter {
    directory: PathBuf,
    vocab_size: usize,
    fingerprint: u64,
    max_tokens: usize,
    buf: Vec<u16>,
    lens: VecDeque<usize>,
    buffered_tokens: usize,
    total_tokens: u64,
    total_docs: u64,
    index: usize,
}

impl BufferWriter {
    fn new(directory: PathBuf, vocab_size: usize, fingerprint: u64, max_tokens: usize) -> Self {
        Self {
            directory,
            vocab_size,
            fingerprint,
            max_tokens,
            buf: Vec::new(),
            lens: VecDeque::new(),
            buffered_tokens: 0,
            total_tokens: 0,
            total_docs: 0,
            index: 0,
        }
    }

    fn feed(&mut self, tokens: &[u16]) -> Result<(), String> {
        self.buf.extend_from_slice(tokens);
        self.lens.push_back(tokens.len());
        self.buffered_tokens += tokens.len();
        self.total_tokens += tokens.len() as u64;
        self.total_docs += 1;
        while self.buffered_tokens >= self.max_tokens {
            let mut acc = 0usize;
            while acc < self.max_tokens {
                match self.lens.pop_front() {
                    Some(length) => acc += length,
                    None => break,
                }
            }
            if acc == 0 {
                break;
            }
            self.write_chunk(acc)?;
            self.buf.drain(..acc);
            self.buffered_tokens -= acc;
        }
        Ok(())
    }

    fn write_chunk(&mut self, count: usize) -> Result<(), String> {
        fs::create_dir_all(&self.directory).map_err(|e| e.to_string())?;
        let path = self.directory.join(format!("shard_{:05}.btok", self.index));
        write_btok(&path, &self.buf[..count], self.vocab_size, self.fingerprint)?;
        self.index += 1;
        Ok(())
    }

    fn flush_rest(&mut self) -> Result<(), String> {
        if !self.buf.is_empty() {
            let count = self.buf.len();
            self.write_chunk(count)?;
            self.buf.clear();
            self.lens.clear();
            self.buffered_tokens = 0;
        }
        Ok(())
    }
}

/// Boyut bazli ic ice alt kume uretimi (bkz. Python subset.build_subset).
/// Hash'ler tek paralel geciste hesaplanip saklanir; yazma seri ve sirali
/// oldugu icin cikti Python surumuyle ayni dokuman secimini uretir.
fn clean_btok_files(dir: &Path) {
    if !dir.exists() {
        return;
    }
    let mut stack = vec![dir.to_path_buf()];
    while let Some(current) = stack.pop() {
        if let Ok(entries) = fs::read_dir(&current) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_dir() {
                    stack.push(path);
                } else if path.extension().is_some_and(|e| e == "btok") {
                    let _ = fs::remove_file(path);
                }
            }
        }
    }
}

/// Staging dizinini hedefle atomik degistirir (rename swap); hata halinde
/// eski cikti geri yuklenir, basarida yedek silinir.
fn swap_atomic_dir(staging: &Path, target: &Path, pid: u32) -> Result<(), String> {
    if !staging.exists() {
        fs::create_dir_all(staging).map_err(|e| e.to_string())?;
    }
    let parent = target.parent().unwrap_or(Path::new("."));
    let name = target
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "out".to_string());
    let backup = parent.join(format!(".{name}.old-{pid}"));
    if backup.exists() {
        fs::remove_dir_all(&backup).map_err(|e| e.to_string())?;
    }
    let mut backed_up = false;
    if target.exists() {
        fs::rename(target, &backup).map_err(|e| e.to_string())?;
        backed_up = true;
    }
    match fs::rename(staging, target) {
        Ok(()) => {
            if backed_up {
                let _ = fs::remove_dir_all(&backup);
            }
            Ok(())
        }
        Err(e) => {
            if backed_up {
                let _ = fs::rename(&backup, target);
            }
            Err(e.to_string())
        }
    }
}

pub fn run_subset(
    master: &Path,
    output: &Path,
    size_name: &str,
    seed: u64,
    workers: usize,
) -> Result<SubsetReport, String> {
    let workers = workers.max(1);
    if let (Ok(m), Ok(o)) = (fs::canonicalize(master), fs::canonicalize(output)) {
        if m == o {
            return Err("cikti dizini master havuz ile ayni olamaz (temizlik veriyi siler)".to_string());
        }
    }
    let fraction = subset_fraction(size_name)?;
    let holdout_fraction = 0.05f64;
    let shard_max_tokens = 2_000_000usize;
    let shard_paths = collect_btok_files(master)?;
    if shard_paths.is_empty() {
        return Err(format!("ana havuzda .btok yok: {}", master.display()));
    }
    let mut strata_paths: BTreeMap<(String, String), Vec<PathBuf>> = BTreeMap::new();
    for path in &shard_paths {
        strata_paths
            .entry(stratum_of(path, master))
            .or_default()
            .push(path.clone());
    }

    // Paralel asama: dokuman hash'leri + uzunluklari (tek gecis).
    let tasks: Vec<(usize, PathBuf, String)> = shard_paths
        .iter()
        .enumerate()
        .map(|(idx, path)| {
            let stratum = stratum_of(path, master);
            (idx, path.clone(), format!("{seed}:{}/{}", stratum.0, stratum.1))
        })
        .collect();
    let next_task = AtomicUsize::new(0);
    let tasks_ref = &tasks;
    let partials: Vec<Vec<(usize, Vec<u16>, Vec<u32>, usize, u64)>> = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for _ in 0..workers {
            let next_ref = &next_task;
            handles.push(scope.spawn(move || -> Result<Vec<(usize, Vec<u16>, Vec<u32>, usize, u64)>, String> {
                let mut local = Vec::new();
                loop {
                    let index = next_ref.fetch_add(1, Ordering::SeqCst);
                    if index >= tasks_ref.len() {
                        break;
                    }
                    let (idx, path, salt) = &tasks_ref[index];
                    let (vs, fp, tokens) = read_btok(path)?;
                    let spans = doc_spans(&tokens, path)?;
                    let mut hashes = Vec::with_capacity(spans.len());
                    let mut lens = Vec::with_capacity(spans.len());
                    for (start, end) in &spans {
                        hashes.push(hash_permille(&tokens[*start..*end], salt));
                        lens.push((end - start) as u32);
                    }
                    local.push((*idx, hashes, lens, vs, fp));
                }
                Ok(local)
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
        Ok::<Vec<Vec<(usize, Vec<u16>, Vec<u32>, usize, u64)>>, String>(results)
    })?;

    let mut infos: Vec<Option<ShardInfo>> = (0..shard_paths.len()).map(|_| None).collect();
    let mut vocab_size: Option<usize> = None;
    let mut fingerprint: Option<u64> = None;
    for partial in partials {
        for (idx, hashes, lens, vs, fp) in partial {
            match (vocab_size, fingerprint) {
                (None, None) => {
                    vocab_size = Some(vs);
                    fingerprint = Some(fp);
                }
                (Some(v0), Some(f0)) if (vs, fp) != (v0, f0) => {
                    return Err("havuzdaki shard'lar farkli sozluk kullaniyor".to_string());
                }
                _ => {}
            }
            let path = shard_paths[idx].clone();
            let stratum = stratum_of(&path, master);
            infos[idx] = Some(ShardInfo {
                path,
                stratum,
                hashes,
                lens,
            });
        }
    }
    let (vocab_size, fingerprint) = match (vocab_size, fingerprint) {
        (Some(v), Some(f)) => (v, f),
        _ => return Err("havuz bos".to_string()),
    };

    let mut pool_tokens: BTreeMap<(String, String), u64> = BTreeMap::new();
    for stratum in strata_paths.keys() {
        pool_tokens.insert(stratum.clone(), 0);
    }
    for info in infos.iter().flatten() {
        let mut total = 0u64;
        for (hash, len) in info.hashes.iter().zip(info.lens.iter()) {
            if (*hash as f64 / 10000.0) >= holdout_fraction {
                total += *len as u64;
            }
        }
        *pool_tokens.get_mut(&info.stratum).unwrap() += total;
    }
    let pool_total: u64 = pool_tokens.values().sum();
    let unique_target_total = fraction * pool_total as f64;

    let mut targets: BTreeMap<(String, String), f64> = BTreeMap::new();
    for (lang, cat) in pool_tokens.keys() {
        targets.insert(
            (lang.clone(), cat.clone()),
            (unique_target_total / 2.0) * category_share(cat),
        );
    }
    for _ in 0..10 {
        let capped: BTreeMap<(String, String), f64> = targets
            .iter()
            .map(|(s, t)| (s.clone(), t.min(pool_tokens[s] as f64)))
            .collect();
        let leftover = unique_target_total - capped.values().sum::<f64>();
        if leftover <= 1.0 {
            break;
        }
        let total_headroom: f64 = pool_tokens
            .iter()
            .map(|(s, p)| (*p as f64 - capped[s]).max(0.0))
            .sum();
        if total_headroom <= 0.0 {
            break;
        }
        for (stratum, target) in targets.iter_mut() {
            let room = pool_tokens[stratum] as f64 - capped[stratum];
            if room > 0.0 {
                *target += leftover * (room / total_headroom);
            }
        }
    }
    let inclusion: BTreeMap<(String, String), f64> = pool_tokens
        .iter()
        .map(|(s, p)| (s.clone(), (targets[s] / (*p as f64).max(1.0)).min(1.0)))
        .collect();

    // Atomik yazim: once kardas staging dizinlerine yazilir; basarili olunca
    // mevcut ciktilarla degistirilir (rename swap). Hata halinde staging
    // temizlenir, mevcut saglam cikti/holdout oldugu gibi kalir.
    let pid = std::process::id();
    let out_name = output
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "subset".to_string());
    let parent = output
        .parent()
        .map(|p| p.to_path_buf())
        .unwrap_or_else(|| PathBuf::from("."));
    let staging_output = parent.join(format!(".{out_name}.tmp-{pid}"));
    let holdout_root = parent.join("holdout");
    let staging_holdout = parent.join(format!(".holdout.tmp-{pid}"));
    for stale in [&staging_output, &staging_holdout] {
        if stale.exists() {
            fs::remove_dir_all(stale).map_err(|e| e.to_string())?;
        }
    }
    let phase = (|staging_output: &Path, staging_holdout: &Path| -> Result<(u64, u64, u64, u64), String> {
    let mut writers: HashMap<(String, String), BufferWriter> = HashMap::new();
    let mut holdout_writers: HashMap<(String, String), BufferWriter> = HashMap::new();
    let mut included_docs: BTreeMap<(String, String), u64> = BTreeMap::new();
    let mut holdout_tokens: u64 = 0;

    for info in infos.iter().flatten() {
        let stratum = info.stratum.clone();
        let threshold = holdout_fraction + inclusion[&stratum] * (1.0 - holdout_fraction);
        let (_vs, _fp, tokens) = read_btok(&info.path)?;
        let spans = doc_spans(&tokens, &info.path)?;
        let sub = writers.entry(stratum.clone()).or_insert_with(|| {
            BufferWriter::new(
                staging_output.join(&stratum.0).join(&stratum.1),
                vocab_size,
                fingerprint,
                shard_max_tokens,
            )
        });
        let hold = holdout_writers.entry(stratum.clone()).or_insert_with(|| {
            BufferWriter::new(
                staging_holdout.join(&stratum.0).join(&stratum.1),
                vocab_size,
                fingerprint,
                shard_max_tokens,
            )
        });
        let mut included = 0u64;
        for (doc_index, &(start, end)) in spans.iter().enumerate() {
            let frac = info.hashes[doc_index] as f64 / 10000.0;
            if frac < holdout_fraction {
                hold.feed(&tokens[start..end])?;
            } else if frac < threshold {
                sub.feed(&tokens[start..end])?;
                included += 1;
            }
        }
        *included_docs.entry(stratum).or_insert(0) += included;
    }
    for writer in writers.values_mut() {
        writer.flush_rest()?;
    }
    for writer in holdout_writers.values_mut() {
        writer.flush_rest()?;
        holdout_tokens += writer.total_tokens;
    }

    let unique_total: u64 = writers.values().map(|w| w.total_tokens).sum();
    let nominal = nominal_params(size_name)?;
    let target_seen = 20 * nominal;
    let denom = unique_total.max(1);
    let epochs_unclamped = target_seen.div_ceil(denom);
    let epochs = epochs_unclamped.clamp(1, 4);
    let seen_tokens = unique_total * epochs;

    let mut strata_json = String::new();
    let mut first = true;
    for (stratum, pool) in &pool_tokens {
        if !first {
            strata_json.push_str(",\n");
        }
        first = false;
        let key = format!("{}/{}", stratum.0, stratum.1);
        let uniq = writers.get(stratum).map(|w| w.total_tokens).unwrap_or(0);
        let docs = included_docs.get(stratum).copied().unwrap_or(0);
        strata_json.push_str(&format!(
            "    \"{key}\": {{\"pool_tokens\": {pool}, \"unique_tokens\": {uniq}, \"documents_included\": {docs}, \"inclusion\": {}}}",
            inclusion[stratum]
        ));
    }
    let manifest = format!(
        "{{\n  \"size\": \"{size_name}\",\n  \"seed\": {seed},\n  \"unique_fraction_of_pool\": {fraction},\n  \"pool_tokens\": {pool_total},\n  \"unique_tokens\": {unique_total},\n  \"holdout_tokens\": {holdout_tokens},\n  \"recommended_epochs\": {epochs},\n  \"seen_tokens\": {seen_tokens},\n  \"tokens_per_parameter_seen\": {},\n  \"vocab_size\": {vocab_size},\n  \"vocab_fingerprint\": {fingerprint},\n  \"strata\": {{\n{strata_json}\n  }}\n}}\n",
        seen_tokens as f64 / nominal as f64
    );
    let staging_manifest = staging_output.join("manifest.json");
    fs::write(&staging_manifest, manifest).map_err(|e| e.to_string())?;
    Ok((unique_total, pool_total, holdout_tokens, epochs))
    })(&staging_output, &staging_holdout);
    let (unique_total, pool_total, holdout_tokens, epochs) = match phase {
        Ok(values) => values,
        Err(e) => {
            let _ = fs::remove_dir_all(&staging_output);
            let _ = fs::remove_dir_all(&staging_holdout);
            return Err(e);
        }
    };
    swap_atomic_dir(&staging_output, output, pid)?;
    swap_atomic_dir(&staging_holdout, &holdout_root, pid)?;
    Ok(SubsetReport {
        unique_tokens: unique_total,
        pool_tokens: pool_total,
        holdout_tokens,
        epochs,
        manifest_path: output.join("manifest.json"),
    })
}

// ---------------------------------------------------------------------------
// BTID paketleme (zlib): Python pack_dataset/unpack_dataset ile ayni format.
// ---------------------------------------------------------------------------

pub struct PackReport {
    pub files: usize,
    pub raw_bytes: u64,
    pub packed_bytes: u64,
}

fn collect_suffix_files(dir: &Path, suffix: &str) -> Result<Vec<PathBuf>, String> {
    let mut files = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(current) = stack.pop() {
        for entry in fs::read_dir(&current).map_err(|e| e.to_string())? {
            let path = entry.map_err(|e| e.to_string())?.path();
            if path.is_dir() {
                stack.push(path);
            } else if path
                .file_name()
                .is_some_and(|n| n.to_string_lossy().ends_with(suffix))
            {
                files.push(path);
            }
        }
    }
    files.sort();
    Ok(files)
}

/// `.btok` shard'larini zlib (seviye `level`) ile `.btok.zz` olarak paketler.
pub fn pack_btok_dir(
    source: &Path,
    output: &Path,
    level: u32,
    workers: usize,
) -> Result<PackReport, String> {
    use flate2::write::ZlibEncoder;
    use flate2::Compression;
    use std::io::Write as _;

    if level > 9 {
        return Err("zlib seviyesi 0-9 araliginda olmali".to_string());
    }
    let workers = workers.max(1);
    let files = collect_suffix_files(source, ".btok")?
        .into_iter()
        .filter(|p| !p.to_string_lossy().ends_with(".btok.zz"))
        .collect::<Vec<_>>();
    if files.is_empty() {
        return Err(format!("paketlenecek .btok yok: {}", source.display()));
    }
    let next = AtomicUsize::new(0);
    let files_ref = &files;
    let source_ref = source;
    let output_ref = output;
    let partials: Vec<(usize, u64, u64)> = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for _ in 0..workers {
            let next_ref = &next;
            handles.push(scope.spawn(move || -> Result<(usize, u64, u64), String> {
                let (mut count, mut raw, mut packed) = (0usize, 0u64, 0u64);
                loop {
                    let index = next_ref.fetch_add(1, Ordering::SeqCst);
                    if index >= files_ref.len() {
                        break;
                    }
                    let path = &files_ref[index];
                    let data = fs::read(path).map_err(|e| e.to_string())?;
                    let mut encoder =
                        ZlibEncoder::new(Vec::with_capacity(data.len() / 3), Compression::new(level));
                    encoder.write_all(&data).map_err(|e| e.to_string())?;
                    let compressed = encoder.finish().map_err(|e| e.to_string())?;
                    let relative = path.strip_prefix(source_ref).unwrap_or(path);
                    let target = output_ref.join(relative).with_extension("btok.zz");
                    if let Some(parent) = target.parent() {
                        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
                    }
                    fs::write(&target, &compressed).map_err(|e| e.to_string())?;
                    count += 1;
                    raw += data.len() as u64;
                    packed += compressed.len() as u64;
                }
                Ok((count, raw, packed))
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
        Ok::<Vec<(usize, u64, u64)>, String>(results)
    })?;
    let mut report = PackReport {
        files: 0,
        raw_bytes: 0,
        packed_bytes: 0,
    };
    for (count, raw, packed) in partials {
        report.files += count;
        report.raw_bytes += raw;
        report.packed_bytes += packed;
    }
    Ok(report)
}

/// `.btok.zz` paketlerini acip BTID shard'larina geri dondurur (magic dogrulanir).
pub fn unpack_btok_dir(
    source: &Path,
    output: &Path,
    workers: usize,
) -> Result<PackReport, String> {
    use flate2::read::ZlibDecoder;
    use std::io::Read as _;

    let workers = workers.max(1);
    let files = collect_suffix_files(source, ".btok.zz")?;
    if files.is_empty() {
        return Err(format!("acacak .btok.zz yok: {}", source.display()));
    }
    let next = AtomicUsize::new(0);
    let files_ref = &files;
    let source_ref = source;
    let output_ref = output;
    let partials: Vec<(usize, u64, u64)> = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for _ in 0..workers {
            let next_ref = &next;
            handles.push(scope.spawn(move || -> Result<(usize, u64, u64), String> {
                let (mut count, mut raw, mut packed) = (0usize, 0u64, 0u64);
                loop {
                    let index = next_ref.fetch_add(1, Ordering::SeqCst);
                    if index >= files_ref.len() {
                        break;
                    }
                    let path = &files_ref[index];
                    let compressed = fs::read(path).map_err(|e| e.to_string())?;
                    let mut data = Vec::new();
                    ZlibDecoder::new(&compressed[..])
                        .read_to_end(&mut data)
                        .map_err(|e| format!("{}: {e}", path.display()))?;
                    if data.len() < 20 || &data[0..4] != b"BTID"
                        || u16::from_le_bytes(data[4..6].try_into().unwrap()) != 2
                    {
                        return Err(format!("acilan veri BTID v2 degil: {}", path.display()));
                    }
                    let relative = path.strip_prefix(source_ref).unwrap_or(path);
                    let target = output_ref.join(relative).with_extension("");
                    if let Some(parent) = target.parent() {
                        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
                    }
                    fs::write(&target, &data).map_err(|e| e.to_string())?;
                    count += 1;
                    packed += compressed.len() as u64;
                    raw += data.len() as u64;
                }
                Ok((count, raw, packed))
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
        Ok::<Vec<(usize, u64, u64)>, String>(results)
    })?;
    let mut report = PackReport {
        files: 0,
        raw_bytes: 0,
        packed_bytes: 0,
    };
    for (count, raw, packed) in partials {
        report.files += count;
        report.raw_bytes += raw;
        report.packed_bytes += packed;
    }
    Ok(report)
}

/// Dizin agacindaki ilk `.btok` shard'inin token sayisi (saglama ciktisi icin).
pub fn first_btok_token_count(dir: &Path) -> Option<usize> {
    let files = collect_suffix_files(dir, ".btok").ok()?;
    let first = files.first()?;
    let (_vs, _fp, tokens) = read_btok(first).ok()?;
    Some(tokens.len())
}

// ---------------------------------------------------------------------------
// Fertility olcumu (Python scripts/fertility.py ile ayni sayaclar).
// ---------------------------------------------------------------------------

pub struct FertilityStat {
    pub tokens: u64,
    pub words: u64,
    pub chars: u64,
}

/// Bir dil icin token/kelime/karakter sayimi: metinler paralel okunur,
/// token sayisi baslik + dosya boyutundan hesaplanir (BTID v2).
pub fn fertility_for(
    filtered_lang: &Path,
    tokenized_lang: &Path,
    workers: usize,
) -> Result<FertilityStat, String> {
    use std::io::Read as _;

    let workers = workers.max(1);
    let mut words: u64 = 0;
    let mut chars: u64 = 0;
    if filtered_lang.is_dir() {
        let files = collect_txt_files(filtered_lang)?;
        let next = AtomicUsize::new(0);
        let files_ref = &files;
        let partials: Vec<(u64, u64)> = std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for _ in 0..workers {
                let next_ref = &next;
                handles.push(scope.spawn(move || -> Result<(u64, u64), String> {
                    let (mut w, mut c) = (0u64, 0u64);
                    loop {
                        let index = next_ref.fetch_add(1, Ordering::SeqCst);
                        if index >= files_ref.len() {
                            break;
                        }
                        let bytes = fs::read(&files_ref[index]).map_err(|e| e.to_string())?;
                        let text = String::from_utf8_lossy(&bytes);
                        w += text.split_whitespace().count() as u64;
                        c += text.chars().count() as u64;
                    }
                    Ok((w, c))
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
            Ok::<Vec<(u64, u64)>, String>(results)
        })?;
        for (w, c) in partials {
            words += w;
            chars += c;
        }
    }
    let mut tokens: u64 = 0;
    if tokenized_lang.is_dir() {
        for path in collect_suffix_files(tokenized_lang, ".btok")? {
            let len = fs::metadata(&path).map_err(|e| e.to_string())?.len();
            if len < 20 || (len - 20) % 2 != 0 {
                return Err(format!("BTID token alani bozuk: {}", path.display()));
            }
            let mut header = [0u8; 20];
            fs::File::open(&path)
                .and_then(|mut f| f.read_exact(&mut header))
                .map_err(|e| e.to_string())?;
            if &header[0..4] != b"BTID" {
                return Err(format!("BTID magic gecersiz: {}", path.display()));
            }
            let version = u16::from_le_bytes(header[4..6].try_into().unwrap());
            if version != 2 {
                return Err(format!("desteklenmeyen BTID surumu: {version}"));
            }
            tokens += (len - 20) / 2;
        }
    }
    Ok(FertilityStat { tokens, words, chars })
}

// ---------------------------------------------------------------------------
// Filtrelenmis havuzu anahtar kelimeyle kategorilere ekleme
// (Python append_filtered_categories.py ile ayni semantik).
// ---------------------------------------------------------------------------

fn history_keywords(lang: &str) -> &'static [&'static str] {
    match lang {
        "tr" => &[
            "tarih", "savaş", "imparatorluk", "osmanlı", "cumhuriyetin kuruluş", "yüzyıl",
            "dönem", "krallık", "fetih", "antlaşma",
        ],
        _ => &[
            "history", "war", "empire", "century", "kingdom", "battle", "treaty", "ancient",
            "dynasty",
        ],
    }
}

fn culture_keywords(lang: &str) -> &'static [&'static str] {
    match lang {
        "tr" => &[
            "edebiyat", "roman", "şiir", "sanat", "müzik", "sinema", "tiyatro", "gelenek",
            "halk", "ressam", "yazar",
        ],
        _ => &[
            "literature", "novel", "poetry", "art", "music", "film", "theatre", "theater",
            "tradition", "painter", "writer",
        ],
    }
}

fn contains_keyword(text_lower: &str, keywords: &[&str]) -> bool {
    keywords.iter().any(|k| text_lower.contains(k))
}

fn classify_record(record: &str, lang: &str) -> &'static str {
    let head: String = record.chars().take(4000).collect();
    let lowered = head.to_lowercase();
    if contains_keyword(&lowered, history_keywords(lang)) {
        "history"
    } else if contains_keyword(&lowered, culture_keywords(lang)) {
        "culture"
    } else {
        "general"
    }
}

struct CategoryWriter {
    directory: PathBuf,
    category: String,
    index: usize,
    records: Vec<String>,
    bytes: usize,
    rows: Vec<(String, usize, String, String, String)>,
}

impl CategoryWriter {
    fn new(directory: PathBuf, category: &str, start_index: usize) -> Self {
        Self {
            directory,
            category: category.to_string(),
            index: start_index,
            records: Vec::new(),
            bytes: 0,
            rows: Vec::new(),
        }
    }

    fn add(
        &mut self,
        record: &str,
        lang: &str,
        confidence: f64,
        category: &str,
    ) -> Result<(), String> {
        self.records.push(record.to_string());
        self.bytes += record.len() + 2;
        self.rows.push((
            format!("{category}/shard_{:05}.txt", self.index),
            self.records.len(),
            lang.to_string(),
            format_confidence(confidence),
            category.to_string(),
        ));
        if self.bytes >= 4 * 1024 * 1024 {
            self.flush()?;
        }
        Ok(())
    }

    fn flush(&mut self) -> Result<(), String> {
        if self.records.is_empty() {
            return Ok(());
        }
        fs::create_dir_all(&self.directory).map_err(|e| e.to_string())?;
        let path = self.directory.join(format!("shard_{:05}.txt", self.index));
        let body = format!("{}\n", self.records.join("\n\n"));
        fs::write(&path, body).map_err(|e| e.to_string())?;
        self.index += 1;
        self.records.clear();
        self.bytes = 0;
        Ok(())
    }
}

fn format_confidence(confidence: f64) -> String {
    if confidence.fract() == 0.0 {
        format!("{confidence:.1}")
    } else {
        format!("{confidence}")
    }
}

fn next_shard_index(directory: &Path) -> usize {
    let mut best: Option<usize> = None;
    if let Ok(entries) = fs::read_dir(directory) {
        for entry in entries.flatten() {
            let path = entry.path();
            let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            if let Some(stem) = name.strip_suffix(".txt") {
                if let Some((_, num)) = stem.split_once('_') {
                    if let Ok(value) = num.parse::<usize>() {
                        best = Some(best.map_or(value, |b: usize| b.max(value)));
                    }
                }
            }
        }
    }
    best.map(|b| b + 1).unwrap_or(0)
}

/// Exact (normalize) kopya denetimi: toplam/benzersiz kayit sayisi.
/// Hash'ler sirali Vec'te tutulur (HashSet'e gore dusuk bellek).
pub fn dedup_audit(dir: &Path) -> Result<(usize, usize), String> {
    let files = collect_txt_files(dir)?;
    let mut hashes: Vec<u64> = Vec::new();
    let mut buf: Vec<u8> = Vec::new();
    let mut total = 0usize;
    for path in &files {
        let text = fs::read_to_string(path).map_err(|e| e.to_string())?;
        for record in split_records(&text) {
            hashes.push(normalized_hash_into(&record, &mut buf));
            total += 1;
        }
    }
    hashes.sort_unstable();
    hashes.dedup();
    Ok((total, hashes.len()))
}

fn word_hash(word: &str, buf: &mut Vec<u8>) -> u64 {
    normalized_hash_into(word, buf)
}

/// MinHash (bottom-k) ile yakin-kopya aday ciftleri sayisi (LSH banding).
/// Shingle = 5 kelime; sketch = en kucuk 32 shingle hash'i; bant = 4'luk
/// dilimler (8 bant). Ileirde tam near-dedup icin aday uretici olarak kullanilir.
pub fn near_dup_candidates(
    dir: &Path,
    limit_records: usize,
) -> Result<(usize, usize, usize), String> {
    let files = collect_txt_files(dir)?;
    let mut buf: Vec<u8> = Vec::new();
    let mut scanned = 0usize;
    let mut sketches: Vec<Vec<u64>> = Vec::new();
    let mut band_index: HashMap<u64, Vec<u32>> = HashMap::new();
    let mut pairs: HashSet<(u32, u32)> = HashSet::new();
    'outer: for path in &files {
        let text = fs::read_to_string(path).map_err(|e| e.to_string())?;
        for record in split_records(&text) {
            if scanned >= limit_records {
                break 'outer;
            }
            scanned += 1;
            let words: Vec<&str> = record.split_whitespace().collect();
            if words.len() < 5 {
                continue;
            }
            let wh: Vec<u64> = words.iter().map(|w| word_hash(w, &mut buf)).collect();
            let mut sketch: Vec<u64> = Vec::new();
            for win in wh.windows(5) {
                let mut h: u64 = 0xcbf29ce484222325;
                for &x in win {
                    h ^= x;
                    h = h.wrapping_mul(0x100000001b3);
                }
                match sketch.binary_search(&h) {
                    Ok(_) => {}
                    Err(pos) => {
                        if sketch.len() < 32 {
                            sketch.insert(pos, h);
                        } else if pos < 32 {
                            sketch.insert(pos, h);
                            sketch.truncate(32);
                        }
                    }
                }
            }
            if sketch.len() < 32 {
                continue;
            }
            let rec_id = sketches.len() as u32;
            for band in 0..8 {
                let mut key: u64 = 0x9E3779B97F4A7C15 ^ (band as u64).wrapping_mul(0xBF58476D1CE4E5B9);
                for &v in &sketch[band * 4..band * 4 + 4] {
                    key ^= v.wrapping_add(0x9E3779B97F4A7C15 + (key << 6) + (key >> 2));
                }
                let bucket = band_index.entry(key).or_default();
                for &other in bucket.iter() {
                    pairs.insert((other.min(rec_id), other.max(rec_id)));
                }
                bucket.push(rec_id);
            }
            sketches.push(sketch);
        }
    }
    // Dogrulama: aday ciftlerin bottom-k Jaccard tahmini >= 0.8 ise yakin-kopya sayilir.
    let mut confirmed = 0usize;
    for (a, b) in &pairs {
        let (sa, sb) = (&sketches[*a as usize], &sketches[*b as usize]);
        let inter = sa.iter().filter(|v| sb.binary_search(v).is_ok()).count();
        let union = sa.len() + sb.len() - inter;
        if union > 0 && inter as f64 / union as f64 >= 0.8 {
            confirmed += 1;
        }
    }
    Ok((scanned, pairs.len(), confirmed))
}

/// Filtreli havuzu (kaynak manifesti opsiyonel) dil kategorilerine ekler;
/// mevcut shard numaralandirma korunur, manifest'e satirlar appenda yazilir.
pub fn append_classified(
    source: &Path,
    lang: &str,
    target_root: &Path,
    manifest_path: &Path,
) -> Result<BTreeMap<String, usize>, String> {
    if !source.is_dir() {
        return Err(format!("kaynak yok: {}", source.display()));
    }
    let mut lang_map: HashMap<(String, usize), (String, f64)> = HashMap::new();
    let source_manifest = source.join("language_manifest.csv");
    if source_manifest.exists() {
        let text = fs::read_to_string(&source_manifest).map_err(|e| e.to_string())?;
        for line in text.lines().skip(1) {
            let parts: Vec<&str> = line.split(',').collect();
            if parts.len() >= 4 {
                if let Ok(record) = parts[1].parse::<usize>() {
                    let conf = parts[3].parse::<f64>().unwrap_or(0.0);
                    lang_map.insert(
                        (parts[0].to_string(), record),
                        (parts[2].to_string(), conf),
                    );
                }
            }
        }
    }
    let mut writers: HashMap<&'static str, CategoryWriter> = HashMap::new();
    for category in ["general", "culture", "history"] {
        let start = next_shard_index(&target_root.join(category));
        writers.insert(
            category,
            CategoryWriter::new(target_root.join(category), category, start),
        );
    }
    // Hedef havuzda zaten var olan exact kayitlar atlanir (C4 korumasi):
    // siralali hash listesi uzerinde binary_search (dusuk bellek).
    let mut existing_hashes: Vec<u64> = Vec::new();
    {
        let mut buf: Vec<u8> = Vec::new();
        for category in ["general", "culture", "history"] {
            let dir = target_root.join(category);
            if dir.is_dir() {
                for path in collect_txt_files(&dir)? {
                    let text = fs::read_to_string(&path).map_err(|e| e.to_string())?;
                    for record in split_records(&text) {
                        existing_hashes.push(normalized_hash_into(&record, &mut buf));
                    }
                }
            }
        }
        existing_hashes.sort_unstable();
        existing_hashes.dedup();
    }
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut skipped_dup = 0usize;
    let mut hash_buf: Vec<u8> = Vec::new();
    let mut shard_paths = collect_txt_files(source)?;
    shard_paths.retain(|p| {
        p.file_name()
            .is_some_and(|n| n.to_string_lossy().starts_with("shard_"))
    });
    for shard_path in &shard_paths {
        let shard_name = shard_path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let text = fs::read_to_string(shard_path).map_err(|e| e.to_string())?;
        for (number, record) in split_records(&text).into_iter().enumerate() {
            let (record_lang, conf) = lang_map
                .get(&(shard_name.clone(), number + 1))
                .cloned()
                .unwrap_or_else(|| ("und".to_string(), 0.0));
            let record_hash = normalized_hash_into(&record, &mut hash_buf);
            if existing_hashes.binary_search(&record_hash).is_ok() {
                skipped_dup += 1;
                continue;
            }
            let category = classify_record(&record, lang);
            writers
                .get_mut(category)
                .unwrap()
                .add(&record, &record_lang, conf, category)?;
            *counts.entry(category.to_string()).or_insert(0) += 1;
        }
    }
    let mut rows: Vec<(String, usize, String, String, String)> = Vec::new();
    for category in ["general", "culture", "history"] {
        let writer = writers.get_mut(category).unwrap();
        writer.flush()?;
        rows.extend(writer.rows.drain(..));
    }
    if skipped_dup > 0 {
        counts.insert("_skipped_dup".to_string(), skipped_dup);
    }
    let existed = manifest_path.exists();
    let mut out = String::new();
    if !existed {
        out.push_str("shard,record,lang,confidence,category\n");
    }
    for (shard, record, rlang, conf, category) in &rows {
        out.push_str(&format!("{shard},{record},{rlang},{conf},{category}\n"));
    }
    if let Some(parent) = manifest_path.parent() {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let mut file = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(manifest_path)
        .map_err(|e| e.to_string())?;
    use std::io::Write as _;
    file.write_all(out.as_bytes()).map_err(|e| e.to_string())?;
    Ok(counts)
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
    fn bpe_training_produces_consistent_roundtrip_vocab() {
        let base = std::env::temp_dir().join(format!(
            "bozkurt-bpe-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let input = base.join("in");
        fs::create_dir_all(&input).unwrap();
        let text = "Türkçe metin örneği. Türkçe ekler: ev, evler, evlerden. \
                    The quick brown fox jumps over the lazy dog. \
                    Matematik: 12 + 7 × 3 = 33. Denklem x² + 5x + 6 = 0 kökleri -2 ve -3.";
        fs::write(input.join("shard_00000.txt"), text).unwrap();
        let shards = collect_txt_files(&input).unwrap();
        let entries = train_vocab_bpe(&shards, 400, 1_000_000).unwrap();
        assert!(!entries.is_empty());
        assert_eq!(entries.len(), entries.iter().collect::<HashSet<_>>().len());
        let vocab = Vocab::new(entries);
        let ids = vocab.encode(text);
        let back = String::from_utf8(vocab.decode(&ids)).unwrap();
        assert_eq!(back, text);
        let _ = fs::remove_dir_all(&base);
        let _ = &shards;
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

    #[test]
    fn pack_unpack_roundtrip() {
        let base = std::env::temp_dir().join(format!(
            "bozkurt-pack-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let src = base.join("src");
        let packed = base.join("packed");
        let out = base.join("out");
        let dir = src.join("tr").join("general");
        fs::create_dir_all(&dir).unwrap();
        let tokens_a: Vec<u16> = (0..5000u16).map(|i| 256 + (i % 700)).collect();
        let tokens_b: Vec<u16> = (0..3000u16).map(|i| 1000 + (i % 13)).collect();
        write_btok(&dir.join("shard_00000.btok"), &tokens_a, 16384, 42).unwrap();
        write_btok(&dir.join("shard_00001.btok"), &tokens_b, 16384, 42).unwrap();

        let report = pack_btok_dir(&src, &packed, 6, 2).unwrap();
        assert_eq!(report.files, 2);
        assert!(packed.join("tr/general/shard_00000.btok.zz").exists());
        assert!(report.packed_bytes < report.raw_bytes);

        let report = unpack_btok_dir(&packed, &out, 2).unwrap();
        assert_eq!(report.files, 2);
        let (_vs, _fp, got_a) = read_btok(&out.join("tr/general/shard_00000.btok")).unwrap();
        let (_vs, _fp, got_b) = read_btok(&out.join("tr/general/shard_00001.btok")).unwrap();
        assert_eq!(got_a, tokens_a);
        assert_eq!(got_b, tokens_b);
        assert_eq!(first_btok_token_count(&out), Some(tokens_a.len()));
        fs::remove_dir_all(&base).unwrap();
    }

    #[test]
    fn fertility_counts_words_chars_tokens() {
        let base = std::env::temp_dir().join(format!(
            "bozkurt-fert-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let filtered = base.join("filtered/tr");
        let tokenized = base.join("tokenized/tr");
        fs::create_dir_all(&filtered).unwrap();
        fs::create_dir_all(&tokenized).unwrap();
        fs::write(filtered.join("shard_00000.txt"), "bir iki üç dört\n\nbeş altı").unwrap();
        write_btok(&tokenized.join("shard_00000.btok"), &[256, 1, 2, 3, 257], 16384, 42).unwrap();
        let stat = fertility_for(&filtered, &tokenized, 2).unwrap();
        assert_eq!(stat.words, 6);
        assert_eq!(stat.chars, "bir iki üç dört\n\nbeş altı".chars().count() as u64);
        assert_eq!(stat.tokens, 5);
        fs::remove_dir_all(&base).unwrap();
    }

    #[test]
    fn append_classified_splits_categories() {
        let base = std::env::temp_dir().join(format!(
            "bozkurt-append-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let source = base.join("src");
        let target = base.join("target");
        fs::create_dir_all(&source).unwrap();
        let history = "Osmanlı tarihi ve savaşlar üzerine uzun bir yazı";
        let culture_rec = "Türk edebiyatı ve roman geleneği üzerine bir deneme";
        let general = "Bugün hava çok güzel ve insanlar dışarıda yürüyüş yapıyor";
        fs::write(
            source.join("shard_00000.txt"),
            format!("{history}\n\n{culture_rec}\n\n{general}\n"),
        )
        .unwrap();
        fs::write(
            source.join("language_manifest.csv"),
            "shard,record,lang,confidence\nshard_00000.txt,1,tr,0.9900\nshard_00000.txt,2,tr,0.9800\nshard_00000.txt,3,tr,0.9700\n",
        )
        .unwrap();
        let manifest = target.join("language_manifest.csv");
        let counts = append_classified(&source, "tr", &target, &manifest).unwrap();
        assert_eq!(counts.get("history"), Some(&1));
        assert_eq!(counts.get("culture"), Some(&1));
        assert_eq!(counts.get("general"), Some(&1));
        let hist = fs::read_to_string(target.join("history/shard_00000.txt")).unwrap();
        assert!(hist.contains("Osmanlı tarihi"));
        let rows = fs::read_to_string(&manifest).unwrap();
        assert!(rows.contains("history/shard_00000.txt,1,tr,0.99,history"), "{rows}");
        fs::remove_dir_all(&base).unwrap();
    }

    #[test]
    fn hash_permille_matches_python_blake2b() {
        // Python hashlib.blake2b(digest_size=8) ile ayni degerler (salt: "0:tr/general").
        assert_eq!(hash_permille(&[256, 100, 200, 257], "0:tr/general"), 7501);
        assert_eq!(hash_permille(&[256, 65, 66, 67, 257], "0:tr/general"), 414);
        assert_eq!(hash_permille(&[300, 301, 302], "0:tr/general"), 1436);
    }

    #[test]
    fn subset_end_to_end() {
        let base = std::env::temp_dir().join(format!(
            "bozkurt-subset-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let master = base.join("master");
        let output = base.join("out");
        for (lang, cat) in [("tr", "general"), ("en", "code")] {
            let dir = master.join(lang).join(cat);
            fs::create_dir_all(&dir).unwrap();
            let mut tokens: Vec<u16> = Vec::new();
            for doc in 0..30u16 {
                tokens.push(BOS_ID);
                for i in 0..40u16 {
                    tokens.push(300 + (doc * 7 + i) % 500);
                }
                tokens.push(EOS_ID);
            }
            write_btok(&dir.join("shard_00000.btok"), &tokens, 16384, 42).unwrap();
        }
        let report = run_subset(&master, &output, "50m", 0, 2).unwrap();
        assert!(report.unique_tokens > 0);
        assert!(report.pool_tokens > report.unique_tokens);
        let manifest = fs::read_to_string(output.join("manifest.json")).unwrap();
        assert!(manifest.contains("\"size\": \"50m\""), "{manifest}");
        assert!(manifest.contains("\"tr/general\""), "{manifest}");
        let holdout = base.join("holdout");
        assert!(holdout.join("tr/general/shard_00000.btok").exists());
        fs::remove_dir_all(&base).unwrap();
    }
}






