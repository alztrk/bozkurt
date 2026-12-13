//! Bozkurt veri hatti ortak kutuphanesi.
//!
//! Format sozlesmesi: docs/btid-format.md (BTID v2).

use std::collections::{HashMap, HashSet};
use std::fs;
use std::hash::{Hash, Hasher};
use std::io::Write as _;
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

fn word_count(text: &str) -> usize {
    let whitespace_words = text.split_whitespace().count();
    let cjk_chars = text.chars().filter(|&ch| is_cjk(ch)).count();
    whitespace_words + cjk_chars
}

/// Dil tespiti: TR/EN ayriminda etiket (`tr`/`en`/`other`/`und`) ve guven dondurur.
pub fn detect_language(text: &str) -> (&'static str, f64) {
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

/// Tek kaydin reddedilme nedeni; None = kabul.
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
    let mut char_counts: HashMap<char, usize> = HashMap::new();
    for ch in text.chars() {
        if ch == '\n' || ch == '\t' || ch == '\r' {
            continue;
        }
        if ch.is_control() {
            controls += 1;
            continue;
        }
        if ch.is_whitespace() {
            continue;
        }
        visible += 1;
        if ch.is_alphanumeric() {
            alphanumeric += 1;
        }
        *char_counts.entry(ch).or_insert(0) += 1;
    }
    if visible == 0 {
        return Some("too_short");
    }
    if controls as f64 / visible as f64 > MAX_CONTROL_RATIO {
        return Some("control_noise");
    }
    if word_count(text) < MIN_WORDS {
        return Some("too_few_words");
    }
    if (alphanumeric as f64) / (visible as f64) < MIN_LETTER_RATIO {
        return Some("low_letter_ratio");
    }
    let max_repeat = char_counts.values().copied().max().unwrap_or(0);
    if max_repeat as f64 / visible as f64 > MAX_REPEATED_RATIO {
        return Some("repeated_char");
    }
    None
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

fn partition_of(normalized: &str) -> usize {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    normalized.hash(&mut hasher);
    (hasher.finish() % DEDUP_PARTITIONS as u64) as usize
}

fn process_shard(
    shard: &Path,
    output: &Path,
    seen: &[Mutex<HashSet<String>>],
) -> Result<(usize, Vec<(String, usize, String)>, Vec<(String, usize, String, f64)>), String> {
    let shard_name = shard
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let bytes = fs::read(shard).map_err(|e| e.to_string())?;
    let raw_records = split_raw_records(&bytes);
    let mut out = fs::File::create(output.join(&shard_name))
        .map_err(|e| format!("cikti shard olusturulamadi: {e}"))?;
    let mut accepted = 0usize;
    let mut rows: Vec<(String, usize, String)> = Vec::new();
    let mut language_rows: Vec<(String, usize, String, f64)> = Vec::new();
    for (index, raw) in raw_records.iter().enumerate() {
        let record_number = index + 1;
        let text = match std::str::from_utf8(raw) {
            Ok(t) => t.to_string(),
            Err(_) => {
                rows.push((shard_name.clone(), record_number, "invalid_utf8".into()));
                continue;
            }
        };
        if let Some(reason) = rejection_reason(&text) {
            rows.push((shard_name.clone(), record_number, reason.to_string()));
            continue;
        }
        let normalized = normalize_for_dedup(&text);
        let partition = &seen[partition_of(&normalized)];
        let mut guard = partition.lock().unwrap_or_else(|e| e.into_inner());
        if !guard.insert(normalized) {
            rows.push((shard_name.clone(), record_number, "duplicate".into()));
            continue;
        }
        drop(guard);
        accepted += 1;
        let (lang, confidence) = detect_language(&text);
        language_rows.push((shard_name.clone(), record_number, lang.to_string(), confidence));
        writeln!(out, "{text}\n").map_err(|e| e.to_string())?;
    }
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

    let seen: Vec<Mutex<HashSet<String>>> = (0..DEDUP_PARTITIONS)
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
                        process_shard(shards_ref[index], output_ref, seen_ref)?;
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

/// UTF-8 denetimi oncesi ham bayt kayitlari (bos satir ayiricilar dahil bolme).
fn split_raw_records(bytes: &[u8]) -> Vec<Vec<u8>> {
    let mut records = Vec::new();
    let mut current: Vec<u8> = Vec::new();
    for chunk in bytes.split(|b| *b == b'\n') {
        let line: &[u8] = chunk.strip_suffix(b"\r").unwrap_or(chunk);
        let blank = line.iter().all(|b| *b == b' ' || *b == b'\t' || *b == b'\r');
        if blank {
            if !current.is_empty() {
                records.push(std::mem::take(&mut current));
            }
        } else {
            if !current.is_empty() {
                current.push(b'\n');
            }
            current.extend_from_slice(line);
        }
    }
    if !current.is_empty() {
        records.push(current);
    }
    records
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

        let report = run_filter(&input, &output, 1).unwrap();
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
        let report = run_filter(&input, &output, 4).unwrap();
        assert_eq!(report.accepted, 5);
        assert_eq!(report.rejected.get("duplicate"), Some(&3));
        assert_eq!(report.rows.len(), 3);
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
        assert!(run_filter(&input, &output, 1).is_err());
        fs::remove_dir_all(&base).unwrap();
    }
}
