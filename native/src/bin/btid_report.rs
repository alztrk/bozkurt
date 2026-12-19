//! BTID corpus ozeti: (dil, kategori) token sayilari.
//!
//! `scripts/dataset_expansion/corpus_report.py tokenized` ile ayni cikti
//! bicimini uretir; agac basina toplam ve ALL satirlari eklenir.
//!
//! Kullanim: btid_report <btid_dizini> [<btid_dizini> ...]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use bozkurt_tools::collect_btok_files;

fn thousands(n: u64) -> String {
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

fn report(root: &Path) -> Result<BTreeMap<(String, String), u64>, String> {
    let files = collect_btok_files(root)?;
    let mut totals: BTreeMap<(String, String), u64> = BTreeMap::new();
    for path in files {
        let rel = path.strip_prefix(root).unwrap_or(&path);
        let parts: Vec<String> = rel.components()
            .map(|c| c.as_os_str().to_string_lossy().into_owned()).collect();
        let (lang, cat) = if parts.len() >= 3 {
            (parts[0].clone(), parts[1].clone())
        } else {
            ("und".to_string(), "general".to_string())
        };
        let tokens = std::fs::metadata(&path).map(|m| m.len().saturating_sub(20) / 2).unwrap_or(0);
        *totals.entry((lang.clone(), cat.clone())).or_insert(0) += tokens;
        *totals.entry((lang.clone(), "ALL".to_string())).or_insert(0) += tokens;
        *totals.entry(("ALL".to_string(), "ALL".to_string())).or_insert(0) += tokens;
    }
    Ok(totals)
}

fn main() -> Result<(), String> {
    let dirs: Vec<PathBuf> = std::env::args().skip(1).map(PathBuf::from).collect();
    if dirs.is_empty() {
        return Err("kullanim: btid_report <btid_dizini> [...]".into());
    }
    for dir in dirs {
        println!("## {}", dir.display());
        for ((lang, cat), tokens) in report(&dir)? {
            println!("| {lang} | {cat} | {} | {:.3}B |", thousands(tokens), tokens as f64 / 1e9);
        }
    }
    Ok(())
}
