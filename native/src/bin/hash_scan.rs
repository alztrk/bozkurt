//! Bir metin dizinindeki kayitlarin normalize SHA-256 hash'lerini uretir.
//!
//! Cikti, Python `pack.norm_hash` ile ayni degerleri tasir; boylece mevcut
//! manifest/ingest_meta hash'leriyle dogrudan kesisim alinabilir.
//!
//! Kullanim:
//!   hash_scan <girdi_dizini> <cikti_dosyasi> [--unique]
//!   hash_scan <cikti_dosyasi> --union <dizin> [<dizin> ...]

use std::collections::HashSet;
use std::fs;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use bozkurt_tools::hashing::record_hash;
use bozkurt_tools::split_records;

fn walk_txt(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    // .txt (bos satir ayirici) ve .bin (uzunluk-onekli kayitlar) birlikte.
    for entry in fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))? {
        let path = entry.map_err(|e| e.to_string())?.path();
        if path.is_dir() {
            walk_txt(&path, out)?;
        } else if path.extension().map(|e| e == "txt" || e == "bin").unwrap_or(false) {
            out.push(path);
        }
    }
    Ok(())
}

fn scan_dirs(dirs: &[PathBuf], unique: bool, out_path: &Path, limit: usize) -> Result<(usize, usize), String> {
    let mut files = Vec::new();
    for dir in dirs {
        walk_txt(dir, &mut files)?;
    }
    files.sort();
    if limit > 0 && files.len() > limit { files.truncate(limit); }
    let mut writer = BufWriter::new(
        fs::File::create(out_path).map_err(|e| format!("cikti yazilamadi: {e}"))?);
    let mut seen: HashSet<[u8; 32]> = HashSet::new();
    let mut total = 0usize;
    for (i, path) in files.iter().enumerate() {
        let records: Vec<String> = if path.extension().map(|e| e == "bin").unwrap_or(false) {
            let data = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
            let mut records = Vec::new();
            let mut pos = 0usize;
            while pos + 4 <= data.len() {
                let len = u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
                pos += 4;
                if pos + len > data.len() { return Err(format!("{}: kesik kayit", path.display())); }
                records.push(String::from_utf8_lossy(&data[pos..pos + len]).into_owned());
                pos += len;
            }
            records
        } else {
            let text = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
            split_records(&text)
        };
        for record in records {
            let hex = record_hash(&record);
            total += 1;
            if unique {
                let mut key = [0u8; 32];
                for (j, chunk) in hex.as_bytes().chunks(2).enumerate() {
                    key[j] = u8::from_str_radix(std::str::from_utf8(chunk).unwrap(), 16).unwrap();
                }
                if !seen.insert(key) {
                    continue;
                }
            }
            writeln!(writer, "{hex}").map_err(|e| e.to_string())?;
        }
        if (i + 1) % 200 == 0 {
            eprintln!("  {}/{} dosya, {total} kayit, {} tekil", i + 1, files.len(), seen.len());
        }
    }
    writer.flush().map_err(|e| e.to_string())?;
    Ok((total, seen.len()))
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 2 {
        return Err("kullanim: hash_scan <girdi_dizini> <cikti> [--unique] | hash_scan <cikti> --union <dizin>...".into());
    }
    let unique = args.iter().any(|a| a == "--unique");
    let limit_files: usize = args.iter().position(|a| a == "--limit-files")
        .and_then(|i| args.get(i + 1)).and_then(|s| s.parse().ok()).unwrap_or(0);
    if let Some(pos) = args.iter().position(|a| a == "--union") {
        let out = PathBuf::from(&args[0]);
        let dirs: Vec<PathBuf> = args[pos + 1..].iter().map(PathBuf::from).collect();
        let (total, kept) = scan_dirs(&dirs, true, &out, 0)?;
        println!("union: {total} kayit -> {kept} tekil hash -> {}", out.display());
    } else {
        let dir = PathBuf::from(&args[0]);
        let out = PathBuf::from(&args[1]);
        let (total, kept) = scan_dirs(&[dir], unique, &out, limit_files)?;
        println!("{total} kayit, {kept} tekil -> {}", out.display());
    }
    Ok(())
}


