//! Metin dizinini vocab ile kodlar ve kayit basina token sayisini CSV yazar.
//!
//! Cikti satirlari: <goreli_shard>,<kayit_no>,<token_sayisi>,<karakter_sayisi>
//! `split_records` (bos satir ayraci) ve `encode_document` (BOS+metin+EOS)
//! Python `pack.py` ile ayni semantigi kullanir.
//!
//! Kullanim: token_count <vocab> <girdi_dizini> <cikti_csv>

use std::fs;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use bozkurt_tools::{read_vocab, split_records};

fn walk_txt(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    for entry in fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))? {
        let path = entry.map_err(|e| e.to_string())?.path();
        if path.is_dir() {
            walk_txt(&path, out)?;
        } else if path.extension().map(|e| e == "txt").unwrap_or(false) {
            out.push(path);
        }
    }
    Ok(())
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() != 3 {
        return Err("kullanim: token_count <vocab> <girdi_dizini> <cikti_csv>".into());
    }
    let vocab = read_vocab(Path::new(&args[0]))?;
    let input = Path::new(&args[1]);
    let mut files = Vec::new();
    walk_txt(input, &mut files)?;
    files.sort();
    let mut out = BufWriter::new(
        fs::File::create(&args[2]).map_err(|e| format!("cikti yazilamadi: {e}"))?);
    let mut total_records = 0usize;
    let mut total_tokens = 0usize;
    for (i, path) in files.iter().enumerate() {
        let text = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let rel = path.strip_prefix(input).unwrap_or(path).to_string_lossy().replace('\\', "/");
        for (no, record) in split_records(&text).iter().enumerate() {
            let tokens = vocab.encode_document(record);
            total_records += 1;
            total_tokens += tokens.len();
            writeln!(out, "{rel},{},{},{}", no + 1, tokens.len(), record.chars().count())
                .map_err(|e| e.to_string())?;
        }
        if (i + 1) % 500 == 0 {
            eprintln!("  {}/{} shard, {total_records} kayit, {total_tokens} token", i + 1, files.len());
        }
    }
    out.flush().map_err(|e| e.to_string())?;
    println!("{total_records} kayit, {total_tokens} token -> {}", args[2]);
    Ok(())
}
