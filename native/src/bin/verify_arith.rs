//! Metin dizinindeki aritmetik zincirleri ve J->kWh donusumlerini dogrular.
//!
//! Mantik kutuphanededir (`bozkurt_tools::arith`, Rust testleriyle);
//! bu ikili yalnizca dosya gezme ve raporlama yapar.
//!
//! Kullanim: verify_arith <metin_dizini> [--clean-out <dizin>]

use std::fs;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use bozkurt_tools::arith::{check_record, compile_patterns};
use bozkurt_tools::split_records;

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
    if args.is_empty() {
        return Err("kullanim: verify_arith <metin_dizini> [--clean-out <dizin>]".into());
    }
    let input = PathBuf::from(&args[0]);
    let clean_out = args.iter().position(|a| a == "--clean-out")
        .map(|i| PathBuf::from(&args[i + 1]));
    let (chain, unit) = compile_patterns()?;

    let mut files = Vec::new();
    walk_txt(&input, &mut files)?;
    files.sort();
    let (mut pass, mut fail, mut unchecked) = (0usize, 0usize, 0usize);
    let (mut checks_total, mut fails_total) = (0usize, 0usize);
    let mut kept = Vec::new();
    let mut examples = Vec::new();
    for path in &files {
        let text = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        for record in split_records(&text) {
            let (checks, fails) = check_record(&record, &chain, &unit);
            checks_total += checks;
            fails_total += fails;
            if checks == 0 {
                unchecked += 1;
            } else if fails > 0 {
                fail += 1;
                if examples.len() < 5 {
                    examples.push(record.chars().take(200).collect::<String>().replace('\n', " | "));
                }
            } else {
                pass += 1;
                kept.push(record);
            }
        }
    }
    println!("kayit: {} | pass {} fail {} unchecked {} | dogrulanan zincir {} | hatali {}",
             pass + fail + unchecked, pass, fail, unchecked, checks_total, fails_total);
    for ex in &examples {
        println!("HATA ORNEGI: {ex}");
    }
    if let Some(dir) = clean_out {
        fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        let mut w = BufWriter::new(
            fs::File::create(dir.join("shard_00000.txt")).map_err(|e| e.to_string())?);
        w.write_all(kept.join("\n\n").as_bytes()).map_err(|e| e.to_string())?;
        w.write_all(b"\n").map_err(|e| e.to_string())?;
        println!("temiz cikti: {} kayit -> {}", kept.len(), dir.display());
    }
    Ok(())
}
