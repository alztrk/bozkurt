//! Iki BTID agacinin dokuman kumelerini karsilastirir (shard sinirlarindan bagimsiz).
//!
//! Her dokuman (BOS..EOS) 64 bit hash'e indirgenir; kumeler esitse icerik
//! esdegerdir. Kullanim: subset_identity <dir_a> <dir_b>

use std::collections::HashSet;
use std::path::PathBuf;

use bozkurt_tools::{read_btok, BOS_ID, EOS_ID};

fn doc_hashes(dir: &PathBuf) -> Result<HashSet<u64>, String> {
    let mut set = HashSet::new();
    let mut docs = 0usize;
    let mut shards = 0usize;
    for entry in walk(dir)? {
        let (_vs, _fp, tokens) = read_btok(&entry)?;
        shards += 1;
        let mut i = 0usize;
        while i < tokens.len() {
            if tokens[i] != BOS_ID {
                i += 1;
                continue;
            }
            let start = i;
            while i < tokens.len() && tokens[i] != EOS_ID {
                i += 1;
            }
            let end = (i + 1).min(tokens.len());
            // FNV-1a 64 (deterministik, bagimlilik yok)
            let mut h: u64 = 14695981039346656037;
            for &t in &tokens[start..end] {
                for b in t.to_le_bytes() {
                    h ^= b as u64;
                    h = h.wrapping_mul(1099511628211);
                }
            }
            set.insert(h);
            docs += 1;
            i = end;
        }
    }
    eprintln!("{dir:?}: {shards} shard, {docs} dokuman, {} tekil", set.len());
    Ok(set)
}

fn walk(dir: &PathBuf) -> Result<Vec<PathBuf>, String> {
    let mut out = Vec::new();
    let mut stack = vec![dir.clone()];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d).map_err(|e| e.to_string())? {
            let p = e.map_err(|e| e.to_string())?.path();
            if p.is_dir() {
                stack.push(p);
            } else if p.extension().map(|x| x == "btok").unwrap_or(false) {
                out.push(p);
            }
        }
    }
    out.sort();
    Ok(out)
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() != 2 {
        return Err("kullanim: subset_identity <dir_a> <dir_b>".into());
    }
    let a = doc_hashes(&PathBuf::from(&args[0]))?;
    let b = doc_hashes(&PathBuf::from(&args[1]))?;
    let only_a = a.difference(&b).count();
    let only_b = b.difference(&a).count();
    println!("esit: {} | yalniz_a: {only_a} | yalniz_b: {only_b} | ortak: {}",
             a == b, a.intersection(&b).count());
    Ok(())
}
