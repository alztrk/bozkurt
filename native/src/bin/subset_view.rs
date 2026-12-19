//! Manifest tabanli mantiksal subset gorunumu.
//!
//! Master BTID havuzu + subset manifest.json'dan (hash kesri, katman
//! inclusion'lari, holdout bandi) dokuman secimi yeniden hesaplanir; boylece
//! fiziksel kopya olmadan ayni alt kume elde edilir.
//!
//! Kullanim:
//!   subset_view <master_subset_dir> <manifest.json> list
//!   subset_view <master_subset_dir> <manifest.json> verify <fiziksel_subset_dir>
//!
//! `verify`: secilen dokuman hash kumesi fiziksel subset ile birebir ayni mi?

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use bozkurt_tools::{collect_btok_files, doc_spans, hash_permille, read_btok};
use serde_json::Value;

fn doc_hash(tokens: &[u16]) -> u64 {
    // FNV-1a 64: hizli, bagimliliksiz, deterministik.
    let mut h: u64 = 14695981039346656037;
    for &t in tokens {
        for b in t.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(1099511628211);
        }
    }
    h
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 3 {
        return Err("kullanim: subset_view <master> <manifest.json> <list|verify|index> [fiziksel|index_cikti]".into());
    }
    let master = Path::new(&args[0]);
    let manifest: Value = serde_json::from_str(
        &fs::read_to_string(&args[1]).map_err(|e| format!("manifest: {e}"))?)
        .map_err(|e| format!("manifest JSON: {e}"))?;
    let mode = args[2].as_str();
    let seed = manifest["seed"].as_u64().unwrap_or(0);

    let mut inclusion: BTreeMap<(String, String), f64> = BTreeMap::new();
    if let Some(strata) = manifest["strata"].as_object() {
        for (key, value) in strata {
            if let Some((lang, cat)) = key.split_once('/') {
                inclusion.insert((lang.to_string(), cat.to_string()),
                                 value["inclusion"].as_f64().unwrap_or(0.0));
            }
        }
    }

    let physical: Option<HashSet<u64>> = if mode == "verify" {
        let dir = args.get(3).ok_or("verify icin fiziksel subset dizini gerekli")?;
        let mut set = HashSet::new();
        for path in collect_btok_files(Path::new(dir))? {
            let (_, _, tokens) = read_btok(&path)?;
            for (start, end) in doc_spans(&tokens, path.as_path())? {
                set.insert(doc_hash(&tokens[start..end]));
            }
        }
        println!("fiziksel subset: {} tekil dokuman", set.len());
        Some(set)
    } else {
        None
    };

    let files = collect_btok_files(master)?;
    let index_dir = if mode == "index" {
        let dir = PathBuf::from(args.get(3).ok_or("index icin cikti dizini gerekli")?);
        fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        Some(dir)
    } else {
        None
    };
    let shard_names: Vec<String> = files.iter()
        .map(|p| p.strip_prefix(master).unwrap_or(p).to_string_lossy().replace('\\', "/"))
        .collect();
    let mut index_writer = match &index_dir {
        Some(dir) => Some(BufWriter::new(fs::File::create(dir.join("index.bin"))
            .map_err(|e| format!("index yazilamadi: {e}"))?)),
        None => None,
    };
    let (mut vocab_size, mut fingerprint) = (0usize, 0u64);
    let mut index_docs = 0usize;
    let mut selected: HashSet<u64> = HashSet::new();
    let mut missing = 0usize;
    for (shard_id, path) in files.iter().enumerate() {
        let (vs, fp, tokens) = read_btok(path)?;
        if vocab_size == 0 {
            vocab_size = vs;
            fingerprint = fp;
        }
        let rel = path.strip_prefix(master).unwrap_or(&path);
        let parts: Vec<String> = rel.components()
            .map(|c| c.as_os_str().to_string_lossy().into_owned()).collect();
        let (lang, cat) = if parts.len() >= 3 {
            (parts[0].clone(), parts[1].clone())
        } else {
            ("und".to_string(), "general".to_string())
        };
        let salt = format!("{seed}:{lang}/{cat}");
        let incl = inclusion.get(&(lang.clone(), cat.clone())).copied().unwrap_or(0.0);
        let threshold = 0.05 + incl * 0.95;
        for (start, end) in doc_spans(&tokens, path.as_path())? {
            let frac = hash_permille(&tokens[start..end], &salt) as f64 / 10000.0;
            if frac < 0.05 {
                continue; // holdout
            }
            if frac < threshold {
                let h = doc_hash(&tokens[start..end]);
                if let Some(phys) = &physical {
                    if !phys.contains(&h) {
                        missing += 1;
                    }
                }
                selected.insert(h);
                if let Some(w) = index_writer.as_mut() {
                    w.write_all(&(shard_id as u32).to_le_bytes()).map_err(|e| e.to_string())?;
                    w.write_all(&(start as u32).to_le_bytes()).map_err(|e| e.to_string())?;
                    w.write_all(&((end - start) as u32).to_le_bytes()).map_err(|e| e.to_string())?;
                    index_docs += 1;
                }
            }
        }
    }
    let equal = physical.as_ref().map(|p| p.len() == selected.len() && missing == 0);
    println!("secili: {} | fiziksel: {} | eksik: {} | esit: {:?}",
             selected.len(), physical.as_ref().map(|p| p.len()).unwrap_or(0), missing, equal);
    if let (Some(dir), Some(mut writer)) = (&index_dir, index_writer.take()) {
        writer.flush().map_err(|e| e.to_string())?;
        let strata: BTreeMap<String, f64> = inclusion.iter()
            .map(|((lang, cat), value)| (format!("{lang}/{cat}"), *value)).collect();
        let meta = serde_json::json!({
            "schema": "bozkurt.subset.index/1",
            "master": master.to_string_lossy(),
            "source_manifest": args[1],
            "seed": seed,
            "holdout_fraction": 0.05,
            "strata_inclusion": strata,
            "vocab_size": vocab_size,
            "vocab_fingerprint": fingerprint,
            "shards": shard_names,
            "documents": index_docs,
            "record_bytes": 12,
            "record_layout": "shard_id u32 LE, start u32 LE, len u32 LE",
            "index_file": "index.bin"
        });
        let text = serde_json::to_string_pretty(&meta).map_err(|e| e.to_string())?;
        fs::write(dir.join("index_manifest.json"), text).map_err(|e| e.to_string())?;
        println!("index yazildi: {} dokuman, {} bayt -> {}",
                 index_docs, index_docs * 12, dir.display());
    }
    Ok(())
}



