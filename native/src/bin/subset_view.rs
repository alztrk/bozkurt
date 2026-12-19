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
use std::path::Path;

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
        return Err("kullanim: subset_view <master> <manifest.json> <list|verify> [fiziksel]".into());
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
            for (start, end) in doc_spans(&tokens, &path)? {
                set.insert(doc_hash(&tokens[start..end]));
            }
        }
        println!("fiziksel subset: {} tekil dokuman", set.len());
        Some(set)
    } else {
        None
    };

    let mut selected: HashSet<u64> = HashSet::new();
    let mut missing = 0usize;
    for path in collect_btok_files(master)? {
        let (_, _, tokens) = read_btok(&path)?;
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
        for (start, end) in doc_spans(&tokens, &path)? {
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
            }
        }
    }
    let equal = physical.as_ref().map(|p| p.len() == selected.len() && missing == 0);
    println!("secili: {} | fiziksel: {} | eksik: {} | esit: {:?}",
             selected.len(), physical.as_ref().map(|p| p.len()).unwrap_or(0), missing, equal);
    Ok(())
}
