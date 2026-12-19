//! BTID koleksiyonu icin butunluk manifesti uretir ve dogrular.
//!
//! Manifest her .btok dosyasi icin goreli yol, boyut, mtime ve SHA-256 tutar;
//! ayrica toplam token ve genel bir ozet hash'i kaydeder. Dogrulama boyut ve
//! hash uyusmazligini raporlar ve hata koduyla cikar.
//!
//! Kullanim:
//!   btid_manifest generate <btid_dizini> <manifest.json> [worker]
//!   btid_manifest verify   <btid_dizini> <manifest.json> [worker]

use std::fs;
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use bozkurt_tools::collect_btok_files;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

fn sha256_file(path: &Path) -> Result<String, String> {
    let mut file = fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = file.read(&mut buf).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let digest = hasher.finalize();
    Ok(digest.iter().map(|b| format!("{b:02x}")).collect())
}

/// Ortak calisma havuzu: dosyalari worker'lara dagitir, sonuclari indeksle toplar.
fn parallel_map<T: Send>(
    files: &[PathBuf],
    workers: usize,
    job: impl Fn(&PathBuf) -> Result<T, String> + Sync,
) -> Result<Vec<T>, String> {
    let next = AtomicUsize::new(0);
    let mut slots: Vec<Option<T>> = (0..files.len()).map(|_| None).collect();
    let mut errors: Vec<String> = Vec::new();
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for _ in 0..workers.max(1) {
            let next = &next;
            let job = &job;
            handles.push(scope.spawn(move || -> (Vec<(usize, T)>, Vec<String>) {
                let mut done = Vec::new();
                let mut errs = Vec::new();
                loop {
                    let i = next.fetch_add(1, Ordering::SeqCst);
                    if i >= files.len() {
                        break;
                    }
                    match job(&files[i]) {
                        Ok(v) => done.push((i, v)),
                        Err(e) => errs.push(e),
                    }
                }
                (done, errs)
            }));
        }
        for handle in handles {
            match handle.join() {
                Ok((done, errs)) => {
                    for (i, v) in done {
                        slots[i] = Some(v);
                    }
                    errors.extend(errs);
                }
                Err(_) => errors.push("is parcacigi panikledi".into()),
            }
        }
    });
    if !errors.is_empty() {
        return Err(errors.join("; "));
    }
    Ok(slots.into_iter().map(|v| v.unwrap()).collect())
}

fn generate(dir: &Path, out: &Path, workers: usize) -> Result<(), String> {
    let files = collect_btok_files(dir)?;
    let entries = parallel_map(&files, workers, |path| {
        let meta = fs::metadata(path).map_err(|e| e.to_string())?;
        Ok(json!({
            "path": path.strip_prefix(dir).unwrap_or(path).to_string_lossy().replace('\\', "/"),
            "size": meta.len(),
            "mtime": meta.modified().ok()
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map(|d| d.as_secs_f64()).unwrap_or(0.0),
            "sha256": sha256_file(path)?,
        }))
    })?;
    let total_tokens: u64 = files.iter()
        .map(|p| fs::metadata(p).map(|m| (m.len().saturating_sub(20)) / 2).unwrap_or(0))
        .sum();
    let mut summary = Sha256::new();
    for e in &entries {
        summary.update(e["path"].as_str().unwrap_or("").as_bytes());
        summary.update(e["sha256"].as_str().unwrap_or("").as_bytes());
    }
    let manifest = json!({
        "schema": "bozkurt.btid.manifest/1",
        "root": dir.to_string_lossy(),
        "files": entries.len(),
        "tokens": total_tokens,
        "sha256": summary.finalize().iter().map(|b| format!("{b:02x}")).collect::<String>(),
        "entries": entries,
    });
    let tmp = out.with_extension("json.tmp");
    let mut w = BufWriter::new(fs::File::create(&tmp).map_err(|e| e.to_string())?);
    w.write_all(serde_json::to_string_pretty(&manifest).map_err(|e| e.to_string())?.as_bytes())
        .map_err(|e| e.to_string())?;
    w.flush().map_err(|e| e.to_string())?;
    fs::rename(&tmp, out).map_err(|e| e.to_string())?;
    println!("manifest: {} dosya, {} token -> {}", entries.len(), total_tokens, out.display());
    Ok(())
}

fn verify(dir: &Path, manifest_path: &Path, workers: usize) -> Result<(), String> {
    let manifest: Value = serde_json::from_str(
        &fs::read_to_string(manifest_path).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    let entries = manifest["entries"].as_array().ok_or("manifest gecersiz")?.clone();
    let mut problems: Vec<String> = Vec::new();
    for e in &entries {
        let path = dir.join(e["path"].as_str().unwrap_or(""));
        match fs::metadata(&path) {
            Ok(meta) if meta.len() == e["size"].as_u64().unwrap_or(u64::MAX) => {}
            Ok(meta) => problems.push(format!("boyut: {} ({} != {})",
                path.display(), meta.len(), e["size"])),
            Err(_) => { problems.push(format!("eksik: {}", path.display())); continue; }
        }
    }
    let files: Vec<PathBuf> = entries.iter()
        .map(|e| dir.join(e["path"].as_str().unwrap_or(""))).collect();
    let hashes = parallel_map(&files, workers, |p| sha256_file(p))?;
    for (e, hash) in entries.iter().zip(hashes.iter()) {
        if e["sha256"].as_str() != Some(hash.as_str()) {
            problems.push(format!("hash: {}", e["path"].as_str().unwrap_or("")));
        }
    }
    if problems.is_empty() {
        println!("DOGRULAMA TAMAM: {} dosya, {} token", entries.len(), manifest["tokens"]);
        Ok(())
    } else {
        for p in problems.iter().take(20) {
            println!(" - {p}");
        }
        Err(format!("{} sorun bulundu", problems.len()))
    }
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 3 {
        return Err("kullanim: btid_manifest <generate|verify> <btid_dizini> <manifest.json> [worker]".into());
    }
    let workers: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(4);
    match args[0].as_str() {
        "generate" => generate(Path::new(&args[1]), Path::new(&args[2]), workers),
        "verify" => verify(Path::new(&args[1]), Path::new(&args[2]), workers),
        _ => Err("bilinmeyen mod".into()),
    }
}
