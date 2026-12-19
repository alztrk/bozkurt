//! BTID shard'larini zstd ile paralel sikistirir/acar ve dogrular.
//!
//! Bicim (.btok.zst): 20 baytlik BTID basligi duz, ardindan zstd cercevesi
//! (token govdesi). Boylece baslik hizli okunur, govde akisli cozulur.
//!
//! Kullanim:
//!   btid_zstd compress <girdi_dizini> <cikti_dizini> [seviye] [worker]
//!   btid_zstd decompress <girdi_dizini> <cikti_dizini> [worker]
//!   btid_zstd verify <ozgun_dizini> <zst_dizini> [worker]

use std::fs;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

const HEADER: usize = 20;
const CHUNK: usize = 8 * 1024 * 1024;

fn walk(dir: &Path, ext: &str, out: &mut Vec<PathBuf>) -> Result<(), String> {
    for entry in fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))? {
        let path = entry.map_err(|e| e.to_string())?.path();
        if path.is_dir() {
            walk(&path, ext, out)?;
        } else if path.extension().map(|e| e == ext).unwrap_or(false) {
            out.push(path);
        }
    }
    Ok(())
}

fn compress_one(src: &Path, dst: &Path, level: i32) -> Result<(), String> {
    dst.parent().map(fs::create_dir_all);
    let mut input = BufReader::new(fs::File::open(src).map_err(|e| e.to_string())?);
    let mut header = [0u8; HEADER];
    input.read_exact(&mut header).map_err(|e| e.to_string())?;
    let tmp = dst.with_extension("zst.tmp");
    let out = fs::File::create(&tmp).map_err(|e| e.to_string())?;
    let mut writer = BufWriter::new(out);
    writer.write_all(&header).map_err(|e| e.to_string())?;
    let mut encoder = zstd::stream::write::Encoder::new(writer, level).map_err(|e| e.to_string())?;
    std::io::copy(&mut input, &mut encoder).map_err(|e| e.to_string())?;
    let mut writer = encoder.finish().map_err(|e| e.to_string())?;
    writer.flush().map_err(|e| e.to_string())?;
    fs::rename(&tmp, dst).map_err(|e| e.to_string())
}

fn decompress_one(src: &Path, dst: &Path) -> Result<(), String> {
    if let Some(parent) = dst.parent() {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let mut input = BufReader::new(fs::File::open(src).map_err(|e| e.to_string())?);
    let mut header = [0u8; HEADER];
    input.read_exact(&mut header).map_err(|e| e.to_string())?;
    let tmp = dst.with_extension("btok.tmp");
    let out = fs::File::create(&tmp).map_err(|e| e.to_string())?;
    let mut writer = BufWriter::new(out);
    writer.write_all(&header).map_err(|e| e.to_string())?;
    let mut decoder = zstd::stream::read::Decoder::new(input).map_err(|e| e.to_string())?;
    std::io::copy(&mut decoder, &mut writer).map_err(|e| e.to_string())?;
    writer.flush().map_err(|e| e.to_string())?;
    fs::rename(&tmp, dst).map_err(|e| e.to_string())
}

fn verify_one(original: &Path, compressed: &Path) -> Result<(), String> {
    let orig = fs::read(original).map_err(|e| e.to_string())?;
    let mut input = BufReader::new(fs::File::open(compressed).map_err(|e| e.to_string())?);
    let mut header = [0u8; HEADER];
    input.read_exact(&mut header).map_err(|e| e.to_string())?;
    if header != orig[..HEADER] {
        return Err(format!("baslik farki: {}", original.display()));
    }
    let mut decoded = Vec::with_capacity(orig.len());
    let mut decoder = zstd::stream::read::Decoder::new(input).map_err(|e| e.to_string())?;
    decoder.read_to_end(&mut decoded).map_err(|e| e.to_string())?;
    if decoded != orig[HEADER..] {
        return Err(format!("govde farki: {}", original.display()));
    }
    Ok(())
}

fn run_parallel(files: Vec<PathBuf>, workers: usize,
                job: impl Fn(&Path) -> Result<(), String> + Sync) -> Result<usize, String> {
    let next = AtomicUsize::new(0);
    let mut errors: Vec<String> = Vec::new();
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for _ in 0..workers.max(1) {
            let next = &next;
            let files = &files;
            let job = &job;
            handles.push(scope.spawn(move || -> Vec<String> {
                let mut errs = Vec::new();
                loop {
                    let i = next.fetch_add(1, Ordering::SeqCst);
                    if i >= files.len() {
                        break;
                    }
                    if let Err(e) = job(&files[i]) {
                        errs.push(e);
                    }
                }
                errs
            }));
        }
        for handle in handles {
            errors.extend(handle.join().unwrap_or_else(|_| vec!["is parcacigi panikledi".into()]));
        }
    });
    if errors.is_empty() { Ok(files.len()) } else { Err(errors.join("; ")) }
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 3 {
        return Err("kullanim: btid_zstd <compress|decompress|verify> <girdi> <cikti> [seviye|worker] [worker]".into());
    }
    let mode = args[0].as_str();
    let input = PathBuf::from(&args[1]);
    let output = PathBuf::from(&args[2]);
    let number: i32 = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(12);
    let workers: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or_else(|| {
        std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4)
    });
    let started = std::time::Instant::now();
    match mode {
        "compress" => {
            let mut files = Vec::new();
            walk(&input, "btok", &mut files)?;
            files.sort();
            let total_in: u64 = files.iter().map(|p| fs::metadata(p).map(|m| m.len()).unwrap_or(0)).sum();
            let n = run_parallel(files, workers, |src| {
                let rel = src.strip_prefix(&input).unwrap();
                let dst = output.join(rel).with_extension("zst");
                compress_one(src, &dst, number)
            })?;
            let total_out: u64 = walk_sum(&output, "zst")?;
            let secs = started.elapsed().as_secs_f64();
            println!("{n} dosya, {:.1} MB -> {:.1} MB, oran {:.2}x, {:.1} MB/s, {workers} worker, seviye {number}",
                     total_in as f64 / 1e6, total_out as f64 / 1e6,
                     total_in as f64 / total_out.max(1) as f64,
                     total_in as f64 / 1e6 / secs);
        }
        "decompress" => {
            let mut files = Vec::new();
            walk(&input, "zst", &mut files)?;
            files.sort();
            let n = run_parallel(files, workers, |src| {
                let rel = src.strip_prefix(&input).unwrap();
                let dst = output.join(rel).with_extension("btok");
                decompress_one(src, &dst)
            })?;
            println!("{n} dosya acildi -> {}", output.display());
        }
        "verify" => {
            let mut files = Vec::new();
            walk(&input, "btok", &mut files)?;
            files.sort();
            let n = run_parallel(files, workers, |orig| {
                let rel = orig.strip_prefix(&input).unwrap();
                let compressed = output.join(rel).with_extension("zst");
                verify_one(orig, &compressed)
            })?;
            println!("{n} dosya kayipsiz dogrulandi");
        }
        _ => return Err("bilinmeyen mod".into()),
    }
    Ok(())
}

fn walk_sum(dir: &Path, ext: &str) -> Result<u64, String> {
    let mut files = Vec::new();
    walk(dir, ext, &mut files)?;
    Ok(files.iter().map(|p| fs::metadata(p).map(|m| m.len()).unwrap_or(0)).sum())
}
