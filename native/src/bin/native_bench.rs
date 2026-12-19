//! Batcher verim olcumu: BTID shard'lari uzerinde pencere ornekleme hizi.
//!
//! Kullanim:
//! `native_bench <btid_dizini> [seq_len] [batch_size] [mode] [steps] [prefetch] [limit]`
//!
//! Ciktilar: tokens/s, batch gecikmesi (ms) ve tepe RSS. Ardindan ayni veri ve
//! parametrelerle Python `TokenBatcher` calistirilip karsilastirma tablosu
//! basilir (venv Python'u bulunursa).

use std::path::Path;
use std::process::Command;
use std::time::Instant;

use bozkurt_tools::batcher::{BatchToken, Batcher, BatcherConfig, Mode};
use bozkurt_tools::collect_btok_files;

const PY_SCRIPT: &str = r#"
import sys, time
from pathlib import Path
from bozkurt.dataset import load_shard, TokenBatcher

directory, seq_len, batch_size, mode, steps, limit = (
    sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4],
    int(sys.argv[5]), int(sys.argv[6]),
)
paths = sorted(Path(directory).rglob("*.btok"))
if limit > 0:
    paths = paths[:limit]
shards = [load_shard(path) for path in paths]
batcher = TokenBatcher(shards, seq_len, batch_size, mode=mode, seed=0)
for _ in range(3):
    batcher.next_batch()
t0 = time.perf_counter()
for _ in range(steps):
    batcher.next_batch()
elapsed = time.perf_counter() - t0
tokens = steps * batch_size * seq_len
print(f"PYTHON {tokens / elapsed:.0f} {elapsed / steps * 1e3:.2f}")
"#;

fn parse_arg<T: std::str::FromStr>(args: &[String], index: usize, default: T, name: &str) -> Result<T, String> {
    match args.get(index) {
        Some(raw) => raw
            .parse()
            .map_err(|_| format!("gecersiz {name}: {raw}")),
        None => Ok(default),
    }
}

fn bench_native<E: BatchToken>(
    config: BatcherConfig,
    steps: usize,
) -> Result<(f64, f64), String> {
    let mut batcher = Batcher::<E>::new(config)?;
    let batch_size = batcher.batch_size();
    let seq_len = batcher.seq_len();
    for _ in 0..5 {
        let _ = batcher.next_batch()?;
    }
    let start = Instant::now();
    for _ in 0..steps {
        let _ = batcher.next_batch()?;
    }
    let elapsed = start.elapsed().as_secs_f64();
    let tokens_per_second = (steps * batch_size * seq_len) as f64 / elapsed;
    let latency_ms = elapsed / steps as f64 * 1e3;
    Ok((tokens_per_second, latency_ms))
}

fn find_python() -> Option<String> {
    if let Ok(explicit) = std::env::var("BOZKURT_PYTHON") {
        if !explicit.is_empty() {
            return Some(explicit);
        }
    }
    let candidates = if cfg!(windows) {
        vec![Path::new(".venv/Scripts/python.exe").to_path_buf()]
    } else {
        vec![Path::new(".venv/bin/python").to_path_buf()]
    };
    candidates
        .into_iter()
        .find(|path| path.exists())
        .map(|path| path.to_string_lossy().into_owned())
        .or_else(|| Some("python".to_string()))
}

fn run_python(
    python: &str,
    directory: &str,
    seq_len: usize,
    batch_size: usize,
    mode: &str,
    steps: usize,
    limit: usize,
) -> Result<(f64, f64), String> {
    let output = Command::new(python)
        .arg("-c")
        .arg(PY_SCRIPT)
        .arg(directory)
        .arg(seq_len.to_string())
        .arg(batch_size.to_string())
        .arg(mode)
        .arg(steps.to_string())
        .arg(limit.to_string())
        .output()
        .map_err(|e| format!("Python calistirilamadi ({python}): {e}"))?;
    if !output.status.success() {
        return Err(format!(
            "Python TokenBatcher basarisiz:\n{}",
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    let line = stdout
        .lines()
        .find(|line| line.starts_with("PYTHON "))
        .ok_or_else(|| format!("Python ciktisi beklenen bicimde degil: {stdout}"))?;
    let mut parts = line.split_whitespace();
    let _tag = parts.next();
    let tokens_per_second = parts
        .next()
        .and_then(|v| v.parse().ok())
        .ok_or("Python tokens/s okunamadi")?;
    let latency_ms = parts
        .next()
        .and_then(|v| v.parse().ok())
        .ok_or("Python ms/batch okunamadi")?;
    Ok((tokens_per_second, latency_ms))
}

#[cfg(windows)]
fn peak_rss_bytes() -> Option<u64> {
    #[repr(C)]
    struct ProcessMemoryCounters {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> *mut core::ffi::c_void;
        fn K32GetProcessMemoryInfo(
            process: *mut core::ffi::c_void,
            counters: *mut ProcessMemoryCounters,
            cb: u32,
        ) -> i32;
    }

    let mut counters = ProcessMemoryCounters {
        cb: std::mem::size_of::<ProcessMemoryCounters>() as u32,
        page_fault_count: 0,
        peak_working_set_size: 0,
        working_set_size: 0,
        quota_peak_paged_pool_usage: 0,
        quota_paged_pool_usage: 0,
        quota_peak_non_paged_pool_usage: 0,
        quota_non_paged_pool_usage: 0,
        pagefile_usage: 0,
        peak_pagefile_usage: 0,
    };
    let ok = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, counters.cb) };
    (ok != 0).then_some(counters.peak_working_set_size as u64)
}

#[cfg(not(windows))]
fn peak_rss_bytes() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = status.lines().find(|line| line.starts_with("VmHWM:"))?;
    let kib: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kib * 1024)
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        return Err(
            "kullanim: native_bench <btid_dizini> [seq_len] [batch_size] [mode] [steps] [prefetch] [limit]"
                .into(),
        );
    }
    let directory = args[0].clone();
    let seq_len: usize = parse_arg(&args, 1, 512, "seq_len")?;
    let batch_size: usize = parse_arg(&args, 2, 8, "batch_size")?;
    let mode = Mode::parse(args.get(3).map(String::as_str).unwrap_or("stream"))?;
    let steps: usize = parse_arg(&args, 4, 30, "steps")?;
    let prefetch: usize = parse_arg(&args, 5, 2, "prefetch")?;
    let limit: usize = parse_arg(&args, 6, 256, "limit")?;

    let mut files = collect_btok_files(Path::new(&directory))?;
    if limit > 0 {
        files.truncate(limit);
    }
    if files.is_empty() {
        return Err(format!("BTID shard yok: {directory}"));
    }
    let total_tokens: u64 = files
        .iter()
        .filter_map(|path| std::fs::metadata(path).ok())
        .map(|meta| meta.len().saturating_sub(20) / 2)
        .sum();

    println!(
        "{} shard, {:.2} M token, seq_len={seq_len}, batch={batch_size}, mode={}, prefetch={prefetch}, steps={steps}",
        files.len(),
        total_tokens as f64 / 1e6,
        mode.as_str()
    );

    let config = BatcherConfig {
        shard_paths: files,
        seq_len,
        batch_size,
        mode,
        seed: 0,
        prefetch,
    };
    let (tokens_per_second, latency_ms) = bench_native::<u16>(config.clone(), steps)?;
    let rss = peak_rss_bytes()
        .map(|bytes| format!("{:.1} MB", bytes as f64 / 1e6))
        .unwrap_or_else(|| "olculemedi".to_string());

    let mut python_row = None;
    if let Some(python) = find_python() {
        match run_python(
            &python,
            &directory,
            seq_len,
            batch_size,
            mode.as_str(),
            steps,
            limit,
        ) {
            Ok((python_tps, python_latency)) => {
                python_row = Some((python_tps, python_latency));
            }
            Err(message) => eprintln!("uyari: {message}"),
        }
    }

    println!();
    println!("motor                     tokens/s    ms/batch    tepe RSS");
    println!(
        "native (prefetch={prefetch})  {tokens_per_second:>10.0}  {latency_ms:>9.2}    {rss}"
    );
    match python_row {
        Some((python_tps, python_latency)) => {
            println!(
                "python TokenBatcher      {python_tps:>10.0}  {python_latency:>9.2}          -"
            );
            println!(
                "\nhiz orani (native/python): {:.2}x",
                tokens_per_second / python_tps.max(f64::MIN_POSITIVE)
            );
        }
        None => println!("python TokenBatcher      (calistirilamadi)"),
    }
    Ok(())
}
