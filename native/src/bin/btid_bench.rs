//! BTID okuma yolu karsilastirmasi: fs::read (kopya) vs mmap (zero-copy).
//!
//! Kullanim: btid_bench <btid_dizini> [dosya_sayisi]

use std::path::Path;
use std::time::Instant;

use bozkurt_tools::btid::BtokMap;
use bozkurt_tools::{collect_btok_files, doc_spans, read_btok};

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        return Err("kullanim: btid_bench <btid_dizini> [dosya_sayisi]".into());
    }
    let limit: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(200);
    let mut files = collect_btok_files(Path::new(&args[0]))?;
    files.truncate(limit);
    if files.is_empty() {
        return Err("btok yok".into());
    }

    let t0 = Instant::now();
    let mut n_copy = 0usize;
    for path in &files {
        let (_, _, tokens) = read_btok(path)?;
        n_copy += doc_spans(&tokens, path)?.len();
    }
    let copy_time = t0.elapsed().as_secs_f64();

    let t1 = Instant::now();
    let mut n_map = 0usize;
    for path in &files {
        let shard = BtokMap::open(path)?;
        n_map += shard.document_spans()?.len();
    }
    let map_time = t1.elapsed().as_secs_f64();

    let bytes: u64 = files.iter().map(|p| std::fs::metadata(p).map(|m| m.len()).unwrap_or(0)).sum();
    println!("{} dosya, {:.1} MB, {} dokuman", files.len(), bytes as f64 / 1e6, n_copy);
    println!("fs::read (kopya) : {copy_time:.3} s ({:.0} MB/s)", bytes as f64 / 1e6 / copy_time);
    println!("mmap (zero-copy): {map_time:.3} s ({:.0} MB/s)", bytes as f64 / 1e6 / map_time);
    println!("hizlanma: {:.2}x | dokuman esit: {}", copy_time / map_time, n_copy == n_map);
    Ok(())
}
