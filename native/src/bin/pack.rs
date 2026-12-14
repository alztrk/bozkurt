use std::path::Path;
use std::process::ExitCode;

use bozkurt_tools::pack_btok_dir;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if !(2..=4).contains(&args.len()) {
        eprintln!("kullanim: pack <kaynak> <cikti> [worker_sayisi] [zlib_seviyesi]");
        return ExitCode::from(2);
    }
    let parse = |s: &str, lo: usize, hi: usize, what: &str| -> Option<usize> {
        match s.parse::<usize>() {
            Ok(v) if (lo..=hi).contains(&v) => Some(v),
            _ => {
                eprintln!("hata: {what} {lo}-{hi} araliginda tam sayi olmali");
                None
            }
        }
    };
    let workers = if args.len() >= 3 {
        match parse(&args[2], 1, 64, "worker sayisi") {
            Some(w) => w,
            None => return ExitCode::from(2),
        }
    } else {
        std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
    };
    let level = if args.len() == 4 {
        match parse(&args[3], 0, 9, "zlib seviyesi") {
            Some(l) => l as u32,
            None => return ExitCode::from(2),
        }
    } else {
        6
    };
    match pack_btok_dir(Path::new(&args[0]), Path::new(&args[1]), level, workers) {
        Ok(report) => {
            println!(
                "paketlendi: {} dosya, {:.2} GB -> {:.2} GB ({:.2}x) -> {}",
                report.files,
                report.raw_bytes as f64 / 1e9,
                report.packed_bytes as f64 / 1e9,
                report.raw_bytes as f64 / report.packed_bytes.max(1) as f64,
                args[1]
            );
            ExitCode::SUCCESS
        }
        Err(message) => {
            eprintln!("hata: {message}");
            ExitCode::FAILURE
        }
    }
}
