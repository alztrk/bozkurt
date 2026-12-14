use std::path::Path;
use std::process::ExitCode;

use bozkurt_tools::{first_btok_token_count, unpack_btok_dir};

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if !(2..=3).contains(&args.len()) {
        eprintln!("kullanim: unpack <kaynak> <cikti> [worker_sayisi]");
        return ExitCode::from(2);
    }
    let workers = if args.len() == 3 {
        match args[2].parse::<usize>() {
            Ok(w) if (1..=64).contains(&w) => w,
            _ => {
                eprintln!("hata: worker sayisi 1-64 araliginda tam sayi olmali");
                return ExitCode::from(2);
            }
        }
    } else {
        std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
    };
    match unpack_btok_dir(Path::new(&args[0]), Path::new(&args[1]), workers) {
        Ok(report) => {
            let sample_note = match first_btok_token_count(Path::new(&args[1])) {
                Some(n) => format!("ornek shard token: {n}"),
                None => "ornek shard yok".to_string(),
            };
            println!(
                "acildi: {} dosya -> {:.2} GB; {}",
                report.files,
                report.raw_bytes as f64 / 1e9,
                sample_note
            );
            ExitCode::SUCCESS
        }
        Err(message) => {
            eprintln!("hata: {message}");
            ExitCode::FAILURE
        }
    }
}
