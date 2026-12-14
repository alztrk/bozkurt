use std::path::Path;
use std::process::ExitCode;

use bozkurt_tools::fertility_for;

fn grouped(mut value: u64) -> String {
    let mut out = String::new();
    let mut group = 0;
    while value >= 1000 {
        out = format!(",{:03}{}", value % 1000, out);
        value /= 1000;
        group += 1;
    }
    let _ = group;
    format!("{value}{out}")
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() > 3 {
        eprintln!("kullanim: fertility [filtreli_kok] [tokenize_kok] [worker_sayisi]");
        return ExitCode::from(2);
    }
    let filtered = args.first().map(String::as_str).unwrap_or("data/filtered");
    let tokenized = args.get(1).map(String::as_str).unwrap_or("data/tokenized");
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
    for lang in ["tr", "en"] {
        let stat = match fertility_for(
            &Path::new(filtered).join(lang),
            &Path::new(tokenized).join(lang),
            workers,
        ) {
            Ok(s) => s,
            Err(message) => {
                eprintln!("hata: {message}");
                return ExitCode::FAILURE;
            }
        };
        println!(
            "{lang}: token={} kelime={} token/kelime={:.3} karakter/token={:.2}",
            grouped(stat.tokens),
            grouped(stat.words),
            stat.tokens as f64 / stat.words.max(1) as f64,
            stat.chars as f64 / stat.tokens.max(1) as f64
        );
    }
    ExitCode::SUCCESS
}
