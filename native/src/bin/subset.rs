use std::path::Path;
use std::process::ExitCode;

use bozkurt_tools::run_subset;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if !(3..=5).contains(&args.len()) {
        eprintln!(
            "kullanim: subset <master> <cikti> <boyut> [worker_sayisi] [seed]  (boyut: 50m|150m|300m|500m|750m|1b)"
        );
        return ExitCode::from(2);
    }
    let workers = if args.len() >= 4 {
        match args[3].parse::<usize>() {
            Ok(w) if (1..=64).contains(&w) => w,
            _ => {
                eprintln!("hata: worker sayisi 1-64 araliginda tam sayi olmali");
                return ExitCode::from(2);
            }
        }
    } else {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    };
    let seed: u64 = if args.len() == 5 {
        match args[4].parse::<u64>() {
            Ok(s) => s,
            _ => {
                eprintln!("hata: seed negatif olmayan tam sayi olmali");
                return ExitCode::from(2);
            }
        }
    } else {
        0
    };
    match run_subset(Path::new(&args[0]), Path::new(&args[1]), &args[2], seed, workers) {
        Ok(report) => {
            println!(
                "size={} unique={} epochs={} manifest={}",
                args[2],
                report.unique_tokens,
                report.epochs,
                report.manifest_path.display()
            );
            ExitCode::SUCCESS
        }
        Err(message) => {
            eprintln!("hata: {message}");
            ExitCode::FAILURE
        }
    }
}
