use std::path::Path;
use std::process::ExitCode;

use bozkurt_tools::run_filter;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 2 || args.len() > 4 {
        eprintln!(
            "kullanim: filter <girdi_dizini> <cikti_dizini> [worker_sayisi] [start_index]"
        );
        return ExitCode::from(2);
    }
    let workers = if args.len() == 3 {
        match args[2].parse::<usize>() {
            Ok(workers) if (1..=64).contains(&workers) => workers,
            _ => {
                eprintln!("hata: worker sayisi 1-64 araliginda tam sayi olmali");
                return ExitCode::from(2);
            }
        }
    } else {
        std::thread::available_parallelism()
            .map(|n| n.get().min(16))
            .unwrap_or(1)
    };
    let start_index = if args.len() == 4 {
        match args[3].parse::<usize>() {
            Ok(value) => value,
            _ => {
                eprintln!("hata: start_index negatif olmayan tam sayi olmali");
                return ExitCode::from(2);
            }
        }
    } else {
        0
    };
    match run_filter(Path::new(&args[0]), Path::new(&args[1]), workers, start_index) {
        Ok(report) => {
            println!("kabul edilen: {}", report.accepted);
            for (reason, count) in &report.rejected {
                println!("reddedilen [{reason}]: {count}");
            }
            ExitCode::SUCCESS
        }
        Err(message) => {
            eprintln!("hata: {message}");
            ExitCode::FAILURE
        }
    }
}
