use std::path::Path;
use std::process::ExitCode;

use bozkurt_tools::run_filter;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 2 || args.len() > 3 {
        eprintln!("kullanim: filter <girdi_dizini> <cikti_dizini> [worker_sayisi]");
        return ExitCode::from(2);
    }
    if args.len() == 3 {
        match args[2].parse::<usize>() {
            Ok(workers) if (1..=64).contains(&workers) => {
                if workers > 1 {
                    eprintln!("uyari: bu surum sirali calisir; worker sayisi sonraki adimda aktif edilecek");
                }
            }
            _ => {
                eprintln!("hata: worker sayisi 1-64 araliginda tam sayi olmali");
                return ExitCode::from(2);
            }
        }
    }
    match run_filter(Path::new(&args[0]), Path::new(&args[1])) {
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
