use std::path::Path;
use std::process::ExitCode;

use bozkurt_tools::append_classified;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() != 4 {
        eprintln!(
            "kullanim: classify_append <kaynak> <dil: tr|en> <hedef_kok> <manifest_yolu>"
        );
        return ExitCode::from(2);
    }
    if args[1] != "tr" && args[1] != "en" {
        eprintln!("hata: dil tr ya da en olmali");
        return ExitCode::from(2);
    }
    match append_classified(
        Path::new(&args[0]),
        &args[1],
        Path::new(&args[2]),
        Path::new(&args[3]),
    ) {
        Ok(counts) => {
            let total: usize = counts.values().sum();
            println!(
                "eklendi: general={} culture={} history={} | manifest satiri: {}",
                counts.get("general").copied().unwrap_or(0),
                counts.get("culture").copied().unwrap_or(0),
                counts.get("history").copied().unwrap_or(0),
                total
            );
            ExitCode::SUCCESS
        }
        Err(message) => {
            eprintln!("hata: {message}");
            ExitCode::FAILURE
        }
    }
}
