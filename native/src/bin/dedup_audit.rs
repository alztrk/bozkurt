use std::path::Path;
use std::process::ExitCode;

use bozkurt_tools::{dedup_audit, near_dup_candidates};

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args.len() > 3 {
        eprintln!("kullanim: dedup_audit <dizin> [exact|minhash] [kayit_siniri]");
        return ExitCode::from(2);
    }
    let mode = args.get(1).map(String::as_str).unwrap_or("exact");
    let limit: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(200_000);
    let result = match mode {
        "exact" => dedup_audit(Path::new(&args[0])).map(|(total, unique)| {
            format!(
                "exact: toplam={total} benzersiz={unique} kopya={} ({:.2}%)",
                total - unique,
                100.0 * (total - unique) as f64 / total.max(1) as f64
            )
        }),
        "minhash" => near_dup_candidates(Path::new(&args[0]), limit)
            .map(|(scanned, cand, confirmed)| {
                format!("minhash: taranan={scanned} aday-cift={cand} dogrulanmis(>=0.8)={confirmed}")
            }),
        other => {
            eprintln!("hata: bilinmeyen mod {other} (exact|minhash)");
            return ExitCode::from(2);
        }
    };
    match result {
        Ok(line) => {
            println!("{line}");
            ExitCode::SUCCESS
        }
        Err(message) => {
            eprintln!("hata: {message}");
            ExitCode::FAILURE
        }
    }
}
