use std::path::{Path, PathBuf};
use std::process::ExitCode;

use bozkurt_tools::{
    collect_txt_files, count_doc_dir, decode_btok, encode_doc_dir, read_vocab, train_vocab,
    train_vocab_balanced, train_vocab_bpe, write_vocab,
};

fn usage() -> ! {
    eprintln!("kullanim:");
    eprintln!("  tokenizer train <filtered_dir> <vocab_out> [vocab_size] [sample_kib] [manifest_csv]");
    eprintln!("  tokenizer train-bpe <filtered_dir> <vocab_out> [vocab_size] [sample_kib]");
    eprintln!("  tokenizer encode-doc-dir <vocab> <input_dir> <output_dir> [workers] [start_index]");
    eprintln!("  tokenizer decode <vocab> <btok> <out_txt>");
    eprintln!("  tokenizer count-doc-dir <vocab> <input_dir> [workers]");
    std::process::exit(2);
}

fn list_shards(dir: &Path) -> Result<Vec<PathBuf>, String> {
    collect_txt_files(dir)
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        usage();
    }
    let result: Result<(), String> = (|| {
        match args[0].as_str() {
            "train" => {
                if args.len() < 3 || args.len() > 6 {
                    usage();
                }
                let vocab_size: usize = args.get(3).map_or(Ok(16384), |s| s.parse().map_err(|_| "vocab_size sayi olmali".to_string()))?;
                let sample_kib: usize = args.get(4).map_or(Ok(256), |s| s.parse().map_err(|_| "sample_kib sayi olmali".to_string()))?;
                let shards = list_shards(Path::new(&args[1]))?;
                if shards.is_empty() {
                    return Err("girdi dizininde .txt shard yok".to_string());
                }
                let entries = if let Some(manifest) = args.get(5) {
                    train_vocab_balanced(
                        &shards,
                        Path::new(manifest),
                        vocab_size,
                        sample_kib * 1024,
                        Some(Path::new(&args[1])),
                    )?
                } else {
                    train_vocab(&shards, vocab_size, sample_kib * 1024)?
                };
                write_vocab(Path::new(&args[2]), &entries)?;
                println!("sozluk yazildi: {} girdi (toplam {})", entries.len(), entries.len() + 260);
                Ok(())
            }
            "train-bpe" => {
                if args.len() < 3 || args.len() > 5 {
                    usage();
                }
                let vocab_size: usize = args.get(3).map_or(Ok(16384), |s| s.parse().map_err(|_| "vocab_size sayi olmali".to_string()))?;
                let sample_kib: usize = args.get(4).map_or(Ok(256), |s| s.parse().map_err(|_| "sample_kib sayi olmali".to_string()))?;
                let shards = list_shards(Path::new(&args[1]))?;
                if shards.is_empty() {
                    return Err("girdi dizininde .txt shard yok".to_string());
                }
                let entries = train_vocab_bpe(&shards, vocab_size, sample_kib * 1024)?;
                write_vocab(Path::new(&args[2]), &entries)?;
                println!("BPE sozluk yazildi: {} girdi (toplam {})", entries.len(), entries.len() + 260);
                Ok(())
            }
            "encode-doc-dir" => {
                if args.len() < 4 || args.len() > 6 {
                    usage();
                }
                let start_index: usize = match args.get(5) {
                    Some(value) => value
                        .parse()
                        .map_err(|_| "start_index negatif olmayan tam sayi olmali".to_string())?,
                    None => 0,
                };
                let workers: usize = match args.get(4) {
                    Some(value) => value
                        .parse()
                        .ok()
                        .filter(|w| (1..=64).contains(w))
                        .ok_or_else(|| "worker sayisi 1-64 olmali".to_string())?,
                    None => std::thread::available_parallelism()
                        .map(|n| n.get().min(16))
                        .unwrap_or(1),
                };
                let written = encode_doc_dir(
                    Path::new(&args[1]),
                    Path::new(&args[2]),
                    Path::new(&args[3]),
                    workers,
                    start_index,
                )?;
                println!("yazilan shard: {written}");
                Ok(())
            }
            "count-doc-dir" => {
                if args.len() < 3 || args.len() > 4 {
                    usage();
                }
                let workers: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(1);
                let total = count_doc_dir(Path::new(&args[1]), Path::new(&args[2]), workers)?;
                println!("{total}");
                Ok(())
            }
            "decode" => {
                if args.len() != 4 {
                    usage();
                }
                let _ = read_vocab(Path::new(&args[1]))?;
                decode_btok(Path::new(&args[1]), Path::new(&args[2]), Path::new(&args[3]))?;
                println!("decode tamam");
                Ok(())
            }
            _ => usage(),
        }
    })();
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("hata: {message}");
            ExitCode::FAILURE
        }
    }
}

