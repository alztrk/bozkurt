//! Uzunluk-onekli ikili kayit akisini BTID'e kodlar ve kayit basina sayim yazar.
//!
//! Girdi bicimi (kucuk-endian): tekrarlanan [u32 bayt_uzunlugu][UTF-8 metin].
//! Bu format, bos satir ayiricisinin cok paragrafli dokumanlari bolmesi
//! sorununu onler: her kayit tam olarak bir dokumandir.
//!
//! Kullanim:
//!   encode_docs <vocab> <girdi.bin> <cikti.btok> <sayim_csv>
//! sayim_csv satirlari: <kayit_no>,<token_sayisi>,<karakter_sayisi>

use std::fs;
use std::io::{BufWriter, Write};
use std::path::Path;

use bozkurt_tools::{read_vocab, vocab_fingerprint, write_btok};

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let count_only = args.iter().any(|a| a == "--count-only");
    let args: Vec<String> = args.into_iter().filter(|a| a != "--count-only").collect();
    if args.len() != 4 {
        return Err("kullanim: encode_docs <vocab> <girdi.bin> <cikti.btok|-> <sayim_csv|- > [--count-only]".into());
    }
    let vocab_path = Path::new(&args[0]);
    let vocab = read_vocab(vocab_path)?;
    let fingerprint = vocab_fingerprint(vocab_path)?;
    let data = fs::read(&args[1]).map_err(|e| format!("{}: {e}", args[1]))?;
    let mut tokens: Vec<u16> = Vec::new();
    let mut counts: Box<dyn Write> = if args[3] == "-" {
        Box::new(std::io::sink())
    } else {
        Box::new(BufWriter::new(
            fs::File::create(&args[3]).map_err(|e| format!("sayim yazilamadi: {e}"))?))
    };
    let mut pos = 0usize;
    let mut no = 0usize;
    while pos + 4 <= data.len() {
        let len = u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;
        if pos + len > data.len() {
            return Err("kesik kayit (uzunluk veriyle uyusmuyor)".into());
        }
        let text = std::str::from_utf8(&data[pos..pos + len]).map_err(|e| e.to_string())?;
        pos += len;
        no += 1;
        let before = tokens.len();
        vocab.encode_document_into(text, &mut tokens);
        writeln!(counts, "{no},{},{}", tokens.len() - before, text.chars().count())
            .map_err(|e| e.to_string())?;
    }
    if pos != data.len() {
        return Err("girdi sonunda artik bayt var".into());
    }
    counts.flush().map_err(|e| e.to_string())?;
    if !count_only && args[2] != "-" {
        write_btok(Path::new(&args[2]), &tokens, vocab.total_size(), fingerprint)?;
    }
    println!("{no} kayit, {} token", tokens.len());
    Ok(())
}
