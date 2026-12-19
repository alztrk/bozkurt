//! Metin yardimcilari: kayit ayirma ve satir sonu normalizasyonu.

/// Bos satirla (satir bosluk/tab icerebilir) ayrilmis kayitlari dondurur.
/// CRLF satir sonlari LF'e normalize edilir.
pub fn split_records(text: &str) -> Vec<String> {
    let mut records = Vec::new();
    let mut current: Vec<&str> = Vec::new();
    for line in text.split('\n') {
        let line = line.strip_suffix('\r').unwrap_or(line);
        if line.trim().is_empty() {
            if !current.is_empty() {
                records.push(current.join("\n"));
                current.clear();
            }
        } else {
            current.push(line);
        }
    }
    if !current.is_empty() {
        records.push(current.join("\n"));
    }
    records
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_on_blank_lines_and_normalises_crlf() {
        assert_eq!(split_records("a\r\nb\r\n\r\nc\n"), vec!["a\nb".to_string(), "c".to_string()]);
        assert_eq!(split_records("  \n\n"), Vec::<String>::new());
        assert_eq!(split_records("tek"), vec!["tek".to_string()]);
    }
}
