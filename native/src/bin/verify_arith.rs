//! Metin icindeki aritmetik zincirlerini ve J->kWh donusumunu bagimsiz dogrular.
//!
//! Python `verify_arith.py` ile ayni semantik: tam ifade zinciri
//! ("410 × 100 × 0.8 = 32800") rasyonel aritmetikle (i128 kesir) degerlendirilir;
//! tolerans max(0,5, |beklenen|/100). Bir kayitta en az bir zincir varsa ve hepsi
//! tutuyorsa 'pass', tutan yoksa 'unchecked', biri bile yanlissa 'fail'.
//!
//! Kullanim: verify_arith <metin_dizini> [--clean-out <dizin>]

use std::fs;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use bozkurt_tools::split_records;
use fancy_regex::Regex;

const NUM: &str = r"-?\d+(?:[.,]\d+)?";
const OP: &str = r"×|x|\*|·|\+|−|-|/|÷";

#[derive(Clone, Copy, Debug)]
struct Rat {
    n: i128,
    d: i128,
}

fn gcd(a: i128, b: i128) -> i128 {
    let (mut a, mut b) = (a.abs(), b.abs());
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a.max(1)
}

impl Rat {
    fn new(n: i128, d: i128) -> Self {
        let g = gcd(n, d);
        Rat { n: n / g, d: d / g }
    }
    fn from_text(text: &str) -> Option<Self> {
        let t = text.replace(',', ".");
        let neg = t.starts_with('-');
        let t = t.trim_start_matches('-');
        let (int_part, frac) = match t.split_once('.') {
            Some((a, b)) => (a, b),
            None => (t, ""),
        };
        let den = 10i128.checked_pow(frac.len() as u32)?;
        let num = format!("{int_part}{frac}").parse::<i128>().ok()?;
        Some(Rat::new(if neg { -num } else { num }, den))
    }
    fn add(self, o: Self) -> Self { Rat::new(self.n * o.d + o.n * self.d, self.d * o.d) }
    fn sub(self, o: Self) -> Self { Rat::new(self.n * o.d - o.n * self.d, self.d * o.d) }
    fn mul(self, o: Self) -> Self { Rat::new(self.n * o.n, self.d * o.d) }
    fn div(self, o: Self) -> Option<Self> {
        if o.n == 0 { None } else { Some(Rat::new(self.n * o.d, self.d * o.n)) }
    }
    fn abs(self) -> Self { Rat { n: self.n.abs(), d: self.d } }
    fn le(self, o: Self) -> bool { self.n * o.d <= o.n * self.d }
}

struct Parser<'a> {
    tokens: Vec<&'a str>,
    pos: usize,
}

impl<'a> Parser<'a> {
    fn peek(&self) -> Option<&'a str> { self.tokens.get(self.pos).copied() }
    fn bump(&mut self) -> Option<&'a str> { let t = self.peek(); self.pos += 1; t }
    fn expr(&mut self) -> Option<Rat> {
        let mut v = self.term()?;
        while let Some(op) = self.peek() {
            if op == "+" || op == "-" || op == "−" {
                self.bump();
                let r = self.term()?;
                v = if op == "+" { v.add(r) } else { v.sub(r) };
            } else { break; }
        }
        Some(v)
    }
    fn term(&mut self) -> Option<Rat> {
        let mut v = self.factor()?;
        while let Some(op) = self.peek() {
            if matches!(op, "*" | "×" | "·" | "x" | "/" | "÷") {
                self.bump();
                let r = self.factor()?;
                v = if op == "/" || op == "÷" { v.div(r)? } else { v.mul(r) };
            } else { break; }
        }
        Some(v)
    }
    fn factor(&mut self) -> Option<Rat> {
        match self.bump()? {
            "(" => { let v = self.expr()?; if self.bump()? != ")" { return None; } Some(v) }
            tok => Rat::from_text(tok),
        }
    }
}

fn tokenize(expr: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let bytes = expr.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let c = bytes[i] as char;
        if c.is_whitespace() { i += 1; continue; }
        let prev_is_op = out.last().map(|t: &&str| {
            matches!(*t, "+" | "-" | "−" | "*" | "×" | "·" | "/" | "÷" | "x" | "(")
        }).unwrap_or(true);
        if c.is_ascii_digit() || (c == '-' && prev_is_op) {
            let start = i;
            if bytes[i] == b'-' { i += 1; }
            while i < bytes.len() && (bytes[i] as char).is_ascii_digit() { i += 1; }
            if i < bytes.len() && (bytes[i] == b'.' || bytes[i] == b',') {
                i += 1;
                while i < bytes.len() && (bytes[i] as char).is_ascii_digit() { i += 1; }
            }
            out.push(&expr[start..i]);
        } else {
            let ch = expr[i..].chars().next().unwrap();
            let len = ch.len_utf8();
            out.push(&expr[i..i + len]);
            i += len;
        }
    }
    out
}

fn evaluate(expr: &str) -> Option<Rat> {
    let mut p = Parser { tokens: tokenize(expr), pos: 0 };
    let v = p.expr()?;
    if p.pos != p.tokens.len() { return None; }
    Some(v)
}

fn max_rat(a: Rat, b: Rat) -> Rat {
    if a.le(b) { b } else { a }
}

fn check_record(record: &str, chain: &Regex, unit: &Regex) -> (usize, usize) {
    let (mut checks, mut fails) = (0usize, 0usize);
    for caps in chain.captures_iter(record).flatten() {
        let m = caps.get(0).unwrap();
        let before = record[..m.start()].chars().last();
        if before.map(|c| c.is_alphanumeric() || c == '.' || c == ',').unwrap_or(false) {
            continue;
        }
        let after = record[m.end()..].chars().next();
        if after.map(|c| c.is_ascii_digit() || c == '.' || c == ',').unwrap_or(false) {
            continue;
        }
        let Some(expected) = evaluate(caps.get(1).unwrap().as_str()) else { continue };
        let Some(stated) = Rat::from_text(caps.get(2).unwrap().as_str()) else { continue };
        checks += 1;
        let tol = max_rat(Rat::new(1, 2), expected.abs().div(Rat::new(100, 1)).unwrap());
        if !expected.sub(stated).abs().le(tol) { fails += 1; }
    }
    for caps in unit.captures_iter(record).flatten() {
        let (Some(joules), Some(stated)) = (Rat::from_text(caps.get(1).unwrap().as_str()),
                                            Rat::from_text(caps.get(2).unwrap().as_str())) else { continue };
        checks += 1;
        let expected = joules.div(Rat::new(3_600_000, 1)).unwrap();
        let tol = max_rat(Rat::new(1, 2), stated.abs().div(Rat::new(100, 1)).unwrap());
        if !expected.sub(stated).abs().le(tol) { fails += 1; }
    }
    (checks, fails)
}

fn walk_txt(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    for entry in fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))? {
        let path = entry.map_err(|e| e.to_string())?.path();
        if path.is_dir() { walk_txt(&path, out)?; }
        else if path.extension().map(|e| e == "txt").unwrap_or(false) { out.push(path); }
    }
    Ok(())
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        return Err("kullanim: verify_arith <metin_dizini> [--clean-out <dizin>]".into());
    }
    let input = PathBuf::from(&args[0]);
    let clean_out = args.iter().position(|a| a == "--clean-out")
        .map(|i| PathBuf::from(&args[i + 1]));
    let chain = Regex::new(&format!(r"({NUM}(?:\s*(?:{OP})\s*{NUM})+)\s*=\s*({NUM})"))
        .map_err(|e| e.to_string())?;
    let unit = Regex::new(&format!(r"({NUM})\s*J\b\s*=\s*({NUM})\s*kWh"))
        .map_err(|e| e.to_string())?;

    let mut files = Vec::new();
    walk_txt(&input, &mut files)?;
    files.sort();
    let (mut pass, mut fail, mut unchecked) = (0usize, 0usize, 0usize);
    let (mut checks_total, mut fails_total) = (0usize, 0usize);
    let mut kept = Vec::new();
    let mut examples = Vec::new();
    for path in &files {
        let text = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        for record in split_records(&text) {
            let (checks, fails) = check_record(&record, &chain, &unit);
            checks_total += checks;
            fails_total += fails;
            if checks == 0 {
                unchecked += 1;
            } else if fails > 0 {
                fail += 1;
                if examples.len() < 5 {
                    examples.push(record.chars().take(200).collect::<String>().replace('\n', " | "));
                }
            } else {
                pass += 1;
                kept.push(record);
            }
        }
    }
    println!("kayit: {} | pass {} fail {} unchecked {} | dogrulanan zincir {} | hatali {}",
             pass + fail + unchecked, pass, fail, unchecked, checks_total, fails_total);
    for ex in &examples {
        println!("HATA ORNEGI: {ex}");
    }
    if let Some(dir) = clean_out {
        fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        let mut w = BufWriter::new(fs::File::create(dir.join("shard_00000.txt")).map_err(|e| e.to_string())?);
        w.write_all(kept.join("\n\n").as_bytes()).map_err(|e| e.to_string())?;
        w.write_all(b"\n").map_err(|e| e.to_string())?;
        println!("temiz cikti: {} kayit -> {}", kept.len(), dir.display());
    }
    Ok(())
}
