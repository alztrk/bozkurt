//! Aritmetik zincir ve birim dogrulama (Python `verify_arith.py` semantigi).
//!
//! Bir kayittaki "410 × 100 × 0.8 = 32800" gibi tam ifade zincirleri rasyonel
//! aritmetikle (i128 kesir) degerlendirilir; J -> kWh donusumu ayrica denetlenir.
//! Tolerans: max(0,5, |beklenen|/100).

use fancy_regex::Regex;

const NUM: &str = r"-?\d+(?:[.,]\d+)?";
const OP: &str = r"×|x|\*|·|\+|−|-|/|÷";

#[derive(Clone, Copy, Debug)]
pub struct Rat {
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
    pub fn new(n: i128, d: i128) -> Self {
        let g = gcd(n, d);
        Rat { n: n / g, d: d / g }
    }
    pub fn from_text(text: &str) -> Option<Self> {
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

pub fn max_rat(a: Rat, b: Rat) -> Rat {
    if a.le(b) { b } else { a }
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

pub fn evaluate(expr: &str) -> Option<Rat> {
    let mut p = Parser { tokens: tokenize(expr), pos: 0 };
    let v = p.expr()?;
    if p.pos != p.tokens.len() { return None; }
    Some(v)
}

pub fn compile_patterns() -> Result<(Regex, Regex), String> {
    let chain = Regex::new(&format!(r"({NUM}(?:\s*(?:{OP})\s*{NUM})+)\s*=\s*({NUM})"))
        .map_err(|e| e.to_string())?;
    let unit = Regex::new(&format!(r"({NUM})\s*J\b\s*=\s*({NUM})\s*kWh"))
        .map_err(|e| e.to_string())?;
    Ok((chain, unit))
}

/// (dogrulanan zincir sayisi, hatali sayisi)
pub fn check_record(record: &str, chain: &Regex, unit: &Regex) -> (usize, usize) {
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

#[cfg(test)]
mod tests {
    use super::*;

    fn check(text: &str) -> (usize, usize) {
        let (chain, unit) = compile_patterns().unwrap();
        check_record(text, &chain, &unit)
    }

    #[test]
    fn good_chains_pass() {
        assert_eq!(check("W = 40 × 3.3 = 132.0 J"), (1, 0));
        // cok terimli zincir (eski ikili eslesmenin yanlis pozitif verdigi durum)
        assert_eq!(check("Ep = 224 × 9,8 × 52 = 114150.4 J"), (1, 0));
    }

    #[test]
    fn bad_chain_fails() {
        let (checks, fails) = check("2 + 3 = 6");
        assert_eq!(checks, 1);
        assert_eq!(fails, 1);
    }

    #[test]
    fn joule_kwh_unit_check() {
        assert_eq!(check("E = 27924480 J = 27.9245 kWh"), (1, 1));
        assert_eq!(check("E = 27924480 J = 7.7568 kWh"), (1, 0));
    }

    #[test]
    fn no_chain_is_unchecked() {
        assert_eq!(check("Bu metinde hesap yok."), (0, 0));
    }
}
