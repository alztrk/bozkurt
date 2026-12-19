"""Etik, devam edebilir scraping altyapisi (stdlib + pypdf).

- robots.txt'e uyar (urllib.robotparser, host bazinda onbellek).
- Host basina hiz siniri, worker havuzu, retry + exponential backoff.
- SQLite frontier: URL dedup, derinlik siniri, resume (durum kalici).
- HTML ana icerik cikarimi (script/style/nav/header/footer/aside/form atilir).
- PDF metin cikarimi (pypdf).
- Lisans haritasi (--licenses domain->lisans JSON): bilinmeyen domainler
  ana havuza degil karantinaya yazilir (lisansi belirsiz icerik egitime girmez).
- Kalite filtreleri, disk kotasi (15GB altinda durur), atomik shard yazimi.
- Ek dil filtresi icin opsiyonel Rust filter cagrisi.

Kullanim:
  python scripts/dataset_expansion/scrape.py --seeds urls.txt --out <dir> \
    --lang tr --max-pages 200 --workers 4 --delay 1.0 --max-depth 1 \
    --licenses licenses.json [--filter-bin ...\\filter.exe]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import urllib.robotparser
from concurrent.futures import ThreadPoolExecutor
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

USER_AGENT = "BozkurtDatasetBot/1.0 (+https://github.com/alztrk/bozkurt; dataset research)"
MIN_FREE_BYTES = 15 * 1024 ** 3
SKIP_TAGS = {"script", "style", "nav", "header", "footer", "aside", "form", "noscript", "iframe", "svg"}
BLOCK_TAGS = {"p", "div", "br", "li", "tr", "section", "article", "h1", "h2", "h3", "h4", "h5", "h6", "pre", "blockquote"}


class MainContent(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.title = ""
        self._skip = 0
        self._in_title = False
        self.links: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag in SKIP_TAGS:
            self._skip += 1
        if tag == "title":
            self._in_title = True
        if tag == "a":
            href = dict(attrs).get("href")
            if href:
                self.links.append(href)
        if tag in BLOCK_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in SKIP_TAGS and self._skip:
            self._skip -= 1
        if tag == "title":
            self._in_title = False
        if tag in BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data):
        if self._in_title:
            self.title += data
            return
        if self._skip:
            return
        if data.strip():
            self.parts.append(data)

    @property
    def text(self) -> str:
        raw = "".join(self.parts)
        raw = re.sub(r"[ \t\u00a0]+", " ", raw)
        raw = re.sub(r"\n\s*\n\s*(?:\n\s*)+", "\n\n", raw)
        return raw.strip()


def domain_of(url: str) -> str:
    return urllib.parse.urlsplit(url).netloc.lower().split(":")[0]


class Frontier:
    """SQLite tabanli URL frontier: dedup + resume."""

    def __init__(self, path: Path) -> None:
        self.conn = sqlite3.connect(path)
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS urls (url TEXT PRIMARY KEY, depth INTEGER, "
            "status TEXT, http INTEGER, error TEXT, ts REAL)")
        self.conn.commit()
        self.lock = threading.Lock()

    def add(self, url: str, depth: int) -> bool:
        with self.lock:
            try:
                self.conn.execute("INSERT INTO urls(url, depth, status) VALUES (?,?, 'pending')",
                                  (url, depth))
                self.conn.commit()
                return True
            except sqlite3.IntegrityError:
                return False

    def take(self, limit: int) -> list[tuple[str, int]]:
        with self.lock:
            rows = self.conn.execute(
                "SELECT url, depth FROM urls WHERE status='pending' ORDER BY rowid LIMIT ?",
                (limit,)).fetchall()
            for url, _ in rows:
                self.conn.execute("UPDATE urls SET status='inflight' WHERE url=?", (url,))
            self.conn.commit()
            return rows

    def finish(self, url: str, status: str, http: int = 0, error: str = "") -> None:
        with self.lock:
            self.conn.execute("UPDATE urls SET status=?, http=?, error=?, ts=? WHERE url=?",
                              (status, http, error[:300], time.time(), url))
            self.conn.commit()

    def counts(self) -> dict:
        with self.lock:
            return dict(self.conn.execute("SELECT status, COUNT(*) FROM urls GROUP BY status").fetchall())

    def close(self) -> None:
        self.conn.close()


class RateLimiter:
    def __init__(self, delay: float) -> None:
        self.delay = delay
        self.last: dict[str, float] = {}
        self.lock = threading.Lock()

    def wait(self, domain: str) -> None:
        while True:
            with self.lock:
                now = time.time()
                ready = self.last.get(domain, 0.0) + self.delay
                if now >= ready:
                    self.last[domain] = now
                    return
                sleep_for = ready - now
            time.sleep(sleep_for)


_robots_cache: dict[str, urllib.robotparser.RobotFileParser | None] = {}
_robots_lock = threading.Lock()


def robots_for(url: str) -> urllib.robotparser.RobotFileParser | None:
    domain = domain_of(url)
    with _robots_lock:
        if domain in _robots_cache:
            return _robots_cache[domain]
    scheme = urllib.parse.urlsplit(url).scheme or "https"
    rp = urllib.robotparser.RobotFileParser()
    rp.set_url(f"{scheme}://{domain}/robots.txt")
    try:
        rp.read()
    except Exception:  # noqa: BLE001 - robots alinamazsa temkinli davran
        rp = None
    with _robots_lock:
        _robots_cache[domain] = rp
    return rp


def allowed(url: str) -> bool:
    rp = robots_for(url)
    if rp is None:
        return False  # robots bilinmiyorsa çekme
    try:
        return rp.can_fetch(USER_AGENT, url)
    except Exception:  # noqa: BLE001
        return False


def fetch(url: str, timeout: int, retries: int, backoff: float) -> tuple[bytes, str, int]:
    last_err = ""
    for attempt in range(retries + 1):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                ctype = resp.headers.get("Content-Type", "")
                data = resp.read(20 * 1024 * 1024 + 1)
                if len(data) > 20 * 1024 * 1024:
                    raise ValueError("too_large")
                return data, ctype, resp.status
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and attempt < retries:
                time.sleep(backoff * (2 ** attempt) + random.random())
                continue
            return b"", "", e.code
        except Exception as e:  # noqa: BLE001
            last_err = str(e)
            if attempt < retries:
                time.sleep(backoff * (2 ** attempt) + random.random())
    return b"", last_err, 0


def fetch_rendered(browser: str, url: str, timeout: int) -> tuple[bytes, str, int]:
    """JS render eden tarayici (or. obscura) ile HTML al."""
    try:
        proc = subprocess.run(
            [browser, "fetch", url, "--dump", "html", "--quiet"],
            capture_output=True, timeout=timeout + 30,
        )
    except subprocess.TimeoutExpired:
        return b"", "timeout", 0
    if proc.returncode != 0 or not proc.stdout:
        return b"", proc.stderr.decode("utf-8", "replace")[:200], 0
    return proc.stdout, "text/html", 200


def extract_pdf(data: bytes) -> str:
    import io as _io

    from pypdf import PdfReader

    reader = PdfReader(_io.BytesIO(data))
    return "\n\n".join((page.extract_text() or "") for page in reader.pages)


def quality_ok(text: str) -> bool:
    if len(text) < 300 or len(text) > 200_000:
        return False
    words = text.split()
    if len(words) < 50:
        return False
    if sum(c.isalpha() for c in text) / max(1, len(text)) < 0.45:
        return False
    lines = [line for line in text.splitlines() if line.strip()]
    if lines and len(set(lines)) / len(lines) < 0.5:
        return False
    return True


def norm_hash(text: str) -> str:
    return hashlib.sha256(re.sub(r"\s+", " ", text.lower()).strip().encode()).hexdigest()


class TextSink:
    def __init__(self, directory: Path, shard_docs: int = 1000):
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)
        idxs = [int(m.group(1)) for p in directory.glob("shard_*.txt")
                if (m := re.search(r"(\d+)", p.stem))]
        self.index = (max(idxs) + 1) if idxs else 0
        self.shard_docs = shard_docs
        self.buf: list[str] = []
        self.seen: set[str] = set()
        self.written = 0
        self.duplicate = 0

    def add(self, text: str) -> bool:
        h = norm_hash(text)
        if h in self.seen:
            self.duplicate += 1
            return False
        self.seen.add(h)
        self.buf.append(text)
        if len(self.buf) >= self.shard_docs:
            self.flush()
        return True

    def flush(self) -> None:
        if not self.buf:
            return
        path = self.directory / f"shard_{self.index:05d}.txt"
        tmp = path.with_suffix(".txt.tmp")
        tmp.write_text("\n\n".join(self.buf) + "\n", encoding="utf-8")
        tmp.replace(path)
        self.index += 1
        self.written += len(self.buf)
        self.buf = []


def main() -> int:
    ap = argparse.ArgumentParser(description="Etik, devam edebilir scraping altyapisi")
    ap.add_argument("--seeds", type=Path, required=True, help="satir basina URL")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--lang", choices=("tr", "en"), required=True)
    ap.add_argument("--max-pages", type=int, default=200)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--delay", type=float, default=1.0, help="host basina saniye")
    ap.add_argument("--timeout", type=int, default=30)
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--backoff", type=float, default=2.0)
    ap.add_argument("--max-depth", type=int, default=1)
    ap.add_argument("--allow", nargs="*", default=[], help="yalniz bu kalibi iceren URL'ler")
    ap.add_argument("--licenses", type=Path, default=None,
                    help="JSON: {\"domain\": \"lisans\"}; bilinmeyen -> karantina")
    ap.add_argument("--filter-bin", type=Path, default=None,
                    help="opsiyonel Rust filter (dil etiketi icin)")
    ap.add_argument("--browser-bin", type=Path, default=None,
                    help="JS render eden tarayici (or. obscura.exe); verilirse HTML onunla alinir")
    args = ap.parse_args()

    if shutil.disk_usage(args.out.anchor or ".").free < MIN_FREE_BYTES:
        raise SystemExit("disk guard: 15GB'in altinda, baslanmiyor")
    args.out.mkdir(parents=True, exist_ok=True)

    licenses = json.loads(args.licenses.read_text(encoding="utf-8")) if args.licenses else {}
    frontier = Frontier(args.out / "frontier.sqlite")
    for line in args.seeds.read_text(encoding="utf-8").splitlines():
        u = line.strip()
        if u and not u.startswith("#"):
            frontier.add(u, 0)

    limiter = RateLimiter(args.delay)
    sink = TextSink(args.out / "text" / args.lang / "scraped")
    quarantine = TextSink(args.out / "quarantine" / "unknown_license")
    meta_rows = []
    fetched_pages = 0

    while fetched_pages < args.max_pages:
        batch = frontier.take(min(args.workers * 2, args.max_pages - fetched_pages))
        if not batch:
            break
        results = []

        def worker(item):
            url, depth = item
            if not allowed(url):
                return url, depth, "skipped_robots", 0, "", [], ""
            limiter.wait(domain_of(url))
            if args.browser_bin and not url.lower().endswith(".pdf"):
                data, ctype, status = fetch_rendered(args.browser_bin, url, args.timeout)
            else:
                data, ctype, status = fetch(url, args.timeout, args.retries, args.backoff)
            if not data:
                return url, depth, "failed", status, "", [], ""
            if "html" in ctype:
                parser = MainContent()
                parser.feed(data.decode("utf-8", errors="replace"))
                text, links, title = parser.text, parser.links, parser.title
            elif "pdf" in ctype or url.lower().endswith(".pdf"):
                try:
                    text, links, title = extract_pdf(data), [], url.rsplit("/", 1)[-1]
                except Exception as e:  # noqa: BLE001
                    return url, depth, "pdf_error", status, "", [], str(e)
            else:
                return url, depth, "skipped_type", status, ctype, [], ""
            return url, depth, "fetched", status, text, links, title

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for res in pool.map(worker, batch):
                results.append(res)
                fetched_pages += 1

        for url, depth, status, http, text, links, title in results:
            frontier.finish(url, status, http, "" if status == "fetched" else str(title))
            meta_rows.append({"url": url, "domain": domain_of(url), "status": status,
                              "http": http, "license": licenses.get(domain_of(url), "unknown"),
                              "chars": len(text), "title": title[:120]})
            if status != "fetched":
                continue
            if quality_ok(text):
                if licenses.get(domain_of(url), "unknown") != "unknown":
                    sink.add(text)
                else:
                    quarantine.add(text)
            if depth < args.max_depth:
                for href in links:
                    full = urllib.parse.urljoin(url, href)
                    parts = urllib.parse.urlsplit(full)
                    if parts.scheme not in ("http", "https"):
                        continue
                    clean = urllib.parse.urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))
                    if domain_of(clean) != domain_of(url):
                        continue
                    if args.allow and not any(p in clean for p in args.allow):
                        continue
                    frontier.add(clean, depth + 1)
        sink.flush()
        quarantine.flush()
        if shutil.disk_usage(args.out.anchor or ".").free < MIN_FREE_BYTES:
            print("disk guard: durduruldu")
            break

    sink.flush()
    quarantine.flush()
    import csv
    with open(args.out / "pages_meta.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["url", "domain", "status", "http", "license", "chars", "title"])
        w.writeheader()
        w.writerows(meta_rows)
    print(json.dumps({"frontier": frontier.counts(), "written_docs": sink.written,
                      "quarantine_docs": quarantine.written,
                      "duplicates": sink.duplicate, "pages": fetched_pages},
                     ensure_ascii=False))
    frontier.close()
    if args.filter_bin and list((args.out / "text" / args.lang).rglob("*.txt")):
        import subprocess
        proc = subprocess.run([str(args.filter_bin), str(args.out / "text"), str(args.out / "filtered")],
                              capture_output=True, text=True)
        print("filter:", proc.returncode, proc.stdout[-300:])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
