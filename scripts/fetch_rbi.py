"""Download RBI Master Directions (raw HTML) for the Regulatory Q&A project.

Run on your own computer:
    python scripts/fetch_rbi.py --limit 5     # quick test
    python scripts/fetch_rbi.py               # everything (polite: ~1.5 s between requests)

Output (not committed to git):
    data/raw/master_directions_index.html     the listing page
    data/raw/md_<id>.html                     one file per Master Direction
    data/raw/manifest.csv                     id, title, url, http status, bytes

Safe to re-run: files already downloaded are skipped.
"""
import argparse
import csv
import re
import sys
import time
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin

import requests

BASE = "https://www.rbi.org.in/Scripts/"
INDEX_URL = BASE + "BS_ViewMasterDirections.aspx"
DETAIL_RE = re.compile(r"BS_ViewMasDirections\.aspx\?id=(\d+)", re.I)
HEADERS = {
    "User-Agent": "Mozilla/5.0 (research project; regulatory Q&A; contact via GitHub samhita18)",
    "Accept-Language": "en",
}
OUT = Path(__file__).resolve().parents[1] / "data" / "raw"


class LinkCollector(HTMLParser):
    """Collect (href, anchor text) pairs."""

    def __init__(self):
        super().__init__()
        self.links, self._href, self._text = [], None, []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            self._href = dict(attrs).get("href")
            self._text = []

    def handle_data(self, data):
        if self._href is not None:
            self._text.append(data)

    def handle_endtag(self, tag):
        if tag == "a" and self._href is not None:
            self.links.append((self._href, " ".join("".join(self._text).split())))
            self._href = None


def get(session, url, tries=3):
    for attempt in range(1, tries + 1):
        try:
            r = session.get(url, headers=HEADERS, timeout=60)
            if r.status_code == 200:
                return r
            print(f"  HTTP {r.status_code} for {url} (attempt {attempt})")
        except requests.RequestException as e:
            print(f"  error {type(e).__name__} for {url} (attempt {attempt})")
        time.sleep(5 * attempt)
    return None


def parse_index(html):
    """Return [(id, title, url)] for every Master Direction detail page, de-duplicated."""
    p = LinkCollector()
    p.feed(html)
    seen, items = set(), []
    for href, text in p.links:
        m = DETAIL_RE.search(href or "")
        if m and m.group(1) not in seen and text:
            seen.add(m.group(1))
            items.append((m.group(1), text, urljoin(BASE, href)))
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="download only the first N (for testing)")
    ap.add_argument("--delay", type=float, default=1.5, help="seconds between requests")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    s = requests.Session()

    print("Fetching index ...")
    r = get(s, INDEX_URL)
    if r is None:
        sys.exit("Could not load the RBI index page. Check your internet connection and try again.")
    (OUT / "master_directions_index.html").write_text(r.text, encoding="utf-8")
    items = parse_index(r.text)
    print(f"Found {len(items)} Master Directions on the index page.")
    if not items:
        sys.exit("No links found: the page layout may have changed. Send me data/raw/master_directions_index.html.")
    if args.limit:
        items = items[: args.limit]

    rows = []
    for n, (did, title, url) in enumerate(items, 1):
        path = OUT / f"md_{did}.html"
        if path.exists() and path.stat().st_size > 2000:
            rows.append([did, title, url, "cached", path.stat().st_size])
            continue
        r = get(s, url)
        if r is None:
            rows.append([did, title, url, "failed", 0])
            continue
        path.write_text(r.text, encoding="utf-8")
        rows.append([did, title, url, r.status_code, len(r.content)])
        print(f"[{n}/{len(items)}] {did}  {title[:70]}")
        time.sleep(args.delay)

    with open(OUT / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "title", "url", "status", "bytes"])
        w.writerows(rows)
    ok = sum(1 for r in rows if r[3] in (200, "cached"))
    print(f"\nDone: {ok}/{len(rows)} downloaded. Files are in {OUT}")


if __name__ == "__main__":
    main()
