"""Turn raw RBI Master Direction pages into clean, citable chunks.

Input : data/raw/md_<id>.html + data/raw/manifest.csv   (downloaded by scripts/fetch_rbi.py)
Output: data/processed/chunks.jsonl   one JSON object per chunk:
        {chunk_id, doc_id, title, url, ref_no, date, section, text, n_words}

Chunking follows the document's own structure: a new chunk starts at each numbered
paragraph ("12.", "12.1", "Chapter IV", "Annex"), and long paragraphs are split into
~350-word windows with overlap. That keeps every chunk citable as "Direction X, para Y".
"""
import csv
import json
import re
import sys
from html import unescape
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
MAX_WORDS, OVERLAP, MIN_WORDS, TARGET_WORDS = 350, 50, 25, 180

BLOCK = {"p", "br", "tr", "li", "div", "h1", "h2", "h3", "h4", "h5", "td", "table"}


class TableText(HTMLParser):
    """Collect text inside the first <table class="tablebg"> (the document body), nested tables included."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.depth, self.done, self.parts = 0, False, []
        self.skip = 0

    def handle_starttag(self, tag, attrs):
        if self.done:
            return
        if tag in ("script", "style"):
            self.skip += 1
        if tag == "table":
            if self.depth == 0 and "tablebg" in (dict(attrs).get("class") or ""):
                self.depth = 1
                return
            if self.depth:
                self.depth += 1
        if self.depth and tag in BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in ("script", "style") and self.skip:
            self.skip -= 1
        if self.depth and tag == "table":
            self.depth -= 1
            if self.depth == 0:
                self.done = True
        if self.depth and tag in BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):
        if self.depth and not self.skip and not self.done:
            self.parts.append(data)


def body_text(html):
    p = TableText()
    p.feed(html)
    t = unescape("".join(p.parts)).replace("\xa0", " ")
    lines = [re.sub(r"[ \t]+", " ", l).strip() for l in t.split("\n")]
    return [l for l in lines if l and not re.fullmatch(r"\(\s*[\d.]+\s*kb\s*\)", l, re.I)]


HEAD_RE = re.compile(r"^(chapter\s+[ivxlc\d]+|annex(ure)?\b|appendix\b|schedule\b|part\s+[a-z\d]+\b|section\s+[a-z\d]+\b)", re.I)
PARA_RE = re.compile(r"^(\d{1,3}(\.\d{1,3}){0,3})[.)]?\s+\S")
REF_RE = re.compile(r"RBI/[\w\-/]+\d{2,4}-\d{2}/\d+")
DATE_RE = re.compile(r"(January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},\s+\d{4}")


def split_long(words):
    if len(words) <= MAX_WORDS:
        return [words]
    out, i = [], 0
    while i < len(words):
        out.append(words[i:i + MAX_WORDS])
        if i + MAX_WORDS >= len(words):
            break
        i += MAX_WORDS - OVERLAP
    return out


def chunk_doc(lines):
    """Group lines into sections by heading / paragraph number; returns [(section_label, text)]."""
    sections, cur_label, cur, chapter = [], "Preamble", [], ""
    for line in lines:
        h = HEAD_RE.match(line)
        p = PARA_RE.match(line)
        if h or (p and len(" ".join(cur).split()) > MIN_WORDS):
            if cur:
                sections.append((cur_label, " ".join(cur)))
            if h:
                chapter = line[:80]
                cur_label, cur = chapter, [line]
            else:
                cur_label = f"{chapter} | para {p.group(1)}" if chapter else f"para {p.group(1)}"
                cur = [line]
        else:
            cur.append(line)
    if cur:
        sections.append((cur_label, " ".join(cur)))
    # merge consecutive short sections (same chapter) until a chunk has ~TARGET_WORDS words,
    # so each chunk carries enough context; the label keeps the first and last paragraph.
    merged = []
    for lab, txt in sections:
        if merged:
            plab, ptxt = merged[-1]
            same_chapter = plab.split(" | ")[0] == lab.split(" | ")[0]
            if len(txt.split()) < MIN_WORDS or (same_chapter and len(ptxt.split()) + len(txt.split()) <= TARGET_WORDS):
                first = plab.split(" – ")[0]
                last = lab.split("para ")[-1] if "para " in lab else ""
                new_lab = f"{first} – {last}" if last and "para " in first and last not in first else plab
                merged[-1] = (new_lab, ptxt + " " + txt)
                continue
        merged.append((lab, txt))
    return merged


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    meta = {r["id"]: r for r in csv.DictReader(open(RAW / "manifest.csv", encoding="utf-8"))}
    n_docs = n_chunks = 0
    with open(OUT / "chunks.jsonl", "w", encoding="utf-8") as f:
        for path in sorted(RAW.glob("md_*.html")):
            doc_id = path.stem.split("_")[1]
            lines = body_text(path.read_text(encoding="utf-8", errors="replace"))
            if not lines:
                print("no body found:", path.name)
                continue
            head = " ".join(lines[:15])
            ref = REF_RE.search(head)
            date = DATE_RE.search(head)
            m = meta.get(doc_id, {})
            n_docs += 1
            for k, (label, txt) in enumerate(chunk_doc(lines)):
                for j, words in enumerate(split_long(txt.split())):
                    rec = {"chunk_id": f"{doc_id}-{k}-{j}", "doc_id": doc_id,
                           "title": m.get("title") or lines[0][:200], "url": m.get("url", ""),
                           "ref_no": ref.group(0) if ref else "", "date": date.group(0) if date else "",
                           "section": label, "text": " ".join(words), "n_words": len(words)}
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    n_chunks += 1
    print(f"{n_docs} documents -> {n_chunks} chunks  ({OUT / 'chunks.jsonl'})")


if __name__ == "__main__":
    main()
