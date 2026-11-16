"""Corpus loading and chunking.

Every chunk keeps its character span in the source document. Ground truth is
expressed as spans too, so relevance is computed by overlap and never by chunk
id. That is what lets us compare a 128-word index with a 512-word index on the
same golden set.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

_FRONT_MATTER = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.S)

# Tokens that end in a period but do not end a sentence in legal text.
_ABBREV = {
    "v", "vs", "no", "nos", "wex", "rev", "stat", "civ", "p", "r", "fed", "tr", "inc", "co", "corp",
    "llc", "ltd", "ass'n", "dept", "mr", "ms", "mrs", "dr", "jr", "sr", "st", "e.g", "i.e", "u.s", "cf",
    "id", "art", "sec", "ct", "app", "supp", "a.m", "p.m", "etc", "al",
}
_WORD = re.compile(r"\S+")


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    text: str
    meta: dict = field(default_factory=dict, hash=False, compare=False)


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    start: int
    end: int
    text: str

    @property
    def n_words(self) -> int:
        return len(self.text.split())


def load_document(path: Path) -> Document:
    raw = path.read_text(encoding="utf-8")
    m = _FRONT_MATTER.match(raw)
    if not m:
        raise ValueError(f"{path}: missing YAML front matter")
    meta = yaml.safe_load(m.group(1)) or {}
    if "doc_id" not in meta:
        raise ValueError(f"{path}: front matter has no doc_id")
    return Document(doc_id=str(meta["doc_id"]), title=str(meta.get("title", "")), text=raw[m.end():], meta=meta)


def corpus_fingerprint(root: Path) -> str:
    """Content hash over every document file (relative path + bytes). Results are pinned to it."""
    import hashlib

    h = hashlib.sha256()
    for path in sorted(Path(root).rglob("*.md")):
        h.update(path.relative_to(root).as_posix().encode())
        h.update(b"\x00")
        h.update(path.read_bytes())
        h.update(b"\x00")
    return h.hexdigest()[:16]


def load_corpus(root: Path) -> dict[str, Document]:
    docs: dict[str, Document] = {}
    for path in sorted(Path(root).rglob("*.md")):
        doc = load_document(path)
        if doc.doc_id in docs:
            raise ValueError(f"duplicate doc_id {doc.doc_id!r} in {path}")
        docs[doc.doc_id] = doc
    if not docs:
        raise ValueError(f"no documents found under {root}")
    return docs


def sentence_spans(text: str) -> list[tuple[int, int]]:
    """Split text into sentence spans (start, end) with legal-abbreviation awareness.

    Blank lines and single newlines both terminate a unit, because captions,
    headings and billing rows are line-oriented and must not glue together.
    """
    spans: list[tuple[int, int]] = []
    for line in re.finditer(r"[^\n]+", text):
        ls, le = line.span()
        seg = text[ls:le]
        if not seg.strip():
            continue
        start = ls + (len(seg) - len(seg.lstrip()))
        for m in re.finditer(r"[.!?][\"')\]]*\s+", seg):
            cut = ls + m.end()
            before = text[start:ls + m.start()].split()
            last = before[-1].lower().rstrip(".") if before else ""
            nxt = text[cut:cut + 1]
            if last in _ABBREV or (len(last) == 1 and last.isalpha()):
                continue
            if nxt and not (nxt.isupper() or nxt.isdigit() or nxt in "\"'(§["):
                continue
            end = ls + m.start() + 1
            while end < cut and text[end] in "\"')]":
                end += 1
            spans.append((start, end))
            start = cut
        end = le
        while end > start and text[end - 1].isspace():
            end -= 1
        if end > start:
            spans.append((start, end))
    return spans


def _split_long(text: str, s: int, e: int, max_words: int) -> list[tuple[int, int]]:
    words = [(m.start() + s, m.end() + s) for m in _WORD.finditer(text[s:e])]
    out = []
    for i in range(0, len(words), max_words):
        group = words[i:i + max_words]
        out.append((group[0][0], group[-1][1]))
    return out


def chunk_document(doc: Document, size: int, overlap: int = 0) -> list[Chunk]:
    """Pack whole sentences into chunks of at most ``size`` words.

    ``overlap`` is measured in sentences carried over from the previous chunk.
    Sentences longer than ``size`` words are split on word boundaries.
    """
    if size < 8:
        raise ValueError("chunk size must be at least 8 words")
    if overlap < 0:
        raise ValueError("overlap must be >= 0")
    units: list[tuple[int, int]] = []
    for s, e in sentence_spans(doc.text):
        n = len(doc.text[s:e].split())
        units.extend(_split_long(doc.text, s, e, size) if n > size else [(s, e)])
    counts = [len(doc.text[s:e].split()) for s, e in units]

    chunks: list[Chunk] = []
    i = 0
    while i < len(units):
        j, words = i, 0
        while j < len(units) and (words + counts[j] <= size or j == i):
            words += counts[j]
            j += 1
        s, e = units[i][0], units[j - 1][1]
        chunks.append(Chunk(f"{doc.doc_id}#{len(chunks)}", doc.doc_id, s, e, doc.text[s:e]))
        if j >= len(units):
            break
        i = max(j - overlap, i + 1)
    return chunks


def header(doc: Document) -> str:
    """One-line document context: title, court, docket, date. Short on purpose; it is paid for in every chunk."""
    m = doc.meta
    parts = [doc.title, m.get("court"), m.get("docket"), str(m.get("date", ""))]
    return " | ".join(str(p) for p in parts if p and p not in ("internal", "n/a")) + "\n"


def chunk_corpus(docs: dict[str, Document], size: int, overlap: int = 0,
                 contextual_headers: bool = False) -> list[Chunk]:
    """Chunk every document. With ``contextual_headers`` each chunk's text is prefixed with its
    document header, so a chunk from the middle of an opinion still "knows" its case name and docket.
    Spans are unchanged: relevance is still judged on the original document offsets.
    """
    out: list[Chunk] = []
    for doc in docs.values():
        chunks = chunk_document(doc, size, overlap)
        if contextual_headers:
            h = header(doc)
            chunks = [Chunk(c.chunk_id, c.doc_id, c.start, c.end, h + c.text) for c in chunks]
        out.extend(chunks)
    return out
