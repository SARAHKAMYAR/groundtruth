"""The golden set: versioned, validated, chunking-independent.

Each record names a query, a category, and one or more gold passages. A gold
passage is an exact quote from a document. At load time the quote is resolved
to a character span, so a typo or an edited source document fails loudly
instead of silently scoring zero.

Human review status lives in a separate append-only ledger
(``reviews_v1.jsonl``) so that signing off on a query never changes the dataset
fingerprint that results are pinned to.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from .corpus import Document

CATEGORIES = ("citation", "doctrine", "fact_pattern", "procedural", "temporal", "multi_passage")


@dataclass(frozen=True)
class GoldPassage:
    doc_id: str
    quote: str
    grade: int  # 2 = directly answers the query, 1 = supporting authority
    start: int
    end: int


@dataclass(frozen=True)
class GoldQuery:
    qid: str
    category: str
    query: str
    passages: tuple[GoldPassage, ...]

    @property
    def doc_ids(self) -> set[str]:
        return {p.doc_id for p in self.passages}


class DatasetError(ValueError):
    pass


def fingerprint(path: Path) -> str:
    """Content hash of the golden file. Results are only comparable on equal fingerprints."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def load_golden(path: Path, docs: dict[str, Document]) -> list[GoldQuery]:
    errors: list[str] = []
    out: list[GoldQuery] = []
    seen: set[str] = set()
    for lineno, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError as e:
            errors.append(f"line {lineno}: invalid JSON ({e})")
            continue
        qid = rec.get("qid", f"<line {lineno}>")
        if qid in seen:
            errors.append(f"{qid}: duplicate qid")
        seen.add(qid)
        if rec.get("category") not in CATEGORIES:
            errors.append(f"{qid}: unknown category {rec.get('category')!r}")
        if not str(rec.get("query", "")).strip():
            errors.append(f"{qid}: empty query")
        passages = []
        for p in rec.get("passages", []):
            doc = docs.get(p.get("doc_id"))
            if doc is None:
                errors.append(f"{qid}: unknown doc_id {p.get('doc_id')!r}")
                continue
            if p.get("grade") not in (1, 2):
                errors.append(f"{qid}: grade must be 1 or 2")
            quote = p.get("quote", "")
            start = doc.text.find(quote)
            if not quote or start < 0:
                errors.append(f"{qid}: quote not found verbatim in {doc.doc_id}: {quote[:70]!r}")
                continue
            passages.append(GoldPassage(doc.doc_id, quote, int(p["grade"]), start, start + len(quote)))
        if len({(p.doc_id, p.start, p.end) for p in passages}) != len(passages):
            errors.append(f"{qid}: duplicate gold passage")
        if not passages:
            errors.append(f"{qid}: no valid gold passages")
        elif not any(p.grade == 2 for p in passages):
            errors.append(f"{qid}: needs at least one grade-2 passage")
        if rec.get("category") == "multi_passage" and len({p.doc_id for p in passages}) < 2:
            errors.append(f"{qid}: multi_passage queries must cite at least two documents")
        out.append(GoldQuery(qid, rec.get("category", ""), rec.get("query", ""), tuple(passages)))
    if not out and not errors:
        errors.append("golden set is empty")
    if errors:
        raise DatasetError("golden set failed validation:\n  " + "\n  ".join(errors))
    return out


# ---------------------------------------------------------------- review ledger

def load_reviews(path: Path) -> dict[str, dict]:
    """Latest review decision per qid (the ledger is append-only; last write wins)."""
    path = Path(path)
    latest: dict[str, dict] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                latest[rec["qid"]] = rec
    return latest


def append_review(path: Path, qid: str, status: str, reviewer: str, dataset_fp: str, note: str = "") -> dict:
    if status not in ("accepted", "rejected", "needs_edit"):
        raise ValueError(f"bad review status {status!r}")
    rec = {
        "qid": qid,
        "status": status,
        "reviewer": reviewer,
        "reviewed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset_fingerprint": dataset_fp,
        "note": note,
    }
    with Path(path).open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


def review_summary(queries: list[GoldQuery], reviews: dict[str, dict], dataset_fp: str) -> dict:
    """Count sign-offs that apply to *this* version of the dataset."""
    counts = {"accepted": 0, "rejected": 0, "needs_edit": 0, "unreviewed": 0, "stale": 0}
    for q in queries:
        r = reviews.get(q.qid)
        if r is None:
            counts["unreviewed"] += 1
        elif r.get("dataset_fingerprint") != dataset_fp:
            counts["stale"] += 1
        else:
            counts[r["status"]] += 1
    counts["total"] = len(queries)
    return counts
