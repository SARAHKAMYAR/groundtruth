"""Human-in-the-loop dataset tooling.

``mine``   proposes candidate passages from real filings (holdings, statutory
           rules, dispositions) so a reviewer writes queries against real text
           instead of asking a model to invent question/answer pairs.
``review`` walks a reviewer through every query that has no sign-off for the
           current dataset version and records the decision in an append-only
           ledger.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

from .corpus import Document, sentence_spans
from .dataset import GoldQuery, append_review, load_reviews

# Sentences that typically carry a rule of law worth asking about.
_CUES = re.compile(
    r"\b(we (?:now |therefore )?hold|we adopt|we decline|we conclude|is not enough|must show|"
    r"provides that|requires|is void|may not|does not|shall)\b",
    re.I,
)
_AUTHORITY_TYPES = {"opinion", "memo", "client_alert", "motion", "deposition_summary"}


def mine(docs: dict[str, Document], existing: list[GoldQuery], per_doc: int = 4) -> list[dict]:
    covered = {(p.doc_id, p.start) for q in existing for p in q.passages}
    out = []
    for doc in docs.values():
        if doc.meta.get("synthetic") or doc.meta.get("doc_type") not in _AUTHORITY_TYPES:
            continue
        picked = 0
        for s, e in sentence_spans(doc.text):
            sent = doc.text[s:e]
            if picked >= per_doc or len(sent.split()) < 10 or not _CUES.search(sent):
                continue
            if any(d == doc.doc_id and s <= st < e for d, st in covered):
                continue
            out.append({"qid": None, "category": None, "query": "",
                        "passages": [{"doc_id": doc.doc_id, "quote": sent, "grade": 2}],
                        "_source": {"title": doc.title, "date": str(doc.meta.get("date", ""))}})
            picked += 1
    return out


def _reviewer_default() -> str:
    try:
        return subprocess.run(["git", "config", "user.name"], capture_output=True, text=True,
                              timeout=5).stdout.strip()
    except Exception:
        return ""


def _context(doc: Document, start: int, end: int, pad: int = 260) -> str:
    a, b = max(0, start - pad), min(len(doc.text), end + pad)
    return (("…" if a else "") + doc.text[a:start] + ">>> " + doc.text[start:end] + " <<<"
            + doc.text[end:b] + ("…" if b < len(doc.text) else "")).replace("\n", " ")


def review(queries: list[GoldQuery], docs: dict[str, Document], ledger: Path, dataset_fp: str,
           reviewer: str | None = None, only: str = "pending", input_fn=input, out=print) -> int:
    reviewer = reviewer or _reviewer_default() or input_fn("Reviewer name: ").strip()
    if not reviewer:
        raise SystemExit("a reviewer name is required (pass --reviewer)")
    latest = load_reviews(ledger)
    todo = [q for q in queries
            if only == "all" or latest.get(q.qid, {}).get("dataset_fingerprint") != dataset_fp]
    width = min(shutil.get_terminal_size((100, 20)).columns, 110)
    out(f"{len(todo)} queries to review as {reviewer!r}. Keys: [a]ccept [r]eject [e] needs edit [s]kip [q]uit\n")
    done = 0
    for n, q in enumerate(todo, 1):
        out("=" * width)
        out(f"{n}/{len(todo)}  {q.qid}  [{q.category}]")
        out(f"QUERY: {q.query}\n")
        for p in q.passages:
            doc = docs[p.doc_id]
            out(f"  grade {p.grade} · {doc.title} ({p.doc_id})")
            out("  " + _context(doc, p.start, p.end)[: width * 6] + "\n")
        out("Is every gold passage correct, and is nothing important missing from the corpus?")
        while True:
            key = input_fn("> ").strip().lower()[:1]
            if key in ("a", "r", "e", "s", "q"):
                break
        if key == "q":
            break
        if key == "s":
            continue
        status = {"a": "accepted", "r": "rejected", "e": "needs_edit"}[key]
        note = input_fn("note (optional): ").strip() if key in ("r", "e") else ""
        append_review(ledger, q.qid, status, reviewer, dataset_fp, note)
        done += 1
    out(f"\nrecorded {done} decisions in {ledger}")
    return done


def write_candidates(cands: list[dict], path: Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", encoding="utf-8") as f:
        for c in cands:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
