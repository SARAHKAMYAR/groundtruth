"""The CI regression gate.

Fails the build when the candidate's recall@10 drops more than ``max_drop``
points (absolute, on a 0-100 scale) below the committed baseline. It refuses to
compare runs made on different versions of the golden set, because a changed
dataset changes the yardstick, not the system.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from .metrics import paired_bootstrap


@dataclass
class GateResult:
    passed: bool
    metric: str
    baseline: float
    candidate: float
    delta_points: float
    max_drop: float
    report: str


class GateError(SystemExit):
    """The two runs are not comparable; the gate refuses to produce a verdict (non-zero exit)."""


def _per_query(run: dict, metric: str, label: str) -> dict[str, float]:
    rows = run.get("queries") or []
    if not rows:
        raise GateError(f"{label} run evaluated zero queries; refusing to gate on an empty evaluation.")
    try:
        out = {r["qid"]: float(r["metrics"][metric]) for r in rows}
    except KeyError as e:
        raise GateError(f"{label} run has no per-query {metric!r} ({e}).") from None
    if len(out) != len(rows):
        raise GateError(f"{label} run contains duplicate query ids.")
    return out


def check(baseline: dict, candidate: dict, metric: str = "recall@10", max_drop: float = 1.0,
          allow_dataset_change: bool = False, allow_corpus_change: bool = False) -> GateResult:
    fb, fc = baseline["meta"]["dataset_fingerprint"], candidate["meta"]["dataset_fingerprint"]
    if fb != fc and not allow_dataset_change:
        raise GateError(
            f"dataset fingerprint mismatch: baseline {fb} vs candidate {fc}.\n"
            "The golden set changed. Re-run the baseline on the new dataset and commit it in the same PR "
            "(make baseline), or pass --allow-dataset-change if you know why."
        )
    cb, cc = baseline["meta"].get("corpus_fingerprint"), candidate["meta"].get("corpus_fingerprint")
    if not allow_corpus_change and (cb is None or cc is None or cb != cc):
        raise GateError(
            f"corpus fingerprint mismatch or missing: baseline {cb} vs candidate {cc}.\n"
            "The documents being searched changed (deleting hard distractors would inflate recall). "
            "Re-freeze the baseline in the same PR (make baseline), or pass --allow-corpus-change."
        )

    # Score from per-query rows, never from the stored summary, and only on identical query sets:
    # a candidate that skipped its hard queries must not be able to pass.
    bq, cq = _per_query(baseline, metric, "baseline"), _per_query(candidate, metric, "candidate")
    if set(bq) != set(cq) and not allow_dataset_change:
        missing, extra = sorted(set(bq) - set(cq)), sorted(set(cq) - set(bq))
        raise GateError(f"candidate was not evaluated on the baseline's queries "
                        f"(missing {len(missing)}: {missing[:10]}, extra {len(extra)}: {extra[:10]}).")
    common = sorted(set(bq) & set(cq))
    if not common:
        raise GateError("baseline and candidate share no queries.")
    b = sum(bq[q] for q in common) / len(common)
    c = sum(cq[q] for q in common) / len(common)
    delta = round((c - b) * 100, 9)  # a drop of exactly max_drop must pass despite float error
    passed = delta >= -max_drop

    boot = paired_bootstrap([bq[q] for q in common], [cq[q] for q in common])
    regressed = [q for q in common if cq[q] < bq[q]]

    lines = [
        f"## Groundtruth retrieval gate: {'PASS' if passed else 'FAIL'}",
        "",
        f"| | {metric} |",
        "|---|---|",
        f"| baseline `{baseline['config']['name']}` | {b:.3f} |",
        f"| candidate `{candidate['config']['name']}` | {c:.3f} |",
        f"| delta | {delta:+.1f} pts (allowed: -{max_drop:.1f}) |",
        f"| queries compared | {len(common)} |",
        f"| 95% CI (paired bootstrap) | [{boot['ci_low'] * 100:+.1f}, {boot['ci_high'] * 100:+.1f}] pts |",
        "",
        "Per category:",
        "",
        "| category | baseline | candidate | delta |",
        "|---|---|---|---|",
    ]
    for cat in sorted(baseline["by_category"]):
        bb = baseline["by_category"][cat][metric]
        cc = candidate["by_category"].get(cat, {}).get(metric, float("nan"))
        flag = "  ⚠" if (cc - bb) * 100 < -max_drop else ""
        lines.append(f"| {cat} | {bb:.3f} | {cc:.3f} | {(cc - bb) * 100:+.1f}{flag} |")
    if regressed:
        lines += ["", f"Queries that lost {metric} ({len(regressed)}): " + ", ".join(regressed[:25])
                  + (" ..." if len(regressed) > 25 else "")]
    report = "\n".join(lines)

    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as f:
            f.write(report + "\n")
    return GateResult(passed, metric, b, c, delta, max_drop, report)
