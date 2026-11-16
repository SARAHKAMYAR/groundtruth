"""Comparison report across runs: Markdown for the repo and PRs, a self-contained HTML page for people."""

from __future__ import annotations

import html
from pathlib import Path

from .metrics import paired_bootstrap

HEAD = ("recall@5", "recall@10", "mrr@10", "ndcg@10", "words@10")
SEQ = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6", "#256abf",
       "#1c5cab", "#184f95", "#104281"]


def _per_query(run: dict, metric: str) -> dict[str, float]:
    return {r["qid"]: r["metrics"][metric] for r in run["queries"]}


def _delta(ref: dict, run: dict, metric: str) -> dict | None:
    if ref is run or ref["meta"]["dataset_fingerprint"] != run["meta"]["dataset_fingerprint"]:
        return None
    a, b = _per_query(ref, metric), _per_query(run, metric)
    common = sorted(set(a) & set(b))
    return paired_bootstrap([a[q] for q in common], [b[q] for q in common])


def _fmt_delta(d: dict | None) -> str:
    if d is None:
        return "—"
    star = " *" if d["significant"] else ""
    return f"{d['delta'] * 100:+.1f} [{d['ci_low'] * 100:+.1f}, {d['ci_high'] * 100:+.1f}]{star}"


def markdown(runs: list[dict], reference: str) -> str:
    ref = next((r for r in runs if r["config"]["name"] == reference), runs[0])
    m0 = ref["meta"]
    rv = m0.get("review_status") or {}
    cats = sorted(ref["by_category"])
    out = [
        "# Groundtruth results",
        "",
        f"Dataset `{m0['dataset']}` (fingerprint `{m0['dataset_fingerprint']}`): {m0['n_queries']} queries over "
        f"{m0['n_documents']} documents. Human sign-off: {rv.get('accepted', 0)}/{rv.get('total', m0['n_queries'])}.",
        "",
        f"Deltas are recall@10 points vs `{ref['config']['name']}` with a 95% paired-bootstrap CI; "
        "`*` marks a CI that excludes zero.",
        "",
        "| config | " + " | ".join(HEAD) + " | p95 ms | Δ recall@10 vs ref |",
        "|---|" + "---|" * (len(HEAD) + 2),
    ]
    best = {k: max(r["overall"][k] for r in runs) for k in HEAD if not k.startswith("words")}
    for r in runs:
        o = r["overall"]
        cells = []
        for k in HEAD:
            v = f"{o[k]:.0f}" if k.startswith("words") else f"{o[k]:.3f}"
            cells.append(f"**{v}**" if k in best and o[k] == best[k] else v)
        out.append(f"| `{r['config']['name']}` | " + " | ".join(cells)
                   + f" | {r['latency_ms']['p95']:.0f} | {_fmt_delta(_delta(ref, r, 'recall@10'))} |")
    out += ["", "## recall@10 by query category", "",
            "| config | " + " | ".join(f"{c} (n={ref['by_category'][c]['n']})" for c in cats) + " |",
            "|---|" + "---|" * len(cats)]
    for r in runs:
        out.append(f"| `{r['config']['name']}` | "
                   + " | ".join(f"{r['by_category'].get(c, {}).get('recall@10', float('nan')):.2f}" for c in cats)
                   + " |")
    out += ["", "## Configurations", ""]
    for r in runs:
        out.append(f"- `{r['config']['name']}`: {r['config']['description']}")
    return "\n".join(out) + "\n"


def _e(s) -> str:
    return html.escape(str(s))


def _seq(v: float) -> tuple[str, str]:
    i = min(len(SEQ) - 1, max(0, round(v * (len(SEQ) - 1))))
    return SEQ[i], ("#0b0b0b" if i < 6 else "#ffffff")


def html_page(runs: list[dict], reference: str, production: str = "production") -> str:
    ref = next((r for r in runs if r["config"]["name"] == reference), runs[0])
    prod = next((r for r in runs if r["config"]["name"] == production), runs[-1])
    m0 = ref["meta"]
    rv = m0.get("review_status") or {}
    cats = sorted(ref["by_category"])
    d_prod = _delta(ref, prod, "recall@10")

    # Bar chart: recall@10 per config, sorted, single hue, production called out by label.
    order = sorted(runs, key=lambda r: r["overall"]["recall@10"])
    bar_h, gap, left, width = 22, 8, 150, 560
    svg_h = len(order) * (bar_h + gap) + 30
    bars = []
    for i, r in enumerate(order):
        v = r["overall"]["recall@10"]
        y = 10 + i * (bar_h + gap)
        w = max(2, v * width)
        name = r["config"]["name"]
        is_prod = name == prod["config"]["name"]
        bars.append(
            f'<g class="bar{" prod" if is_prod else ""}"><title>{_e(name)}: recall@10 {v:.3f}, '
            f'MRR@10 {r["overall"]["mrr@10"]:.3f}, p95 {r["latency_ms"]["p95"]:.0f} ms</title>'
            f'<text x="{left - 10}" y="{y + bar_h / 2 + 4}" text-anchor="end" class="lbl">{_e(name)}</text>'
            f'<path d="M{left},{y} h{w - 4} a4,4 0 0 1 4,4 v{bar_h - 8} a4,4 0 0 1 -4,4 h-{w - 4} z" class="mark"/>'
            f'<text x="{left + w + 8}" y="{y + bar_h / 2 + 4}" class="val">{v:.3f}{"  ◀ production" if is_prod else ""}</text></g>')
    ticks = "".join(
        f'<line x1="{left + t * width}" x2="{left + t * width}" y1="4" y2="{svg_h - 22}" class="grid"/>'
        f'<text x="{left + t * width}" y="{svg_h - 6}" text-anchor="middle" class="tick">{t:.2f}</text>'
        for t in (0, 0.25, 0.5, 0.75, 1.0))
    chart = (f'<svg viewBox="0 0 {left + width + 150} {svg_h}" role="img" '
             f'aria-label="recall at 10 by configuration">{ticks}{"".join(bars)}</svg>')

    rows = []
    for r in runs:
        o, d = r["overall"], _delta(ref, r, "recall@10")
        cls = ' class="prod"' if r is prod else ""
        sig = ""
        if d:
            sig = (f'<span class="{"up" if d["delta"] > 0 else "down"}{" sig" if d["significant"] else ""}">'
                   f'{d["delta"] * 100:+.1f}</span> <span class="ci">[{d["ci_low"] * 100:+.1f}, '
                   f'{d["ci_high"] * 100:+.1f}]</span>')
        rows.append(
            f"<tr{cls}><td><code>{_e(r['config']['name'])}</code><div class='desc'>{_e(r['config']['description'])}</div></td>"
            + "".join(f"<td class='num'>{o[k]:.0f}</td>" if k.startswith("words") else f"<td class='num'>{o[k]:.3f}</td>"
                      for k in HEAD)
            + f"<td class='num'>{r['latency_ms']['p95']:.0f}</td><td class='num'>{sig or '—'}</td></tr>")

    heat = []
    for r in runs:
        cells = []
        for c in cats:
            v = r["by_category"].get(c, {}).get("recall@10", 0.0)
            bg, fg = _seq(v)
            cells.append(f'<td class="cell" style="background:{bg};color:{fg}" '
                         f'title="{_e(r["config"]["name"])} · {c}: {v:.3f}">{v:.2f}</td>')
        heat.append(f"<tr><th scope='row'><code>{_e(r['config']['name'])}</code></th>{''.join(cells)}</tr>")

    fails = []
    for q in prod["queries"]:
        if q["metrics"]["recall@10"] < 1:
            missed = "".join(f"<li><b>grade {m['grade']}</b> · {_e(m['doc_id'])} — “{_e(m['quote'][:140])}”</li>"
                             for m in q["missed_passages"]) or "<li>found, but only below rank 10</li>"
            fails.append(f"<div class='fail'><div class='fq'><code>{q['qid']}</code> <span class='tag'>{q['category']}</span> "
                         f"recall@10 {q['metrics']['recall@10']:.2f}</div><div class='q'>{_e(q['query'])}</div>"
                         f"<ul>{missed}</ul></div>")

    kpi = [
        ("recall@10", f"{prod['overall']['recall@10']:.3f}",
         f"vs {ref['overall']['recall@10']:.3f} at {_e(ref['config']['name'])}"),
        ("Δ vs " + _e(ref["config"]["name"]), f"{d_prod['delta'] * 100:+.1f} pts" if d_prod else "—",
         f"95% CI [{d_prod['ci_low'] * 100:+.1f}, {d_prod['ci_high'] * 100:+.1f}]" if d_prod else ""),
        ("MRR@10", f"{prod['overall']['mrr@10']:.3f}", "rank of first relevant chunk"),
        ("p95 latency", f"{prod['latency_ms']['p95']:.0f} ms", "retrieval only, CPU"),
    ]
    kpis = "".join(f"<div class='kpi'><div class='k'>{a}</div><div class='v'>{b}</div><div class='s'>{c}</div></div>"
                   for a, b, c in kpi)

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Groundtruth Results</title>
<style>
:root{{--bg:#fcfcfb;--panel:#f3f2ef;--ink:#0b0b0b;--ink2:#52514e;--muted:#7a7974;--line:#e2e0da;--accent:#b4622a;
--mark:#2a78d6;--mark-prod:#184f95;--up:#1d7a4a;--down:#b3261e;color-scheme:light}}
@media (prefers-color-scheme:dark){{:root:not([data-theme="light"]){{--bg:#121211;--panel:#1a1a19;--ink:#f0efec;--ink2:#c3c2b7;
--muted:#8f8e86;--line:#2c2c2a;--accent:#d98a4e;--mark:#3987e5;--mark-prod:#86b6ef;--up:#5cc28c;--down:#f08a80;color-scheme:dark}}}}
:root[data-theme="dark"]{{--bg:#121211;--panel:#1a1a19;--ink:#f0efec;--ink2:#c3c2b7;--muted:#8f8e86;--line:#2c2c2a;
--accent:#d98a4e;--mark:#3987e5;--mark-prod:#86b6ef;--up:#5cc28c;--down:#f08a80;color-scheme:dark}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);font:15px/1.55 ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif}}
main{{max-width:1080px;margin:0 auto;padding:40px 16px 80px}}
code,.mono,.num{{font-family:ui-monospace,"SF Mono",Menlo,Consolas,monospace}}
.eyebrow{{color:var(--accent);font:600 12px/1 ui-monospace,Menlo,monospace;letter-spacing:.12em;text-transform:uppercase}}
h1{{font:700 34px/1.15 ui-monospace,Menlo,monospace;margin:10px 0 8px;letter-spacing:-.01em}}
h2{{font:600 13px/1 ui-monospace,Menlo,monospace;letter-spacing:.1em;text-transform:uppercase;color:var(--ink2);margin:44px 0 14px}}
.lede{{color:var(--ink2);max-width:72ch;margin:0}}
.meta{{display:flex;flex-wrap:wrap;gap:6px 18px;margin-top:14px;color:var(--muted);font:12px ui-monospace,Menlo,monospace}}
.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px;margin-top:28px}}
.kpi{{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:16px}}
.kpi .k{{color:var(--ink2);font-size:12px}}.kpi .v{{font:700 28px/1.2 ui-monospace,Menlo,monospace;margin:6px 0 2px}}.kpi .s{{color:var(--muted);font-size:12px}}
.panel{{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:18px;overflow-x:auto}}
svg{{width:100%;height:auto;min-width:560px}}
.grid{{stroke:var(--line);stroke-width:1}}.tick,.lbl,.val{{font:12px ui-monospace,Menlo,monospace;fill:var(--ink2)}}
.mark{{fill:var(--mark)}}.bar.prod .mark{{fill:var(--mark-prod)}}.bar.prod .lbl,.bar.prod .val{{fill:var(--ink);font-weight:700}}
.bar:hover .mark{{opacity:.8}}
table{{border-collapse:collapse;width:100%;font-size:13px}}th,td{{padding:9px 10px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}}
th{{color:var(--ink2);font-weight:600;font-size:12px}}td.num,th.num{{text-align:right;white-space:nowrap}}
tr.prod td{{background:color-mix(in srgb,var(--accent) 10%,transparent)}}tr.prod td:first-child{{box-shadow:inset 3px 0 var(--accent)}}
.desc{{color:var(--muted);font-size:12px;margin-top:2px}}.ci{{color:var(--muted);font-size:11px}}
.up{{color:var(--up)}}.down{{color:var(--down)}}.sig{{font-weight:700}}
.heat td.cell{{text-align:center;font:12px ui-monospace,Menlo,monospace;border:2px solid var(--panel);border-radius:4px;min-width:72px}}
.heat th[scope=row]{{white-space:nowrap}}
.fails{{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:12px}}
.fail{{background:var(--panel);border:1px solid var(--line);border-left:3px solid var(--accent);border-radius:8px;padding:12px 14px;font-size:13px}}
.fq{{color:var(--ink2);font-size:12px}}.tag{{border:1px solid var(--line);border-radius:99px;padding:1px 8px;margin:0 6px}}
.q{{margin:6px 0;font-weight:600}}.fail ul{{margin:4px 0 0;padding-left:18px;color:var(--ink2)}}
.note{{color:var(--muted);font-size:12px;margin-top:10px}}
</style></head><body><main>
<div class="eyebrow">Groundtruth · retrieval evaluation</div>
<h1>What changed, measured.</h1>
<p class="lede">{len(runs)} retrieval configurations, scored on the same {m0['n_queries']}-query golden set drawn from the firm's filings.
Relevance is judged on exact passage spans, so chunk sizes are compared fairly. Deltas use a paired bootstrap; a bold delta is one whose 95% interval excludes zero.</p>
<div class="meta"><span>dataset {_e(m0['dataset_fingerprint'])}</span><span>{m0['n_documents']} documents</span>
<span>human sign-off {rv.get('accepted', 0)}/{rv.get('total', m0['n_queries'])}</span><span>reference: {_e(ref['config']['name'])}</span>
<span>git {_e(prod['meta'].get('git_sha') or 'n/a')}</span><span>{_e(prod['meta']['created_at'])}</span></div>
<div class="kpis">{kpis}</div>
<h2>recall@10 by configuration</h2>
<div class="panel">{chart}</div>
<h2>All metrics</h2>
<div class="panel"><table><thead><tr><th>config</th>{''.join(f"<th class='num'>{k}</th>" for k in HEAD)}<th class="num">p95 ms</th><th class="num">Δ recall@10 [95% CI]</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table>
<p class="note">words@10 = words the top 10 chunks put into the generator's context: the cost side of every chunk-size decision.</p></div>
<h2>recall@10 by query category</h2>
<div class="panel"><table class="heat"><thead><tr><th>config</th>{''.join(f"<th style='text-align:center'>{c}<div class='desc'>n={ref['by_category'][c]['n']}</div></th>" for c in cats)}</tr></thead>
<tbody>{''.join(heat)}</tbody></table></div>
<h2>Still failing in <code>{_e(prod['config']['name'])}</code> ({len(fails)})</h2>
<div class="fails">{''.join(fails) or '<p>None.</p>'}</div>
</main></body></html>
"""


def write_reports(runs: list[dict], reference: str, out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    md, page = out_dir / "RESULTS.md", out_dir / "results.html"
    md.write_text(markdown(runs, reference), encoding="utf-8")
    page.write_text(html_page(runs, reference), encoding="utf-8")
    return md, page
