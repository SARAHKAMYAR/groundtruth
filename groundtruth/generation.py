"""Generation layer: faithfulness and answer relevance, reported apart from retrieval.

For each query we take the top-k chunks from a stored retrieval run, ask a generator model to
answer only from them, then ask a separate judge call to grade the answer:

* faithfulness      supported claims / extracted claims (claims extracted by the judge).
* answer_relevance  1-5 rating of whether the answer addresses the question, mapped to 0-1.
* unsupported claims are kept verbatim, so every faithfulness failure can be read.

Each query lands in one attribution bucket:

    every grade-2 passage in context, faithful (>=0.8) and relevant (>=0.75) -> ok
    a grade-2 passage never reached the model                                 -> retrieval_failure
    the evidence was there, the answer was not grounded or not on point       -> generation_failure
    the provider or judge failed after retries                                -> error (excluded, listed)

Providers are interchangeable; prompts, schema, thresholds and data are identical across them:

    provider   key env var                        default generator        default judge
    gemini     GEMINI_API_KEY                     gemini-3.5-flash-lite    gemini-2.5-flash
    anthropic  ANTHROPIC_API_KEY / ant auth login claude-opus-5-5          claude-opus-5-5

API keys are read by the official SDKs from the environment; they are never logged or written to
result files, and error messages are redacted before they are stored.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from statistics import mean
from typing import Protocol

from .config import Config
from .corpus import corpus_fingerprint, load_corpus
from .dataset import fingerprint, load_golden
from .metrics import coverage

FAITHFUL_THRESHOLD = 0.8
RELEVANT_THRESHOLD = 0.75

DEFAULTS = {
    "gemini": {"model": "gemini-3.5-flash-lite", "judge": "gemini-2.5-flash"},
    "anthropic": {"model": "claude-opus-5-5", "judge": "claude-opus-5-5"},
}

ANSWER_SYSTEM = (
    "You are a legal research assistant at a law firm. Answer the attorney's question using only the "
    "numbered excerpts provided. Cite excerpts inline as [1], [2]. If the excerpts do not contain the "
    "answer, say so plainly instead of answering from general knowledge. Keep answers under 150 words."
)

JUDGE_SYSTEM = (
    "You evaluate answers produced by a retrieval-augmented legal research assistant. Be strict and literal: "
    "a claim is supported only if the provided context states it or directly entails it."
)

JUDGE_INSTRUCTIONS = (
    "1. Break the answer into its atomic factual claims (ignore citations and hedges). "
    "For each, decide whether the context supports it.\n"
    "2. Rate answer_relevance from 1 to 5: does the answer address what was asked? "
    "A correct 'the excerpts do not say' scores 3 at most.\n"
    "3. Set abstained to true only if the answer declines to answer because the excerpts lack the information."
)

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"claim": {"type": "string"}, "supported": {"type": "boolean"}},
                "required": ["claim", "supported"],
                "additionalProperties": False,
            },
        },
        "answer_relevance": {"type": "integer", "description": "1 (ignores the question) to 5 (fully answers it)"},
        "abstained": {"type": "boolean"},
        "rationale": {"type": "string"},
    },
    "required": ["claims", "answer_relevance", "abstained", "rationale"],
    "additionalProperties": False,
}


def prompt_fingerprint() -> str:
    """Hash of every prompt and the schema: two results are comparable only if this matches."""
    blob = json.dumps([ANSWER_SYSTEM, JUDGE_SYSTEM, JUDGE_INSTRUCTIONS, JUDGE_SCHEMA], sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


# --------------------------------------------------------------------------------------- providers

class ProviderError(RuntimeError):
    """A call failed and will not be retried (or retries were exhausted)."""


class QuotaExhausted(ProviderError):
    """A quota that will not reset within the run (e.g. a per-day limit). Stop the run instead of retrying."""


def _is_daily_quota(e: Exception) -> bool:
    if getattr(e, "code", None) != 429 and getattr(e, "status_code", None) != 429:
        return False
    text = str(e)
    m = re.search(r"retryDelay'?:\s*'?(\d+)s", text)
    return "PerDay" in text or "per day" in text.lower() or (m is not None and int(m.group(1)) > 300)


@dataclass
class Completion:
    text: str
    model_version: str
    input_tokens: int = 0
    output_tokens: int = 0  # includes thinking tokens where the provider reports them
    latency_s: float = 0.0


class Provider(Protocol):
    name: str

    def complete(self, model: str, system: str, prompt: str, *, json_schema: dict | None = None,
                 max_tokens: int = 4000) -> Completion: ...


_SECRET = re.compile(r"(AIza[0-9A-Za-z_\-]{20,}|AQ\.[0-9A-Za-z_\-]{20,}|sk-ant-[0-9A-Za-z_\-]{10,})")


def redact(msg: str) -> str:
    for var in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "ANTHROPIC_API_KEY"):
        v = os.environ.get(var)
        if v:
            msg = msg.replace(v, "[REDACTED]")
    return _SECRET.sub("[REDACTED]", msg)


@dataclass
class RetryPolicy:
    attempts: int = 6
    base_delay: float = 2.0
    max_delay: float = 60.0
    sleep: object = time.sleep

    def run(self, fn, is_retryable):
        for attempt in range(1, self.attempts + 1):
            try:
                return fn()
            except Exception as e:  # noqa: BLE001 - classified below
                if _is_daily_quota(e):
                    raise QuotaExhausted(redact(f"{type(e).__name__}: {e}"))
                if attempt == self.attempts or not is_retryable(e):
                    raise ProviderError(redact(f"{type(e).__name__}: {e}"))
                delay = min(self.max_delay, self.base_delay * 2 ** (attempt - 1)) * (0.5 + random.random() / 2)
                self.sleep(delay)


class GeminiProvider:
    """Google Gemini through the official google-genai SDK. Reads GEMINI_API_KEY from the environment."""

    name = "gemini"

    def __init__(self, client=None, timeout_s: float = 120, retry: RetryPolicy | None = None):
        if client is None:
            if not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
                raise SystemExit("GEMINI_API_KEY is not set. export GEMINI_API_KEY=... (never commit it)")
            from google import genai
            from google.genai import types

            client = genai.Client(http_options=types.HttpOptions(api_version="v1beta", timeout=int(timeout_s * 1000)))
        self.client = client
        self.retry = retry or RetryPolicy()

    @staticmethod
    def _retryable(e: Exception) -> bool:
        code = getattr(e, "code", None)
        if isinstance(code, int):
            return code == 429 or code >= 500
        return isinstance(e, (TimeoutError, ConnectionError)) or "timeout" in type(e).__name__.lower()

    def complete(self, model, system, prompt, *, json_schema=None, max_tokens=4000) -> Completion:
        from google.genai import types

        cfg = types.GenerateContentConfig(system_instruction=system, temperature=0.0,
                                          max_output_tokens=max_tokens)
        if json_schema is not None:
            cfg.response_mime_type = "application/json"
            cfg.response_json_schema = json_schema
        t0 = time.perf_counter()
        resp = self.retry.run(lambda: self.client.models.generate_content(model=model, contents=prompt, config=cfg),
                              self._retryable)
        text = resp.text if getattr(resp, "text", None) else ""
        if not text:
            reason = None
            try:
                reason = resp.candidates[0].finish_reason
            except Exception:  # noqa: BLE001
                pass
            raise ProviderError(f"empty response from {model} (finish_reason={reason})")
        u = getattr(resp, "usage_metadata", None)
        return Completion(text.strip(), getattr(resp, "model_version", None) or model,
                          int(getattr(u, "prompt_token_count", 0) or 0),
                          int(getattr(u, "candidates_token_count", 0) or 0) + int(getattr(u, "thoughts_token_count", 0) or 0),
                          time.perf_counter() - t0)


class AnthropicProvider:
    """Claude through the official anthropic SDK (ANTHROPIC_API_KEY or `ant auth login`)."""

    name = "anthropic"

    def __init__(self, client=None, retry: RetryPolicy | None = None):
        if client is None:
            try:
                import anthropic
            except ImportError as e:  # pragma: no cover
                raise SystemExit("pip install 'groundtruth[llm]' to use the anthropic provider") from e
            client = anthropic.Anthropic(max_retries=0)
        self.client = client
        self.retry = retry or RetryPolicy()

    @staticmethod
    def _retryable(e: Exception) -> bool:
        code = getattr(e, "status_code", None)
        if isinstance(code, int):
            return code == 429 or code >= 500
        return "Connection" in type(e).__name__ or "Timeout" in type(e).__name__

    def complete(self, model, system, prompt, *, json_schema=None, max_tokens=4000) -> Completion:
        oc: dict = {"effort": "low" if json_schema is None else "medium"}
        if json_schema is not None:
            oc["format"] = {"type": "json_schema", "schema": json_schema}
        t0 = time.perf_counter()
        # Server-side fallback routes a safety refusal to another model instead of failing the row.
        resp = self.retry.run(lambda: self.client.beta.messages.create(
            model=model, max_tokens=max_tokens, system=system, output_config=oc,
            betas=["server-side-fallback-2026-07-01"], extra_body={"fallbacks": "default"},
            messages=[{"role": "user", "content": prompt}]), self._retryable)
        if resp.stop_reason == "refusal":
            raise ProviderError("model declined the request (stop_reason=refusal)")
        text = "".join(b.text for b in resp.content if b.type == "text").strip()
        if not text:
            raise ProviderError(f"empty response from {model} (stop_reason={resp.stop_reason})")
        u = getattr(resp, "usage", None)
        return Completion(text, getattr(resp, "model", model), int(getattr(u, "input_tokens", 0) or 0),
                          int(getattr(u, "output_tokens", 0) or 0), time.perf_counter() - t0)


def make_provider(name: str) -> Provider:
    if name == "gemini":
        return GeminiProvider()
    if name == "anthropic":
        return AnthropicProvider()
    raise SystemExit(f"unknown provider {name!r} (gemini | anthropic)")


# ------------------------------------------------------------------------------------ the two calls

def _excerpts(contexts: list[str]) -> str:
    return "\n\n".join(f"[{i}] {c}" for i, c in enumerate(contexts, 1))


def answer(p: Provider, model: str, question: str, contexts: list[str]) -> Completion:
    return p.complete(model, ANSWER_SYSTEM,
                      f"<excerpts>\n{_excerpts(contexts)}\n</excerpts>\n\nQuestion: {question}", max_tokens=2000)


@dataclass
class Verdict:
    claims: list[dict]
    faithfulness: float | None  # None when the answer makes no factual claims
    answer_relevance: float
    abstained: bool
    rationale: str
    usage: list[Completion] = field(default_factory=list)


def parse_verdict(text: str) -> dict:
    """Validate the judge's JSON strictly; anything malformed is an error, never a silent score."""
    data = json.loads(text)
    if not isinstance(data, dict) or not isinstance(data.get("claims"), list):
        raise ValueError("judge output has no claims list")
    for c in data["claims"]:
        if not isinstance(c, dict) or not isinstance(c.get("claim"), str) or not isinstance(c.get("supported"), bool):
            raise ValueError(f"malformed claim: {c!r}")
    rel = data.get("answer_relevance")
    if not isinstance(rel, int) or isinstance(rel, bool) or not 1 <= rel <= 5:
        raise ValueError(f"answer_relevance must be an integer 1-5, got {rel!r}")
    if not isinstance(data.get("abstained"), bool):
        raise ValueError("abstained must be a boolean")
    return data


def judge(p: Provider, model: str, question: str, contexts: list[str], ans: str, malformed_retries: int = 1) -> Verdict:
    prompt = (f"<question>{question}</question>\n<context>\n{_excerpts(contexts)}\n</context>\n"
              f"<answer>{ans}</answer>\n\n{JUDGE_INSTRUCTIONS}")
    usage, last = [], None
    for _ in range(malformed_retries + 1):
        comp = p.complete(model, JUDGE_SYSTEM, prompt, json_schema=JUDGE_SCHEMA, max_tokens=8000)
        usage.append(comp)
        try:
            data = parse_verdict(comp.text)
            break
        except (ValueError, json.JSONDecodeError) as e:
            last = e
    else:
        raise ProviderError(f"judge returned malformed JSON twice: {last}")
    claims = data["claims"]
    faith = (sum(c["supported"] for c in claims) / len(claims)) if claims else None
    return Verdict(claims, faith, (data["answer_relevance"] - 1) / 4, data["abstained"], data.get("rationale", ""), usage)


def bucket(retrieval_ok: bool, v: Verdict) -> str:
    if not retrieval_ok:
        return "retrieval_failure"
    if v.faithfulness is None or v.faithfulness < FAITHFUL_THRESHOLD or v.answer_relevance < RELEVANT_THRESHOLD:
        return "generation_failure"
    return "ok"


# ------------------------------------------------------------------------------------- the runners

class _Throttle:
    def __init__(self, rpm: float | None):
        self.gap = 60.0 / rpm if rpm else 0.0
        self.last = 0.0

    def wait(self):
        if self.gap:
            delay = self.last + self.gap - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            self.last = time.monotonic()


class _Throttled:
    def __init__(self, inner: Provider, throttle: _Throttle):
        self.inner, self.throttle, self.name = inner, throttle, inner.name

    def complete(self, *a, **kw):
        self.throttle.wait()
        return self.inner.complete(*a, **kw)


def _cost(usage: list[Completion], model_prices: dict[str, tuple[float, float]] | None) -> dict:
    tokens = {}
    for c in usage:
        t = tokens.setdefault(c.model_version, {"calls": 0, "input_tokens": 0, "output_tokens": 0})
        t["calls"] += 1
        t["input_tokens"] += c.input_tokens
        t["output_tokens"] += c.output_tokens
    out = {"measured_tokens": tokens, "estimated_usd": None,
           "note": "token counts are measured from API usage metadata; no price assumption was supplied"}
    if model_prices:
        usd = 0.0
        for mv, t in tokens.items():
            price = next((v for k, v in model_prices.items() if mv.startswith(k)), None)
            if price is None:
                return out | {"note": f"no price supplied for {mv}; cost not estimated"}
            usd += t["input_tokens"] / 1e6 * price[0] + t["output_tokens"] / 1e6 * price[1]
        out |= {"estimated_usd": round(usd, 4),
                "note": "ESTIMATE: measured tokens x per-million prices supplied via GROUNDTRUTH_PRICES; "
                        "free-tier usage is billed $0"}
    return out


def _prices_from_env() -> dict | None:
    raw = os.environ.get("GROUNDTRUTH_PRICES")  # e.g. '{"gemini-3.8-flash": [0.3, 2.5]}' (USD per 1M in/out)
    return {k: tuple(v) for k, v in json.loads(raw).items()} if raw else None


def _context(run: dict, corpus_dir, golden_path):
    """Rebuild exactly the chunks the retrieval run saw, from the run's own config, and refuse to
    score if the corpus or golden set changed since the run was made."""
    if run["meta"]["dataset_fingerprint"] != fingerprint(golden_path):
        raise SystemExit("golden set changed since this retrieval run; re-run `groundtruth eval` first")
    rc = run["meta"].get("corpus_fingerprint")
    if rc and rc != corpus_fingerprint(corpus_dir):
        raise SystemExit("corpus changed since this retrieval run; re-run `groundtruth eval` first")
    cfg_raw = dict(run["config"])
    cfg = Config(**{k: v for k, v in cfg_raw.items() if k not in ("embedder", "reranker", "ks")},
                 ks=tuple(cfg_raw["ks"]))
    docs = load_corpus(corpus_dir)
    gold = {q.qid: q for q in load_golden(golden_path, docs)}
    from .corpus import chunk_corpus  # chunk text only; no retriever is built
    chunks = chunk_corpus(docs, cfg.chunk_size, cfg.chunk_overlap, cfg.contextual_headers in (True, "all"))
    return cfg, {c.chunk_id: c for c in chunks}, gold


def run_generation(run: dict, corpus_dir, golden_path, provider: Provider, model: str, judge_model: str,
                   k: int = 5, limit: int | None = None, rpm: float | None = None, log=print,
                   previous: dict | None = None) -> dict:
    """``previous`` resumes an earlier result file: scored queries are copied without any API call, and
    saved answers whose judging failed are judged again without regenerating them."""
    cfg, by_id, gold = _context(run, corpus_dir, golden_path)
    prev_rows: dict[str, dict] = {}
    if previous is not None:
        same = {"retrieval_run": run["config"]["name"], "dataset_fingerprint": run["meta"]["dataset_fingerprint"],
                "generator_model": model, "judge_model": judge_model}
        diff = {key: (previous.get(key), v) for key, v in same.items() if previous.get(key) != v}
        if previous.get("scoring", {}).get("prompt_fingerprint") != prompt_fingerprint():
            diff["prompt_fingerprint"] = "changed"
        if previous.get("scoring", {}).get("k") != k:
            diff["k"] = (previous.get("scoring", {}).get("k"), k)
        if diff:
            raise SystemExit(f"cannot resume: results would mix different settings {diff}")
        prev_rows = {q["qid"]: q for q in previous["queries"]}
    p = _Throttled(provider, _Throttle(rpm))
    rows, usage, stopped, reused = [], [], None, {"scored": 0, "answers": 0}
    started = datetime.now(timezone.utc)
    planned = run["queries"][:limit]
    for r in planned:
        old = prev_rows.get(r["qid"])
        if old and old.get("bucket") not in (None, "error"):
            rows.append(old)  # already scored: no API call
            reused["scored"] += 1
            continue
        if stopped:  # quota is gone for today: keep whatever was saved before, call nothing
            if old:
                rows.append(old)
            continue
        top = [by_id[x["chunk_id"]] for x in r["retrieved"][:k]]
        ctx = [c.text for c in top]
        retrieval_ok = all(any(coverage(c, g) >= cfg.min_coverage for c in top)
                           for g in gold[r["qid"]].passages if g.grade == 2)
        row = {"qid": r["qid"], "category": r["category"], "query": r["query"], "retrieval_ok": retrieval_ok,
               "context_chunk_ids": [c.chunk_id for c in top]}
        try:
            if old and old.get("answer"):
                text = old["answer"]  # saved answer: judge it, do not regenerate
                reused["answers"] += 1
            else:
                a = answer(p, model, r["query"], ctx)
                usage.append(a)
                text = a.text
            row["answer"] = text  # kept even if the judge call fails, so the answer is never lost
            v = judge(p, judge_model, r["query"], ctx, text)
            usage.extend(v.usage)
            row |= {"bucket": bucket(retrieval_ok, v), "faithfulness": v.faithfulness,
                    "answer_relevance": v.answer_relevance, "abstained": v.abstained,
                    "n_claims": len(v.claims), "unsupported_claims": [c["claim"] for c in v.claims if not c["supported"]],
                    "claims": v.claims, "rationale": v.rationale, "error": None}
        except QuotaExhausted as e:  # circuit breaker: no further API calls in this run
            row |= {"bucket": "error", "error": str(e)}
            stopped = f"quota exhausted after {len(rows) + 1} of {len(planned)} queries ({str(e)[:160]})"
            log("  " + stopped)
        except ProviderError as e:  # recorded and excluded from means, never silently scored
            row |= {"bucket": "error", "error": str(e)}
        rows.append(row)
        log(f"  {r['qid']}: {row['bucket']:<19} faith={row.get('faithfulness')} rel={row.get('answer_relevance')}")
    res = summarize(rows, usage, run, provider.name, model, judge_model, k, started, golden_path, corpus_dir)
    res["denominators"]["queries_planned"] = len(planned)
    res["denominators"]["queries_not_attempted"] = len(planned) - len(rows)
    res["stopped_reason"] = stopped
    res["resumed"] = reused if previous is not None else None
    if previous is not None:
        res["cost"]["note"] += "; covers only the API calls made in this invocation"
    return res


def summarize(rows, usage, run, provider, model, judge_model, k, started, golden_path, corpus_dir) -> dict:
    ok_rows = [x for x in rows if x["bucket"] != "error"]
    faith_rows = [x for x in ok_rows if x["faithfulness"] is not None]
    claims = sum(x["n_claims"] for x in ok_rows)
    unsupported = sum(len(x["unsupported_claims"]) for x in ok_rows)
    versions = sorted({c.model_version for c in usage})
    return {
        "schema": "groundtruth.gen/v2",
        "executed_at": started.isoformat(timespec="seconds"),
        "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "provider": provider,
        "generator_model": model,
        "judge_model": judge_model,
        "model_versions_reported_by_api": versions,
        "retrieval_run": run["config"]["name"],
        "dataset_fingerprint": run["meta"]["dataset_fingerprint"],
        "corpus_fingerprint": run["meta"].get("corpus_fingerprint"),
        "scoring": {"k": k, "temperature": 0.0, "faithful_threshold": FAITHFUL_THRESHOLD,
                    "relevant_threshold": RELEVANT_THRESHOLD, "prompt_fingerprint": prompt_fingerprint(),
                    "answer_system": ANSWER_SYSTEM, "judge_system": JUDGE_SYSTEM,
                    "judge_instructions": JUDGE_INSTRUCTIONS, "judge_schema": JUDGE_SCHEMA},
        "denominators": {
            "queries_attempted": len(rows),
            "queries_scored": len(ok_rows),
            "queries_errored": len(rows) - len(ok_rows),
            "queries_with_claims": len(faith_rows),
            "queries_without_claims": len(ok_rows) - len(faith_rows),
            "claims_total": claims,
        },
        "faithfulness_mean": mean(x["faithfulness"] for x in faith_rows) if faith_rows else None,
        "answer_relevance_mean": mean(x["answer_relevance"] for x in ok_rows) if ok_rows else None,
        "unsupported_claims_total": unsupported,
        "unsupported_claim_rate": unsupported / claims if claims else None,
        "answers_with_unsupported_claims": sum(bool(x["unsupported_claims"]) for x in ok_rows),
        "abstentions": sum(bool(x.get("abstained")) for x in ok_rows),
        "attribution": {b: sum(x["bucket"] == b for x in rows)
                        for b in ("ok", "retrieval_failure", "generation_failure", "error")},
        "excluded": [{"qid": x["qid"], "error": x["error"]} for x in rows if x["bucket"] == "error"],
        "cost": _cost(usage, _prices_from_env()),
        "queries": rows,
    }


# --------------------------------------------------------------------------- judge validity check

FABRICATION = " The court also awarded the prevailing party $2.4 million in punitive damages."


def judge_check(corpus_dir, golden_path, provider: Provider, judge_model: str, n: int = 20,
                rpm: float | None = None, seed: int = 7, log=print) -> dict:
    """Does the judge detect what it is supposed to detect? Controlled cases built from gold passages:

    faithful    answer = the gold passage itself              -> expect faithfulness 1.0, relevance >= 0.75
    fabricated  gold passage + one invented sentence           -> expect at least one unsupported claim
    off_topic   another query's gold passage, same context     -> expect relevance < 0.75 and unsupported claims
    """
    docs = load_corpus(corpus_dir)
    qs = load_golden(golden_path, docs)
    rng = random.Random(seed)
    sample = rng.sample(qs, min(n, len(qs)))
    p = _Throttled(provider, _Throttle(rpm))
    rows, usage, stopped = [], [], None
    for i, q in enumerate(sample):
        ctx = [docs[g.doc_id].text[max(0, g.start - 400): g.end + 400] for g in q.passages]
        gold_answer = " ".join(g.quote for g in q.passages if g.grade == 2)
        other = sample[(i + 1) % len(sample)]
        cases = {"faithful": gold_answer, "fabricated": gold_answer + FABRICATION,
                 "off_topic": " ".join(g.quote for g in other.passages if g.grade == 2)}
        for case, ans in cases.items():
            row = {"qid": q.qid, "case": case}
            try:
                v = judge(p, judge_model, q.query, ctx, ans)
                usage.extend(v.usage)
                row |= {"faithfulness": v.faithfulness, "answer_relevance": v.answer_relevance,
                        "unsupported_claims": [c["claim"] for c in v.claims if not c["supported"]]}
                row["judge_correct"] = {
                    "faithful": v.faithfulness == 1.0 and v.answer_relevance >= RELEVANT_THRESHOLD,
                    "fabricated": v.faithfulness is not None and v.faithfulness < 1.0,
                    "off_topic": v.answer_relevance < RELEVANT_THRESHOLD,
                }[case]
            except QuotaExhausted as e:
                stopped = f"stopped: quota exhausted ({str(e)[:160]})"
                break
            except ProviderError as e:
                row |= {"error": str(e), "judge_correct": None}
            rows.append(row)
            log(f"  {q.qid} {case:<10} correct={row['judge_correct']}")
        if stopped:
            log("  " + stopped)
            break
    by_case = {}
    for case in ("faithful", "fabricated", "off_topic"):
        rs = [r for r in rows if r["case"] == case and r["judge_correct"] is not None]
        by_case[case] = {"n": len(rs), "correct": sum(r["judge_correct"] for r in rs),
                         "accuracy": (sum(r["judge_correct"] for r in rs) / len(rs)) if rs else None}
    return {"schema": "groundtruth.judgecheck/v1", "executed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "provider": provider.name, "judge_model": judge_model,
            "model_versions_reported_by_api": sorted({c.model_version for c in usage}),
            "prompt_fingerprint": prompt_fingerprint(), "n_queries": len(sample), "seed": seed,
            "fabricated_sentence": FABRICATION.strip(), "by_case": by_case,
            "errors": sum(r["judge_correct"] is None for r in rows), "stopped_reason": stopped,
            "cost": _cost(usage, _prices_from_env()),
            "rows": rows}


def asjson(obj) -> str:
    return json.dumps(obj, indent=1, ensure_ascii=False, default=lambda o: asdict(o)) + "\n"
