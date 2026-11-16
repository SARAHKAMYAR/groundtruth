"""Generation layer with mocked providers: no network, no API key, no cost."""

import json
from types import SimpleNamespace

import pytest

from groundtruth import generation as gen
from groundtruth.evaluate import load

from .conftest import ROOT

CORPUS, GOLDEN = ROOT / "data" / "corpus", ROOT / "data" / "golden" / "golden_v1.jsonl"
NO_SLEEP = gen.RetryPolicy(attempts=3, sleep=lambda s: None)


def verdict(supported=(True, True), rel=5, abstained=False):
    return json.dumps({"claims": [{"claim": f"c{i}", "supported": s} for i, s in enumerate(supported)],
                       "answer_relevance": rel, "abstained": abstained, "rationale": "r"})


# ------------------------------------------------------------------------------------- Gemini

class FakeModels:
    def __init__(self, script):
        self.script, self.calls = list(script), []

    def generate_content(self, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return SimpleNamespace(text=item, model_version=f"{model}-001", candidates=[],
                               usage_metadata=SimpleNamespace(prompt_token_count=100, candidates_token_count=20,
                                                              thoughts_token_count=5))


def gemini(script):
    fm = FakeModels(script)
    return gen.GeminiProvider(client=SimpleNamespace(models=fm), retry=NO_SLEEP), fm


def test_gemini_answer_and_judge_request_shape():
    p, fm = gemini(["Rent is owed [1].", verdict((True, True, True, False))])
    a = gen.answer(p, "gemini-3.5-flash-lite", "Is rent owed?", ["ctx one", "ctx two"])
    v = gen.judge(p, "gemini-3.8-flash", "Is rent owed?", ["ctx one", "ctx two"], a.text)
    assert a.text == "Rent is owed [1]." and a.model_version == "gemini-3.5-flash-lite-001"
    assert (a.input_tokens, a.output_tokens) == (100, 25)  # thinking tokens are billed as output
    first, second = fm.calls
    assert first["config"].system_instruction == gen.ANSWER_SYSTEM and first["config"].temperature == 0.0
    assert "[1] ctx one" in first["contents"] and first["config"].response_json_schema is None
    assert second["config"].response_mime_type == "application/json"
    assert second["config"].response_json_schema == gen.JUDGE_SCHEMA
    assert v.faithfulness == 0.75 and v.answer_relevance == 1.0
    assert gen.bucket(True, v) == "generation_failure"  # 0.75 < 0.8


def test_gemini_retries_rate_limit_then_succeeds():
    from google.genai import errors

    p, fm = gemini([errors.ClientError(429, {"error": {"code": 429, "message": "quota", "status": "RESOURCE_EXHAUSTED"}}),
                    errors.ServerError(503, {"error": {"code": 503, "message": "busy", "status": "UNAVAILABLE"}}),
                    "ok"])
    assert p.complete("m", "s", "p").text == "ok" and len(fm.calls) == 3


def test_gemini_does_not_retry_bad_request_and_redacts_key(monkeypatch):
    from google.genai import errors

    fake = "AI" + "za" + "x" * 30  # assembled at runtime so secret scanners do not flag the test source
    monkeypatch.setenv("GEMINI_API_KEY", fake)
    p, fm = gemini([errors.ClientError(400, {"error": {"code": 400, "message": f"bad key {fake}",
                                                       "status": "INVALID_ARGUMENT"}})])
    with pytest.raises(gen.ProviderError) as e:
        p.complete("m", "s", "p")
    assert len(fm.calls) == 1 and fake not in str(e.value) and "[REDACTED]" in str(e.value)


def test_gemini_gives_up_after_retries():
    from google.genai import errors

    err = errors.ServerError(500, {"error": {"code": 500, "message": "x", "status": "INTERNAL"}})
    p, fm = gemini([err, err, err])
    with pytest.raises(gen.ProviderError):
        p.complete("m", "s", "p")
    assert len(fm.calls) == 3


def test_empty_response_is_an_error():
    p, _ = gemini([""])
    with pytest.raises(gen.ProviderError, match="empty response"):
        p.complete("m", "s", "p")


def test_malformed_judge_json_is_retried_once_then_fails():
    p, fm = gemini(["not json", verdict()])
    assert gen.judge(p, "j", "q", ["c"], "a").faithfulness == 1.0 and len(fm.calls) == 2
    p, _ = gemini(["{}", '{"claims": [], "answer_relevance": 9, "abstained": false, "rationale": ""}'])
    with pytest.raises(gen.ProviderError, match="malformed JSON"):
        gen.judge(p, "j", "q", ["c"], "a")


@pytest.mark.parametrize("bad", [
    '{"claims": "x", "answer_relevance": 3, "abstained": false}',
    '{"claims": [{"claim": "a", "supported": "yes"}], "answer_relevance": 3, "abstained": false}',
    '{"claims": [], "answer_relevance": true, "abstained": false}',
    '{"claims": [], "answer_relevance": 3}',
])
def test_parse_verdict_rejects_malformed(bad):
    with pytest.raises(ValueError):
        gen.parse_verdict(bad)


def test_no_claims_means_no_faithfulness_score_not_a_perfect_one():
    p, _ = gemini([verdict(supported=(), rel=3, abstained=True)])
    v = gen.judge(p, "j", "q", ["c"], "The excerpts do not say.")
    assert v.faithfulness is None and v.abstained and gen.bucket(True, v) == "generation_failure"


def test_missing_gemini_key_fails_fast(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(SystemExit, match="GEMINI_API_KEY"):
        gen.GeminiProvider()


# ---------------------------------------------------------------------------------- Anthropic

def test_anthropic_request_shape_through_real_sdk():
    httpx = pytest.importorskip("httpx2")
    anthropic = pytest.importorskip("anthropic")
    seen = []

    def msg(text, stop="end_turn"):
        return {"id": "m", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
                "content": [{"type": "text", "text": text}], "stop_reason": stop, "stop_sequence": None,
                "usage": {"input_tokens": 10, "output_tokens": 4}}

    replies = [msg("Rent is owed [1]."), msg(verdict()), msg("", "refusal")]

    def handler(request):
        seen.append((json.loads(request.content), request.headers.get("anthropic-beta", "")))
        return httpx.Response(200, json=replies.pop(0))

    client = anthropic.Anthropic(api_key="test", max_retries=0,
                                 http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    p = gen.AnthropicProvider(client=client, retry=NO_SLEEP)
    a = gen.answer(p, "claude-opus-5-5", "q", ["ctx"])
    v = gen.judge(p, "claude-opus-5-5", "q", ["ctx"], a.text)
    assert a.text == "Rent is owed [1]." and v.faithfulness == 1.0
    body, beta = seen[1]
    assert body["output_config"]["format"]["schema"] == gen.JUDGE_SCHEMA
    assert body["fallbacks"] == "default" and "server-side-fallback" in beta
    with pytest.raises(gen.ProviderError, match="refusal"):
        gen.answer(p, "claude-opus-5-5", "q", ["ctx"])


# ------------------------------------------------------------------------------------ runners

class ScriptedProvider:
    """Answers with fixed text; the judge says 'faithful' unless the qid is in `unfaithful`; errors on `broken`."""

    name = "fake"

    def __init__(self, unfaithful=(), broken=()):
        self.unfaithful, self.broken, self.prompts = set(unfaithful), set(broken), []

    def complete(self, model, system, prompt, *, json_schema=None, max_tokens=4000):
        self.prompts.append(prompt)
        qid = self.current
        if qid in self.broken:
            raise gen.ProviderError("HTTP 503 after retries")
        if json_schema is None:
            return gen.Completion("answer text", model, 50, 10)
        return gen.Completion(verdict((True, False) if qid in self.unfaithful else (True, True)), model, 80, 30)


def test_run_generation_denominators_exclusions_and_context(monkeypatch):
    run = load(ROOT / "baselines" / "production.json")
    qids = [q["qid"] for q in run["queries"][:4]]
    prov = ScriptedProvider(unfaithful={qids[1]}, broken={qids[2]})
    orig = gen.answer

    def tracking_answer(p, model, question, contexts):
        prov.current = next(q["qid"] for q in run["queries"] if q["query"] == question)
        return orig(p, model, question, contexts)

    monkeypatch.setattr(gen, "answer", tracking_answer)
    res = gen.run_generation(run, CORPUS, GOLDEN, prov, "gen-model", "judge-model", k=5, limit=4, log=lambda *_: None)
    d = res["denominators"]
    assert d == {"queries_attempted": 4, "queries_scored": 3, "queries_errored": 1, "queries_with_claims": 3,
                 "queries_without_claims": 0, "claims_total": 6, "queries_planned": 4, "queries_not_attempted": 0}
    assert res["excluded"] == [{"qid": qids[2], "error": "HTTP 503 after retries"}]
    assert res["unsupported_claims_total"] == 1 and res["faithfulness_mean"] == pytest.approx((1 + 0.5 + 1) / 3)
    assert res["attribution"]["error"] == 1 and sum(res["attribution"].values()) == 4
    assert res["cost"]["measured_tokens"]["gen-model"]["calls"] == 3
    assert res["scoring"]["prompt_fingerprint"] == gen.prompt_fingerprint()
    # the context sent to the model is exactly the run's top-5 chunks
    row = res["queries"][0]
    assert row["context_chunk_ids"] == [x["chunk_id"] for x in run["queries"][0]["retrieved"][:5]]


def test_run_generation_refuses_a_stale_retrieval_run(tmp_path):
    run = load(ROOT / "baselines" / "production.json")
    other = tmp_path / "g.jsonl"
    other.write_text(GOLDEN.read_text() + "\n")
    with pytest.raises(SystemExit, match="golden set changed"):
        gen.run_generation(run, CORPUS, other, ScriptedProvider(), "m", "j", limit=1)


def test_judge_check_with_a_perfect_judge_scores_100_percent():
    class PerfectJudge:
        name = "fake"

        def complete(self, model, system, prompt, *, json_schema=None, max_tokens=4000):
            ans = prompt.split("<answer>")[1].split("</answer>")[0]
            q = prompt.split("<question>")[1].split("</question>")[0]
            if gen.FABRICATION.strip() in ans:
                return gen.Completion(verdict((True, False)), model)
            on_topic = any(g["quote"] in ans for rec in map(json.loads, GOLDEN.read_text().splitlines())
                           if rec["query"] == q for g in rec["passages"])
            return gen.Completion(verdict((True,) if on_topic else (False,), rel=5 if on_topic else 1), model)

    res = gen.judge_check(CORPUS, GOLDEN, PerfectJudge(), "judge", n=6, log=lambda *_: None)
    assert {c: v["accuracy"] for c, v in res["by_case"].items()} == {"faithful": 1.0, "fabricated": 1.0, "off_topic": 1.0}
    assert res["errors"] == 0


def test_daily_quota_429_stops_immediately_without_retrying():
    from google.genai import errors

    daily = errors.ClientError(429, {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED",
                                               "message": "Quota exceeded for metric: ... limit: 20",
                                               "details": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"},
                                                           {"retryDelay": "47768s"}]}})
    p, fm = gemini([daily, "never reached"])
    with pytest.raises(gen.QuotaExhausted):
        p.complete("m", "s", "p")
    assert len(fm.calls) == 1  # no backoff loop against a quota that resets tomorrow


def test_run_generation_circuit_breaks_on_quota(monkeypatch):
    run = load(ROOT / "baselines" / "production.json")

    class QuotaAfterTwo:
        name = "fake"
        calls = 0

        def complete(self, model, system, prompt, *, json_schema=None, max_tokens=4000):
            QuotaAfterTwo.calls += 1
            if QuotaAfterTwo.calls > 4:
                raise gen.QuotaExhausted("429 RESOURCE_EXHAUSTED PerDay")
            return gen.Completion("a" if json_schema is None else verdict(), model)

    res = gen.run_generation(run, CORPUS, GOLDEN, QuotaAfterTwo(), "m", "j", limit=10, log=lambda *_: None)
    d = res["denominators"]
    assert d["queries_planned"] == 10 and d["queries_scored"] == 2 and d["queries_errored"] == 1
    assert d["queries_not_attempted"] == 7 and "quota exhausted" in res["stopped_reason"]
    assert QuotaAfterTwo.calls == 5


def test_answer_is_kept_when_the_judge_fails():
    run = load(ROOT / "baselines" / "production.json")

    class JudgeDown:
        name = "fake"

        def complete(self, model, system, prompt, *, json_schema=None, max_tokens=4000):
            if json_schema is not None:
                raise gen.ProviderError("HTTP 503 after retries")
            return gen.Completion("the generated answer", model)

    res = gen.run_generation(run, CORPUS, GOLDEN, JudgeDown(), "m", "j", limit=1, log=lambda *_: None)
    row = res["queries"][0]
    assert row["bucket"] == "error" and row["answer"] == "the generated answer"


def test_resume_reuses_scores_and_saved_answers_without_regenerating():
    run = load(ROOT / "baselines" / "production.json")

    class Counting:
        name = "fake"
        gen_calls = judge_calls = 0
        quota_after = None

        def complete(self, model, system, prompt, *, json_schema=None, max_tokens=4000):
            if json_schema is None:
                Counting.gen_calls += 1
                return gen.Completion("fresh answer", model)
            Counting.judge_calls += 1
            if Counting.quota_after is not None and Counting.judge_calls > Counting.quota_after:
                raise gen.QuotaExhausted("429 PerDay")
            return gen.Completion(verdict(), model)

    # day 1: judge quota allows 2 judgments, answers for the 3rd query are kept, the rest never start
    Counting.quota_after = 2
    day1 = gen.run_generation(run, CORPUS, GOLDEN, Counting(), "g", "j", limit=5, log=lambda *_: None)
    assert day1["denominators"]["queries_scored"] == 2 and day1["queries"][2]["answer"] == "fresh answer"
    assert Counting.gen_calls == 3
    # day 2: resume -> 2 copied, 1 judged from its saved answer, 2 generated + judged
    Counting.gen_calls = Counting.judge_calls = 0
    Counting.quota_after = None
    day2 = gen.run_generation(run, CORPUS, GOLDEN, Counting(), "g", "j", limit=5, log=lambda *_: None,
                              previous=json.loads(gen.asjson(day1)))
    assert day2["denominators"]["queries_scored"] == 5 and day2["resumed"] == {"scored": 2, "answers": 1}
    assert Counting.gen_calls == 2 and Counting.judge_calls == 3


def test_resume_refuses_to_mix_different_models():
    run = load(ROOT / "baselines" / "production.json")
    prev = {"retrieval_run": "production", "dataset_fingerprint": run["meta"]["dataset_fingerprint"],
            "generator_model": "other", "judge_model": "j",
            "scoring": {"prompt_fingerprint": gen.prompt_fingerprint(), "k": 5}, "queries": []}
    with pytest.raises(SystemExit, match="cannot resume"):
        gen.run_generation(run, CORPUS, GOLDEN, ScriptedProvider(), "g", "j", limit=1, previous=prev)
