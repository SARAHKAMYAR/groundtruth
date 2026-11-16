# Groundtruth — common tasks. `make help` lists them.
PY      ?= .venv/bin/python
GT      ?= .venv/bin/groundtruth
CONFIGS := baseline chunk_128 chunk_512 bm25 hybrid dense_rerank hybrid_rerank dense_bge hybrid_bge \
           hybrid_bge_128 hybrid_bge_rerank bm25_rerank bm25_ctx hybrid_bge_ctx dense_bge_ctx production bad_change

.PHONY: help install distractors validate test test-fast eval report audit gate demo-bad-change baseline review mine gen-eval judge-check clean

help:  ## list targets
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-16s %s\n", $$1, $$2}'

install:  ## create .venv and install with dev + llm extras
	python3 -m venv .venv && .venv/bin/pip install -q --upgrade pip && .venv/bin/pip install -q -e ".[dev,llm]"

distractors:  ## regenerate the 400 deterministic distractor documents (changes the corpus!)
	$(PY) scripts/generate_distractors.py --n 400 --seed 7

validate:  ## corpus + golden set integrity, sign-off count
	$(GT) validate

test:  ## full test suite, including end-to-end model tests
	$(PY) -m pytest -q

test-fast:  ## unit tests only
	$(PY) -m pytest -q -m "not models"

eval:  ## evaluate every configuration -> runs/
	$(GT) eval $(addprefix configs/,$(addsuffix .yaml,$(CONFIGS)))

report:  ## comparison report -> reports/RESULTS.md, reports/results.html
	$(GT) report $(addprefix runs/,$(addsuffix .json,$(CONFIGS))) --reference baseline

audit:  ## independent metric recomputation + selection-bias estimate (needs `make eval` first)
	$(PY) scripts/audit.py $(addprefix runs/,$(addsuffix .json,$(CONFIGS)))
	$(PY) scripts/selection_bias.py

gate:  ## what CI runs: evaluate production.yaml and gate it against the baseline
	$(GT) eval configs/production.yaml --out runs/candidate.json
	$(GT) gate --baseline baselines/production.json --candidate runs/candidate.json

demo-bad-change:  ## show the gate failing on the deliberately bad PR (exits non-zero)
	$(GT) eval configs/bad_change.yaml --out runs/bad_change.json
	$(GT) gate --baseline baselines/production.json --candidate runs/bad_change.json

baseline:  ## re-freeze baselines/production.json (only alongside a reviewed, intended change)
	$(GT) eval configs/production.yaml --out baselines/production.json

review:  ## human sign-off on golden queries
	$(GT) review

mine:  ## propose candidate passages for new golden queries
	$(GT) mine

gen-eval:  ## generation layer on all 100 queries (needs GEMINI_API_KEY; PROVIDER=anthropic to switch)
	$(GT) gen-eval configs/production.yaml --provider $(or $(PROVIDER),gemini) --rpm 8 --out reports/generation.$(or $(PROVIDER),gemini).json

judge-check:  ## does the LLM judge catch planted fabrications and off-topic answers?
	$(GT) judge-check --provider $(or $(PROVIDER),gemini) --n 20 --rpm 8 --out reports/judge_check.$(or $(PROVIDER),gemini).json

clean:
	rm -rf runs/*.json .pytest_cache
