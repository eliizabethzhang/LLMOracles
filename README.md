# Polymarket LLM Oracle Study

This is the clean working directory for the reviewed 4,000-market dataset and oracle code. Benchmark labels are physically separated from model inputs and must never be passed to an LM, retriever, DSPy optimizer, or prompt builder.

## Project layout

```text
config/
  secrets.toml                 LM Studio and search settings; ignored by git
data/
  model_inputs/                2,800 train / 600 development / 600 test
  benchmarks/                  labels; evaluation use only
  pilot_50/                    frozen training pilot and isolated labels
  evidence_cutoffs.jsonl       resolved_at, otherwise closed_at
  policy/                      evidence schema and domain blocklist
scripts/
  parse_rules.py               DSPy rule-parser runner
  run_model_only_baseline.py   no-retrieval comparison baseline
  run_offline_pilot.py         API-free end-to-end 30-market pilot
src/polymarket_oracle/
  rule_parser.py               first DSPy module
tests/
outputs/                       generated files; ignored by git
```

## Setup

Use Python 3.11 or later:

```bash
uv sync --extra dev
```

Start LM Studio's local server, load a chat/instruct model, and add its model
identifier plus the web-search credential to `config/secrets.toml`:

```toml
[lm_studio]
base_url = "http://127.0.0.1:1234/v1"
model = "MODEL_IDENTIFIER_FROM_LM_STUDIO"
api_key = "lm-studio"

[search]
provider = "altra_compatible"
# Recommended; leave blank to fall back to DuckDuckGo without an API key.
searxng_url = ""
```

Do not commit or share that file. The corresponding overrides are
`LM_STUDIO_BASE_URL`, `LM_STUDIO_MODEL`, `LM_STUDIO_API_KEY`,
`ORACLE_SEARCH_PROVIDER`, and `SEARXNG_URL`.

The search adapter follows the backend strategy documented by
[`altra/web-search`](https://lmstudio.ai/altra/web-search): configured SearXNG
first, then a no-key DuckDuckGo fallback. Altra is an LM Studio UI tools plugin;
its tools are not exposed by LM Studio's OpenAI-compatible model endpoint, so
the repository invokes the equivalent search backends directly. DSPy uses LM
Studio to parse rules, generate queries, extract evidence, and resolve the
market. Deterministic code applies the domain blocklist, retrieves archived
content, checks timestamps against each frozen evidence cutoff, and records
every candidate.

## Rule parser

The first DSPy module performs:

```text
question + rules + outcomes -> ResolutionSpecification
```

It parses rules; it does not resolve markets and does not read benchmark labels. Run a one-market check first:

```bash
uv run python scripts/parse_rules.py --split train --limit 1
```

Then parse development data while designing and evaluating the parser:

```bash
uv run python scripts/parse_rules.py --split development
```

Keep the test split untouched until the module, metric, and DSPy optimization procedure are frozen.

## Full LM Studio oracle

Run a small end-to-end pilot after the LM Studio server is running:

```bash
uv run python scripts/run_lmstudio_oracle.py --limit 1
uv run python scripts/run_lmstudio_oracle.py --limit 30
```

Predictions and the SQLite retrieval audit are written under
`outputs/lmstudio_oracle/`. This inference command never reads benchmark labels.

## Model-only baseline

The previous no-retrieval baseline is included and uses the same LM Studio configuration:

```bash
uv run python scripts/run_model_only_baseline.py smoke-test
uv run python scripts/run_model_only_baseline.py run
uv run python scripts/run_model_only_baseline.py evaluate
```

The runner reads only `data/pilot_50/model_inputs.jsonl`. Benchmark labels are opened only by the separate `evaluate` command.

## API-free end-to-end pilot

This path uses a fixed-seed 30-market subset, deterministic local parsing, and the frozen evidence archive. It does not read `secrets.toml` or make network requests. Inference finishes before the evaluator opens benchmark labels.

```bash
uv run python scripts/run_offline_pilot.py
```

Outputs are written to `outputs/offline_pilot_30/`.

## Tests

```bash
uv run pytest
```

# LLMOracles
