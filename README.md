# Polymarket LLM Oracle Study

This is the clean working directory for the reviewed 4,000-market dataset and oracle code. Benchmark labels are physically separated from model inputs and must never be passed to an LM, retriever, DSPy optimizer, or prompt builder.

## Project layout

```text
config/
  secrets.toml                 local API key; ignored by git
data/
  model_inputs/                2,800 train / 600 development / 600 test
  benchmarks/                  labels; evaluation use only
  pilot_50/                    frozen training pilot and isolated labels
  evidence_cutoffs.jsonl       resolved_at, otherwise closed_at
  policy/                      evidence schema and domain blocklist
scripts/
  parse_rules.py               DSPy rule-parser runner
  run_model_only_baseline.py   no-retrieval comparison baseline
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

Add the API key locally to `config/secrets.toml`:

```toml
[openai]
api_key = "YOUR_KEY"
model = "gpt-5.6-sol"
```

Do not commit or share that file. `OPENAI_API_KEY` and `OPENAI_MODEL` environment variables override the TOML values.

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

## Model-only baseline

The previous no-retrieval baseline is included and reads the API key from the same local configuration:

```bash
uv run python scripts/run_model_only_baseline.py smoke-test
uv run python scripts/run_model_only_baseline.py run
uv run python scripts/run_model_only_baseline.py evaluate
```

The runner reads only `data/pilot_50/model_inputs.jsonl`. Benchmark labels are opened only by the separate `evaluate` command.

## Tests

```bash
uv run pytest
```

# LLMOracles
