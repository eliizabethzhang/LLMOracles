# Oracle upgrade
Replace the four same-named modules in your existing `polymarket_oracle` package (often `src/polymarket_oracle`). Keep the existing runner, domain blocklist, and other files. Back up original modules first. The alternate `retrieval.py` and hardcoded offline pilot are unchanged.

On the Zoo host, start an OpenAI-compatible model server and confirm `curl http://127.0.0.1:1234/v1/models`. Set `LM_STUDIO_MODEL` to the exact returned model ID. Use port 8000 instead for vLLM if configured that way. Set `SEARXNG_URL` to your actual authorized SearXNG instance (JSON search must be enabled). The adapter tries SearXNG first, then DDG; it does not install SearXNG.

```bash
export LM_STUDIO_BASE_URL=http://127.0.0.1:1234/v1
export LM_STUDIO_MODEL='YOUR_MODEL_ID'
export LM_STUDIO_MAX_TOKENS=2048
export ORACLE_SEARCH_PROVIDER=altra_compatible
export SEARXNG_URL=http://127.0.0.1:8080
export ORACLE_FETCH_WORKERS=2
export ORACLE_MAX_PASSAGES=6
export ORACLE_LM_CACHE=1
export ORACLE_USE_WAYBACK=0
export ORACLE_LIVE_FIRST=1
uv run python scripts/run_lmstudio_oracle.py --limit 1 --output outputs/upgrade/predictions.jsonl --audit-db outputs/upgrade/audit.sqlite3
```
This version ignores archive capture timestamps for acceptance and lookup. `ORACLE_USE_WAYBACK=0` disables Wayback entirely; `1` enables an optional latest-snapshot fallback. `ORACLE_LIVE_FIRST=0` prefers archives if enabled. Both live and archived pages require recognized sources with explicit timezone-bearing publication AND modification timestamps <= cutoff. The old ORACLE_EVIDENCE_POLICY variable no longer controls this retriever. This is weaker than version verification and is not a leakage-free backtest. Official structured record adapters are not implemented. No search snippets enter the resolver. Explicit timezone-bearing `evidence_cutoff` is now required for each market; do not invent one from the settlement label. A cutoff before the event calls for a separate forecasting task, not forced resolution.

```bash
sqlite3 outputs/upgrade/audit.sqlite3 'SELECT accepted, COALESCE(rejection_reason, acceptance_reason), COUNT(*) FROM retrieval_documents GROUP BY 1,2 ORDER BY 3 DESC;'
```
Predictions include timings_seconds and retrieval_errors. Compare 20 fixed markets against the previous strict archive-only version using separate output paths; measure coverage, selective accuracy, leakage via human audit, and runtime. The default model output budget can be overridden; increase it if JSON truncates. Cache is local DSPy cache plus in-process archive fetch memoization, not a persistent web cache. Parallel fetching is bounded, not provider-specific rate limiting; comply with shared server/provider policies. Do not expose unauthenticated model or search endpoints publicly. Only run against trusted research sources; live/archived HTML is untrusted and this patch does not implement hardened network sandboxing.

Validation for this revision: Python compilation and isolated timestamp-policy checks. No live SearXNG, DSPy, Zoo GPU or dataset end-to-end run was possible in the supplied environment. The original runner and domain policy were not supplied; verify integration on a one-market run.
