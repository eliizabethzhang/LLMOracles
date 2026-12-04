from pathlib import Path

from polymarket_oracle.config import load_lmstudio_config, load_search_config
from polymarket_oracle import controlled_retrieval as retrieval


def test_local_configuration_needs_no_openai_key(tmp_path: Path, monkeypatch):
    secrets = tmp_path / "secrets.toml"
    secrets.write_text(
        '[lm_studio]\nbase_url="http://localhost:1234/v1"\nmodel="qwen-test"\n'
        '[search]\nprovider="altra_compatible"\nsearxng_url="http://localhost:8080"\n'
    )
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    lm = load_lmstudio_config(secrets)
    search = load_search_config(secrets)
    assert lm.model == "qwen-test"
    assert lm.api_key == "lm-studio"
    assert search.provider == "altra_compatible"
    assert search.searxng_url == "http://localhost:8080"


def test_altra_compatible_ddg_search_parses_results(monkeypatch):
    class Response:
        text = '''<div class="result"><a class="result__a"
        href="https://duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fresult">Result</a>
        <div class="result__snippet">Evidence text</div></div>'''
        def raise_for_status(self):
            return None

    monkeypatch.setattr(retrieval.requests, "get", lambda *a, **k: Response())
    rows = retrieval._altra_compatible_search("specific query", k=3, searxng_url=None)
    assert rows == [{
        "url": "https://example.com/result",
        "title": "Result",
        "snippet": "Evidence text",
    }]


def test_prediction_market_domains_remain_blocked():
    assert retrieval.is_blocked_url("https://polymarket.com/event/example")
    assert retrieval.is_blocked_url("https://subdomain.predmart.com/result")
    assert not retrieval.is_blocked_url("https://xtracker.polymarket.com/api/users/test")
