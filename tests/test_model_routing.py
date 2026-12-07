"""Offline checks for the single-model routing setup."""
import dspy
from polymarket_oracle.config import configure_dspy_lmstudio, get_configured_lm
from polymarket_oracle.evidence_grounded_oracle import EvidenceGroundedOracle


def setup_model(monkeypatch, tmp_path):
    monkeypatch.setenv('LM_STUDIO_MODEL', 'qwen2.5-3b-instruct')
    monkeypatch.setenv('LM_STUDIO_BASE_URL', 'http://127.0.0.1:1234/v1')
    for key in ('LM_STUDIO_FAST_MODEL', 'LM_STUDIO_REASONING_MODEL',
                'ORACLE_QUERY_COT', 'ORACLE_RESOLVE_COT', 'ORACLE_RELEVANCE_GATE'):
        monkeypatch.delenv(key, raising=False)
    lm, cfg = configure_dspy_lmstudio(tmp_path / 'missing.toml')
    assert lm is get_configured_lm()
    assert cfg.model == 'qwen2.5-3b-instruct'
    return lm


def assert_bound(module, lm):
    predictors = module.named_predictors()
    assert predictors
    assert all(p.lm is lm for _, p in predictors)


def test_all_oracle_stages_use_one_qwen_model(monkeypatch, tmp_path):
    model = setup_model(monkeypatch, tmp_path)
    oracle = EvidenceGroundedOracle(retriever=None)
    assert_bound(oracle.rule_parser, model)
    assert_bound(oracle.query_generator, model)
    assert_bound(oracle.evidence_extractor, model)
    assert len(oracle.evidence_extractor.named_predictors()) == 2
    assert_bound(oracle.resolver, model)
    assert isinstance(oracle.query_generator.generate, dspy.ChainOfThought)
    assert isinstance(oracle.resolver.resolve, dspy.ChainOfThought)
    assert dspy.settings.lm is model
