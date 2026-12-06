"""Offline routing tests; run inside the oracle's existing DSPy environment."""
import dspy
from polymarket_oracle.config import configure_dspy_lmstudio, get_stage_models
from polymarket_oracle.evidence_grounded_oracle import EvidenceGroundedOracle, Resolver


def setup_models(monkeypatch, tmp_path, fast=True):
    monkeypatch.setenv('LM_STUDIO_FAST_MODEL', 'fast-test' if fast else '')
    monkeypatch.setenv('LM_STUDIO_REASONING_MODEL', 'reasoning-test')
    monkeypatch.setenv('LM_STUDIO_BASE_URL', 'http://127.0.0.1:1234/v1')
    monkeypatch.setenv('LM_STUDIO_FAST_MAX_TOKENS', '1536')
    monkeypatch.setenv('LM_STUDIO_REASONING_MAX_TOKENS', '4096')
    for key in ('ORACLE_QUERY_COT', 'ORACLE_RESOLVE_COT', 'ORACLE_RELEVANCE_GATE',
                'ORACLE_PARSER_ROUTE', 'ORACLE_EXTRACT_WORKERS'):
        monkeypatch.delenv(key, raising=False)
    lm, cfg = configure_dspy_lmstudio(tmp_path / 'missing.toml')
    fast_lm, reasoning_lm = get_stage_models()
    assert lm is reasoning_lm
    assert cfg.model == 'reasoning-test'
    return fast_lm, reasoning_lm


def assert_bound(module, lm):
    predictors = module.named_predictors()
    assert predictors
    assert all(p.lm is lm for _, p in predictors)


def test_hybrid_routes_all_predictors(monkeypatch, tmp_path):
    fast, reasoning = setup_models(monkeypatch, tmp_path)
    oracle = EvidenceGroundedOracle(retriever=None)
    assert_bound(oracle.rule_parser, fast)
    assert_bound(oracle.query_generator, fast)
    assert_bound(oracle.evidence_extractor, fast)
    assert len(oracle.evidence_extractor.named_predictors()) == 2
    assert_bound(oracle.resolver, reasoning)
    assert isinstance(oracle.query_generator.generate, dspy.Predict)
    assert isinstance(oracle.resolver.resolve, dspy.ChainOfThought)
    assert dspy.settings.lm is reasoning


def test_single_model_and_ablation(monkeypatch, tmp_path):
    fast, reasoning = setup_models(monkeypatch, tmp_path, fast=False)
    assert fast is None
    oracle = EvidenceGroundedOracle(retriever=None)
    assert isinstance(oracle.query_generator.generate, dspy.ChainOfThought)
    assert_bound(oracle.rule_parser, reasoning)
    assert_bound(oracle.resolver, reasoning)
    assert dspy.settings.lm is reasoning
    fast, reasoning = setup_models(monkeypatch, tmp_path)
    monkeypatch.setenv('ORACLE_PARSER_ROUTE', 'reasoning')
    monkeypatch.setenv('ORACLE_RELEVANCE_GATE', '0')
    monkeypatch.setenv('ORACLE_EXTRACT_WORKERS', '2')
    oracle = EvidenceGroundedOracle(retriever=None)
    assert_bound(oracle.rule_parser, reasoning)
    assert_bound(oracle.evidence_extractor, fast)
    assert not oracle.evidence_extractor.use_gate
    assert oracle.extract_workers == 2
    monkeypatch.setenv('ORACLE_RESOLVE_COT', '0')
    assert isinstance(Resolver().resolve, dspy.Predict)
