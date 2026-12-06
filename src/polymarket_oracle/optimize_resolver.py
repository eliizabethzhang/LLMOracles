"""Run as python -m polymarket_oracle.optimize_resolver with frozen JSONL evidence.
Training and development market inputs and labels must be separate JSONL files.
"""
import argparse
import json
from pathlib import Path
import dspy
from .config import configure_dspy_lmstudio, DEFAULT_SECRETS
from .evidence_grounded_oracle import Resolver, RetrievedPassage, CitationVerifier, _is_usable_evidence
from .rule_parser import ResolutionSpecification


def read(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    result = {str(row['market_id']): row for row in rows}
    if len(rows) != len(result):
        raise ValueError(f'Duplicate market IDs in {path}')
    return result


def examples(records, inputs, labels):
    result = []
    for mid, row in records.items():
        spec = ResolutionSpecification.model_validate(row['specification'])
        if spec.outcomes != inputs[mid]['outcomes']:
            raise ValueError(f'Outcome mismatch: {mid}')
        gold = labels[mid]['benchmark_outcome']
        if gold not in spec.outcomes:
            raise ValueError(f'Invalid benchmark outcome: {mid}')
        evidence = [i for i in row['evidence'] if _is_usable_evidence(i, spec)]
        ids = {i['passage_id'] for i in evidence}
        passages = [p for p in row['stored_passages'] if p['passage_id'] in ids]
        result.append(dspy.Example(market_id=mid, question=inputs[mid]['question'], specification=spec,
            evidence_items=evidence, stored_passages=passages, gold=gold).with_inputs('question','specification','evidence_items'))
    return result


def verified_outcome(example, prediction):
    if not example.evidence_items:
        return 'ABSTAIN'
    decision, _ = CitationVerifier.verify(specification=example.specification,
        stored_passages=[RetrievedPassage(**p) for p in example.stored_passages], decision=prediction.decision)
    return decision.outcome


def metric(example, prediction, trace=None):
    outcome = verified_outcome(example, prediction)
    # Bootstrap only correct, citation-valid demonstrations. The graded score
    # distinguishes abstention from a wrong answer without rewarding guesses.
    if trace is not None:
        return outcome == example.gold
    return 1.0 if outcome == example.gold else (0.25 if outcome == 'ABSTAIN' else 0.0)


def evaluate(program, rows):
    counts = dict(correct=0, wrong=0, abstained=0, errors=0)
    for ex in rows:
        if not ex.evidence_items:
            counts['abstained'] += 1
            continue
        try:
            outcome = verified_outcome(ex, program(**ex.inputs()))
        except Exception as exc:
            print(f'{ex.market_id}: {exc}', flush=True)
            counts['errors'] += 1
            continue
        counts['abstained' if outcome == 'ABSTAIN' else 'correct' if outcome == ex.gold else 'wrong'] += 1
    n = len(rows)
    answered = counts['correct'] + counts['wrong']
    return {**counts, 'n': n, 'coverage': answered/n, 'accuracy_all': counts['correct']/n,
            'accuracy_answered': counts['correct']/answered if answered else None,
            'utility': (counts['correct'] + .25*counts['abstained'])/n}


def main():
    p = argparse.ArgumentParser()
    for split in ('train','dev'):
        for kind in ('records','inputs','labels'):
            p.add_argument(f'--{split}-{kind}', required=True)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--secrets', type=Path, default=DEFAULT_SECRETS)
    a = p.parse_args()
    train = examples(read(a.train_records), read(a.train_inputs), read(a.train_labels))
    dev = examples(read(a.dev_records), read(a.dev_inputs), read(a.dev_labels))
    if not train or not dev or {x.market_id for x in train} & {x.market_id for x in dev}:
        raise ValueError('Require nonempty, disjoint train/dev markets')
    configure_dspy_lmstudio(a.secrets)
    baseline = Resolver()
    before = evaluate(baseline, dev)
    eligible = [x for x in train if x.evidence_items]
    if not eligible:
        raise ValueError('No training markets with usable evidence')
    optimized = dspy.BootstrapFewShot(metric=metric, metric_threshold=1.0,
        max_bootstrapped_demos=4, max_labeled_demos=0, max_rounds=1).compile(Resolver(), trainset=eligible)
    after = evaluate(optimized, dev)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    optimized.save(str(a.output))
    print(json.dumps({'baseline':before,'optimized':after}, indent=2))

if __name__ == '__main__':
    main()
