"""Recount the 60 saved continuations of the repair pilot (15 arithmetic problems).

Reads saved files only; no model or network calls."""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_pilot():
    root = Path('cods/Repair/gap_a/runs/pilot')
    calls = [json.loads(line) for line in (root / 'calls.jsonl').read_text().splitlines()]
    by_key = {row['key']: row for row in calls}
    assert len(by_key) == len(calls) == 293
    results = json.loads((root / 'results.json').read_text())
    outcomes = {}
    failed_reviews = []
    covered = set()
    for task in range(2, 17):
        prefix = f'task{task}/'
        task_text = by_key[prefix + 'prefix1']['request']['contents'][0]['parts'][0]['text']
        value = int(re.search(r'Start with x = ([0-9]+)', task_text)[1])
        values = []
        for multiplier, offset in re.findall(r'[(]([0-9]+)[*]x [+] ([0-9]+)[)] mod 97', task_text):
            value = (int(multiplier) * value + int(offset)) % 97
            values.append(value)
        assert len(values) == 5
        for step in (1, 2):
            key = prefix + f'prefix{step}'
            assert by_key[key]['reply'] == f'STEP {step} = {values[step - 1]}'
            covered.add(key)
        for arm in ('self', 'handoff'):
            review_key = prefix + arm + '/review'
            review = by_key[review_key]
            covered.add(review_key)
            wrong_value = int(re.search(r'STEP 2 = ([0-9]+)', str(review['request']))[1])
            assert wrong_value != values[1]
            for condition in ('control', 'guided'):
                turn_prefix = prefix + arm + '/' + condition + '/r0/'
                turns = [(key, row) for key, row in by_key.items() if key.startswith(turn_prefix)]
                assert turns
                for key, row in turns:
                    covered.add(key)
                    assert ('[SUPERVISOR]' in str(row['request'])) == (condition == 'guided')
                    assert review['reply'] in str(row['request'])
                answer = int(re.search(r'ANSWER: *([0-9]+)', turns[-1][1]['reply'])[1])
                success = answer == values[-1]
                saved, = [row for row in results if (row['task'], row['arm'], row['condition']) == (task, arm, condition)]
                assert saved['success'] == success
                assert saved['turns'] == [row['reply'] for key, row in turns]
                outcomes[task, arm, condition] = success
                if not success:
                    assert 'no error' in review['reply'].lower()
                    failed_reviews.append({'task': task, 'arm': arm, 'condition': condition})
    assert covered == set(by_key) and len(outcomes) == len(results) == 60
    totals = {arm: {condition: sum(outcomes[task, arm, condition] for task in range(2, 17)) for condition in ('control', 'guided')} for arm in ('self', 'handoff')}
    contributions = {task: int(outcomes[task, 'handoff', 'guided']) - int(outcomes[task, 'handoff', 'control']) - int(outcomes[task, 'self', 'guided']) + int(outcomes[task, 'self', 'control']) for task in range(2, 17)}
    assert totals == {'self': {'control': 14, 'guided': 15}, 'handoff': {'control': 11, 'guided': 15}}
    return {'tasks': 15, 'continuations': 60, 'saved_call_records': len(calls), 'recorded_models': sorted({row['model'] for row in calls}), 'totals': totals, 'nonzero_difference_tasks': {str(k): v for k, v in contributions.items() if v}, 'difference_of_benefits_percentage_points': 100 * sum(contributions.values()) / 15, 'failed_reviews': failed_reviews, 'hashes': {str(p): sha256(p) for p in [root / 'calls.jsonl', root / 'results.json']}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True, help="folder holding the raw inputs")
    parser.add_argument("--output", type=Path, required=True, help="new JSON file (never overwritten)")
    args = parser.parse_args()
    destination = args.output.resolve()
    os.chdir(args.workspace)
    result = verify_pilot()
    with destination.open("x", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(destination)


if __name__ == "__main__":
    main()
