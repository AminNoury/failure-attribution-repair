"""Score two fixed outputs against the published and MP-Bench expert references.

Reads saved files only; no model or network calls."""
import argparse
import hashlib
import json
import os
import re
import zipfile
from pathlib import Path

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_mpbench(archive):
    archive = Path(archive)
    z = zipfile.ZipFile(archive)
    matched = {}
    files = {}
    for name in z.namelist():
        if not re.fullmatch(r'[^/]+/MP-Bench/[123]/manual/[0-9]+[.]json', name):
            continue
        entry = json.loads(z.read(name))
        source = entry['log_source']
        if '/Who%26When/Hand-Crafted/' not in source:
            continue
        annotator = int(name.split('/')[-3])
        instance = int(source.split('/')[-1].split('.')[0])
        prior = matched.setdefault(instance, {})
        assert annotator not in prior
        prior[annotator] = entry
    assert set(matched) == set(range(1, 59)) - {30}
    root = Path('cods/Who_And_When/Who&When/Hand-Crafted')
    pred_path = Path('cods/Who_And_When/Automated_FA/outputs/all_at_once_gemini-3.5-flash-lite_handcrafted.txt')
    blocks = re.findall(r'Prediction for ([0-9]+)[.]json:(.*?)(?=Prediction for|$)', pred_path.read_text(), re.S)
    predictions = {int(k): re.search(r'Agent Name:[ *]*([A-Za-z_]+)', value)[1] for k, value in blocks}
    assert len(predictions) == len(blocks) == 58
    first_labels = {}
    sets = {}
    original = {}
    for instance, perspectives in sorted(matched.items()):
        assert set(perspectives) == {1, 2, 3}
        assert len({value['log_source'] for value in perspectives.values()}) == 1
        p = root / f'{instance}.json'
        data = json.loads(p.read_text())
        files[str(p)] = sha256(p)
        original[instance] = data['mistake_agent']
        for annotator, entry in perspectives.items():
            steps = [int(row['step']) for row in entry['annotation']]
            assert steps and len(set(steps)) == len(steps)
            assert all(row['fail_annotation'] == '1' for row in entry['annotation'])
            assert all(0 <= step < len(data['history']) for step in steps)
            # Roles such as Orchestrator (thought) and Orchestrator (-> WebSurfer)
            # are actions of Orchestrator. The array indices are zero based.
            who = lambda step: data['history'][step]['role'].split()[0]
            first_labels[instance, annotator] = (min(steps), who(min(steps)))
            sets[instance, annotator] = set(map(who, steps))
    scores = []
    for rule, expert in [('original', None)] + [('first_marked_step', k) for k in (1, 2, 3)] + [('any_marked_agent', k) for k in (1, 2, 3)]:
        model_count = simple_count = 0
        for instance in sorted(matched):
            target = {original[instance]} if rule == 'original' else {first_labels[instance, expert][1]} if rule == 'first_marked_step' else sets[instance, expert]
            model_count += predictions[instance] in target
            simple_count += 'WebSurfer' in target
        scores.append({'rule': rule, 'expert': expert, 'model': model_count, 'always_WebSurfer': simple_count, 'denominator': len(matched)})
    assert [(r['model'], r['always_WebSurfer']) for r in scores] == [(30, 33), (19, 20), (20, 22), (19, 22), (37, 41), (42, 44), (35, 34)]
    agents_agree = sum(len({first_labels[i, k][1] for k in (1, 2, 3)}) == 1 for i in matched)
    steps_agree = sum(len({first_labels[i, k][0] for k in (1, 2, 3)}) == 1 for i in matched)
    assert agents_agree == 29 and steps_agree == 5
    return {'repository_commit': z.comment.decode(), 'archive_sha256': sha256(archive), 'trace_ids': sorted(matched), 'missing_local_trace_ids': [30], 'independent_annotation_files_by_repository_layout': 171, 'content_equality_with_referenced_upstream_trace_revision': 'نامشخص', 'first_marked_agent_agreement': agents_agree, 'first_marked_step_agreement': steps_agree, 'scores': scores, 'identical_annotations_experts_1_3': sum(matched[i][1]['annotation'] == matched[i][3]['annotation'] for i in matched), 'source_urls': {str(i): matched[i][1]['log_source'] for i in matched}, 'prediction_file_sha256': sha256(pred_path), 'local_trace_sha256': files}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True, help="folder holding the raw inputs")
    parser.add_argument("--output", type=Path, required=True, help="new JSON file (never overwritten)")
    args = parser.parse_args()
    destination = args.output.resolve()
    os.chdir(args.workspace)
    result = verify_mpbench(Path("research/synthesis/mpbench_public_2026-12-29.zip"))
    with destination.open("x", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(destination)


if __name__ == "__main__":
    main()
