"""Match Who&When Hand-Crafted question_IDs against AssistantBench.

Put this file in Automated_FA/, then:
  pip install datasets
  python check_task_source.py
"""
import collections
import glob
import json
import os
import re

from datasets import get_dataset_config_names, load_dataset

HERE = os.path.dirname(os.path.abspath(__file__))
LOGS = os.path.join(HERE, "../Who&When/Hand-Crafted/*.json")
REPO = "AssistantBench/AssistantBench"


def norm(text):
    return re.sub(r"\s+", " ", str(text)).strip().lower()


logs = {}
for path in glob.glob(LOGS):
    with open(path, encoding="utf-8") as f:
        logs[os.path.basename(path)] = json.load(f)
assert len(logs) == 58, f"expected 58 logs, got {len(logs)}"

# value -> set of "config/split/column" where it appears
index = collections.defaultdict(set)
for config in get_dataset_config_names(REPO):
    for split, table in load_dataset(REPO, config).items():
        print(config, split, len(table), table.column_names)
        for row in table:
            for column, value in row.items():
                if isinstance(value, str):
                    index[norm(value)].add(f"{config}/{split}/{column}")

summary = collections.Counter()
problems = []
for name, log in sorted(logs.items()):
    qid = str(log["question_ID"])
    kind = "uuid" if "-" in qid else f"len{len(qid)}"
    id_hit = norm(qid) in index
    text_hit = norm(log["question"]) in index
    summary[(kind, f"id={id_hit}", f"text={text_hit}")] += 1
    # expected: long IDs match, UUIDs do not
    if id_hit != (kind != "uuid") or text_hit != id_hit:
        problems.append((name, kind, id_hit, text_hit))

print("\nsummary:")
for key, count in sorted(summary.items()):
    print(" ", key, count)
print("unexpected:", problems or "none")
