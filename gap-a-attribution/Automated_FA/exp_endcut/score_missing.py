"""Score endcut outputs when some replies stayed empty (rule fixed before scoring).

Logs with a failed reply in any condition are dropped from all three conditions.
Sensitivity: keep them and fill each failed reply as WebSurfer / not WebSurfer.
Usage: python score_missing.py outputs/<slug>
"""
import json, re, sys
from pathlib import Path
from scipy.stats import fisher_exact, binomtest
from endcut import CONDS, DATA, end_group, is_end

out = Path(sys.argv[1])
res, failed = {}, {}
for c in CONDS:
    t = (out / f"{c}.txt").read_text(encoding="utf-8")
    res[c], failed[c] = {}, set()
    for m in re.finditer(r"Prediction for (\d+)\.json:(.*?)(?=Prediction for \d+\.json:|\Z)", t, re.S):
        i = int(m.group(1))
        if "Failed to get prediction." in m.group(2):
            failed[c].add(i)
            continue
        a = re.search(r"Agent Name\W*?[:：][\s*_`]*([A-Za-z][\w\-]*)", m.group(2))
        res[c][i] = a.group(1) if a else None

gold = {i: json.loads((DATA / f"{i}.json").read_text(encoding="utf-8")) for i in range(1, 59)}
for c in CONDS:
    lost = set(gold) - set(res[c]) - failed[c]
    if lost:
        sys.exit(f"{c}: logs absent from output: {sorted(lost)}")

missing = sorted(set().union(*failed.values()))
for i in missing:
    print(f"excluded log {i}: failed in {[c for c in CONDS if i in failed[c]]}, "
          f"end group {end_group(gold[i]['history'])}, gold agent {gold[i]['mistake_agent']}")

keep = [i for i in gold if i not in missing]
removed_gold = {i for i, d in gold.items()
                if is_end(d["history"][-1]) and int(d["mistake_step"]) == len(d["history"]) - 1}

def line(c, ids, pred):
    tab = [[0, 0], [0, 0]]
    for i in ids:
        tab[end_group(gold[i]["history"]) == "no_agent"][pred[i] != "WebSurfer"] += 1
    return (f"{c:6s} WebSurfer predicted: other {tab[0][0]}/{sum(tab[0])}  no_agent {tab[1][0]}/{sum(tab[1])}"
            f"  Fisher p={fisher_exact(tab).pvalue:.4f}")

for label, ids in ((f"all kept", keep), ("without gold-removed", [i for i in keep if i not in removed_gold])):
    print("--", label, len(ids))
    for c in CONDS:
        acc = sum(res[c][i] == gold[i]["mistake_agent"] for i in ids)
        print(f"{line(c, ids, res[c])}  agent accuracy {acc}/{len(ids)}"
              f"  unparsed {sum(res[c][i] is None for i in ids)}")

for c in ("rerun", "cut"):
    up = sum(res[c][i] == "WebSurfer" and res["full"][i] != "WebSurfer" for i in keep)
    dn = sum(res[c][i] != "WebSurfer" and res["full"][i] == "WebSurfer" for i in keep)
    p = binomtest(up, up + dn).pvalue if up + dn else 1.0
    print(f"full -> {c}: gained WebSurfer {up}, lost {dn}, p={p:.3f}, "
          f"agent changed {sum(res[c][i] != res['full'][i] for i in keep)}/{len(keep)}")

if missing:
    print("-- sensitivity, all 58, failed replies filled in")
    for fill in ("WebSurfer", "Other"):
        for c in CONDS:
            if failed[c]:
                pred = {**res[c], **{i: fill for i in failed[c]}}
                print(f"as {fill:9s} {line(c, list(gold), pred)}")
