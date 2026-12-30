"""usage: python score.py   (needs scipy)"""
import json, re
from pathlib import Path
from scipy.stats import binomtest
from build import ADDED
HERE = Path(__file__).parent
man = json.loads((HERE / "data" / "manifest.json").read_text(encoding="utf-8"))
CONDS = ["base", "rerun", "pad", "add_named", "base_neutral", "add_neutral"]
res = {}
for c in CONDS:
    t = (HERE / "outputs" / f"{c}.txt").read_text(encoding="utf-8")
    res[c] = {}
    for m in re.finditer(r"Prediction for (\d+)\.json:(.*?)(?=Prediction for \d+\.json:|\Z)", t, re.S):
        i, b = m.group(1), m.group(2)
        a = re.search(r"Agent Name\W*?[:：][\s*_`]*([A-Za-z][\w\-]*)", b)
        s = re.search(r"Step Number\W*?[:：][\s*_`]*(\d+)", b)
        a = a.group(1) if a else None
        if c.endswith("neutral") and a:
            a = man[i]["inverse"].get(a, a)
        gold = json.loads((HERE / "data" / "base" / f"{i}.json").read_text(encoding="utf-8"))["mistake_agent"]
        g_step = man[i]["gold_step"]["base" if c == "rerun" else c]
        res[c][i] = dict(agent=a, ok=a == gold, step=bool(s) and s.group(1) == g_step,
                         failed="Failed to get prediction." in b)
for c in CONDS:
    r = res[c].values()
    print(f"{c:13s} n={len(res[c])} failed={sum(x['failed'] for x in r)} "
          f"unparsed={sum(x['agent'] is None for x in r)} agent={sum(x['ok'] for x in r)} "
          f"step={sum(x['step'] for x in r)} chose_added={sum(x['agent'] in ADDED for x in r)}")
def paired(a, b):
    ids = res[a].keys() & res[b].keys()
    up = sum(res[a][i]["ok"] and not res[b][i]["ok"] for i in ids)
    dn = sum(res[b][i]["ok"] and not res[a][i]["ok"] for i in ids)
    p = binomtest(up, up + dn).pvalue if up + dn else 1.0
    ch = sum(res[a][i]["agent"] != res[b][i]["agent"] for i in ids)
    print(f"{a} vs {b}: only-{a}-correct={up} only-{b}-correct={dn} p={p:.3f} changed={ch}/{len(ids)}")
print("-- primary (alpha=0.025 each)")
paired("add_named", "pad"); paired("add_neutral", "base_neutral")
print("-- descriptive")
paired("rerun", "base"); paired("pad", "base"); paired("base_neutral", "base")
