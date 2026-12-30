import json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from perturb import PATTERNS
d = sys.argv[1]; man = json.load(open(os.path.join(d, "manifest.json")))
bad = {"len": 0, "leftover_names": 0, "label_step_changed": 0, "speaker_match_changed": 0, "content_other_than_name": 0}
match = 0
for f, info in man.items():
    o, n, k = (json.load(open(os.path.join(d, c, f))) for c in ("orig", "neutral", "clone"))
    s = info["step"]
    bad["len"] += not len(o["history"]) == len(n["history"]) == len(k["history"])
    bad["leftover_names"] += any(p.search(m["role"] + m["content"]) for m in n["history"] for p in PATTERNS.values())
    bad["label_step_changed"] += o["history"][s] != k["history"][s] and s != 1
    a = o["history"][s]["role"].startswith(o["mistake_agent"]); b = n["history"][s]["role"].startswith(n["mistake_agent"])
    bad["speaker_match_changed"] += a != b
    match += a
    for i, (x, y) in enumerate(zip(o["history"], k["history"])):
        if i != 1 and x["content"] != y["content"].replace(info["clone_name"], "WebSurfer"):
            if not PATTERNS["WebSurfer"].search(x["content"]):
                bad["content_other_than_name"] += 1
print(bad, "speaker==label:", match, "/", len(man))
