"""Sanity checks on the built data. usage: python check.py "../../Who&When/Hand-Crafted" """
import json, re, sys
from pathlib import Path
from build import ORIGINAL, ADDED
D = Path(__file__).parent / "data"
man = json.loads((D / "manifest.json").read_text(encoding="utf-8"))
bad = []
for i in range(1, 59):
    load = lambda p: json.loads(p.read_text(encoding="utf-8"))
    src = load(Path(sys.argv[1]) / f"{i}.json")
    c = {n: load(D / n / f"{i}.json") for n in ("base", "pad", "add_named", "base_neutral", "add_neutral")}
    n0 = len(src["history"])
    idx = set(man[str(i)]["added_idx"])
    if c["base"] != src: bad.append((i, "base changed"))
    for n in ("pad", "add_named", "add_neutral"):
        if len(c[n]["history"]) != n0 + len(ADDED): bad.append((i, n, "length"))
    kept = [m for k, m in enumerate(c["pad"]["history"]) if k not in idx]
    if kept != src["history"]: bad.append((i, "pad altered original messages"))
    g = src["history"][int(src["mistake_step"])]
    for n in ("pad", "add_named"):
        h = c[n]["history"][int(c[n]["mistake_step"])]
        if h["role"] != g["role"]: bad.append((i, n, "gold step moved wrongly"))
    for n in ("base_neutral", "add_neutral"):
        text = " ".join(m["role"] + " " + m["content"] for m in c[n]["history"])
        left = [a for a in ORIGINAL if re.search(rf"\b{a}\b", text)]
        if left: bad.append((i, n, left))
    if not man[str(i)]["team_ok"]: bad.append((i, "team list not found"))
print("OK" if not bad else bad)
