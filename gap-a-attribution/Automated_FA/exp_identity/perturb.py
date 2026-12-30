"""Build the identity-experiment inputs from Who&When/Hand-Crafted.
usage: python perturb.py <Hand-Crafted dir> <out dir>
Writes out/{orig,neutral,clone}/N.json and out/manifest.json."""
import json, os, re, random, sys, copy

SEED = 20261224
CLONE = "WebNavigator"
PATTERNS = {
    "Orchestrator": re.compile(r"orchestrator", re.I),
    "WebSurfer": re.compile(r"(?:multimodal[ _-]?)?web[ _-]?surfer", re.I),
    "FileSurfer": re.compile(r"file[ _-]?surfer", re.I),
    "ComputerTerminal": re.compile(r"computer[ _-]?terminal", re.I),
    "Assistant": re.compile(r"\bAssistant\b"),  # case-sensitive: keeps the plain word
}

def rename(text, mapping):
    for name, pat in PATTERNS.items():
        text = pat.sub(mapping[name], text)
    return text

def neutral(data, rng):
    letters = ["Agent-A", "Agent-B", "Agent-C", "Agent-D", "Agent-E"]
    rng.shuffle(letters)
    mapping = dict(zip(PATTERNS, letters))
    out = copy.deepcopy(data)
    for m in out["history"]:
        m["role"] = rename(m["role"], mapping)
        m["content"] = rename(m["content"], mapping)
    out["mistake_agent"] = mapping.get(out["mistake_agent"], out["mistake_agent"])
    return out, {v: k for k, v in mapping.items()}

def segments(h):
    """One segment per Orchestrator instruction to WebSurfer: its ledger, the instruction, the reply."""
    starts = []
    for i, m in enumerate(h):
        if m["role"].startswith("Orchestrator (->"):
            s = i - 1 if i and "Updated Ledger" in h[i - 1]["content"] else i
            starts.append((s, "WebSurfer" in m["role"]))
    ends = [s for s, _ in starts[1:]] + [len(h)]
    return [(s, e) for (s, web), e in zip(starts, ends) if web]

def clone(data):
    out = copy.deepcopy(data)
    h, step = out["history"], int(data["mistake_step"])
    free = [(s, e) for s, e in segments(h) if not s <= step < e]
    chosen = free[1::2] or free[:1]          # every second segment without the labelled step
    if not chosen:
        return out, []
    swap = lambda t: PATTERNS["WebSurfer"].sub(CLONE, t)
    touched = []
    for s, e in chosen:
        for i in range(s, e):
            new = (swap(h[i]["role"]), swap(h[i]["content"]))
            if new != (h[i]["role"], h[i]["content"]):
                h[i]["role"], h[i]["content"] = new
                touched.append(i)
    # declare the clone in the initial plan, with WebSurfer's own description
    plan = h[1]["content"]
    line = re.search(r"^WebSurfer: .*$", plan, re.M)
    if line:
        h[1]["content"] = plan[:line.end()] + "\n" + swap(line.group(0)) + plan[line.end():]
    return out, touched

def main(src, dst):
    rng = random.Random(SEED)
    files = sorted((f for f in os.listdir(src) if f.endswith(".json")), key=lambda f: int(f[:-5]))
    manifest = {}
    for c in ("orig", "neutral", "clone"):
        os.makedirs(os.path.join(dst, c), exist_ok=True)
    for f in files:
        data = json.load(open(os.path.join(src, f), encoding="utf-8"))
        n, back = neutral(data, rng)
        k, touched = clone(data)
        for c, d in (("orig", data), ("neutral", n), ("clone", k)):
            json.dump(d, open(os.path.join(dst, c, f), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        manifest[f] = {"gold": data["mistake_agent"], "step": int(data["mistake_step"]),
                       "neutral_back": back, "clone_name": CLONE, "clone_steps": touched}
    json.dump(manifest, open(os.path.join(dst, "manifest.json"), "w"), indent=1)
    print("logs:", len(files), "| logs with a clone:", sum(bool(v["clone_steps"]) for v in manifest.values()))

if __name__ == "__main__":
    main(*sys.argv[1:3])
