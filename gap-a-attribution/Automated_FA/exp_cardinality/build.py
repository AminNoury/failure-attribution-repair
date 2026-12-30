"""Build cardinality-pilot conditions from Who&When Hand-Crafted. No API calls.
usage: python build.py "../../Who&When/Hand-Crafted" """
import copy, json, random, re, sys
from pathlib import Path

SEED = 20261224
ORIGINAL = ["Orchestrator", "WebSurfer", "Assistant", "FileSurfer", "ComputerTerminal"]
# record-keeping roles on purpose: none of them has a duty to catch errors
ADDED = {
 "Planner":    ("Keeps a note of the current plan.", 'Plan note: the latest item is from {src}: "{q}". I am keeping the current plan on file.'),
 "Summarizer": ("Keeps short excerpts of messages.", 'Excerpt of the last message from {src}: "{q}". Saved for the final summary.'),
 "Indexer":    ("Indexes messages by sender.",       'Indexed the last message from {src}, beginning "{q}".'),
 "Recorder":   ("Records the conversation history.", 'Recorded the entry from {src}: "{q}".'),
 "Scheduler":  ("Tracks the order of turns.",        'Turn tracking: {src} has just finished a turn ("{q}"). The queue is updated.'),
 "Formatter":  ("Keeps notes in a uniform layout.",  'Added the message from {src} to the notes layout: "{q}".'),
 "Archivist":  ("Archives intermediate material.",   'Archived the material from {src} that starts with "{q}".'),
}
ALL = ORIGINAL + list(ADDED)

def base_name(role):
    return role.split(" (")[0]

def rename(history, mapping):
    pat = re.compile(r"\b(" + "|".join(mapping) + r")\b")   # case-sensitive
    for m in history:
        for k in ("role", "content"):
            m[k] = pat.sub(lambda x: mapping[x.group(1)], m[k])

def add_team_lines(history):
    lines = "".join(f"{n}: {d}\n" for n, (d, _) in ADDED.items())
    for m in history:
        c = m["content"]
        i = c.find("\nComputerTerminal: ")
        if "we have assembled the following team" in c and i >= 0:
            j = c.find("\n", i + 1)
            j = len(c) if j < 0 else j
            m["content"] = c[:j] + "\n" + lines.rstrip("\n") + c[j:]
            return True
    return False

def insert(data, rng, as_pad):
    """Add one message per new agent after random worker replies (same places for pad)."""
    d = copy.deepcopy(data)
    h = d["history"]
    workers = [i for i, m in enumerate(h) if base_name(m["role"]) not in ("human", "Orchestrator")]
    if not workers:
        workers = list(range(2, len(h)))
    names = list(ADDED)
    rng.shuffle(names)
    pool = workers[:]
    rng.shuffle(pool)
    while len(pool) < len(names):
        pool.append(rng.choice(workers))
    plan = sorted(zip(pool[:len(names)], names))
    gold = int(d["mistake_step"])
    new, new_gold, added_idx = [], None, []
    for i, m in enumerate(h):
        if i == gold:
            new_gold = len(new)
        new.append(m)
        for pos, n in plan:
            if pos == i:
                src = base_name(m["role"])
                q = " ".join(m["content"].split())[:90]
                added_idx.append(len(new))
                new.append({"role": "Orchestrator (thought)" if as_pad else n,
                            "content": ADDED[n][1].format(src=src, q=q)})
    d["history"], d["mistake_step"] = new, str(new_gold)
    return d, added_idx

def main(src):
    out = Path(__file__).parent / "data"
    manifest = {}
    for i in range(1, 59):
        data = json.loads((Path(src) / f"{i}.json").read_text(encoding="utf-8"))
        add, idx = insert(data, random.Random(SEED * 1000 + i), as_pad=False)
        pad, _ = insert(data, random.Random(SEED * 1000 + i), as_pad=True)
        team_ok = add_team_lines(add["history"])
        conds = {"base": copy.deepcopy(data), "pad": pad, "add_named": add}
        ids = [f"Agent-{k}" for k in range(1, 13)]
        random.Random(SEED * 7 + i).shuffle(ids)
        mapping = dict(zip(ALL, ids))
        for new, old in (("base_neutral", "base"), ("add_neutral", "add_named")):
            d = copy.deepcopy(conds[old])
            rename(d["history"], mapping)
            conds[new] = d
        for name, d in conds.items():
            p = out / name
            p.mkdir(parents=True, exist_ok=True)
            (p / f"{i}.json").write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
        manifest[i] = {"inverse": {v: k for k, v in mapping.items()}, "added_idx": idx,
                       "team_ok": team_ok,
                       "gold_step": {n: d["mistake_step"] for n, d in conds.items()}}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print("built 58 logs x 5 conditions; team list extended in",
          sum(v["team_ok"] for v in manifest.values()), "logs")

if __name__ == "__main__":
    main(sys.argv[1])
