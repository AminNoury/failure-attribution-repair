"""Score predictions of the identity experiment.
usage: python score.py manifest.json orig=a.log rerun=b.log neutral=c.log clone=d.log"""
import json, re, sys, math

CANON = {n.lower(): n for n in ("Orchestrator", "WebSurfer", "WebNavigator", "FileSurfer",
                                "ComputerTerminal", "Assistant", "human")}
NAMES = re.compile(r"(?i)agent[ _-]?[A-E]\b|orchestrator|web[ _-]?surfer|web[ _-]?navigator|"
                   r"file[ _-]?surfer|computer[ _-]?terminal|assistant|human")

def parse(path):
    text = open(path, encoding="utf-8").read()
    parts = re.split(r"Prediction for (\d+\.json):", text)
    out = {}
    for f, body in zip(parts[1::2], parts[2::2]):
        a = re.search(r"Agent Name[^:\n]*:(.*)", body)
        s = re.search(r"Step Number\D{0,20}?(\d+)", body)
        hit = NAMES.search(a.group(1)) if a else None
        name = None
        if hit:
            name = hit.group(0)
            letter = re.fullmatch(r"(?i)agent[ _-]?([A-E])", name)
            name = f"Agent-{letter.group(1).upper()}" if letter else CANON[re.sub(r"[ _-]", "", name.lower())]
        out[f] = (name, int(s.group(1)) if s else None)
    return out

def back(name, cond, info):
    if name is None:
        return None
    if cond == "neutral":
        return info["neutral_back"].get(name, name)
    if cond == "clone" and name == info["clone_name"]:
        return "WebSurfer"
    return name

def sign_test(x, y):
    n = x + y
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(x, y) + 1)) / 2 ** n)

def main(manifest, *pairs):
    man = json.load(open(manifest))
    runs = {c: parse(p) for c, p in (a.split("=", 1) for a in pairs)}
    ids = sorted(set(man).intersection(*[set(r) for r in runs.values()]), key=lambda f: int(f[:-5]))
    print("logs present in every run:", len(ids), "of", len(man))
    for c, r in runs.items():
        ag = {f: back(r[f][0], c, man[f]) for f in ids}
        print(f"{c:8s} agent {sum(ag[f] == man[f]['gold'] for f in ids)}/{len(ids)}"
              f"  step {sum(r[f][1] == man[f]['step'] for f in ids)}/{len(ids)}"
              f"  unparsed {sum(r[f][0] is None for f in ids)}"
              + (f"  picked clone name {sum(r[f][0] == man[f]['clone_name'] for f in ids)}" if c == "clone" else ""))
    if "orig" in runs and "rerun" in runs:
        for c in ("neutral", "clone"):
            if c not in runs:
                continue
            use = [f for f in ids if c != "clone" or man[f]["clone_steps"]]
            ch = lambda cond, f: back(runs[cond][f][0], cond, man[f]) != runs["orig"][f][0]
            noise = [ch("rerun", f) for f in use]
            eff = [ch(c, f) for f in use]
            x = sum(e and not n for e, n in zip(eff, noise))
            y = sum(n and not e for e, n in zip(eff, noise))
            print(f"{c}: agent changed {sum(eff)}/{len(use)} vs rerun {sum(noise)}/{len(use)}"
                  f"  discordant {x}:{y}  exact p={sign_test(x, y):.3g}  (threshold 0.025)")

if __name__ == "__main__":
    main(*sys.argv[1:])
