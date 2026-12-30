#!/usr/bin/env python3
"""Reproduce the failure-attribution data tables. Put in Automated_FA/ and run: python data_tables.py
Needs numpy and scipy. No API calls. Reads the logs, the content-filter CSV and saved outputs/.
Task source is inferred from the ID format: 64-hex = AssistantBench (ID prefixes
checked on the dataset page), UUID = GAIA (not verified).
"""
import collections, contextlib, csv, io, json, math, os, random, re

os.chdir(os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy import optimize, stats

from evaluate import read_predictions

IDS = range(1, 59)
LOGS = {}
for n in IDS:
    with open(f"../Who&When/Hand-Crafted/{n}.json", encoding="utf-8") as f:
        LOGS[n] = json.load(f)
with open("hand_crafted_content_filter_scan.csv", encoding="utf-8-sig") as f:
    CF = {int(r["file"]) for r in csv.DictReader(f) if r["harness_exc"] == "BadRequestError"}
assert len(CF) == 25, len(CF)

def out(model, suffix=""):
    return f"outputs/all_at_once_{model}_handcrafted{suffix}.txt"

def end_state(n):
    if n in CF:
        return "content_filter"
    if n == 17:  # APIConnectionError traceback
        return "connection"
    last = LOGS[n]["history"][-1]["content"]
    for name, pattern in (("max_rounds", r"(?i)max(imum)? rounds"),
                          ("max_time", r"(?i)max(imum)? time"),
                          ("no_agent", r"No agent selected")):
        if re.search(pattern, last):
            return name
    return "other"

def agents(path):
    """Agent name from raw text, even when the step number cannot be parsed."""
    with open(path, encoding="utf-8") as f:
        blocks = re.findall(r"Prediction for (\d+)\.json:(.*?)(?=Prediction for|\Z)", f.read(), re.S)
    found = {}
    for n, text in blocks:
        m = re.search(r"Agent Name:[\s*]*(\w+)", text)
        found[int(n)] = m[1] if m else None
    return found

def steps(path):
    with contextlib.redirect_stdout(io.StringIO()):
        return {int(k[:-5]): v["predicted_step"] for k, v in read_predictions(path).items()}

def mcnemar(a, b):
    n = a + b
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(a, b) + 1)) / 2 ** n) if n else 1.0

def fisher(a, b, c, d):
    r, s, k = a + b, c + d, a + c
    p = lambda x: math.comb(r, x) * math.comb(s, k - x) / math.comb(r + s, k)
    return min(1.0, sum(p(x) for x in range(max(0, k - s), min(r, k) + 1) if p(x) <= p(a) * (1 + 1e-9)))

def compare(x, y, ids):
    up = sum(x[n] and not y[n] for n in ids)
    down = sum(y[n] and not x[n] for n in ids)
    diff = [int(x[n]) - int(y[n]) for n in ids]
    rng = random.Random(0)
    boot = sorted(100 * sum(rng.choices(diff, k=len(diff))) / len(diff) for _ in range(20000))
    return (f"{sum(x[n] for n in ids):2d} vs {sum(y[n] for n in ids):2d}  +{up} -{down}  "
            f"p={mcnemar(up, down):.3g}  95% CI [{boot[500]:.1f}, {boot[19499]:.1f}]")

END = {n: end_state(n) for n in IDS}
SRC = {n: "GAIA?" if "-" in LOGS[n]["question_ID"] else "AssistantBench" for n in IDS}
WS = {n: LOGS[n]["mistake_agent"] == "WebSurfer" for n in IDS}

def end_states():
    print("== end state (all 58):", dict(collections.Counter(END.values())))
    num = den = observed = 0
    dist = {0: 1.0}
    for src in ("AssistantBench", "GAIA?"):
        ids = [n for n in IDS if SRC[n] == src]
        ab = [n for n in ids if END[n] != "no_agent"]
        no = [n for n in ids if END[n] == "no_agent"]
        a, c = sum(WS[n] for n in ab), sum(WS[n] for n in no)
        b, d = len(ab) - a, len(no) - c
        print(f"{src} (N={len(ids)}, cf={len(CF & set(ids))}): WebSurfer label abnormal {a}/{a+b}, "
              f"no_agent {c}/{c+d}, Fisher p={fisher(a, b, c, d):.3g}")
        total = len(ids)
        num += a * d / total
        den += b * c / total
        observed += a
        r, s, k = a + b, c + d, a + c
        new = collections.defaultdict(float)
        for t, p in dist.items():
            for x in range(max(0, k - s), min(r, k) + 1):
                new[t + x] += p * math.comb(r, x) * math.comb(s, k - x) / math.comb(total, k)
        dist = new
    print(f"Mantel-Haenszel OR={num/den:.1f}, exact stratified one-sided p="
          f"{sum(p for t, p in dist.items() if t >= observed):.3g}")

def models():
    ok = {}
    for name, model in (("3.5", "gemini-3.5-flash-lite"), ("3.1", "gemini-3.1-flash-lite")):
        pred = agents(out(model))
        ok[name] = {n: pred.get(n) == LOGS[n]["mistake_agent"] for n in IDS}
        step = steps(out(model))
        print(f"\n== {name}: step correct {sum(step.get(n) == str(LOGS[n]['mistake_step']) for n in IDS)}/58, "
              f"predicted agents {dict(collections.Counter(pred.values()))}")
    subsets = {"all": list(IDS), "no_cf": [n for n in IDS if n not in CF], "cf": sorted(CF),
               "AssistantBench": [n for n in IDS if SRC[n] == "AssistantBench"],
               "GAIA?": [n for n in IDS if SRC[n] == "GAIA?"]}
    for title, ids in subsets.items():
        print(f"\n== agent accuracy: {title} (N={len(ids)})")
        for x, y in (("3.5", "WS"), ("3.1", "WS"), ("3.1", "3.5")):
            print(f"  {x} vs {y:3s}: {compare(ok[x], {**ok, 'WS': WS}[y], ids)}")

def label_checks():
    """Label consistency and speaker heuristics (from chk.py and lastspk.py)."""
    base = lambda role: re.match(r"\w+", role).group(0)
    mismatch, last, most = [], {}, {}
    for n in IDS:
        h, label = LOGS[n]["history"], LOGS[n]["mistake_agent"]
        if base(h[int(LOGS[n]["mistake_step"])]["role"]) != label:
            mismatch.append(n)
        workers = [base(m["role"]) for m in h]
        workers = [w for w in workers if w not in ("Orchestrator", "human")] or ["Orchestrator"]
        last[n] = workers[-1] == label
        most[n] = collections.Counter(workers).most_common(1)[0][0] == label
    print(f"\n== speaker at mistake_step differs from label: {len(mismatch)}/58, logs {mismatch}")
    keep = [n for n in IDS if n not in CF]
    print(f"always-WebSurfer: all {sum(WS.values())}/58={sum(WS.values())/58:.1%}, "
          f"without cf25 {sum(WS[n] for n in keep)}/{len(keep)}={sum(WS[n] for n in keep)/len(keep):.1%}")
    for name, pred in (("last worker speaker", last), ("most frequent worker", most)):
        print(f"  {name} vs WS: {compare(pred, WS, list(IDS))}")

def length_control():
    """Log length control and end-state predictor (from strat.py, inputrestr.py, srcctl.py)."""
    y = np.array([float(WS[n]) for n in IDS])
    abn = np.array([float(END[n] != "no_agent") for n in IDS])
    length = np.array([len(LOGS[n]["history"]) for n in IDS])
    src = np.array([float(SRC[n] == "AssistantBench") for n in IDS])
    one, loglen = np.ones(58), np.log(length)

    def fit(*columns):
        x = np.column_stack(columns)
        nll = lambda b: np.sum(np.logaddexp(0, x @ b) - y * (x @ b))
        r = optimize.minimize(nll, np.zeros(x.shape[1]), method="BFGS")
        return r.x, r.fun

    def lr_p(small, big):
        return stats.chi2.sf(2 * (small - big), 1)

    print(f"\n== length: median abnormal {np.median(length[abn == 1]):.0f}, "
          f"no_agent {np.median(length[abn == 0]):.0f}, Mann-Whitney p="
          f"{stats.mannwhitneyu(length[abn == 1], length[abn == 0]).pvalue:.3g}")
    f0, (b_a, f_a), f_l = fit(one)[1], fit(one, abn), fit(one, loglen)[1]
    b_al, f_al = fit(one, abn, loglen)
    print(f"logistic: abnormal OR={np.exp(b_a[1]):.1f} (LR p={lr_p(f0, f_a):.2g}); with log length "
          f"OR={np.exp(b_al[1]):.1f} (LR p={lr_p(f_l, f_al):.2g}); length given abnormal p={lr_p(f_a, f_al):.2f}")
    f_sl = fit(one, src, loglen)[1]
    b_f, f_f = fit(one, abn, src, loglen)
    print(f"logistic with source and log length: abnormal OR={np.exp(b_f[1]):.1f} (LR p={lr_p(f_sl, f_f):.2g})")

    bins = np.digitize(length, np.quantile(length, [1 / 3, 2 / 3]))
    num = den = 0
    for b in range(3):
        m = bins == b
        a, c = m & (abn == 1), m & (abn == 0)
        print(f"  length tertile {b+1} ({length[m].min()}-{length[m].max()}): WebSurfer abnormal "
              f"{int(y[a].sum())}/{a.sum()}, no_agent {int(y[c].sum())}/{c.sum()}")
        num += y[a].sum() * (c.sum() - y[c].sum()) / m.sum()
        den += (a.sum() - y[a].sum()) * y[c].sum() / m.sum()

    def statistic(v):
        total = 0
        for b in range(3):
            a, c = (bins == b) & (abn == 1), (bins == b) & (abn == 0)
            total += a.sum() * c.sum() / (a.sum() + c.sum()) * (v[a].mean() - v[c].mean())
        return total

    rng, observed, hits = np.random.default_rng(1), statistic(y), 0
    for _ in range(20000):
        perm = y.copy()
        for b in range(3):
            m = np.where(bins == b)[0]
            perm[m] = rng.permutation(y[m])
        hits += statistic(perm) >= observed
    print(f"length-stratified MH OR={num/den:.1f}, permutation one-sided p={(hits+1)/20001:.2g}")
    for name, states in (("crash (filter+connection)", ("content_filter", "connection")),
                         ("budget (rounds+time)", ("max_rounds", "max_time"))):
        a = [WS[n] for n in IDS if END[n] in states]
        c = [WS[n] for n in IDS if END[n] == "no_agent"]
        print(f"  {name} vs no_agent: {sum(a)}/{len(a)} vs {sum(c)}/{len(c)}, "
              f"Fisher p={fisher(sum(a), len(a)-sum(a), sum(c), len(c)-sum(c)):.2g}")

    # leave-one-out majority label per end state, against always-WebSurfer
    labels = [LOGS[n]["mistake_agent"] for n in IDS]
    for name, key in (("6 end states, primary", [END[n] for n in IDS]), ("2 classes, post-hoc", list(abn))):
        ok = []
        for j in range(58):
            same = [labels[k] for k in range(58) if k != j and key[k] == key[j]]
            same = same or [labels[k] for k in range(58) if k != j]
            ok.append(collections.Counter(same).most_common(1)[0][0] == labels[j])
        ok, ws = np.array(ok), y == 1
        up, down = int((ok & ~ws).sum()), int((~ok & ws).sum())
        rng = np.random.default_rng(0)
        boot = []
        for _ in range(5000):
            i = rng.integers(0, 58, 58)
            boot.append(ok[i].mean() - ws[i].mean())
        lo, hi = np.percentile(boot, [2.5, 97.5]) * 100
        print(f"LOO predictor ({name}): {ok.sum()}/58={ok.mean():.1%}, +{up} -{down}, "
              f"p={mcnemar(up, down):.3g}, 95% CI [{lo:.1f}, {hi:.1f}]")

# Extra methods compared with the constant baseline; add step_by_step here if it is run.
METHODS = {"binary_search 3.5": "outputs/binary_search_gemini-3.5-flash-lite_handcrafted.txt"}

def other_methods():
    for name, path in METHODS.items():
        pred, step = agents(path), steps(path)
        ok = {n: pred.get(n) == LOGS[n]["mistake_agent"] for n in IDS}
        print(f"\n== {name}: step correct {sum(step.get(n) == str(LOGS[n]['mistake_step']) for n in IDS)}/58, "
              f"predicted agents {dict(collections.Counter(pred.values()))}")
        for title, ids in (("all", list(IDS)), ("no_cf", [n for n in IDS if n not in CF]), ("cf", sorted(CF))):
            print(f"  {title:5s} (N={len(ids)}) vs WS: {compare(ok, WS, ids)}")
        with open(path, encoding="utf-8") as f:
            replies = re.findall(r"LLM Prediction for segment (\d+-\d+): (.*?)"
                                 r"(?=\nAnalyzing step|\n\nPrediction for|\nAPI call|\Z)", f.read(), re.S)
        flipped = [seg for seg, text in replies
                   if "upper half" in text.lower() and text.lower().rfind("lower half") > text.lower().rfind("upper half")]
        print(f"  replies {len(replies)}; last mention 'lower half' but parsed as upper: {len(flipped)} {flipped}")

def crash_position():
    """Where the label points relative to the content-filter message (the last one)."""
    gap = {n: len(LOGS[n]["history"]) - 1 - int(LOGS[n]["mistake_step"]) for n in CF}
    same_agent = sum(re.match(r"\w+", LOGS[n]["history"][-1]["role"]).group(0) == LOGS[n]["mistake_agent"] for n in CF)
    print(f"\n== cf25: label step is the crash message {sum(g == 0 for g in gap.values())}/25 "
          f"(others at least {min(g for g in gap.values() if g)} steps earlier); "
          f"label agent is the crash-message agent {same_agent}/25")

def websurfer_share_control():
    """Stratify by the share of all messages whose role starts with WebSurfer (tertiles)."""
    share = np.array([sum(m["role"].startswith("WebSurfer") for m in LOGS[n]["history"]) / len(LOGS[n]["history"])
                      for n in IDS])
    bins = np.digitize(share, np.quantile(share, [1 / 3, 2 / 3]))
    num = den = 0
    for b in range(3):
        ids = [n for n in IDS if bins[n - 1] == b]
        ab = [WS[n] for n in ids if END[n] != "no_agent"]
        no = [WS[n] for n in ids if END[n] == "no_agent"]
        print(f"  WebSurfer-share tertile {b+1}: abnormal {sum(ab)}/{len(ab)}, no_agent {sum(no)}/{len(no)}")
        num += sum(ab) * (len(no) - sum(no)) / len(ids)
        den += (len(ab) - sum(ab)) * sum(no) / len(ids)
    print(f"share-stratified MH OR={num/den:.1f} (post-hoc control)")

def ablation():
    base = "gemini-3.5-flash-lite"
    pred = {"original": agents(out(base))}
    for arm in ("nocrash", "rerun", "noanswer"):
        pred[arm] = agents(out(base, f"_abl_{arm}"))
    print("\n== ablation, raw agent name (post-hoc measure)")
    for x, y in (("original", "nocrash"), ("original", "rerun"), ("rerun", "nocrash"), ("original", "noanswer")):
        ids = sorted(pred[y] if y == "noanswer" else pred["nocrash"])
        okx, oky = ({n: pred[a].get(n) == LOGS[n]["mistake_agent"] for n in ids} for a in (x, y))
        changed = sum(pred[x].get(n) != pred[y].get(n) for n in ids)
        print(f"  {y:8s} vs {x:8s} (N={len(ids)}): {compare(oky, okx, ids)}  changed={changed}")

if __name__ == "__main__":
    end_states()
    label_checks()
    length_control()
    websurfer_share_control()
    crash_position()
    models()
    other_methods()
    ablation()
