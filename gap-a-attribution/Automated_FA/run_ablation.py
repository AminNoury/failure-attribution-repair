#!/usr/bin/env python3
"""all_at_once ablations. Put in Automated_FA/. Original code and logs are not modified.
  python run_ablation.py --dry-run   # no API calls
  python run_ablation.py             # <=108 calls; safe to re-run (cached)
  python run_ablation.py --report    # only the comparison
Arms: nocrash  (25 filtered logs, crash text cut from the last message)
      rerun    (same 25 unchanged, fresh cache: measures model noise)
      noanswer (58 logs, the ground-truth answer line removed from the prompt)
"""
import os, sys, re, csv, io, json, math, shutil, hashlib, tempfile, contextlib, argparse
from types import SimpleNamespace

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ".")
from Lib.utils import all_at_once
from evaluate import read_predictions

MODEL, MAXTOK = "gemini-3.5-flash-lite", 1024
DATA = "../Who&When/Hand-Crafted"
BASE = f"outputs/all_at_once_{MODEL}_handcrafted"
SENT = "__NO_ANSWER__"
ARMS = ("nocrash", "rerun", "noanswer")
CRASH = re.compile(r"Error processing publish message")
LEFT = re.compile(r"BadRequestError|content_filter|content management policy")

cf = sorted(int(r["file"]) for r in csv.DictReader(
    open("hand_crafted_content_filter_scan.csv", encoding="utf-8-sig"))
    if r["harness_exc"] == "BadRequestError")

def load(n):
    with open(f"{DATA}/{n}.json", encoding="utf-8") as f:
        return json.load(f)

def make_dir(arm, root):
    d = os.path.join(root, arm)
    os.makedirs(d)
    for n in (range(1, 59) if arm in ("noanswer", "original") else cf):
        x = load(n)
        if arm == "nocrash":
            last = x["history"][-1]
            m = CRASH.search(last["content"])
            assert m, f"{n}.json: crash marker not found"
            last["content"] = last["content"][:m.start()]
            assert not any(LEFT.search(h["content"]) for h in x["history"]), f"{n}.json: filter text left"
        if arm == "noanswer":
            x["ground_truth"] = SENT
        with open(f"{d}/{n}.json", "w", encoding="utf-8") as f:
            json.dump(x, f, ensure_ascii=False)
    return d

def wrap(create):
    """Remove the whole answer line in the noanswer arm."""
    def f(**kw):
        msgs = [dict(m, content=m["content"].replace(f"The Answer for the problem is: {SENT}\n", ""))
                for m in kw["messages"]]
        if any(SENT in m["content"] for m in msgs):
            sys.exit("answer line was not removed")
        kw["messages"] = msgs
        return create(**kw)
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=f)))

def dry_run(root):
    for arm in ("original",) + ARMS:
        calls = []
        def fake(model, messages, max_tokens, temperature=0):
            key = hashlib.sha256(json.dumps(["gemini", model, messages, max_tokens, temperature],
                                 sort_keys=True, ensure_ascii=False).encode()).hexdigest()
            calls.append((os.path.exists(f".cache/llm/gemini_{key}.json"),
                          "The Answer for the problem is" in messages[1]["content"]))
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="x"))])
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            all_at_once(wrap(fake), make_dir(arm, root), True, MODEL, MAXTOK)
        print(f"{arm:9s} prompts={len(calls)} identical_to_cached_run={sum(c for c, _ in calls)} "
              f"with_answer_line={sum(a for _, a in calls)}")

def run(root):
    from Lib.llm_clients import build_client
    for arm in ARMS:
        os.environ["CLG_CACHE_DIR"] = ".cache/rerun" if arm == "rerun" else ".cache/llm"
        client = wrap(build_client("gemini", MODEL, []).chat.completions.create)
        print(f"== {arm}", flush=True)
        d = make_dir(arm, root)
        with open(f"{BASE}_abl_{arm}.txt", "w", encoding="utf-8") as out, contextlib.redirect_stdout(out):
            all_at_once(client, d, True, MODEL, MAXTOK)

def preds(path):
    with contextlib.redirect_stdout(io.StringIO()):
        p = read_predictions(path)
    return {int(k[:-5]): v for k, v in p.items()}

def mcnemar(a, b):
    n, k = a + b, min(a, b)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0

def report():
    gold = {n: load(n) for n in range(1, 59)}
    old = preds(BASE + ".txt")
    for arm in ARMS:
        path = f"{BASE}_abl_{arm}.txt"
        if not os.path.exists(path):
            print(arm, ": not run"); continue
        new = preds(path)
        ids = list(range(1, 59)) if arm == "noanswer" else cf
        ok = lambda p, n, k, g: n in p and p[n][k] == str(gold[n][g])
        print(f"\n{arm} (N={len(ids)}; failed calls={open(path, encoding='utf-8').read().count('Failed to get prediction')}; "
              f"unparsed={sum(n not in new for n in ids)})")
        both = [n for n in ids if n in old and n in new]
        for k, g in (("predicted_agent", "mistake_agent"), ("predicted_step", "mistake_step")):
            o = sum(ok(old, n, k, g) for n in ids); w = sum(ok(new, n, k, g) for n in ids)
            up = sum(ok(new, n, k, g) and not ok(old, n, k, g) for n in ids)
            down = sum(ok(old, n, k, g) and not ok(new, n, k, g) for n in ids)
            ch = sum(old[n][k] != new[n][k] for n in both)
            print(f"  {g}: correct {o} -> {w} | gained {up}, lost {down}, McNemar p={mcnemar(up, down):.3g}"
                  f" | changed {ch}/{len(both)}")
        print("  predicts WebSurfer:", sum(n in old and old[n]["predicted_agent"] == "WebSurfer" for n in ids),
              "->", sum(n in new and new[n]["predicted_agent"] == "WebSurfer" for n in ids))

if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--dry-run", action="store_true")
    a.add_argument("--report", action="store_true")
    args = a.parse_args()
    if not args.report:
        root = tempfile.mkdtemp(prefix="abl_")
        try:
            if args.dry_run:
                dry_run(root)
            else:
                from dotenv import load_dotenv
                load_dotenv()  # same .env handling as inference.py
                if not os.getenv("GEMINI_API_KEY"):
                    sys.exit("Set GEMINI_API_KEY first")
                run(root)
        finally:
            shutil.rmtree(root, ignore_errors=True)
    if not args.dry_run:
        report()
