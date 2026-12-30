"""Judge each Hand-Crafted log with and without its end-state message (released all_at_once prompt).
Run from Automated_FA/exp_endcut/.  pip install openai tqdm scipy
  python endcut.py --provider kilo --list
  python endcut.py --provider kilo --model <id:free> --pilot
  python endcut.py --provider kilo --model <id:free>          (resumable)
  python endcut.py --provider kilo --model <id:free> --score"""
import argparse, contextlib, hashlib, json, os, re, shutil, sys, tempfile, time
from pathlib import Path
from types import SimpleNamespace as NS
import urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
DATA = ROOT / "Who&When" / "Hand-Crafted"
PROVIDERS = {"openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
             "kilo": ("https://api.kilo.ai/api/gateway", "KILO_API_KEY")}
CONDS = ["full", "rerun", "cut"]

def load_env():
    f = ROOT / ".env"
    if f.exists():
        for line in f.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                v = v.strip().strip("\"'")
                if v: os.environ.setdefault(k.strip(), v)

def is_end(m):
    return "termination condition" in m["role"] or "Error processing publish message" in m["content"]

def end_group(history):
    return "no_agent" if "No agent selected" in history[-1]["content"] else "other"

def build():
    out = HERE / "data"
    for c in ("full", "cut"): (out / c).mkdir(parents=True, exist_ok=True)
    for i in range(1, 59):
        d = json.loads((DATA / f"{i}.json").read_text(encoding="utf-8"))
        (out / "full" / f"{i}.json").write_text(json.dumps(d), encoding="utf-8")
        if is_end(d["history"][-1]): d["history"] = d["history"][:-1]
        (out / "cut" / f"{i}.json").write_text(json.dumps(d), encoding="utf-8")

class Client:
    def __init__(self, real, folder):
        self.real, self.dir, self.fails, self.last = real, folder, 0, ""
        self.dir.mkdir(parents=True, exist_ok=True)
        self.chat = NS(completions=NS(create=self.create))
    def create(self, **kw):
        f = self.dir / (hashlib.sha256(json.dumps(kw, sort_keys=True).encode()).hexdigest() + ".json")
        if not f.exists():
            if self.fails >= 5:
                raise RuntimeError("stopped after 5 failures in a row: " + self.last)
            try:
                r = self.real.chat.completions.create(temperature=0, **kw)
                text = re.sub(r"(?s)<think>.*?</think>", "", r.choices[0].message.content or "").strip()
                if not text: raise RuntimeError("empty reply")
            except Exception as e:
                self.fails += 1
                self.last = str(e)[:300]
                print(self.last, file=sys.stderr)
                raise
            self.fails = 0
            f.write_text(json.dumps({"text": text, "served_model": r.model}), encoding="utf-8")
        t = json.loads(f.read_text(encoding="utf-8"))["text"]
        return NS(choices=[NS(message=NS(content=t))])

class Record:
    """Collects the requests all_at_once would send, without calling any API."""
    def __init__(self):
        self.calls = []
        self.chat = NS(completions=NS(create=self.create))
    def create(self, **kw):
        self.calls.append(kw)
        return NS(choices=[NS(message=NS(content="x"))])

class Offline:
    """Stands in for the API while writing outputs: only cached replies are used."""
    def __init__(self):
        self.chat = NS(completions=NS(create=self.create))
    def create(self, **kw):
        raise RuntimeError("not in cache")

def prefill(real, jobs, workers):
    stats = {"fails_in_row": 0, "ok": 0, "failed": 0}
    def one(job):
        folder, kw = job
        if stats["fails_in_row"] >= 10: return
        client = Client(real, folder)
        try:
            client.create(**kw)
            stats["fails_in_row"] = 0; stats["ok"] += 1
        except Exception:
            stats["fails_in_row"] += 1; stats["failed"] += 1
        print(f"progress: ok {stats['ok']}  failed {stats['failed']}  of {len(jobs)}", file=sys.stderr)
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, jobs))
    if stats["fails_in_row"] >= 10:
        print("stopped: 10 failures in a row; run the same command again later", file=sys.stderr)

def score(out):
    from scipy.stats import fisher_exact, binomtest
    res = {}
    for c in CONDS:
        t = (out / f"{c}.txt").read_text(encoding="utf-8")
        res[c] = {}
        for m in re.finditer(r"Prediction for (\d+)\.json:(.*?)(?=Prediction for \d+\.json:|\Z)", t, re.S):
            a = re.search(r"Agent Name\W*?[:：][\s*_`]*([A-Za-z][\w\-]*)", m.group(2))
            if "Failed to get prediction." not in m.group(2):
                res[c][int(m.group(1))] = a.group(1) if a else None
    gold = {i: json.loads((DATA / f"{i}.json").read_text(encoding="utf-8")) for i in range(1, 59)}
    for c in CONDS:
        if len(res[c]) < 58:
            sys.exit(f"{c}: only {len(res[c])}/58 answered; finish the run first")
    def ws_table(c, ids):
        tab = [[0, 0], [0, 0]]
        for i in ids:
            tab[end_group(gold[i]["history"]) == "no_agent"][res[c][i] != "WebSurfer"] += 1
        return tab
    removed_gold = {i for i, d in gold.items()
                    if is_end(d["history"][-1]) and int(d["mistake_step"]) == len(d["history"]) - 1}
    for label, ids in (("all 58", list(gold)), ("without gold-removed", [i for i in gold if i not in removed_gold])):
        print("--", label, len(ids))
        for c in CONDS:
            tab = ws_table(c, ids)
            acc = sum(res[c][i] == gold[i]["mistake_agent"] for i in ids)
            print(f"{c:6s} WebSurfer predicted: other {tab[0][0]}/{sum(tab[0])}  no_agent {tab[1][0]}/{sum(tab[1])}"
                  f"  Fisher p={fisher_exact(tab).pvalue:.4f}  agent accuracy {acc}/{len(ids)}"
                  f"  unparsed {sum(res[c][i] is None for i in ids)}")
    for c in ("rerun", "cut"):
        up = sum(res[c][i] == "WebSurfer" and res["full"][i] != "WebSurfer" for i in gold)
        dn = sum(res[c][i] != "WebSurfer" and res["full"][i] == "WebSurfer" for i in gold)
        p = binomtest(up, up + dn).pvalue if up + dn else 1.0
        print(f"full -> {c}: gained WebSurfer {up}, lost {dn}, p={p:.3f}, "
              f"agent changed {sum(res[c][i] != res['full'][i] for i in gold)}/58")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", choices=PROVIDERS, required=True)
    ap.add_argument("--model")
    ap.add_argument("--workers", type=int, default=4)
    for x in ("--list", "--pilot", "--score"): ap.add_argument(x, action="store_true")
    a = ap.parse_args()
    load_env()
    base, keyname = PROVIDERS[a.provider]
    if a.list:
        with urllib.request.urlopen(urllib.request.Request(base + "/models", headers={"User-Agent": "endcut"}), timeout=60) as r:
            for m in json.load(r)["data"]:
                if m["id"].endswith(":free"): print(m["id"], m.get("context_length"))
        return
    if not a.model: sys.exit("--model is required")
    if not a.model.endswith(":free"): sys.exit("only :free models (to avoid charges)")
    slug = a.provider + "__" + re.sub(r"\W+", "_", a.model)
    out = HERE / "outputs" / slug
    if a.score: return score(out)
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(HERE.parent))
    from Lib.utils import all_at_once          # the released prompt, unchanged
    from openai import OpenAI
    key = os.environ.get(keyname) or sys.exit(f"{keyname} is empty (set it in .env)")
    real = OpenAI(api_key=key, base_url=base, max_retries=2, timeout=240)
    build()
    srcs, jobs = {}, []
    for c in CONDS:
        src = HERE / "data" / ("full" if c == "rerun" else c)
        if a.pilot:
            tmp = Path(tempfile.mkdtemp())
            for i in (1, 2, 3): shutil.copy(src / f"{i}.json", tmp)
            src = tmp
        srcs[c] = src
        rec, folder = Record(), HERE / "cache" / slug / c
        folder.mkdir(parents=True, exist_ok=True)
        with contextlib.redirect_stdout(open(os.devnull, "w")), contextlib.redirect_stderr(open(os.devnull, "w")):
            all_at_once(rec, str(src), True, a.model, 16000)
        for kw in rec.calls:
            key = hashlib.sha256(json.dumps(kw, sort_keys=True).encode()).hexdigest()
            if not (folder / f"{key}.json").exists():
                jobs.append((folder, kw))
    print(f"{len(jobs)} requests to send, {a.workers} at a time")
    prefill(real, jobs, a.workers)
    for c in CONDS:
        name = out / f"{c}{'_pilot' if a.pilot else ''}.txt"
        client = Client(Offline(), HERE / "cache" / slug / c)
        with open(name, "w", encoding="utf-8") as f, contextlib.redirect_stdout(f), \
             contextlib.redirect_stderr(open(os.devnull, "w")):
            all_at_once(client, str(srcs[c]), True, a.model, 16000)
        print(c, "done; failed:", name.read_text(encoding="utf-8").count("Failed to get prediction."))

if __name__ == "__main__":
    main()
