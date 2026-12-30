"""Run the identity experiment (all_at_once). Put this folder in Automated_FA/.
  python exp_identity/run_identity.py --dry-run    # no API calls
  python exp_identity/run_identity.py --pilot      # first 3 logs, <=12 calls
  python exp_identity/run_identity.py              # all, <=232 calls in total; resumes from cache
Each condition has its own cache, so orig and rerun are both fresh calls.
Outputs go to outputs/identity/ only; earlier results are not touched."""
import os, sys, argparse, contextlib, io, shutil, tempfile
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(os.path.dirname(HERE))
sys.path.insert(0, ".")
from Lib.utils import all_at_once

MODEL, MAXTOK = "gemini-3.5-flash-lite", 1024
CONDS = {"orig": "orig", "rerun": "orig", "neutral": "neutral", "clone": "clone"}

def subset(src, files, root, cond):
    d = os.path.join(root, cond)
    os.makedirs(d)
    for f in files:
        shutil.copy(os.path.join(src, f), os.path.join(d, f))
    return d

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    if not a.dry_run:
        from dotenv import load_dotenv
        from Lib.llm_clients import build_client
        load_dotenv()
    with tempfile.TemporaryDirectory(prefix="ident_") as root:
        for cond, folder in CONDS.items():
            src = os.path.join(HERE, "data", folder)
            files = sorted((f for f in os.listdir(src) if f.endswith(".json")), key=lambda f: int(f[:-5]))
            if a.pilot:
                files = files[:3]
            d = subset(src, files, root, cond)
            os.environ["CLG_CACHE_DIR"] = f".cache/identity/{cond}"
            if a.dry_run:
                chars = []
                def fake(model, messages, max_tokens, temperature=0):
                    chars.append(len(messages[1]["content"]))
                    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="x"))])
                client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake)))
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    all_at_once(client, d, True, MODEL, MAXTOK)
                print(f"{cond:8s} prompts={len(chars)} total_chars={sum(chars)}")
                continue
            os.makedirs("outputs/identity", exist_ok=True)
            out = f"outputs/identity/{cond}{'_pilot' if a.pilot else ''}.txt"
            print("==", cond, "->", out, flush=True)
            client = build_client("gemini", MODEL, [])   # no fallback: one model only
            with open(out, "w", encoding="utf-8") as f, contextlib.redirect_stdout(f):
                all_at_once(client, d, True, MODEL, MAXTOK)
            print("  ", client.stats, flush=True)

if __name__ == "__main__":
    main()
