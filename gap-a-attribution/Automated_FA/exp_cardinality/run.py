"""Run the released all_at_once prompt on each condition. Resumable (cache per condition).
Run from Automated_FA/exp_cardinality/. Needs: pip install openai ; env GEMINI_API_KEY.
usage: python run.py --pilot   |   python run.py"""
import contextlib, hashlib, json, os, shutil, sys, tempfile, time
from pathlib import Path
from types import SimpleNamespace as NS

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from Lib.utils import all_at_once          # the released prompt, unchanged
from openai import OpenAI

MODEL = "gemini-3.5-flash-lite"
CONDS = ["base", "rerun", "pad", "add_named", "base_neutral", "add_neutral"]

class Cached:
    def __init__(self, real, cond):
        self.real, self.dir = real, HERE / "cache" / cond
        self.dir.mkdir(parents=True, exist_ok=True)
        self.chat = NS(completions=NS(create=self.create))
    def create(self, **kw):
        f = self.dir / (hashlib.sha256(json.dumps(kw, sort_keys=True).encode()).hexdigest() + ".txt")
        if not f.exists():
            r = self.real.chat.completions.create(temperature=0, **kw)
            text = r.choices[0].message.content
            if not text:
                raise RuntimeError("empty reply")
            f.write_text(text, encoding="utf-8")
            time.sleep(4.5)                 # stay under the per-minute limit
        t = f.read_text(encoding="utf-8")
        return NS(choices=[NS(message=NS(content=t))])

def main():
    pilot = "--pilot" in sys.argv
    real = OpenAI(api_key=os.environ["GEMINI_API_KEY"], max_retries=4,
                  base_url="https://generativelanguage.googleapis.com/v1beta/openai/")
    out = HERE / "outputs"; out.mkdir(exist_ok=True)
    for cond in CONDS:
        src = HERE / "data" / ("base" if cond == "rerun" else cond)
        tmp = None
        if pilot:
            tmp = tempfile.mkdtemp()
            for i in (1, 2, 3): shutil.copy(src / f"{i}.json", tmp)
            src = Path(tmp)
        name = out / f"{cond}{'_pilot' if pilot else ''}.txt"
        with open(name, "w", encoding="utf-8") as f, contextlib.redirect_stdout(f):
            all_at_once(Cached(real, cond), str(src), True, MODEL, 2048)
        t = name.read_text(encoding="utf-8")
        print(cond, "done; failed:", t.count("Failed to get prediction."))

if __name__ == "__main__":
    main()
