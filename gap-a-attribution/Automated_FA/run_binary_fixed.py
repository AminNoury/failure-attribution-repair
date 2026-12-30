#!/usr/bin/env python3
"""binary_search with one change: if a reply names both halves, use the LAST one.
Put in Automated_FA/ and run: python run_binary_fixed.py
Lib/ and the original output are not modified. Earlier replies come from .cache/llm,
so only the paths that change cost new API calls.
Writes (older copies are renamed, never overwritten):
  outputs/binary_search_fixed_<model>_handcrafted.txt        run log and predictions
  outputs/binary_search_fixed_<model>_handcrafted.changed.jsonl  raw replies that were re-read
"""
import contextlib, json, os, random, sys, time
from types import SimpleNamespace

from dotenv import load_dotenv

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ".")
from Lib.llm_clients import build_client
from Lib.utils import binary_search

MODEL, MAXTOK = "gemini-3.5-flash-lite", 1024  # same as the original run
DATA = "../Who&When/Hand-Crafted"
BASE = f"outputs/binary_search_fixed_{MODEL}_handcrafted"

def last_half(create, changed):
    def f(**kw):
        response = create(**kw)
        raw = response.choices[0].message.content or ""
        low = raw.lower()
        if "upper half" not in low or "lower half" not in low:
            return response
        verdict = max(("upper half", "lower half"), key=low.rfind)
        if verdict == "lower half":  # the released parser would take "upper half"
            changed.write(json.dumps({"prompt_tail": kw["messages"][-1]["content"][-700:],
                                      "reply": raw}, ensure_ascii=False) + "\n")
            changed.flush()
        message = SimpleNamespace(content=verdict)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=f)))

def main():
    load_dotenv()
    random.seed(0)  # only used if a reply names neither half
    os.makedirs("outputs", exist_ok=True)
    for path in (BASE + ".txt", BASE + ".changed.jsonl"):
        if os.path.exists(path):
            os.rename(path, f"{path}.{time.strftime('%Y%m%d-%H%M%S')}.bak")
    client = build_client("gemini", MODEL, [])
    with open(BASE + ".txt", "w", encoding="utf-8") as out, \
         open(BASE + ".changed.jsonl", "w", encoding="utf-8") as changed, \
         contextlib.redirect_stdout(out):
        binary_search(last_half(client.chat.completions.create, changed), DATA, True, MODEL, MAXTOK)
    print("stats:", client.stats)
    print("saved:", BASE + ".txt")

if __name__ == "__main__":
    main()
