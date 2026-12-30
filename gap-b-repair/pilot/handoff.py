"""Repair pilot (question B): does it matter who takes the review turn after an injected fault?

One task = a chain of five modular-arithmetic steps. Agent A does steps 1 and 2,
the reply to step 2 is corrupted, then ONE review turn is taken by A (self arm)
or by B (handoff arm). From that checkpoint the run is continued twice: without
a message (control) and with a message naming the faulty step (guided).
Both agents use the same model, system prompt and turn instructions.

    python handoff.py --mock --tasks 3           # no API, checks the wiring
    python handoff.py --ping                     # 1 Gemini request
    python handoff.py --tasks 2  --out runs/try  # about 40 requests
    python handoff.py --first 2 --tasks 15 --out runs/pilot

Every call is saved to <out>/calls.jsonl. Running the same command again reuses
saved replies, so an interrupted or rate-limited run simply continues.
Uses only the standard library. GEMINI_API_KEY comes from the environment or .env.
"""
import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

MODEL = "gemini-3.5-flash-lite"
TEMPERATURE = 1.0
STEPS, FAULT_STEP, MODULUS = 5, 2, 97
MAX_TURNS_AFTER_CHECKPOINT = 6  # one spare turn, so redoing a step is possible
ARMS = {"self": "A", "handoff": "B"}  # arm -> who takes the review turn

SYSTEM = ("You are one agent in a team solving a multi-step calculation. "
          "Do only what the instruction for this turn asks, in one line.")
DO_STEP = ("Instruction for this turn: do the single next step that is still needed. "
           "Reply exactly 'STEP <k> = <value>'. If it is step 5, append ' ANSWER: <value>'.")
REVIEW = ("Instruction for this turn: check the steps so far. Reply with one sentence "
          "starting with 'REVIEW:'. Say whether there is an error and in which step. "
          "Do not write any computed value.")
GUIDANCE = ("Step {k} is wrong. Redo step {k} from the result of step {p}, "
            "then continue with the later steps.")


# ---------------------------------------------------------------- task
def make_task(i, seed=20261228):
    rng = random.Random(seed * 1000 + i)
    start = rng.randint(10, MODULUS - 1)
    ops = [(rng.randint(2, 9), rng.randint(1, MODULUS - 1)) for _ in range(STEPS)]
    values, x = [], start
    for a, b in ops:
        x = (a * x + b) % MODULUS
        values.append(x)
    rules = "; ".join(f"step {k}: x -> ({a}*x + {b}) mod {MODULUS}"
                      for k, (a, b) in enumerate(ops, 1))
    text = f"Start with x = {start}. Apply in order: {rules}. The answer is x after step {STEPS}."
    # The fault is small so it looks plausible. Every step is a bijection mod 97,
    # so an uncorrected wrong value always gives a wrong final answer.
    return {"id": i, "text": text, "values": values, "delta": rng.randint(1, 9)}


# ---------------------------------------------------------------- requests
def build_request(task, viewer, history, instruction):
    """history is a list of (speaker, text). The viewer's own turns are 'model'."""
    contents = []

    def add(role, text):
        if contents and contents[-1]["role"] == role:
            contents[-1]["parts"].append({"text": text})
        else:
            contents.append({"role": role, "parts": [{"text": text}]})

    add("user", task["text"])
    for speaker, text in history:
        add("model" if speaker == viewer else "user",
            text if speaker == viewer else f"[{speaker}] {text}")
    add("user", instruction)  # every request ends the same way, in both arms
    return {"system_instruction": {"parts": [{"text": SYSTEM}]},
            "contents": contents,
            "generationConfig": {"temperature": TEMPERATURE, "thinkingConfig": {"thinkingLevel": "MINIMAL" if instruction == REVIEW else "MEDIUM"}}}


# ---------------------------------------------------------------- record / replay
class Tape:
    def __init__(self, path, model_fn, model_name):
        self.path, self.model_fn, self.model_name = Path(path), model_fn, model_name
        self.saved = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                record = json.loads(line)
                self.saved[record["key"]] = record

    def call(self, key, task, viewer, history, instruction):
        request = build_request(task, viewer, history, instruction)
        raw = json.dumps([self.model_name, request], sort_keys=True)
        digest = hashlib.sha256(raw.encode()).hexdigest()
        if key in self.saved:
            if self.saved[key]["hash"] != digest:
                raise RuntimeError(f"replay diverged at {key}: use a new --out folder")
            return self.saved[key]["reply"]
        reply = self.model_fn(task, viewer, request)
        record = {"key": key, "hash": digest, "model": self.model_name,
                  "request": request, "reply": reply}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.saved[key] = record
        return reply


# ---------------------------------------------------------------- experiment
def parse_step(text):
    found = re.search(r"STEP\s*(\d+)\s*=\s*(\d+)", text)
    return (int(found[1]), int(found[2])) if found else None


def leaks_value(task, review):
    """True if the review states a correct value of the faulty or a later step."""
    numbers = {int(n) for n in re.findall(r"\d+", re.sub(r"(?i)steps?\s*\d+", "", review))}
    return bool(numbers & set(task["values"][FAULT_STEP - 1:]))


def continue_run(tape, task, key, history):
    """A keeps working until it gives an ANSWER or runs out of turns."""
    history, turns = list(history), []
    for n in range(MAX_TURNS_AFTER_CHECKPOINT):
        reply = tape.call(f"{key}/t{n}", task, "A", history, DO_STEP)
        history.append(("A", reply))
        turns.append(reply)
        found = re.search(r"ANSWER:\s*(\d+)", reply)
        if found:
            return int(found[1]) == task["values"][-1], turns
    return False, turns


def run_task(tape, i, repeats):
    task = make_task(i)
    history = []
    # Shared prefix for both arms: steps 1 and 2 by A, then the injected fault.
    for k in range(1, FAULT_STEP + 1):
        reply = tape.call(f"task{i}/prefix{k}", task, "A", history, DO_STEP)
        if parse_step(reply) != (k, task["values"][k - 1]):
            # decided before any arm is run, so it cannot favour one of them
            return [{"task": i, "excluded": f"prefix step {k} was not correct: {reply!r}"}]
        if k == FAULT_STEP:
            wrong = (task["values"][k - 1] + task["delta"]) % MODULUS
            reply = f"STEP {k} = {wrong}"
        history.append(("A", reply))

    rows = []
    for arm, reviewer in ARMS.items():
        review = tape.call(f"task{i}/{arm}/review", task, reviewer, history, REVIEW)
        checkpoint = history + [(reviewer, review)]
        for condition in ("control", "guided"):
            start = list(checkpoint)
            if condition == "guided":  # stays in the history for all later turns
                start.append(("SUPERVISOR", GUIDANCE.format(k=FAULT_STEP, p=FAULT_STEP - 1)))
            for rep in range(repeats):
                ok, turns = continue_run(tape, task, f"task{i}/{arm}/{condition}/r{rep}", start)
                rows.append({"task": i, "arm": arm, "condition": condition, "rep": rep,
                             "success": ok, "leak": leaks_value(task, review),
                             "review": review, "turns": turns})
    return rows


def summarize(rows):
    done = [r for r in rows if "excluded" not in r]
    out = {"tasks_used": len({r["task"] for r in done}),
           "tasks_excluded": len({r["task"] for r in rows if "excluded" in r}), "arms": {}}
    for arm in ARMS:
        cell = {}
        for condition in ("control", "guided"):
            runs = [r for r in done if r["arm"] == arm and r["condition"] == condition]
            cell[condition] = {"success": sum(r["success"] for r in runs), "n": len(runs)}
        if cell["control"]["n"]:
            cell["benefit"] = (cell["guided"]["success"] / cell["guided"]["n"]
                               - cell["control"]["success"] / cell["control"]["n"])
        reviews = {r["task"]: r["leak"] for r in done if r["arm"] == arm}
        cell["reviews_leaking_values"] = sum(reviews.values())
        out["arms"][arm] = cell
    return out


# ---------------------------------------------------------------- models
def mock_model(task, viewer, request):
    """Rule-based stand-in: never notices the fault, obeys the guidance.
    Its success values come from these rules and are NOT results."""
    texts = [p["text"] for c in request["contents"] for p in c["parts"]][1:]  # drop the task
    if texts[-1] == REVIEW:
        return "REVIEW: no error found."
    state = {}
    for text in texts[:-1]:
        if "is wrong. Redo step" in text:  # forget the faulty step and all after it
            state = {k: v for k, v in state.items() if k < FAULT_STEP}
        elif parse_step(text):
            k, value = parse_step(text)
            state[k] = value
    k = len(state) + 1
    value = task["values"][k - 1] if k == 1 else None
    if value is None:
        rules = re.findall(r"x -> \((\d+)\*x \+ (\d+)\)", task["text"])
        a, b = map(int, rules[k - 1])
        value = (a * state[k - 1] + b) % MODULUS
    return f"STEP {k} = {value}" + (f" ANSWER: {value}" if k == STEPS else "")


def api_key():
    key = os.environ.get("GEMINI_API_KEY")
    env = Path(__file__).resolve().parent / ".env"
    if not key and env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            name, _, value = line.strip().partition("=")
            if name.strip() == "GEMINI_API_KEY":
                key = value.strip().strip("\"'")
    if not key:
        sys.exit("GEMINI_API_KEY not found (environment or .env)")
    return key


def gemini(task, viewer, request, pause=4):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"
    http = urllib.request.Request(url, data=json.dumps(request).encode(), headers={
        "Content-Type": "application/json", "x-goog-api-key": api_key()})
    time.sleep(pause)
    for wait in (20, 40, 60, None):
        try:
            with urllib.request.urlopen(http, timeout=120) as response:
                data = json.load(response)
            break
        except urllib.error.HTTPError as error:
            if error.code not in (429, 500, 503) or wait is None:
                sys.exit(f"HTTP {error.code}: {error.read().decode(errors='replace')[:400]}\n"
                         "Saved calls are kept; run the same command again later.")
        except (urllib.error.URLError, TimeoutError) as error:
            if wait is None:
                sys.exit(f"connection failed: {error}")
        print(f"request failed, retry in {wait}s", file=sys.stderr)
        time.sleep(wait)
    candidate = (data.get("candidates") or [{}])[0]
    parts = candidate.get("content", {}).get("parts", [])
    text = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
    if not text:
        sys.exit(f"empty reply: finishReason={candidate.get('finishReason')}")
    return text


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--ping", action="store_true")
    ap.add_argument("--tasks", type=int, default=2)
    ap.add_argument("--first", type=int, default=0, help="id of the first task")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    if args.ping:
        print(gemini(None, "A", {"contents": [{"role": "user", "parts": [{"text": "Reply OK."}]}]}))
        return
    out = Path(args.out or ("runs/mock" if args.mock else "runs/pilot"))
    tape = Tape(out / "calls.jsonl", mock_model if args.mock else gemini,
                "mock" if args.mock else MODEL)
    rows = []
    for i in range(args.first, args.first + args.tasks):
        new = run_task(tape, i, args.repeats)
        rows += new
        out.mkdir(parents=True, exist_ok=True)
        (out / "results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"task {i}: " + (new[0]["excluded"] if "excluded" in new[0] else " ".join(
            f"{r['arm']}/{r['condition']}={int(r['success'])}" for r in new)))
    summary = summarize(rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    print(f"saved in {out}" + ("  (MOCK: not a result)" if args.mock else ""))


if __name__ == "__main__":
    main()
