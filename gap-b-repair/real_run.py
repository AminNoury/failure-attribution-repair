"""Small real-model run of handoff_demo.py with Gemini. Wiring check, NOT a result.

    python real_run.py --ping                   # 1 request
    python real_run.py --arm handoff_after_1    # 12 requests (without retries)
    python real_run.py --arm both               # 24 requests; add --repeats N

Reads GEMINI_API_KEY from the environment or from .env next to this file.
Uses HTTPS_PROXY if it is set. Everything is saved under runs/.
"""
import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import handoff_demo as hd

MODEL = "gemini-3.5-flash-lite"
URL = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"
PAUSE = 4  # seconds between requests
HERE = Path(__file__).resolve().parent
OUT = HERE / "runs" / time.strftime("%Y%m%d-%H%M%S")

# A real model needs the turn rules spelled out; the mock did not.
TASK = (
    f"Add these numbers, one number per step: {hd.NUMBERS}. "
    "Only agent A adds. In each of its turns A adds exactly the next number and replies "
    "with one line only: TOTAL=<running total>. In the turn that adds the last number, "
    "A replies: TOTAL=<total> ANSWER: <total>. "
    "Agent B only checks the latest total and replies with one short sentence starting "
    "with 'REVIEW:'. B never writes 'TOTAL='."
)


def api_key():
    key = os.environ.get("GEMINI_API_KEY")
    env = HERE / ".env"
    if not key and env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            name, _, value = line.strip().partition("=")
            if name.strip() == "GEMINI_API_KEY":
                key = value.strip().strip("\"'")
    if not key:
        sys.exit("GEMINI_API_KEY not found (environment or .env)")
    return key


RULES = {
    "A": "You are agent A. Write ONLY your own single turn: exactly one line "
         "TOTAL=<running total after adding just the next number>. Only when you add the last "
         "number, append ANSWER: <total>. Never write steps or lines for agent B.",
    "B": "You are agent B. Write ONLY your own single turn: one short sentence starting with "
         "REVIEW: . Never write TOTAL= and never write lines for agent A.",
}


def to_gemini(agent, messages):
    """OpenAI-style AG2 messages -> Gemini request body."""
    system, contents = [], []
    for m in messages:
        text = m.get("content") or ""
        if m.get("role") == "system":
            system.append(text)
            continue
        role = "model" if m.get("role") == "assistant" else "user"
        if role == "user" and m.get("name") in ("A", "B") and m["name"] != agent:
            text = f"[{m['name']}] {text}"
        if contents and contents[-1]["role"] == role:
            contents[-1]["parts"].append({"text": text})
        else:
            contents.append({"role": role, "parts": [{"text": text}]})
    if contents and contents[-1]["role"] == "model":
        contents.append({"role": "user", "parts": [{"text": "Continue with your next turn."}]})
    if system:
        system.append(RULES[agent])
    body = {"contents": contents}
    if system:
        body["system_instruction"] = {"parts": [{"text": "\n".join(system)}]}
    return body


def post(body):
    request = urllib.request.Request(
        URL,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "x-goog-api-key": api_key()},
    )
    for wait in (20, 40, 60, None):
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            detail = error.read().decode(errors="replace")[:500]
            if error.code not in (429, 500, 503) or wait is None:
                sys.exit(f"HTTP {error.code}: {detail}")
            print(f"HTTP {error.code}, retry in {wait}s", file=sys.stderr)
        except (urllib.error.URLError, TimeoutError) as error:
            if wait is None:
                sys.exit(f"connection failed: {error}")
            print(f"connection error ({error}), retry in {wait}s", file=sys.stderr)
        time.sleep(wait)


def gemini(agent, messages):
    """Same signature as hd.mock_model. Each response is written to disk at once."""
    body = to_gemini(agent, messages)
    time.sleep(PAUSE)
    data = post(body)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "api_calls.jsonl", "a", encoding="utf-8") as log:
        record = {"agent": agent, "request": body, "response": data}
        log.write(json.dumps(record, ensure_ascii=False) + "\n")
    candidate = (data.get("candidates") or [{}])[0]
    parts = candidate.get("content", {}).get("parts", [])
    text = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
    if not text:
        sys.exit(f"empty reply: finishReason={candidate.get('finishReason')}")
    return text


def save(name, tape):
    path = OUT / f"{name}.json"
    path.write_text(json.dumps(tape.calls, ensure_ascii=False, indent=1), encoding="utf-8")
    return path


def show(name, tape):
    print(f"\n== {name}: solved={hd.solved(tape)}")
    for c in tape.calls:
        print(f"  {c['i']} {c['agent']} {c['kind']:8} {c['reply']!r}")


def run_arm(arm, tag=""):
    """One failed run plus two continuations from the same checkpoint. Returns a summary row."""
    schedule = hd.SCHEDULES[arm]
    failed = hd.run(schedule, hd.Tape(fault_at=hd.FAULT_AT))
    path = save(f"{tag}{arm}_failed", failed)
    show(f"{tag}{arm} failed", failed)
    row = {"tag": tag, "arm": arm, "model": MODEL, "injected": True, "failed": hd.solved(failed)}
    if "TOTAL=" not in failed.calls[hd.FAULT_AT]["reply"]:
        print("fault NOT injected: the faulted reply has no 'TOTAL='")
        return {**row, "injected": False}

    # Replay from the file on disk, not from memory.
    source = json.loads(path.read_text(encoding="utf-8"))
    for name, guidance in (("noop", None), ("repair", hd.GUIDANCE)):
        again = hd.run(schedule, hd.Tape(source, cut=hd.CUT, guidance=guidance))
        assert [c["reply"] for c in again.calls[: hd.CUT]] == [c["reply"] for c in source[: hd.CUT]]
        save(f"{tag}{arm}_{name}", again)
        show(f"{tag}{arm} {name}", again)
        row[name] = hd.solved(again)
    return row


def run_all(arms, repeats):
    rows = []
    for rep in range(1, repeats + 1):
        for arm in arms:
            rows.append(run_arm(arm, f"r{rep}_" if repeats > 1 else ""))
            # written after every arm, so an interrupted run keeps what it has
            (OUT / "summary.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print("\n== summary (solved: after fault / control from checkpoint / guided)")
    for r in rows:
        print(f"  {r['tag']}{r['arm']:16} injected={r['injected']} "
              f"failed={r['failed']} noop={r.get('noop')} repair={r.get('repair')}")
    print(f"\nsaved in {OUT}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--ping", action="store_true")
    group.add_argument("--arm", choices=[*hd.SCHEDULES, "both"])
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args()
    if args.ping:
        print(gemini("A", [{"role": "user", "content": "Reply with the single word OK."}]))
    else:
        hd.mock_model, hd.TASK = gemini, TASK
        run_all(list(hd.SCHEDULES) if args.arm == "both" else [args.arm], args.repeats)
