"""Record/replay of a two-agent AG2 chat with controlled handoff timing.

MOCK MODEL ONLY, no API. The success/failure printed below is fixed by the
mock's rules: it checks the wiring and is NOT a research result.

    pip install "ag2==0.13.3"
    python handoff_demo.py
"""
import contextlib
import hashlib
import io
import json
import logging
import re
from types import SimpleNamespace

from autogen import ConversableAgent, GroupChat, GroupChatManager

logging.getLogger("autogen.oai.client").setLevel(logging.WARNING)

NUMBERS = [17, 25, 8, 30, 12]
TASK = f"Add these numbers one per step: {NUMBERS}. Finish with 'ANSWER: <total>'."
GUIDANCE = "REPAIR: the running total is wrong. Recompute it from the task numbers."

FAULT_AT = 1          # LLM call index (0-based) whose reply is corrupted
CUT = FAULT_AT + 2    # intervention point: same distance in both arms
# Both schedules: 5 turns of A, 1 of B, A at CUT, A speaks last.
SCHEDULES = {
    "handoff_after_1": ["A", "A", "B", "A", "A", "A"],
    "handoff_after_3": ["A", "A", "A", "A", "B", "A"],
}


def mock_model(agent, messages):
    """Replace with a real chat call later: (agent, messages) -> text."""
    if agent == "B":
        return "REVIEW: looks fine."
    totals = [int(m) for x in messages for m in re.findall(r"TOTAL=(\d+)", x.get("content") or "")]
    step = len(totals)
    repaired = messages[-1].get("content") == GUIDANCE
    previous = sum(NUMBERS[:step]) if repaired else (totals[-1] if totals else 0)
    total = previous + NUMBERS[step]
    tail = f" ANSWER: {total}" if step == len(NUMBERS) - 1 else ""
    return f"TOTAL={total}{tail}"


def corrupt(reply):
    return re.sub(r"TOTAL=(\d+)", lambda m: f"TOTAL={int(m[1]) + 100}", reply)


def request_hash(agent, messages):
    raw = json.dumps([agent, [(m.get("role"), m.get("name"), m.get("content")) for m in messages]])
    return hashlib.sha256(raw.encode()).hexdigest()


class Tape:
    """One record per LLM call. Calls below `cut` are replayed, the rest are live."""

    def __init__(self, source=(), cut=0, fault_at=None, guidance=None):
        self.source, self.cut = list(source), cut
        self.fault_at, self.guidance = fault_at, guidance
        self.calls = []

    def call(self, agent, messages):
        i = len(self.calls)
        if i == self.cut and self.guidance:
            # Seen by this one call only; it is not added to the group history.
            messages = messages + [{"role": "user", "content": self.guidance}]
        key = request_hash(agent, messages)
        if i < self.cut:
            old = self.source[i]
            if old["hash"] != key:
                raise RuntimeError(f"replay diverged at call {i} ({agent})")
            reply, kind = old["reply"], "replay"
        else:
            reply, kind = mock_model(agent, messages), "live"
            if i == self.fault_at:
                reply, kind = corrupt(reply), "injected"
        self.calls.append({"i": i, "agent": agent, "kind": kind, "hash": key, "reply": reply})
        return reply


class TapeClient:
    """AG2 custom model client: every agent LLM call goes through the tape."""

    def __init__(self, config, tape, agent_name):
        self.tape, self.agent_name = tape, agent_name

    def create(self, params):
        text = self.tape.call(self.agent_name, params["messages"])
        message = SimpleNamespace(content=text, function_call=None, tool_calls=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], model="mock", cost=0)

    def message_retrieval(self, response):
        return [c.message.content for c in response.choices]

    def cost(self, response):
        return 0

    @staticmethod
    def get_usage(response):
        return {}


def run(schedule, tape):
    config = {"config_list": [{"model": "mock", "model_client_cls": "TapeClient"}], "cache_seed": None}
    agents = {}
    for name, role in (("A", "You solve the task step by step."), ("B", "You review A's work.")):
        agents[name] = ConversableAgent(name, system_message=role, llm_config=config,
                                        human_input_mode="NEVER")
        agents[name].register_model_client(TapeClient, tape=tape, agent_name=name)

    def next_speaker(last, chat):
        turn = len(chat.messages) - 1          # message 0 is the task
        return agents[schedule[turn]] if turn < len(schedule) else None

    chat = GroupChat(agents=list(agents.values()), messages=[], max_round=len(schedule) + 1,
                     speaker_selection_method=next_speaker, allow_repeat_speaker=True)
    manager = GroupChatManager(chat, llm_config=False)
    user = ConversableAgent("user", llm_config=False, human_input_mode="NEVER",
                            max_consecutive_auto_reply=0)
    with contextlib.redirect_stdout(io.StringIO()):     # hide AG2 chat printing
        user.initiate_chat(manager, message=TASK, silent=True)
    assert [c["agent"] for c in tape.calls] == schedule, "schedule not followed"
    return tape


def solved(tape):
    last = [c["reply"] for c in tape.calls if c["agent"] == "A"][-1]
    found = re.search(r"ANSWER: (\d+)", last)
    return bool(found) and int(found[1]) == sum(NUMBERS)


if __name__ == "__main__":
    for arm, schedule in SCHEDULES.items():
        failed = run(schedule, Tape(fault_at=FAULT_AT))
        for name, guidance in (("noop", None), ("repair", GUIDANCE)):
            again = run(schedule, Tape(failed.calls, cut=CUT, guidance=guidance))
            same = [c["reply"] for c in again.calls[:CUT]] == [c["reply"] for c in failed.calls[:CUT]]
            assert same, "prefix differs"
            live = sum(c["kind"] == "live" for c in again.calls)
            assert live == len(schedule) - CUT
            print(f"{arm:16} {name:6} replayed={CUT} live={live} solved={solved(again)}")

    # Negative check: a changed prefix must be rejected, not silently replayed.
    base = run(SCHEDULES["handoff_after_1"], Tape(fault_at=FAULT_AT))
    base.calls[1]["reply"] = "TOTAL=999"
    try:
        run(SCHEDULES["handoff_after_1"], Tape(base.calls, cut=CUT))
    except RuntimeError as error:
        print("divergence detected:", error)
    else:
        raise AssertionError("changed prefix was accepted")
