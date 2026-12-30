import os, sys, json, time, hashlib, datetime as dt
from types import SimpleNamespace
from zoneinfo import ZoneInfo
from google import genai
from google.genai import types, errors

# مدل: (RPM, RPD) از صفحه Rate Limit
LIMITS = {
    "gemini-3.5-flash-lite": (15, 500),
    "gemini-3.1-flash-lite": (15, 500),
    "gemini-3.8-flash": (5, 20),
    "gemini-3.6-flash": (5, 20),
}
DEFAULT_LIMIT = (5, 20)
PT = ZoneInfo("America/Los_Angeles")   # ریست روزانه گوگل
THINK_PAD = int(os.getenv("GEMINI_THINK_PAD", "2048"))  # توکن thinking جزو max_output است


def _log(*a):
    print("[gemini]", *a, file=sys.stderr, flush=True)   # stderr: داخل فایل outputs نمی‌رود


class _Skip(Exception): ...


class GeminiClient:
    def __init__(self, models, ledger="quota_ledger.jsonl"):
        self.models = list(models)
        self.ledger = ledger
        self.cache_dir = os.getenv("CLG_CACHE_DIR", ".cache/llm")
        os.makedirs(self.cache_dir, exist_ok=True)
        self.client = genai.Client(
            api_key=os.environ["GEMINI_API_KEY"],
            http_options=types.HttpOptions(api_version="v1beta"),
        )
        self._last = {}
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    # ---------- ledger ----------
    def _today(self):
        return dt.datetime.now(PT).date().isoformat()

    def _rows_today(self, model):
        if not os.path.exists(self.ledger):
            return []
        out = []
        for line in open(self.ledger, encoding="utf-8"):
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("model") == model and r.get("day") == self._today():
                out.append(r)
        return out

    def _write(self, **row):
        row["day"] = self._today()
        row["ts"] = dt.datetime.utcnow().isoformat()
        with open(self.ledger, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def _available(self, m):
        rpm, rpd = LIMITS.get(m, DEFAULT_LIMIT)
        rows = self._rows_today(m)
        if any(r["status"] == "exhausted" for r in rows):
            return False
        return sum(1 for r in rows if r["status"] == "ok") < rpd

    # ---------- main ----------
    def _create(self, model=None, messages=None, max_tokens=1024, temperature=0, **kw):
        key = hashlib.sha256(json.dumps([model, messages, max_tokens, temperature],
                                        sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        cpath = os.path.join(self.cache_dir, f"gem_{key}.json")
        if os.path.exists(cpath):
            c = json.load(open(cpath, encoding="utf-8"))
            _log("cache hit")
            return self._wrap(c["text"], c["usage"], c["model"])

        order = [model] + [m for m in self.models if m != model]
        for m in order:
            if not self._available(m):
                _log(f"{m}: سهمیه‌ی امروز تمام است، مدل بعدی")
                continue
            try:
                text, usage = self._call(m, messages, max_tokens, temperature)
            except _Skip:
                continue
            json.dump({"text": text, "usage": usage, "model": m},
                      open(cpath, "w", encoding="utf-8"), ensure_ascii=False)
            return self._wrap(text, usage, m)
        raise sys.exit("همه‌ی مدل‌ها امروز تمام شدند. فردا دوباره اجرا کن (کش کارهای انجام‌شده را نگه می‌دارد).")

    def _call(self, m, messages, max_tokens, temperature):
        rpm, _ = LIMITS.get(m, DEFAULT_LIMIT)
        system, contents = [], []
        for msg in messages:
            c = msg["content"]
            if isinstance(c, list):
                c = "\n".join(p.get("text", "") for p in c if isinstance(p, dict))
            if msg["role"] == "system":
                system.append(c)
            else:
                role = "user" if msg["role"] == "user" else "model"
                contents.append(types.Content(role=role, parts=[types.Part(text=c)]))
        cfg = types.GenerateContentConfig(
            system_instruction="\n".join(system) or None,
            max_output_tokens=max_tokens + THINK_PAD,
            temperature=temperature,
        )
        tb = os.getenv("GEMINI_THINKING_BUDGET")
        if tb is not None:
            cfg.thinking_config = types.ThinkingConfig(thinking_budget=int(tb))

        for attempt in range(5):
            wait = 60 / rpm + 0.5 - (time.time() - self._last.get(m, 0))
            if wait > 0:
                time.sleep(wait)
            self._last[m] = time.time()
            try:
                r = self.client.models.generate_content(model=m, contents=contents, config=cfg)
                u = r.usage_metadata
                usage = {"prompt_tokens": (u.prompt_token_count or 0) if u else 0,
                         "completion_tokens": (u.candidates_token_count or 0) if u else 0,
                         "total_tokens": (u.total_token_count or 0) if u else 0}
                self._write(model=m, status="ok", tokens=usage["total_tokens"])
                return (r.text or ""), usage
            except errors.APIError as e:
                msg = str(e).lower()
                if e.code == 429 and ("perday" in msg or "per day" in msg):
                    self._write(model=m, status="exhausted")
                    _log(f"{m}: سقف روزانه پر شد")
                    raise _Skip()
                if e.code == 429:
                    _log(f"{m}: 429، صبر {20*(attempt+1)}s"); time.sleep(20 * (attempt + 1)); continue
                if e.code in (500, 503, 504):
                    _log(f"{m}: {e.code}، صبر {5*2**attempt}s"); time.sleep(5 * 2 ** attempt); continue
                if e.code in (400, 403, 404):
                    _log(f"{m}: code={e.code} {str(e.message)[:150]}")
                    raise _Skip()
                raise
        raise _Skip()

    @staticmethod
    def _wrap(text, usage, model):
        return SimpleNamespace(
            model=model,
            choices=[SimpleNamespace(finish_reason="stop",
                                     message=SimpleNamespace(role="assistant", content=text))],
            usage=SimpleNamespace(**usage),
        )