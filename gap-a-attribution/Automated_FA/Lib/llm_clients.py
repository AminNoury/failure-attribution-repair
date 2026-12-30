"""
OpenAI-compatible adapters for Who&When (drop-in for the AzureOpenAI client).

utils.py only calls   client.chat.completions.create(model=, messages=, max_tokens=)
and reads             response.choices[0].message.content
so these classes expose exactly that and add: RPM pacing, daily counters (ledger),
retry/backoff, optional fallback models, and an on-disk cache.

Providers: gemini (native google-genai SDK, works with the new "AQ." keys),
           openrouter / mistral / cerebras / groq (OpenAI-compatible endpoints).
"""
import os
import sys
import json
import time
import hashlib
import datetime as dt
from types import SimpleNamespace

try:
    from zoneinfo import ZoneInfo
    _PT = ZoneInfo("America/Los_Angeles")      # Google resets daily quotas at midnight Pacific
except Exception:                              # tzdata missing
    _PT = dt.timezone(dt.timedelta(hours=-8))

# (RPM, RPD) read from the AI Studio "Rate Limit" page (free tier, Dec 2026).
GEMINI_LIMITS = {
    "gemini-3.5-flash-lite": (15, 500),
    "gemini-3.1-flash-lite": (15, 500),
    "gemini-2.5-flash-lite": (10, 20),
    "gemini-3.8-flash": (5, 20),
    "gemini-3.6-flash": (5, 20),
    "gemini-3-flash-preview": (5, 20),
}
GEMINI_DEFAULT = (5, 20)

# Approximate free-tier numbers. Override everything with LLM_RPM / LLM_RPD in .env.
COMPAT = {
    "openrouter": dict(base_url="https://openrouter.ai/api/v1", key_env="OPENROUTER_API_KEY", rpm=15, rpd=50),
    "mistral":    dict(base_url="https://api.mistral.ai/v1",    key_env="MISTRAL_API_KEY",    rpm=50, rpd=100000),
    "cerebras":   dict(base_url="https://api.cerebras.ai/v1",   key_env="CEREBRAS_API_KEY",   rpm=10, rpd=100000),
    "groq":       dict(base_url="https://api.groq.com/openai/v1", key_env="GROQ_API_KEY",     rpm=25, rpd=1000),
    "nvidia":     dict(base_url="https://integrate.api.nvidia.com/v1", key_env="NVIDIA_API_KEY", rpm=40, rpd=100000),
}
PROVIDERS = ["gemini"] + list(COMPAT)


def _log(*a):
    # stderr on purpose: stdout is redirected into outputs/*.txt by inference.py
    print("[llm]", *a, file=sys.stderr, flush=True)


class _Skip(Exception):
    """Give up on this model (for now) and try the next one."""


class _Err(Exception):
    """kind: daily | rate | server | bad | fatal"""
    def __init__(self, kind, msg=""):
        super().__init__(msg)
        self.kind, self.msg = kind, msg


class _Base:
    provider = "base"

    def __init__(self, models):
        self.models = [m for m in models if m]
        self.ledger = os.getenv("LLM_LEDGER", "quota_ledger.jsonl")
        self.cache_dir = os.getenv("CLG_CACHE_DIR", ".cache/llm")
        os.makedirs(self.cache_dir, exist_ok=True)
        self._last = {}
        self.stats = {"api_calls": 0, "cache_hits": 0, "tokens": 0}
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    # --- to be provided by subclasses ---
    def limits(self, model):
        raise NotImplementedError

    def _request(self, model, messages, max_tokens, temperature):
        raise NotImplementedError

    # --- limits / ledger ---
    def _limits(self, m):
        rpm, rpd = self.limits(m)
        return int(os.getenv("LLM_RPM", rpm)), int(os.getenv("LLM_RPD", rpd))

    @staticmethod
    def _today():
        return dt.datetime.now(_PT).date().isoformat()

    def _rows_today(self, m):
        if not os.path.exists(self.ledger):
            return []
        rows, today = [], self._today()
        with open(self.ledger, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                if r.get("provider") == self.provider and r.get("model") == m and r.get("day") == today:
                    rows.append(r)
        return rows

    def _write(self, **row):
        row.update(provider=self.provider, day=self._today(), ts=dt.datetime.utcnow().isoformat())
        with open(self.ledger, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def _available(self, m):
        _, rpd = self._limits(m)
        rows = self._rows_today(m)
        if any(r.get("status") == "exhausted" for r in rows):
            return False
        return sum(1 for r in rows if r.get("status") == "ok") < rpd

    # --- main entry (mimics openai client) ---
    def _create(self, model=None, messages=None, max_tokens=1024, temperature=0, **kw):
        key = hashlib.sha256(json.dumps([self.provider, model, messages, max_tokens, temperature],
                                        sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        cpath = os.path.join(self.cache_dir, f"{self.provider}_{key}.json")
        if os.path.exists(cpath):
            with open(cpath, encoding="utf-8") as f:
                c = json.load(f)
            self.stats["cache_hits"] += 1
            _log("cache hit")
            return self._wrap(c["text"], c["usage"], c["model"])

        for m in [model] + [x for x in self.models if x != model]:
            if not self._available(m):
                _log(f"{m}: today's quota is used up, trying next model")
                continue
            try:
                text, usage = self._call(m, messages, max_tokens, temperature)
            except _Skip:
                continue
            if text.strip():
                with open(cpath, "w", encoding="utf-8") as f:
                    json.dump({"text": text, "usage": usage, "model": m}, f, ensure_ascii=False)
            else:
                _log(f"{m}: empty response (not cached). Try a larger --max_tokens.")
            return self._wrap(text, usage, m)
        sys.exit("No model could answer (quota used up or errors, see [llm] lines above). "
                 "Re-run later: finished requests are served from the cache.")

    def _call(self, m, messages, max_tokens, temperature):
        rpm, _ = self._limits(m)
        for attempt in range(5):
            wait = 60.0 / rpm + 0.3 - (time.time() - self._last.get(m, 0))
            if wait > 0:
                time.sleep(wait)
            self._last[m] = time.time()
            try:
                text, usage = self._request(m, messages, max_tokens, temperature)
            except _Err as e:
                if e.kind == "daily":
                    self._write(model=m, status="exhausted")
                    _log(f"{m}: daily limit reached. {e.msg[:150]}")
                    raise _Skip()
                if e.kind == "rate":
                    s = 20 * (attempt + 1)
                    _log(f"{m}: 429 rate limit, sleeping {s}s")
                    time.sleep(s)
                    continue
                if e.kind == "server":
                    s = 5 * 2 ** attempt
                    _log(f"{m}: server/network error ({e.msg[:100]}), sleeping {s}s")
                    time.sleep(s)
                    continue
                if e.kind == "bad":
                    _log(f"{m}: request rejected: {e.msg[:250]}")
                    raise _Skip()
                sys.exit(f"{m}: unrecoverable error: {e.msg[:300]}")
            self._write(model=m, status="ok", tokens=usage["total_tokens"])
            self.stats["api_calls"] += 1
            self.stats["tokens"] += usage["total_tokens"]
            return text, usage
        _log(f"{m}: gave up after 5 attempts")
        raise _Skip()

    @staticmethod
    def _wrap(text, usage, model):
        return SimpleNamespace(
            model=model,
            choices=[SimpleNamespace(finish_reason="stop",
                                     message=SimpleNamespace(role="assistant", content=text))],
            usage=SimpleNamespace(**usage),
        )


class GeminiClient(_Base):
    provider = "gemini"

    def __init__(self, models):
        super().__init__(models)
        from google import genai
        from google.genai import types, errors
        self._types, self._errors = types, errors
        key = os.getenv("GEMINI_API_KEY")
        if not key:
            sys.exit("GEMINI_API_KEY is not set (check .env / envFile).")
        # preview models only exist on v1beta; the SDK default (v1) gives 404
        self.client = genai.Client(api_key=key, http_options=types.HttpOptions(api_version="v1beta"))

    def limits(self, m):
        return GEMINI_LIMITS.get(m, GEMINI_DEFAULT)

    def _request(self, m, messages, max_tokens, temperature):
        types, errors = self._types, self._errors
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
        # thinking tokens count against max_output_tokens -> add head-room
        pad = int(os.getenv("GEMINI_THINK_PAD", "2048"))
        cfg = types.GenerateContentConfig(system_instruction="\n".join(system) or None,
                                          max_output_tokens=max_tokens + pad,
                                          temperature=temperature)
        tb = os.getenv("GEMINI_THINKING_BUDGET")
        if tb not in (None, ""):
            cfg.thinking_config = types.ThinkingConfig(thinking_budget=int(tb))
        try:
            r = self.client.models.generate_content(model=m, contents=contents, config=cfg)
        except errors.APIError as e:
            low = str(e).lower()
            if e.code == 429:
                if "perday" in low or "per day" in low or "limit: 0" in low:
                    raise _Err("daily", str(e.message))
                raise _Err("rate", str(e.message))
            if e.code in (500, 502, 503, 504):
                raise _Err("server", f"{e.code}")
            if e.code in (400, 401, 403, 404):
                raise _Err("bad", f"code={e.code} {e.message}")
            raise _Err("fatal", f"code={e.code} {e.message}")
        except Exception as e:                      # httpx / proxy / timeout
            raise _Err("server", repr(e))
        u = r.usage_metadata
        usage = {"prompt_tokens": (getattr(u, "prompt_token_count", 0) or 0) if u else 0,
                 "completion_tokens": (getattr(u, "candidates_token_count", 0) or 0) if u else 0,
                 "total_tokens": (getattr(u, "total_token_count", 0) or 0) if u else 0}
        try:
            text = r.text or ""
        except Exception:
            text = ""
        return text, usage


class CompatClient(_Base):
    def __init__(self, provider, models):
        self.provider = provider
        super().__init__(models)
        import openai
        self._openai = openai
        cfg = COMPAT[provider]
        key = os.getenv(cfg["key_env"])
        if not key:
            sys.exit(f"{cfg['key_env']} is not set (check .env / envFile).")
        self._cfg = cfg
        self.client = openai.OpenAI(api_key=key, base_url=cfg["base_url"], max_retries=0, timeout=180)

    def limits(self, m):
        return self._cfg["rpm"], self._cfg["rpd"]

    def _request(self, m, messages, max_tokens, temperature):
        openai = self._openai
        try:
            r = self.client.chat.completions.create(model=m, messages=messages,
                                                    max_tokens=max_tokens, temperature=temperature)
        except openai.RateLimitError as e:
            low = str(e).lower()
            if "per-day" in low or "per day" in low or "daily" in low:
                raise _Err("daily", str(e))
            raise _Err("rate", str(e))
        except openai.APIStatusError as e:
            if e.status_code >= 500:
                raise _Err("server", str(e.status_code))
            if e.status_code in (400, 401, 403, 404):
                raise _Err("bad", f"code={e.status_code} {e}")
            raise _Err("fatal", f"code={e.status_code} {e}")
        except openai.APIConnectionError as e:      # includes timeouts
            raise _Err("server", repr(e))
        u = getattr(r, "usage", None)
        usage = {"prompt_tokens": getattr(u, "prompt_tokens", 0) or 0,
                 "completion_tokens": getattr(u, "completion_tokens", 0) or 0,
                 "total_tokens": getattr(u, "total_tokens", 0) or 0}
        return (r.choices[0].message.content or ""), usage


def build_client(provider, model, fallbacks=()):
    models = [model] + [m for m in fallbacks if m and m != model]
    if provider == "gemini":
        return GeminiClient(models)
    if provider in COMPAT:
        return CompatClient(provider, models)
    raise ValueError(f"unknown provider '{provider}', choose from {PROVIDERS}")
