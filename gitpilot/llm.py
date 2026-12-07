"""Minimal LLM client: Anthropic API or any OpenAI-compatible endpoint (OpenAI, OpenRouter, Groq, Ollama,
llama.cpp server ...).

It is deliberately forgiving, because every provider accepts a slightly different request:
  * a request the server rejects (HTTP 400/422) is re-sent in simpler formats (no temperature, other token-limit name,
    no token limit, system prompt folded into the first user message) and GitPilot remembers the one that worked;
  * messages are always "user / assistant / user ..." (local chat templates reject anything else);
  * for local models the history is trimmed to fit the context window;
  * "<think>...</think>" blocks of reasoning models are removed from the answer;
  * every failure becomes ONE readable LLMError that says what to do next.
"""
from __future__ import annotations

import json
import re
import time
from urllib.parse import urlparse

from . import __version__, chats, config, llamacpp

URLS = {
    "ollama": "http://localhost:11434/v1",
    "llamacpp": "http://localhost:8080/v1",
    "openai": "https://api.openai.com/v1",
}
USER_AGENT = f"GitPilot/{__version__}"

THINK_BLOCK = re.compile(r"<think(?:ing)?>.*?</think(?:ing)?>", re.S | re.I)
# models that spend hidden "thinking" tokens: those count against the output limit, so give them more room
REASONING_MODEL = re.compile(r"gpt-oss|(?:^|[/:_-])o[1-9](?:$|[-_:.])|gpt-5|deepseek-r1|(?:^|[^a-z])r1(?:[^a-z]|$)|qwq|qwen3|"
                             r"magistral|reasoner|thinking", re.I)
TEMPLATE_ERR = re.compile(r"role|system|template|jinja|alternate", re.I)
# llama-server answers 500 "The model produced output that does not match the expected peg-native format" when a small model
# is sent native tool definitions but writes its tool call in some other shape: retry without the native tool list
PARSE_ERR = re.compile(r"peg|native format|does not match the expected|failed to parse|parse.{0,20}(?:tool|output|chat)|"
                       r"chat format|tool.?call", re.I)
CONTINUE_PROMPT = ("Your last message was cut off because it hit the length limit. It ended with: <<{tail}>>\n"
                   "Continue from exactly that point: first repeat those last words, then go on and finish the message. "
                   "Do not restart, do not summarize, do not add an intro. If you were writing a tool block, finish it.")
CONTEXT_ERR = re.compile(r"context|exceed|too long|n_ctx|too many tokens|maximum.{0,20}length", re.I)
NOT_A_FORMAT_PROBLEM = re.compile(
    r"api[ _-]?key|unauthori[sz]ed|authenticat|permission|quota|billing|credit|rate.?limit|does not exist|not found|"
    r"decommission|no such model|invalid model|unknown model|model_not_found|access to it", re.I)


class LLMError(Exception):
    pass


class RateLimitError(LLMError):
    """HTTP 429 that did not clear after GitPilot's automatic waits.
    `wait` = seconds the provider asked for (0 if unknown); `hopeless` = waiting cannot help (one request is bigger than the
    whole per-minute limit, the daily quota is used up, or the account has no credit)."""

    def __init__(self, message: str, wait: float = 0.0, hopeless: bool = False):
        super().__init__(message)
        self.wait = wait
        self.hopeless = hopeless


_WAIT_TOKEN = re.compile(r"(\d+(?:\.\d+)?)\s*(ms|[dhms])(?![a-z])", re.I)
_WAIT_TEXT = re.compile(r"(?:try again|retry|wait|resets?)\s*(?:in|after)?\s*((?:\d+(?:\.\d+)?\s*(?:ms|[dhms])(?![a-z])\s*)+)", re.I)
_LIMIT_NUMBERS = re.compile(r"Limit\s+(\d+),\s*Used\s+(\d+),\s*Requested\s+(\d+)", re.I)
_NO_CREDIT = re.compile(r"insufficient_quota|exceeded your current quota|billing (?:hard )?limit|out of credit|no credit", re.I)
_PER_DAY = re.compile(r"per day|\bTPD\b|\bRPD\b|daily", re.I)
_UNITS = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0}


def parse_wait(text: str, headers: dict | None = None) -> float:
    """Seconds a rate-limit answer asks us to wait: the Retry-After header, or 'try again in 6.69s' / '1m5.2s' / '250ms' in the
    message. 0.0 when the provider did not say."""
    ra = str((headers or {}).get("retry-after", "")).strip()
    if ra.replace(".", "", 1).isdigit():
        return float(ra)
    m = _WAIT_TEXT.search(text or "")
    if not m:
        return 0.0
    return sum(float(n) * _UNITS[u.lower()] for n, u in _WAIT_TOKEN.findall(m.group(1)))


def rate_hopeless(message: str, wait: float) -> bool:
    """True when waiting will not fix a 429, so GitPilot should say so instead of waiting."""
    nums = _LIMIT_NUMBERS.search(message or "")
    if nums and int(nums.group(3)) > int(nums.group(1)):      # "Limit 8000 ... Requested 9000": it can never fit
        return True
    if _NO_CREDIT.search(message or ""):
        return True
    return bool(_PER_DAY.search(message or "")) and wait > 900


class _NetworkError(LLMError):
    """The request never got an HTTP answer (offline, refused, proxy, TLS, timeout ...)."""


def clean_reply(text: str) -> str:
    """Remove reasoning blocks (<think>...</think>) that some models put in front of the real answer."""
    t = THINK_BLOCK.sub("", text or "")
    low = t.lower()
    if "</think>" in low:                       # the opening tag was added by the chat template, only the closing one is left
        t = t[low.rindex("</think>") + len("</think>"):]
    elif low.lstrip().startswith("<think>"):    # thinking that never ended (cut off): there is no answer in it
        t = ""
    return t.strip()


def _error_message(text: str) -> tuple:
    """(readable message, True when it is a JSON error from a real API / False for empty, HTML or plain text)."""
    t = (text or "").strip()
    if not t:
        return "", False
    try:
        d = json.loads(t)
    except ValueError:
        return re.sub(r"\s+", " ", t)[:300], False
    if isinstance(d, dict):
        err = d.get("error")
        if isinstance(err, dict):
            return str(err.get("message") or err.get("error") or json.dumps(err))[:400], True
        if isinstance(err, str):
            return err[:400], True
        if d.get("message"):
            return str(d["message"])[:400], True
    return t[:300], True


class _Fail:
    """An HTTP error answer (status >= 400)."""

    def __init__(self, r, url: str):
        self.status = r.status_code
        self.reason = r.reason or ""
        self.url = url
        self.headers = {str(k).lower(): str(v) for k, v in r.headers.items()}
        self.message, self.from_api = _error_message(r.text or "")
        self.wait = parse_wait(self.message, self.headers) if self.status == 429 else 0.0
        self.hopeless = self.status == 429 and rate_hopeless(self.message, self.wait)


def _system_proxy(url: str) -> bool:
    """True when this PC sends the traffic to `url` through a proxy (env variables or the Windows proxy settings)."""
    try:
        import urllib.request
        return bool(urllib.request.getproxies()) and not urllib.request.proxy_bypass(urlparse(url).hostname or "")
    except Exception:
        return False


def _fit(messages: list, budget: int) -> list:
    """Drop the oldest messages until the text fits `budget` characters (the context window of a local model)."""
    msgs = [dict(m) for m in messages]
    while len(msgs) > 1 and sum(len(m["content"]) for m in msgs) > budget:
        msgs.pop(0)
    while msgs and msgs[0]["role"] != "user":
        msgs.pop(0)
    if not msgs:
        msgs = [{"role": "user", "content": messages[-1]["content"]}]
    if len(msgs[0]["content"]) > budget:
        msgs[0]["content"] = "[...earlier part cut to fit the model]\n" + msgs[0]["content"][-budget:]
    return msgs


def stitch(a: str, b: str) -> str:
    """Join a cut-off reply `a` with its continuation `b` (the model was asked to repeat the last words, so drop the repeat)."""
    if not a:
        return b
    if not b:
        return a
    tail = a[-80:]
    for n in range(min(len(tail), len(b)), 7, -1):      # the end of a == the start of b
        if b.startswith(tail[-n:]):
            return a + b[n:]
    if len(a) >= 24:                                    # the model added a few words before repeating the end
        probe = a[-24:]
        i = b.find(probe)
        if 0 <= i <= 160:
            return a + b[i + len(probe):]
    inside_fence = a.count("```") % 2 == 1              # e.g. a tool block cut in the middle of its JSON: no space
    glue = "" if (inside_fence or a[-1].isspace() or b[0].isspace() or b[0] in ".,;:!?)]}'\"") else " "
    return a + glue + b


def ollama_models(base_url: str = "", timeout: float = 3.0):
    """Names of the models installed in Ollama, or None when Ollama does not answer at that address."""
    import requests

    root = llamacpp.normalize_url(base_url or URLS["ollama"])
    root = root[:-3] if root.endswith("/v1") else root
    try:
        with requests.Session() as sess:
            sess.trust_env = False
            r = sess.get(root + "/api/tags", timeout=timeout)
        if r.status_code != 200:
            return None
        return [m["name"] for m in r.json().get("models", []) if isinstance(m, dict) and m.get("name")]
    except Exception:
        return None


def list_models(cfg: dict, timeout: float = 12.0):
    """Models the provider offers for this key. Returns (names, error): names is a sorted list or None on failure."""
    import requests

    prov = cfg.get("provider", "")
    try:
        if prov == "ollama":
            names = ollama_models(cfg.get("base_url", ""))
            return (names, "") if names else (None, "Ollama is not answering or has no models.")
        key = (config.api_key(cfg) or "").strip().strip("\"'").strip()
        if prov == "anthropic":
            base = str(cfg.get("base_url") or "https://api.anthropic.com").strip().rstrip("/")
            if base.endswith("/v1/messages"):
                base = base[: -len("/v1/messages")]
            if not key:
                return None, "No API key."
            url, headers = base + "/v1/models?limit=100", {"x-api-key": key, "anthropic-version": "2023-06-01",
                                                          "user-agent": USER_AGENT}
        else:
            base = LLM(dict(cfg))._base_url()
            url, headers = base + "/models", {"user-agent": USER_AGENT}
            if key:
                headers["authorization"] = "Bearer " + key
        with requests.Session() as sess:
            sess.trust_env = True
            r = sess.get(url, headers=headers, timeout=timeout)
        if r.status_code != 200:
            msg, _ = _error_message(r.text or "")
            if r.status_code in (400, 401, 403):
                return None, "the API key was rejected. Run /setup and paste it again"
            return None, f"HTTP {r.status_code}" + (f": {msg}" if msg else "")
        data = r.json()
        items = data.get("data") if isinstance(data, dict) else data
        names = sorted({str(m.get("id") or m.get("name") or "") for m in (items or []) if isinstance(m, dict)} - {""})
        return (names, "") if names else (None, "The service returned no models.")
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"


def probe(cfg: dict) -> list:
    """Try the model-list request in a few ways and report what came back (for /doctor). Returns [(what, result)]."""
    import requests

    rows = []
    key = config.api_key(cfg)
    rows.append(("key", f"{len(key)} chars, starts '{key[:4]}', ends '{key[-3:]}'" if key else "none found"))
    if cfg.get("provider") == "anthropic":
        url, auth = "https://api.anthropic.com/v1/models", {"x-api-key": key, "anthropic-version": "2023-06-01"}
    else:
        url, auth = LLM(dict(cfg))._base_url() + "/models", {"authorization": "Bearer " + key} if key else {}
    rows.append(("url", url))
    for label, env, ua in (("normal", True, True), ("without proxy", False, True), ("plain headers", False, False)):
        h = dict(auth)
        if ua:
            h["user-agent"] = USER_AGENT
        try:
            with requests.Session() as sess:
                sess.trust_env = env
                r = sess.get(url, headers=h, timeout=12)
            rows.append((label, f"HTTP {r.status_code}" + (" (empty answer)" if not (r.text or "").strip() else "")))
        except Exception as e:
            rows.append((label, f"{type(e).__name__}"))
    return rows

_noted: set = set()
_SESSIONS: dict = {}        # trust_env -> requests.Session, kept alive so each step of a chat skips the TCP/TLS handshake


def _session(trust_env: bool):
    import requests

    sess = _SESSIONS.get(trust_env)
    if sess is None:
        sess = _SESSIONS[trust_env] = requests.Session()
        sess.trust_env = trust_env
    return sess


def _drop_session(trust_env: bool) -> None:
    sess = _SESSIONS.pop(trust_env, None)
    if sess is not None:
        try:
            sess.close()
        except Exception:
            pass


def _note_once(text: str) -> None:
    if text in _noted:
        return
    _noted.add(text)
    try:
        from . import ui
        ui.dim(text)
    except Exception:
        pass


def _pause(text: str, seconds: float) -> None:
    """Tell the user why GitPilot is waiting, then wait (Ctrl+C still stops it)."""
    try:
        from . import ui
        ui.dim(text)
    except Exception:
        pass
    end = time.monotonic() + max(0.0, seconds)
    while True:
        left = end - time.monotonic()
        if left <= 0:
            break
        time.sleep(min(0.25, left))


class LLM:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.provider = cfg.get("provider", "none")
        self._variant = 0           # request format (index into the ladder) that worked last time
        self._direct = False        # True once a system proxy was found to break the requests
        self.truncated = False      # the last answer stopped because of the token limit (finish_reason "length")
        self.cut_off = False        # ... and auto-continue could not finish it

    @property
    def available(self) -> bool:
        if self.provider == "none" or not self.cfg.get("model"):
            return False
        return bool(config.api_key(self.cfg)) or self.provider in config.LOCAL_PROVIDERS or (
            self.provider == "openai" and bool(self.cfg.get("base_url"))
        )

    @property
    def label(self) -> str:
        return f"{self.provider}:{self.cfg.get('model')}" if self.available else "no AI configured"

    # ------------------------------------------------------------------ public
    def chat(self, messages: list, system: str = "", max_tokens: int | None = None, tools: list | None = None,
             auto_continue: bool = False, on_continue=None) -> str:
        """Ask the model. With auto_continue=True a reply that was cut off by the token limit is continued automatically
        (up to cfg["max_continues"] times) and returned as ONE complete text. `self.cut_off` is True when it is still cut."""
        self.cut_off = False
        text = self._chat_once(messages, system, max_tokens, tools)
        if not auto_continue:
            return text
        rounds = int(self.cfg.get("max_continues", 5))
        saved = self._variant
        try:
            for n in range(rounds):
                if not self.truncated or not text:
                    break
                if on_continue:
                    on_continue(n + 1)
                more = self._chat_once(list(messages) + [
                    {"role": "assistant", "content": text},
                    {"role": "user", "content": CONTINUE_PROMPT.format(tail=text[-60:])}], system, max_tokens, None)
                if not more.strip():
                    break
                text = stitch(text, more)
        finally:
            self._variant = saved
        self.cut_off = bool(self.truncated)
        return text

    def _chat_once(self, messages: list, system: str = "", max_tokens: int | None = None, tools: list | None = None) -> str:
        self.truncated = False
        if not self.available:
            raise LLMError("No AI configured. Run `python GitPilot.py setup`.")
        max_tokens = int(max_tokens or self.cfg.get("max_tokens", 2048))
        if REASONING_MODEL.search(str(self.cfg.get("model", ""))):
            max_tokens = max(max_tokens, 4096)      # hidden thinking tokens count against the limit
        key = (config.api_key(self.cfg) or "").strip().strip("\"'").strip()
        if key and not key.isascii():
            raise LLMError("The API key has characters that are not allowed (letters/digits/dashes only). "
                           "Copy it again from your provider and run `python GitPilot.py setup`.")
        messages = chats.merge_roles(messages)
        if not messages:
            raise LLMError("Nothing to send: the message was empty.")
        if self.provider == "llamacpp":      # start / reach the local llama.cpp server first
            try:
                self.cfg = dict(self.cfg, base_url=llamacpp.ensure_running(self.cfg))
            except llamacpp.LlamaError as e:
                raise LLMError(str(e))
            if llamacpp.managed(self.cfg) and llamacpp._proc is not None:
                key = llamacpp.managed_key()        # the server GitPilot started itself is protected by its own key
        if self.provider == "anthropic":
            return self._anthropic(messages, system, max_tokens, key)
        return self._openai_compatible(messages, system, max_tokens, key, tools or [])

    # ------------------------------------------------------------------ OpenAI-compatible
    def _base_url(self) -> str:
        base = config.clean_url(self.cfg.get("base_url") or URLS.get(self.provider, URLS["openai"])).strip("\"'").rstrip("/")
        if "://" not in base:       # "localhost:11434" / "192.168.1.20:11434" / "api.groq.com/openai/v1"
            base = ("http://" if self.provider in config.LOCAL_PROVIDERS or llamacpp.is_local("http://" + base) else "https://") + base
        for tail in ("/chat/completions", "/completions"):      # accept a pasted full endpoint
            if base.endswith(tail):
                base = base[: -len(tail)].rstrip("/")
        if self.provider in config.LOCAL_PROVIDERS and not base.endswith("/v1"):
            base += "/v1"           # Ollama / llama-server answer on /v1/chat/completions
        return base

    def _ladder(self, host: str, use_tools: bool = False) -> list:
        """Request formats to try, from the most featureful to the most basic. With tools, the formats that still send
        the tool list come first and the ones without it last (a server or model that rejects tools still works)."""
        openai_host = host == "api.openai.com"
        tok0 = "max_completion_tokens" if openai_host else "max_tokens"
        tok1 = "max_tokens" if openai_host else "max_completion_tokens"
        t = use_tools
        steps = [
            dict(sys="role", tok=tok0, temp=not openai_host, extras=True, tools=t),
            dict(sys="role", tok=tok0, temp=False, extras=False, tools=t),
            dict(sys="role", tok=tok1, temp=False, extras=False, tools=t),
            dict(sys="role", tok=None, temp=False, extras=False, tools=t),
            dict(sys="role", tok=tok0, temp=False, extras=False, tools=False),
            dict(sys="role", tok=None, temp=False, extras=False, tools=False),
            dict(sys="fold", tok=tok0, temp=False, extras=False, tools=False),
            dict(sys="fold", tok=None, temp=False, extras=False, tools=False),
        ]
        out: list = []
        for step in steps:
            if step not in out:
                out.append(step)
        return out

    def _openai_body(self, v: dict, messages: list, system: str, max_tokens: int, budget: int, tools: list) -> dict:
        msgs = _fit(messages, budget) if budget else [dict(m) for m in messages]
        if system:
            if v["sys"] == "role":
                msgs = [{"role": "system", "content": system}] + msgs
            else:   # chat templates without a system role (Gemma, some Mistral ...): put the instructions in the first user message
                msgs[0]["content"] = f"[Instructions]\n{system}\n\n[Conversation]\n{msgs[0]['content']}"
        body: dict = {"model": self.cfg["model"], "messages": msgs}
        if v["tok"]:
            body[v["tok"]] = max_tokens
        if v["temp"]:
            body["temperature"] = self.cfg.get("temperature", 0.2)
        if v.get("tools") and tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        if v["extras"] and self.provider == "llamacpp":
            body["cache_prompt"] = True     # reuse the already-processed system prompt on the next message
        return body

    def _openai_compatible(self, messages: list, system: str, max_tokens: int, key: str, tools: list) -> str:
        base = self._base_url()
        url = base + "/chat/completions"
        host = (urlparse(base).hostname or "").lower()
        is_local_url = llamacpp.is_local(base)
        local = self.provider in config.LOCAL_PROVIDERS and is_local_url
        if self.provider == "openai" and not key and not is_local_url:
            env = config.env_key_name(self.cfg)
            raise LLMError("This service needs an API key but none is saved. Run /setup and paste your key"
                           + (f" (or set the {env} environment variable)" if env else "") + "."
                           + (" Groq keys: https://console.groq.com/keys" if "groq.com" in host else ""))
        headers = {"content-type": "application/json", "user-agent": USER_AGENT}
        if key:
            headers["authorization"] = f"Bearer {key}"
        budget = 0
        if local:
            ctx = int(self.cfg.get("llamacpp_ctx", 8192)) if self.provider == "llamacpp" else 8192
            budget = max(2000, (ctx - min(max_tokens, ctx // 4)) * 3 - len(system))      # ~3 characters per token
        use_tools = bool(tools)         # a server / model without tool support rejects it: the ladder then drops the tools
        ladder = self._ladder(host, use_tools)
        start = self._variant if self._variant < len(ladder) else 0
        no_tools_at = next((n for n, v in enumerate(ladder) if not v["tools"]), None) if use_tools else None

        def make(i: int, shrink: float) -> dict:
            return self._openai_body(ladder[i], messages, system, max_tokens, int(budget * shrink), tools if use_tools else [])

        def fixable(f: _Fail) -> bool:
            """Could a simpler request format help? (Not for a wrong key / unknown model / quota.)"""
            if f.status not in (400, 422, 500) or NOT_A_FORMAT_PROBLEM.search(f.message):
                return False
            return bool(TEMPLATE_ERR.search(f.message) or PARSE_ERR.search(f.message)) if f.status == 500 else True

        return self._run(url, headers, local, make, len(ladder), start, fixable, shrinkable=local, direct_retry=not local,
                         no_tools_at=no_tools_at)

    # ------------------------------------------------------------------ Anthropic
    def _anthropic(self, messages: list, system: str, max_tokens: int, key: str) -> str:
        url = str(self.cfg.get("base_url") or "https://api.anthropic.com").strip().rstrip("/")
        url = (url[: -len("/v1/messages")] if url.endswith("/v1/messages") else url) + "/v1/messages"
        if not key:
            raise LLMError("No Anthropic API key. Run /setup and paste it (or set the ANTHROPIC_API_KEY environment variable).")
        headers = {"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json",
                   "user-agent": USER_AGENT}

        def make(i: int, shrink: float) -> dict:
            body = {"model": self.cfg["model"], "max_tokens": max_tokens, "messages": messages}
            if system:
                body["system"] = system
            return body

        return self._run(url, headers, False, make, 1, 0, lambda f: False, shrinkable=False, direct_retry=True)

    # ------------------------------------------------------------------ sending
    def _run(self, url, headers, local, make, count, start, fixable, shrinkable, direct_retry, no_tools_at=None) -> str:
        """Send the request, walking down the format ladder on 'bad request' errors. Raises LLMError."""
        modes = [self._direct]
        if direct_retry and not self._direct and _system_proxy(url):
            modes.append(True)      # a failing system proxy / VPN is a common reason for empty 400/403/502 answers
        first_fail = None
        net_error = None
        for direct in modes:
            try:
                out = self._ladder_run(url, headers, local, make, count, start, fixable, shrinkable, direct, no_tools_at)
            except _NetworkError as e:
                net_error = net_error or e
                continue
            if isinstance(out, str):
                if direct and not self._direct:
                    self._direct = True
                    _note_once("(Your system proxy/VPN broke the request, so GitPilot now connects directly.)")
                return out
            first_fail = first_fail or out
            if out.from_api or out.status in (401, 404, 429):      # a real answer from the API: a proxy is not the problem
                break
        if first_fail is not None:
            if first_fail.status == 429:
                raise RateLimitError(self._explain(first_fail, url, local), first_fail.wait, first_fail.hopeless)
            raise LLMError(self._explain(first_fail, url, local))
        raise net_error  # type: ignore[misc]

    def _ladder_run(self, url, headers, local, make, count, start, fixable, shrinkable, direct, no_tools_at=None):
        i, shrink, first = start, 1.0, None
        while i < count:
            r = self._post(url, headers, make(i, shrink), local, direct)
            if r.status_code < 400:
                self._variant = i
                return self._parse(r)
            f = _Fail(r, url)
            first = first or f
            if shrinkable and shrink > 0.3 and f.status in (400, 413, 500) and CONTEXT_ERR.search(f.message):
                shrink /= 2         # the prompt is longer than the model's context window: send less history
                continue
            if fixable(f):
                i += 1
                if no_tools_at is not None and i < no_tools_at and (re.search(r"\btools?\b|function", f.message, re.I)
                                                                   or PARSE_ERR.search(f.message)):
                    i = no_tools_at         # "tool choice is none" / "does not support tools": stop sending the tool list
                continue
            break
        return first

    def _post(self, url: str, headers: dict, body: dict, local: bool, direct: bool):
        import requests

        trust = not (local or direct)                       # local servers / direct mode: ignore proxy settings
        fresh_retry = False
        server_tries = 0                                    # 502 / 503 / 504 / 529
        rate_tries, rate_waited = 0, 0.0                    # 429
        max_rate_tries = int(self.cfg.get("rate_limit_retries", 12))
        max_rate_wait = float(self.cfg.get("rate_limit_max_wait", 600))     # total seconds one request may wait out a rate limit
        while True:
            try:
                r = _session(trust).post(url, headers=headers, json=body, timeout=(10, 1800 if local else 300))
            except requests.ConnectionError as e:
                if not isinstance(e, (requests.exceptions.ProxyError, requests.exceptions.SSLError)) and not fresh_retry:
                    fresh_retry = True                      # a kept-alive connection the server closed meanwhile: retry on a new one
                    _drop_session(trust)
                    try:
                        r = _session(trust).post(url, headers=headers, json=body, timeout=(10, 1800 if local else 300))
                    except requests.ReadTimeout:
                        raise _NetworkError(f"No answer from {url} in time.")
                    except requests.RequestException as e2:
                        raise _NetworkError(self._network_message(url, e2, local))
                else:
                    raise _NetworkError(self._network_message(url, e, local))
            except requests.ReadTimeout:
                hint = ("The local model is too slow on this PC (CPU-only, big prompt). Use a smaller / faster model, set GPU "
                        "layers to 99 in /setup if you have a GPU, or use a cloud API key.") if local else "The server took too long."
                tail = llamacpp.log_tail(5) if self.provider == "llamacpp" else ""
                raise _NetworkError(f"No answer from {url} in time. {hint}" + (f"\nLast server log lines:\n{tail}" if tail else ""))
            except requests.RequestException as e:
                raise _NetworkError(self._network_message(url, e, local))
            except Exception as e:      # bad header / encoding / anything odd inside requests
                raise LLMError(f"Request to {url} failed: {type(e).__name__}: {e}")
            if r.status_code in (502, 503, 504, 529) and server_tries < 2:
                server_tries += 1
                wait = r.headers.get("retry-after", "")
                time.sleep(min(float(wait), 10.0) if wait.replace(".", "", 1).isdigit() else 2 * server_tries)
                continue
            if r.status_code == 429:
                # Rate limit (e.g. Groq "tokens per minute"): wait as long as the provider says, then send the SAME request again,
                # so the chat / tool step carries on exactly where it was instead of failing.
                fail = _Fail(r, url)
                if not fail.hopeless and rate_tries < max_rate_tries:
                    pause = (fail.wait + 0.75) if fail.wait else min(5.0 * (rate_tries + 1), 30.0)
                    if rate_waited + pause <= max_rate_wait:
                        rate_tries += 1
                        rate_waited += pause
                        _pause(f"(Rate limit reached - waiting {pause:.0f}s, then trying again automatically "
                               f"[{rate_tries}/{max_rate_tries}]...)", pause)
                        continue
            return r

    def _network_message(self, url: str, e: Exception, local: bool) -> str:
        import requests

        short = re.sub(r"\s+", " ", str(e))[:160]
        if isinstance(e, requests.exceptions.ProxyError):
            return f"Cannot reach {url}: your proxy / VPN refused the connection ({short}). Turn it off or fix its settings."
        if isinstance(e, requests.exceptions.SSLError):
            return (f"Secure connection to {url} failed ({short}). Check the PC's date/time, and whether an antivirus / "
                    "VPN / school or work network is intercepting HTTPS.")
        if local and self.provider == "ollama":
            return (f"Ollama is not running at {url}. Start the Ollama app (or run `ollama serve`) and try again. "
                    "Not installed? https://ollama.com")
        if local:
            return f"Cannot reach the local server at {url}. Is it running? ({short})"
        return f"Cannot reach {url}: {short}. Check your internet connection, VPN / firewall and the URL."

    def _explain(self, f: _Fail, url: str, local: bool) -> str:
        s, model = f.status, self.cfg.get("model")
        detail = f.message
        key_hint = "Run /setup and paste the API key again."
        if s in (401, 403) or (s == 400 and not detail):
            # an empty 400 from a cloud service almost always means a malformed key (stray space / hidden character)
            what = "The API key was rejected" if s != 403 else "Access was denied"
            hint = f"{what}. {key_hint}"
            if s == 403:
                hint += " (A VPN or blocked network can cause this too.)"
        elif s == 404:
            hint = (f"Model '{model}' is not installed. Run: ollama pull {model}" if self.provider == "ollama" else
                    f"Model '{model}' was not found. Type /model to see the models you can use.")
        elif s == 429:
            if f.hopeless:
                hint = ("Waiting will not fix this: the request is bigger than the model's limit, or the quota / credit is used up. "
                        "Pick another model with /model, or check your plan.")
            else:
                hint = "Rate limit is still active after GitPilot waited and retried. Wait a minute, or pick another model with /model."
        elif s == 413:
            hint = "The request is too large for this model. Start a /new chat."
        elif s >= 500:
            hint = "The server had a problem. Try again, or pick another model with /model."
            tail = llamacpp.log_tail(5) if self.provider == "llamacpp" else ""
            if tail:
                hint += f"\nLast llama-server log lines:\n{tail}"
        else:
            hint = f"The model '{model}' may not be right. Type /model to see the models you can use."
        head = f"{self.provider} API error {s}"
        return f"{head}: {detail}\n{hint}" if detail else f"{head}\n{hint}"

    # ------------------------------------------------------------------ parsing
    @staticmethod
    def _native_calls(tool_calls) -> str:
        """Native tool_calls -> the ```tool JSON blocks GitPilot's agent loop already understands."""
        blocks = []
        for c in tool_calls if isinstance(tool_calls, list) else []:
            fn = (c.get("function") if isinstance(c, dict) else None) or {}
            name, args = str(fn.get("name") or ""), fn.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args) if args.strip() else {}
                except ValueError:
                    args = {}
            if not isinstance(args, dict):
                args = {}
            if name in ("tool", "tools", "function") and args.get("tool"):      # some models wrap the real name in "tool"
                name, args = str(args["tool"]), (args.get("args") if isinstance(args.get("args"), dict) else {})
            if name:
                blocks.append("```tool\n" + json.dumps({"tool": name, "args": args}, ensure_ascii=False) + "\n```")
        return "\n".join(blocks)

    def _parse(self, r) -> str:
        """Pull the reply text out of the response; any unexpected shape becomes a readable LLMError."""
        try:
            data = r.json()
        except ValueError:
            raise LLMError(f"{self.provider} returned something that is not JSON - is the URL right? "
                           f"First bytes: {r.text[:120]!r}")
        if not isinstance(data, dict):
            raise LLMError(f"Unexpected reply from {self.provider}: {str(data)[:200]}")
        if data.get("error"):
            err = data["error"]
            raise LLMError(f"{self.provider} error: {(err.get('message') if isinstance(err, dict) else err) or err}")
        if self.provider == "anthropic":
            blocks = data.get("content")
            if isinstance(blocks, str):
                return blocks.strip()
            self.truncated = data.get("stop_reason") == "max_tokens"
            return "".join(b.get("text", "") for b in (blocks or []) if isinstance(b, dict) and b.get("type") == "text").strip()
        choices = data.get("choices")
        if not choices or not isinstance(choices, list) or not isinstance(choices[0], dict):
            raise LLMError(f"{self.provider} reply has no answer in it: {str(data)[:200]}")
        message = choices[0].get("message") or {}
        content = message.get("content", choices[0].get("text"))
        if isinstance(content, list):   # some servers return a list of parts
            content = "".join(c.get("text", "") if isinstance(c, dict) else str(c) for c in content)
        text = clean_reply(content or "")
        calls = self._native_calls(message.get("tool_calls"))
        self.truncated = choices[0].get("finish_reason") == "length" and not calls
        if calls:                       # the model used native tool calling: hand it to the agent as a ```tool block
            text = (text + "\n\n" if text else "") + calls
        if not text and choices[0].get("finish_reason") == "length":
            raise LLMError("The model used all its output tokens before it wrote an answer (reasoning models 'think' first). "
                           "Raise \"max_tokens\" in ~/.gitpilot/config.json (try 8192) or pick a model that does not think.")
        return text
