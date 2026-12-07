# Local Chat — a small, stateless Streamlit front-end for the inference server(s) on the box it runs on
# (vLLM, Splash, NInfer, SGLang, llama-server, anything OpenAI-compatible). https://github.com/mike-nott/local-chat
# Nothing to configure: it names itself after the machine, finds the inference servers and MCP servers listening on
# this box, and asks each model what thinking levels it takes. The one file it writes is settings.toml, and only
# when you add an MCP server or its token in the sidebar. Conversations stay in the browser session.
import base64, html, itertools, json, os, re, socket, subprocess, sys, threading, time, tomllib, urllib.parse
from concurrent.futures import ThreadPoolExecutor
import requests, streamlit as st

VERSION = "1.1"                                          # bump for notable changes, with a matching git tag (v1.0)
HERE = os.path.dirname(os.path.abspath(__file__))
SETTINGS_PATH = os.path.join(HERE, "settings.toml")
LEGACY_PATH = os.path.join(HERE, "servers.toml")         # before settings.toml: its MCP entries are carried across once

PROFILES = {   # fallback when the server can't show its prompt (NInfer): Thinking levels by model family, matched on the model id.
    # The server's default level is unknown here, so none starts selected (effort_default None) and nothing is sent until one is picked.
    "glm":      dict(effort=["low", "high", "max"],     effort_default=None, thinking_toggle=False),
    "qwen4":    dict(effort=["low", "high", "xhigh"],   effort_default=None, thinking_toggle=True),
    "qwen":     dict(effort=["low", "medium", "xhigh"], effort_default=None, thinking_toggle=True),
    "deepseek": dict(effort=["low", "high", "max"],     effort_default=None, thinking_toggle=True),
    "generic":  dict(effort=None,                       effort_default=None, thinking_toggle=False),
}
# How each engine takes the thinking settings and which field prior reasoning goes back in.
#   kwargs: chat_template_kwargs {reasoning_effort, enable_thinking}   top: top-level reasoning_effort, "none" = off
ENGINES = {
    "vllm":         dict(label="vLLM",         thinking="kwargs", passback="reasoning"),
    "llama-server": dict(label="llama-server", thinking="kwargs", passback="reasoning_content"),
    "splash":       dict(label="Splash",       thinking="top",    passback="reasoning_content"),
    "ninfer":       dict(label="NInfer",       thinking="top",    passback="reasoning_content"),
    "sglang":       dict(label="SGLang",       thinking="top",    passback="reasoning_content"),
    "openai":       dict(label="OpenAI API",   thinking=None,     passback=None),   # anything else: plain chat, no thinking settings
}
OWNED_BY = {"vllm": "vllm", "splash": "splash", "ninfer": "ninfer", "sglang": "sglang", "llamacpp": "llama-server"}   # /v1/models owned_by → engine
RENDERS = ("vllm", "sglang", "llama-server")  # engines that show the prompt a request would build (level detection)
EFFORTS = ["minimal", "low", "medium", "high", "xhigh", "max"]          # the OpenAI effort names, lowest first
EFFORT_LABEL = {"xhigh": "XHigh"}             # display names where capitalize() is wrong
TOOL_ROUNDS = list(range(1, 31))              # Tools → Tool rounds: rounds of tool calls one reply may take (a video render polls
TOOL_ROUNDS_DEFAULT = 20                      # wait_for_job across several); the round after the last answers without tools
TOOL_CHARS = [4000, 8000, 16000, 24000, 32000, 48000, 64000, 96000, 128000]   # Tools → Tool result size: what of one result goes back to the
TOOL_CHARS_DEFAULT = 64000                    # model. Prompt processing is the slow part on small boxes, so bigger costs time
LIMIT_NOTE = "Tool limit reached: answer now from what you have, without calling any more tools."
STATUS_TIMEOUT = 15                           # seconds for an MCP server's server_status (comfy-mcp checks every ComfyUI server)


# ---- names -------------------------------------------------------------------------------------------------------
def tidy_name(name):
    """'spark-1' → 'Spark 1', 'ai-server-1' → 'AI Server 1', 'dgx-sparks' → 'DGX Sparks', 'MacBook Pro' unchanged.
    Short words with no vowels are initials (DGX, GPU, RTX)."""
    def word(w):
        if w.lower() == "ai" or (len(w) <= 4 and w.isalpha() and not re.search(r"[aeiouy]", w, re.I)): return w.upper()
        return w[:1].upper() + w[1:]
    return " ".join(word(w) for w in re.split(r"[-_\s]+", name or "") if w)

def model_name(mid):
    """A model id as shown: without any leading folders (Atomic/Qwen4-35B → Qwen4-35B, /models/x.gguf → x.gguf). The full
    id is still what is sent to the server."""
    return re.split(r"[/\\]", (mid or "").rstrip("/\\"))[-1] or mid or ""

def page_title(url, machine):
    """The name in the address the page was opened with (its Tailscale name: dgx-sparks.….ts.net → DGX Sparks), else the
    computer's. Where both name the same thing (macbook-pro / MacBook Pro), the computer's spelling wins."""
    host = urllib.parse.urlsplit(url or "").hostname or ""
    if not host or host == "localhost" or re.fullmatch(r"[\d.]+|[\da-f:]+", host): return machine
    label = host.split(".")[0]
    flat = lambda x: re.sub(r"[^a-z0-9]", "", x.lower())
    return machine if flat(label) == flat(machine) else tidy_name(label) or machine

@st.cache_resource(show_spinner=False)
def machine_title():
    """The computer's name, tidied. Read once per process."""
    name = ""
    if sys.platform == "darwin":
        try: name = subprocess.run(["scutil", "--get", "ComputerName"], capture_output=True, text=True, timeout=2).stdout.strip()
        except Exception: pass
    return tidy_name(name or socket.gethostname().split(".")[0]) or "Local Chat"

def mcp_name(server_name):
    """comfy-mcp or comfy → Comfy-MCP."""
    words = [w for w in re.split(r"[-_\s]+", server_name or "") if w]
    if not any(w.lower() == "mcp" for w in words): words.append("MCP")
    return "-".join("MCP" if w.lower() == "mcp" else w[:1].upper() + w[1:] for w in words)


# ---- settings.toml: saved MCP servers only (name, url, token, optional timeout and [mcp.tool_defaults.<tool>]) --------
def toml_value(v): return json.dumps(v)       # str/int/float/bool: JSON's spelling is valid TOML
def toml_key(k): return k if re.fullmatch(r"[A-Za-z0-9_-]+", k) else json.dumps(k)

def settings_text(mcps):
    out = ["# Local Chat settings, written by the app: the MCP servers added in the sidebar. Tokens are secrets.", ""]
    for m in mcps:
        out.append("[[mcp]]")
        out += [f"{k} = {toml_value(m[k])}" for k in ("name", "url", "token", "timeout") if m.get(k) is not None]
        for tool, args in (m.get("tool_defaults") or {}).items():
            out.append(f"[mcp.tool_defaults.{toml_key(tool)}]")
            out += [f"{toml_key(k)} = {toml_value(v)}" for k, v in args.items()]
        out.append("")
    return "\n".join(out)

def save_settings(mcps):
    """Rewrite settings.toml, readable by this user only (it holds tokens)."""
    tmp = SETTINGS_PATH + ".tmp"
    with os.fdopen(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as f: f.write(settings_text(mcps))
    os.replace(tmp, SETTINGS_PATH)

def load_settings():
    if not os.path.exists(SETTINGS_PATH) and os.path.exists(LEGACY_PATH):
        with open(LEGACY_PATH, "rb") as f: old = tomllib.load(f).get("mcp") or []
        if isinstance(old, dict): old = [{"name": "Web-MCP", **old}]            # the oldest layout: one [mcp] table
        old = [m for m in old if m.get("url") and m.get("token")]
        if old: save_settings([{k: m[k] for k in ("name", "url", "token", "timeout", "tool_defaults") if k in m} for m in old])
    if not os.path.exists(SETTINGS_PATH): return []
    with open(SETTINGS_PATH, "rb") as f: return tomllib.load(f).get("mcp") or []


# ---- what is listening on this box -------------------------------------------------------------------------------------
def listening_ports():
    """(host, port) for every TCP port something on this machine listens on. Linux: /proc/net/tcp* (any user's);
    macOS: lsof and netstat. A socket bound to one address is reached on that address, everything else on 127.0.0.1."""
    found = set()
    if os.path.exists("/proc/net/tcp"):
        for fn in ("/proc/net/tcp", "/proc/net/tcp6"):
            try: rows = open(fn).read().splitlines()[1:]
            except OSError: continue
            for r in rows:
                f = r.split()
                if len(f) > 3 and f[3] == "0A":                                 # 0A = LISTEN
                    addr, port = f[1].rsplit(":", 1)
                    host = socket.inet_ntoa(bytes.fromhex(addr)[::-1]) if len(addr) == 8 else "127.0.0.1"
                    found.add(("127.0.0.1" if host == "0.0.0.0" or host.startswith("127.") else host, int(port, 16)))
    else:                                     # macOS: lsof sees this user's servers; netstat all users', when it is allowed to
        local = lambda h: h in ("*", "127.0.0.1", "::1", "localhost") or ":" in h
        def run(cmd):
            try: return subprocess.run(cmd, capture_output=True, text=True, timeout=5).stdout
            except Exception: return ""
        for ln in run(["lsof", "-nP", "-iTCP", "-sTCP:LISTEN", "-Fn"]).splitlines():
            if ln.startswith("n") and ":" in ln:
                host, port = ln[1:].rsplit(":", 1); host = host.strip("[]")
                if port.isdigit(): found.add(("127.0.0.1" if local(host) else host, int(port)))
        for ln in run(["netstat", "-an", "-p", "tcp"]).splitlines():
            f = ln.split()
            if len(f) >= 6 and f[-1] == "LISTEN" and f[0].startswith("tcp"):
                host, port = f[3].rsplit(".", 1)
                if port.isdigit(): found.add(("127.0.0.1" if local(host) else host, int(port)))
    return sorted(found, key=lambda x: x[1])

@st.cache_resource(show_spinner=False)
def silent_ports(): return {}                  # (host, port) → (skip until, misses): it took a connection, never answered

@st.cache_resource(show_spinner=False)
def chat_checked(): return {}                  # (host, port, model ids) → takes chat? Asked once per server and model set, not every scan

def look_at(hp):
    """One port: ('llm', base, [models]) for an OpenAI-style server that takes chat, ('mcp', url, (needs_token, name))
    for an MCP endpoint, else None. Changes nothing: GETs, an empty chat request that is always refused, and an MCP
    initialize where the endpoint is open."""
    if silent_ports().get(hp, (0, 0))[0] > time.time(): return None
    base = f"http://{hp[0]}:{hp[1]}"
    try:
        r = requests.get(f"{base}/v1/models", timeout=(0.3, 1.5))
        silent_ports().pop(hp, None)                 # it answered
        if r.ok and isinstance((d := r.json()).get("data"), list) and d["data"]:
            seen = (*hp, tuple(m.get("id") for m in d["data"]))
            if seen not in chat_checked():          # an empty request: a chat server refuses it as incomplete (400/422),
                c = requests.post(f"{base}/v1/chat/completions", json={}, timeout=(0.3, 3))   # one without chat (Clef) as unknown;
                chat_checked()[seen] = c.status_code not in (404, 405)                       # servers log the refusal, so ask once
            return ("llm", base, d["data"]) if chat_checked()[seen] else None
    except requests.exceptions.ReadTimeout:     # skipped for a while: 10 s, then 20, 40 … up to 10 min. Short at first, as a
        n = silent_ports().get(hp, (0, 0))[1] + 1    # model still loading (after a Fleet switch) looks the same until it's ready
        silent_ports()[hp] = (time.time() + min(600, 10 * 2 ** (n - 1)), n); return None
    except Exception: pass
    try:
        r = requests.get(f"{base}/mcp", timeout=(0.3, 1))
        if r.status_code == 401 and "bearer" in r.headers.get("www-authenticate", "").lower(): return "mcp", f"{base}/mcp", (True, None)
        if r.status_code in (400, 405, 406):                     # an MCP endpoint that wants a POST: one without a token answers initialize
            i = requests.post(f"{base}/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": MCP.HELLO},
                              headers={"Accept": "application/json, text/event-stream"}, timeout=(0.3, 2))
            if i.ok and (n := re.search(r'"serverInfo"\s*:\s*\{[^}]*?"name"\s*:\s*"([^"]+)"', i.text)):
                return "mcp", f"{base}/mcp", (False, mcp_name(n[1]))
    except Exception: pass
    return None

@st.cache_data(ttl=30, show_spinner=False)
def scan():
    """Every 30 s: the inference servers and MCP servers on this box."""
    own = st.get_option("server.port")             # Local Chat itself: nothing to find there, and each probe would land in its log
    with ThreadPoolExecutor(16) as ex: hits = [h for h in ex.map(look_at, [hp for hp in listening_ports() if hp[1] != own]) if h]
    llms = [{"base": b, "models": ms} for kind, b, ms in hits if kind == "llm"]
    mcps = [{"url": u, "needs_token": t[0], "name": t[1]} for kind, u, t in hits if kind == "mcp"]
    return llms, mcps


# ---- engines and thinking levels ---------------------------------------------------------------------------------------
def engine_of(info):
    """What /v1/models says the server is (owned_by), else plain OpenAI API."""
    return OWNED_BY.get(str(info.get("owned_by", "")).lower(), "openai")

def think_params(engine, level, toggle):
    """The thinking settings for one request, shaped the way this engine takes them. level: None (send nothing),
    "off", "on" (thinking with no level) or an effort name; toggle: the model can turn thinking off."""
    if level is None or not ENGINES[engine]["thinking"]: return {}
    if ENGINES[engine]["thinking"] == "top":           # OpenAI's own field; enable_thinking as well would conflict
        return {"reasoning_effort": "none"} if level == "off" else {} if level == "on" else {"reasoning_effort": level}
    if level in ("off", "on"): return {"chat_template_kwargs": {"enable_thinking": level == "on"}}   # a real JSON boolean
    return {"chat_template_kwargs": {"reasoning_effort": level, **({"enable_thinking": True} if toggle else {})}}

def render_prompt(base, model, engine, params):
    """The prompt (or its tokens) the server builds for one user turn with these thinking settings, None if refused."""
    msg = [{"role": "user", "content": "x"}]
    if engine in ("vllm", "sglang"):
        r = requests.post(f"{base}/tokenize", json={"model": model, "messages": msg, "add_generation_prompt": True, **params}, timeout=10)
        return tuple(r.json()["tokens"]) if r.ok else None
    r = requests.post(f"{base}/apply-template", json={"messages": msg, **params}, timeout=10)   # llama-server
    return r.json().get("prompt") if r.ok else None

def levels_from_renders(render):
    """Thinking levels from a render(level) function → profile dict, or None if it can't tell. Each effort name is
    rendered; names that give the same prompt are one level (DeepSeek: minimal = low), names it refuses are dropped.
    Off exists when turning thinking off changes the prompt. The default is the level the plain prompt matches."""
    plain, on, off = render(None), render("on"), render("off")
    if plain is None or on is None: return None
    groups = {}                                            # prompt → effort names that give it, in EFFORTS order
    for e in EFFORTS:
        if (p := render(e)) is not None: groups.setdefault(p, []).append(e)
    pick = lambda names: next(n for n in ("low", "high", "max", "medium", "xhigh", "minimal") if n in names)   # the name to show
    levels = [pick(n) for n in groups.values()] if len(groups) > 1 else []
    default = next((pick(n) for p, n in groups.items() if p == plain), levels[len(levels) // 2]) if levels else None
    return dict(effort=levels or None, effort_default=default, thinking_toggle=off is not None and off != on)

@st.cache_data(ttl=3600, show_spinner=False)
def detect_levels(base, model, engine):
    try: return levels_from_renders(lambda level: render_prompt(base, model, engine, think_params(engine, level, True)))
    except Exception: return None

def thinking_profile(base, info, model, engine):
    """(name, profile): the levels this model takes. Splash lists them in /v1/models; vLLM, SGLang and llama-server
    show the prompt each level builds; otherwise (NInfer) the model family, matched on the model id."""
    if not ENGINES[engine]["thinking"]: return "generic", PROFILES["generic"]
    r = info.get("reasoning") if engine == "splash" else None
    if isinstance(r, dict):
        if r.get("thinks") is False: return "splash", PROFILES["generic"]
        if r.get("efforts"): return "splash", dict(effort=list(r["efforts"]), effort_default=r.get("default"), thinking_toggle=True)
    if engine in RENDERS and (p := detect_levels(base, model, engine)): return "detected", p
    m = (model or "").lower()
    name = next((k for k in ("glm", "qwen4", "qwen", "deepseek") if k in m), "generic")
    return name, PROFILES[name]

DEFAULT = "Default"                           # a sampling setting left to the engine (the model's recommended value)
TOKEN_STEPS = [1024, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576]

def token_steps(context):
    """Max tokens positions: Default, then powers up to the model's context length (32K when the server doesn't say)."""
    return [DEFAULT] + [n for n in TOKEN_STEPS if n <= (context or 32768)]

def sampling_params(max_tokens, temperature, top_p):
    """Only the settings moved off Default go on the request; the engine fills in the rest from the model's own defaults."""
    return {k: v for k, v in (("max_tokens", max_tokens), ("temperature", temperature), ("top_p", top_p)) if v != DEFAULT}

def cut_result(text, limit):
    """A tool result as the model gets it: at most `limit` characters, with a note that asking again won't return more."""
    if not text or len(text) <= limit: return text
    return (text[:limit] + f"\n\n[Cut to {limit} of {len(text)} characters by Local Chat. Asking again returns the same cut;"
            " work with this, or ask for a narrower part.]")

def fit_args(args, schema, limit):
    """A tool that takes max_chars gets at most the result size, so the server trims cleanly instead of Local Chat cutting."""
    if "max_chars" in ((schema or {}).get("properties") or {}):
        try: args["max_chars"] = min(int(args.get("max_chars", limit)), limit)
        except (TypeError, ValueError): args["max_chars"] = limit
    return args

TOOL_MARKUP = re.compile(r"<tool_call>.*?(?:</tool_call>|\Z)|<｜DSML｜\s*calls>.*?(?:</｜DSML｜\s*calls>|\Z)", re.S)

def strip_tool_markup(text):
    """A tool call the model wrote as plain text (it had no tools left) is not an answer: → (text without it, whether any)."""
    clean = TOOL_MARKUP.sub("", text or "")
    return clean.strip() if clean != (text or "") else (text or ""), clean != (text or "")

def cache_counters(base, engine):
    """vLLM's prefix-cache counters: the fallback when a reply's usage has no cached_tokens."""
    h = q = 0.0
    if engine != "vllm": return h, q
    try:
        for ln in requests.get(f"{base}/metrics", timeout=5).text.splitlines():
            if ln.startswith("vllm:prefix_cache_hits_total"): h += float(ln.rsplit(" ", 1)[1])
            elif ln.startswith("vllm:prefix_cache_queries_total"): q += float(ln.rsplit(" ", 1)[1])
    except Exception: pass
    return h, q


# ---- MCP client --------------------------------------------------------------------------------------------------------
class MCP:
    """Minimal MCP Streamable-HTTP client (JSON or SSE responses). Reconnects once if the server forgot the session."""
    HELLO = {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "local-chat", "version": VERSION}}
    DOWNLOAD = re.compile(r"^download: comfy://result/(\S+)$", re.M)

    def __init__(self, url, token=None, timeout=300):
        self.url, self.timeout, self.n = url, timeout, itertools.count(1)
        self.auth = {"Authorization": f"Bearer {token}"} if token else {}
        self.h = {**self.auth, "Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
        self.connect()

    def connect(self):
        self.sid = None
        self.info = (self._rpc("initialize", self.HELLO) or {}).get("serverInfo") or {}
        self._post({"jsonrpc": "2.0", "method": "notifications/initialized"})

    def _post(self, payload, timeout=None, retry=True):
        h = dict(self.h)
        if self.sid: h["Mcp-Session-Id"] = self.sid
        r = requests.post(self.url, headers=h, data=json.dumps(payload), timeout=(10, timeout or self.timeout))   # connect fast, then wait out the render
        if r.status_code == 404 and self.sid and retry:          # the server restarted and forgot our session: start a new one
            self.connect(); return self._post(payload, timeout, retry=False)
        r.raise_for_status()
        self.sid = r.headers.get("Mcp-Session-Id", self.sid)
        ct = r.headers.get("content-type", "")
        if "charset=" not in ct.lower(): r.encoding = "utf-8"       # requests reads a charset-less text/* as latin-1; MCP is always UTF-8
        if ct.startswith("text/event-stream"):
            msgs = [json.loads(l[6:]) for l in r.text.splitlines() if l.startswith("data: ")]
            return next((m for m in reversed(msgs) if "result" in m or "error" in m), None)
        return r.json() if r.text.strip() else None

    def _rpc(self, method, params, timeout=None):
        m = self._post({"jsonrpc": "2.0", "id": next(self.n), "method": method, "params": params}, timeout)
        if m and "error" in m: raise RuntimeError(m["error"].get("message", str(m["error"])))
        return m["result"] if m else None

    def tools(self): return self._rpc("tools/list", {})["tools"]

    def call(self, name, args, timeout=None):
        """→ (text for the model, image data URLs for the page, files for download buttons).
        Image blocks are shown, not sent: the tool caller is rarely the vision model."""
        try:
            res = self._rpc("tools/call", {"name": name, "arguments": args}, timeout)
            content = res.get("content", [])
            text = "\n".join(c.get("text", "") for c in content if c.get("type") == "text")
            imgs = [f"data:{c.get('mimeType', 'image/png')};base64,{c['data']}" for c in content if c.get("type") == "image" and c.get("data")]
            text, files = self.downloads(text)
            return (text or ("" if imgs else json.dumps(res)[:6000])), imgs, files
        except Exception as e: return f"tool error: {e}", [], []

    def downloads(self, text):
        """comfy-mcp (save_policy = "never") hands out one-shot handles. Fetch each now, with the bearer token, so the
        bytes leave the MCP server within seconds; the model sees a note instead of the handle, so it cannot echo it."""
        files, o = [], urllib.parse.urlsplit(self.url)
        def grab(m):
            try:
                r = requests.get(f"{o.scheme}://{o.netloc}/dl/{m[1]}", headers=self.auth, timeout=(10, self.timeout)); r.raise_for_status()
                fn = re.search(r'filename="([^"]+)"', r.headers.get("content-disposition", "")); fn = fn[1] if fn else m[1]
                files.append({"name": fn, "mime": r.headers.get("content-type", "application/octet-stream"), "data": r.content})
                return f"({fn} delivered to the user as a download)"
            except Exception as e: return f"(download failed: {e})"
        return self.DOWNLOAD.sub(grab, text), files

def openai_tools(mcp_tools):
    return [{"type": "function", "function": {"name": t["name"], "description": t.get("description", "")[:1200],
             "parameters": t.get("inputSchema") or {"type": "object", "properties": {}}}} for t in mcp_tools]

def mcp_connect(m):
    """A new client for one MCP server, connected and with its tool list. Touches no session state, so it can run in a thread."""
    cli = MCP(m["url"], m.get("token"), int(m.get("timeout", 300)))
    cli.listed = openai_tools(cli.tools())
    cli.switcher = {"server_status", "use_server"} <= {t["function"]["name"] for t in cli.listed}   # comfy-mcp: several back-end servers
    return cli

def backend_refresh(cli):
    """Re-read server_status (empty if it fails, so a broken server is not asked again for 30 s). No session state: thread-safe."""
    txt, _, _ = cli.call("server_status", {}, timeout=STATUS_TIMEOUT)
    try: cli.status = json.loads(txt)
    except Exception: cli.status = {}
    cli.status_at, cli.refreshing = time.time(), False

def backend_servers(cli, fresh=False):
    """server_status of an MCP server that can switch back ends. It can be slow (comfy-mcp waits on offline ComfyUI
    servers), so after the first read a stale copy is shown while a thread refreshes it every 30 s. None = not read yet."""
    if fresh: backend_refresh(cli)
    elif getattr(cli, "status_at", None) and time.time() - cli.status_at > 30 and not getattr(cli, "refreshing", False):
        cli.refreshing = True; threading.Thread(target=backend_refresh, args=(cli,), daemon=True).start()
    return getattr(cli, "status", None)


# ---- page --------------------------------------------------------------------------------------------------------------
try: TITLE = page_title(st.context.url, machine_title())   # per visit: the address the browser used
except Exception: TITLE = machine_title()
st.set_page_config(page_title=TITLE, page_icon=os.path.join(HERE, "static", "favicon.png"), layout="centered",
                   initial_sidebar_state="auto")        # auto: open on a computer, closed on a phone
ss = st.session_state
for k, v in dict(msgs=[], temperature=DEFAULT, top_p=DEFAULT, max_tokens=DEFAULT, tool_rounds=TOOL_ROUNDS_DEFAULT,
                 tool_chars=TOOL_CHARS_DEFAULT, show_meta=True, thinking=True, system="",
                 raw=False, mcp_on={}, mcp_pool={}, model=None, mode="light" if st.query_params.get("light") else "dark").items():
    ss.setdefault(k, v)            # model: chosen model id, when the box serves several
SAVED_MCP = load_settings()

# Everforest (github.com/sainnhe/everforest), medium contrast: bg0 page, bg_dim sidebar, bg1 bubbles and code, bg3 borders,
# fg text, grey1 muted, green accent; the message box uses the hard variant's bg0 in light so it stands off the page.
# Streamlit draws switch and slider fills from one theme colour (.streamlit/config.toml), so both modes share #93B259.
LIGHT = dict(bg="#FDF6E3", side="#EFEBD4", text="#5C6A72", muted="#939F91", bubble="#F4F0D9", input="#FFFBEF", border="#E6E2CC",
             accent="#8DA101", accent_fg="#FDF6E3", card="#FFFBEF", ctl="#93B259", shadow="0.06",
             ok="#8DA101", warn="#DFA000", bad="#F85552", link="#3A94C5")
DARK = dict(bg="#2D353B", side="#232A2E", text="#D3C6AA", muted="#859289", bubble="#343F44", input="#3D484D", border="#475258",
            accent="#A7C080", accent_fg="#2D353B", card="#3D484D", ctl="#93B259", shadow="0.35",
            ok="#A7C080", warn="#DBBC7F", bad="#E67E80", link="#7FBBB3")
P = DARK if ss.mode == "dark" else LIGHT
SEG = '[data-testid="stButtonGroup"] button[data-variant="segmented_control"]'
MD = '[data-testid="stMarkdownContainer"]'

st.markdown(f"""<style>
html, body, .stApp, [data-testid="stSidebar"], .stMarkdown, button, input, textarea, {MD} p {{
  font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif !important;}}
[data-testid="stHeader"] {{background: transparent;}}
[data-testid="stToolbarActions"], [data-testid="stMainMenu"], [data-testid="stAppDeployButton"], [data-testid="stStatusWidget"],
[data-testid="stDecoration"], #MainMenu, footer {{display: none;}}
[data-testid="stExpandSidebarButton"] {{color: {P['muted']} !important; background: transparent !important;}}
[data-testid="stExpandSidebarButton"] * {{color: inherit !important;}}
.stApp, [data-testid="stAppViewContainer"], [data-testid="stBottom"] > div, [data-testid="stBottomBlockContainer"] {{background: {P['bg']}; color: {P['text']};}}
.block-container {{max-width: 46rem; padding-top: 2.5rem; padding-bottom: 7rem;}}
{MD}, {MD} p, {MD} li, {MD} h1, {MD} h2, {MD} h3, [data-testid="stWidgetLabel"] p, .stRadio label p,
[data-testid="stExpander"] summary p {{color: {P['text']};}}
{MD} p {{line-height: 1.65; font-size: 0.98rem;}}
/* sidebar */
[data-testid="stSidebar"], [data-testid="stSidebar"] > div {{background: {P['side']}; border-right: 1px solid {P['border']};}}
[data-testid="stSidebarUserContent"] {{padding: 0.4rem 1.2rem var(--lc-pad, 0.75rem); height: calc(100% - 2.4rem); margin-top: -2.4rem;}}  /* pulled up 2.4rem: as much shorter, or it overflows */
[data-testid="stSidebarUserContent"] > div > div {{display: flex; flex-direction: column;   /* the light/dark switch sits at the bottom */
  min-height: calc(100dvh - 3.2rem - var(--lc-pad, 0.75rem));}}  /* dvh: the height iOS shows, toolbars and all */
.brand {{font-weight: 700; font-size: 1.6rem; letter-spacing: -0.02em; color: {P['text']}; display: flex; align-items: center;
  gap: 0.55rem; margin-top: -0.2rem;}}
.brand .dot {{width: 0.62rem; height: 0.62rem; border-radius: 50%; display: inline-block; box-shadow: 0 0 0 3px rgba(0,0,0,0.04);}}
.dot.ok {{background: {P['ok']};}} .dot.warn {{background: {P['warn']};}} .dot.bad {{background: {P['bad']};}}
.engine {{font-size: 0.68rem; letter-spacing: 0.08em; text-transform: uppercase; font-weight: 600; color: {P['muted']}; margin: 0.5rem 0 0.1rem;}}
.model {{font-size: 0.82rem; color: {P['text']}; margin: 0 0 0.9rem; word-break: break-all;}}
{MD} a {{color: {P['link']};}}
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {{font-size: 0.82rem; font-weight: 500;}}
[data-testid="stSidebar"] hr {{margin: 0.6rem 0; border-color: {P['border']};}}
[data-testid="stSlider"], [data-testid="stToggle"], .stToggle {{opacity: 0.72;}}
[data-testid="stSlider"] [role="slider"] {{background: {P['ctl']} !important; border-color: {P['ctl']} !important;}}
.st-key-mode_ctl {{margin-top: auto !important;}}
[data-testid="stButtonGroup"] [role="radiogroup"] {{gap: 0.35rem; flex-wrap: nowrap;}}
{SEG} {{border-radius: 0.7rem !important; border: 1px solid {P['border']} !important; background: {P['card']} !important;
  color: {P['text']} !important; font-size: 0.82rem !important; padding: 0.15rem 0.6rem !important; min-height: 0 !important;}}
{SEG}[aria-checked="true"] {{background: {P['bubble']} !important; color: {P['accent']} !important; border-color: {P['accent']} !important;}}
{SEG} * {{color: inherit !important; fill: currentColor !important; font-size: 0.74rem !important;}}
[data-testid="stSliderThumbValue"] p, [data-testid="stSliderTickBar"] p {{font-size: 0.72rem !important;}}
[data-testid="stSliderThumbValue"] {{color: {P['text']} !important;}}
[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"] {{background: {P['card']}; color: {P['text']}; border: 1px solid {P['border']};}}
[data-testid="stSelectbox"] [role="group"], [data-testid="stTextInputRootElement"] {{background: {P['input']} !important; border-color: {P['border']} !important;}}
[data-testid="stSelectbox"] input, [data-testid="stTextInputRootElement"] input {{color: {P['text']} !important; -webkit-text-fill-color: {P['text']};}}
[data-testid="stSelectbox"] svg {{color: {P['muted']};}}
[data-testid="stTextInputRootElement"] input::placeholder, [data-testid="stSelectbox"] input::placeholder {{color: {P['muted']} !important;
  -webkit-text-fill-color: {P['muted']}; opacity: 0.8;}}
[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"] {{min-height: 0; padding: 0.25rem 0.7rem;}}
[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"] p {{font-size: 0.8rem;}}
[class*="st-key-mcprow_"] [data-testid="stBaseButton-tertiary"] {{min-height: 0; padding: 0 0.2rem; color: {P['muted']};}}
[class*="st-key-mcprow_"] [data-testid="stBaseButton-tertiary"]:hover {{color: {P['bad']};}}
[class*="st-key-mcprow_"] [data-testid="stBaseButton-tertiary"] p {{font-size: 1rem;}}
[class*="st-key-backend_"] {{margin: -0.5rem 0 0.3rem 1.05rem; padding: 0.15rem 0 0.15rem 1.2rem; border-left: 2px solid {P['border']};
  width: calc(100% - 1.05rem) !important; box-sizing: border-box;}}
[class*="st-key-backend_"] [data-testid="stWidgetLabel"] p {{font-size: 0.7rem !important; color: {P['muted']} !important;}}
[class*="st-key-backend_"] [role="group"] {{min-height: 0; font-size: 0.8rem;}}
[class*="st-key-backend_"] input {{font-size: 0.8rem !important;}}
[role="listbox"] {{background: {P['card']} !important; color: {P['text']} !important; border: 1px solid {P['border']};}}
[role="listbox"] [role="option"] {{color: {P['text']} !important;}} [role="listbox"] [role="option"]:hover, [role="listbox"] [aria-selected="true"] {{background: {P['bubble']} !important;}}
/* chat */
[data-testid="stChatMessage"] {{background: transparent; border: none; padding: 0.3rem 0;}}
[data-testid="stChatMessageAvatarUser"], [data-testid="stChatMessageAvatarAssistant"] {{display: none;}}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {{justify-content: flex-end;}}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] {{
  background: {P['bubble']}; border-radius: 1.2rem; padding: 0.7rem 1.1rem; max-width: 78%; margin-left: auto; width: fit-content;}}
[data-testid="stExpander"] {{border: none; box-shadow: none; font-size: 0.85rem;}}
[data-testid="stExpander"] details {{border: none; background: transparent;}}
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary:hover, [data-testid="stExpander"] details[open] summary {{
  padding: 0.1rem 0; color: {P['muted']}; background: transparent !important;}}
[data-testid="stExpanderDetails"] {{color: {P['muted']}; border-left: 2px solid {P['border']}; padding-left: 0.8rem;}}
[data-testid="stSidebar"] [data-testid="stExpanderDetails"] {{border: none !important; padding-left: 0; padding-right: 0;}}
[data-testid="stTextArea"] textarea, [data-testid="stTextAreaRootElement"] {{background: {P['input']} !important; color: {P['text']} !important;
  border-color: {P['border']} !important;}}
[data-testid="stSidebar"] [data-testid="stExpander"] summary, [data-testid="stSidebar"] [data-testid="stExpander"] details {{
  border: none !important; box-shadow: none !important;}}
[data-testid="stSidebar"] [data-testid="stExpander"] summary p, [data-testid="stSidebar"] [data-testid="stExpander"] summary span {{
  font-size: 0.82rem !important; font-weight: 500;}}
.turnmeta {{color: {P['muted']}; font-size: 0.72rem; margin-top: -0.3rem;}}
.turnnote {{color: {P['warn']}; font-size: 0.72rem; margin-top: -0.3rem;}}
.hello {{text-align: center; margin-top: 24vh; font-size: 1.85rem; font-weight: 600; letter-spacing: -0.02em; color: {P['text']};}}
.loading {{display: flex; align-items: center; justify-content: center; gap: 0.7rem; margin-top: 26vh; color: {P['muted']}; font-size: 0.9rem;}}
.loading .ring {{width: 1.1rem; height: 1.1rem; border-radius: 50%; border: 2px solid {P['border']}; border-top-color: {P['ctl']};
  animation: lc-spin 0.8s linear infinite;}}
@keyframes lc-spin {{to {{transform: rotate(360deg);}}}}
/* composer */
[data-testid="stChatInput"], [data-testid="stChatInput"] > div {{background: {P['input']} !important; border: 1px solid {P['border']} !important;
  border-radius: 1.4rem !important; box-shadow: 0 4px 24px rgba(0,0,0,{P['shadow']});}}
.stChatInput textarea {{background: transparent !important; color: {P['text']} !important;}}
.stChatInput textarea::placeholder {{color: {P['muted']};}}
[data-testid="stChatInputSubmitButton"] {{background: {P['accent']}; color: {P['accent_fg']}; border-radius: 50%;}}
[data-testid="stChatInputSubmitButton"]:hover {{opacity: 0.85;}}
code, {MD} code {{background: {P['bubble']} !important; color: {P['text']} !important; border: 1px solid {P['border']}; border-radius: 0.3rem;}}
pre, [data-testid="stCode"] {{background: {P['bubble']} !important;}} pre code, [data-testid="stCode"] code {{border: none;}}
[data-testid="stCode"] pre, [data-testid="stCode"] code, [data-testid="stCode"] span, [data-testid="stText"] {{color: {P['text']} !important; opacity: 1 !important;}}
[data-testid="stExpanderDetails"] [data-testid="stText"] {{font-size: 0.8rem; white-space: pre-wrap;}}
.st-key-headtags {{display: none;}}
[data-testid="InputInstructions"] {{display: none !important;}}   /* "Press Enter to apply" under text boxes */
/* phones: room for the notch and home bar when opened from the home screen, 16px text boxes so iOS doesn't zoom,
   and touch targets of about 40px */
/* the message box sits low: one small gap, or the home bar's height where there is one (Streamlit leaves 56px) */
html.lc-home {{--lc-pad: 1.5rem;}}  /* home-screen app: clear of the home bar, unless the keyboard is up */
html.lc-home.lc-kbup {{--lc-pad: 0.75rem;}}
[data-testid="stBottomBlockContainer"] {{padding: 1rem 1rem var(--lc-pad, 0.75rem) !important; position: relative;}}
/* the message box sits on top of a phone keyboard (--lc-kb, set by the script below), and the conversation keeps room for it */
[data-testid="stBottom"] {{bottom: var(--lc-kb, 0px) !important;}}
/* the page itself never scrolls (the conversation scrolls inside it): nothing for iOS to slide up and leave there */
html, body {{height: 100%; overflow: hidden; overscroll-behavior: none;}}
@media (max-width: 640px) {{
  .block-container {{padding: 1.5rem 1rem 7rem;}}
  [data-testid="stSidebarUserContent"] {{padding-top: 0.4rem;}}
  [data-testid="stExpandSidebarButton"] {{top: 0; min-width: 44px; min-height: 44px;}}
  .hello {{margin-top: 18vh; font-size: 1.6rem;}} .loading {{margin-top: 20vh;}}
  input, textarea, [data-testid="stChatInput"] textarea, [data-testid="stTextInputRootElement"] input,
  [data-testid="stSelectbox"] input, [data-testid="stTextArea"] textarea {{font-size: 16px !important;}}
  [data-testid="stButtonGroup"] [role="radiogroup"] {{flex-wrap: wrap;}}
  {SEG} {{min-height: 40px !important; padding: 0.3rem 0.7rem !important; max-width: none !important;}}
  {SEG} * {{font-size: 0.85rem !important; overflow: visible !important; text-overflow: clip !important;}}
  [data-testid="stSidebar"] [data-testid="stCheckbox"] label {{min-height: 40px; align-items: center;}}
  [class*="st-key-mcprow_"] [data-testid="stBaseButton-tertiary"] {{min-width: 40px; min-height: 40px;}}
  [data-testid="stSidebar"] [data-testid="stBaseButton-secondary"] {{min-height: 40px;}}
}}
</style>""", unsafe_allow_html=True)

# Home-screen app: iOS and Android read these from the page when it's added to the home screen. Streamlit has no way to
# set <head> tags, so a script adds them: the icon (static/, served by Streamlit), full-screen with no browser bars, the
# box's name, and the page colour. No viewport-fit=cover: added by a script it comes too late, and iOS
# then counts the notch twice.
APP_META = json.dumps({"title": TITLE, "color": P["bg"]})
# Never write '<' followed by a letter or digit in this script (write 20>n, not n<20): st.html cleans it with
# DOMPurify, which then drops the whole script, with no error.
with st.container(key="headtags"):
    st.html("""<script>(function(){const m=""" + APP_META + """,h=document.head;
function set(tag,key,val,attrs){let e=h.querySelector(tag+'['+key+'="'+val+'"]');if(!e){e=document.createElement(tag);e.setAttribute(key,val);h.appendChild(e);}
for(const k in attrs)e.setAttribute(k,attrs[k]);}
const root=location.origin+location.pathname.replace(/[^/]*$/,'');
set('link','rel','apple-touch-icon',{href:root+'app/static/icon-180.png'});
set('meta','name','apple-mobile-web-app-capable',{content:'yes'});set('meta','name','mobile-web-app-capable',{content:'yes'});
set('meta','name','apple-mobile-web-app-title',{content:m.title});set('meta','name','application-name',{content:m.title});
set('meta','name','theme-color',{content:m.color});
set('link','rel','manifest',{href:'data:application/manifest+json,'+encodeURIComponent(JSON.stringify({name:m.title,short_name:m.title,
 display:'standalone',start_url:root,background_color:m.color,theme_color:m.color,
 icons:[{src:root+'app/static/icon-512.png',sizes:'512x512',type:'image/png'},{src:root+'app/static/icon-180.png',sizes:'180x180',type:'image/png'}]}))});

if(!window.__lcSide){window.__lcSide=1;
/* Streamlit saves the sidebar's open/closed state whenever it's toggled, and on the next load that beats "auto"; forget
   it, so a computer always starts with the sidebar out and a phone with it in */
try{const keys=()=>Object.keys(localStorage).filter(k=>k.startsWith('stSidebarCollapsed-'));
const shut=keys().some(k=>localStorage.getItem(k)==='true');keys().forEach(k=>localStorage.removeItem(k));
addEventListener('pagehide',()=>keys().forEach(k=>localStorage.removeItem(k)));
if(shut&&window.innerWidth>768){let n=0;const open=()=>{const b=document.querySelector('[data-testid="stExpandSidebarButton"]');
if(b)b.click();else if(20>++n)setTimeout(open,100);};open();}}catch(e){}}
if(!window.__lcFocus){window.__lcFocus=1;
/* computers: the cursor starts in the message box, once the page has loaded (unless something else has been clicked by
   then). Not on phones, where it would pop the keyboard up. */
if(window.matchMedia('(hover: hover)').matches){let n=0;const go=()=>{const t=document.querySelector('[data-testid="stChatInputTextArea"]');
const a=document.activeElement;if(a&&a!==document.body)return;if(t&&!t.disabled)t.focus();else if(60>++n)setTimeout(go,250);};go();}}
if(!window.__lcKeyboard){window.__lcKeyboard=1;const vv=window.visualViewport;
/* phones: --lc-kb is how much of the page the keyboard covers; the message box rides on it, and the page is put back
   wherever iOS slid it, so the conversation stays put. */
if(navigator.standalone)document.documentElement.classList.add('lc-home');
let last=-1,tick=0;const fit=()=>{if(!vv)return;const kb=Math.max(0,Math.round(window.innerHeight-vv.height-vv.offsetTop));
if(kb!==last){last=kb;const h=document.documentElement;h.style.setProperty('--lc-kb',kb+'px');h.classList.toggle('lc-kbup',kb>0);}if(window.scrollY||window.scrollX)window.scrollTo(0,0);};
if(vv){vv.addEventListener('resize',fit);vv.addEventListener('scroll',fit);}
document.addEventListener('focusin',e=>{if(e.target.matches('textarea,input')&&!tick)tick=setInterval(()=>{fit();const a=document.activeElement;if(!(a&&a.matches('textarea,input'))){clearInterval(tick);tick=0;fit();}},120);},true);
document.addEventListener('focusout',e=>{if(e.target.matches('textarea,input'))setTimeout(fit,60);},true);
/* sending closes an on-screen keyboard: the page redraws after a send, and a keyboard left up would cover the new
   message box. Only when one is covering the page (last, from fit): with a real keyboard the box keeps focus. */
const close=()=>{fit();if(!(last>0))return;
setTimeout(()=>{const a=document.activeElement;if(a&&a.matches('textarea,input'))a.blur();},30);};
document.addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.shiftKey&&e.target.matches('[data-testid="stChatInputTextArea"]'))close();},true);
document.addEventListener('click',e=>{if(e.target.closest('[data-testid="stChatInputSubmitButton"]'))close();},true);}})();</script>""",
            unsafe_allow_javascript=True)


# ---- sidebar helpers (session state) -----------------------------------------------------------------------------------
def mcp_client(m):
    """This browser session's client for one MCP server, made once and kept."""
    if m["url"] not in ss.mcp_pool: ss.mcp_pool[m["url"]] = mcp_connect(m)
    return ss.mcp_pool[m["url"]]

def add_mcp(url, token, name=""):
    """Connect once to check the token and learn the server's name, then save it. → error text or None."""
    try: cli = MCP(url, token, 30)
    except Exception as e: return f"Could not connect: {e}"
    entry = {"name": name.strip() or mcp_name(cli.info.get("name")), "url": url, "token": token}
    save_settings([m for m in SAVED_MCP if m["url"] != url] + [entry]); ss.mcp_pool.pop(url, None)
    scan.clear(); return None

def on_add_mcp():
    """Add button: runs before the page is drawn, so the boxes can be emptied once the server is saved."""
    url, token = (ss.get("add_url") or "").strip(), ss.get("add_token") or ""
    if not (url and token): ss.add_msg = "Enter the server's address and its token."; return
    if err := add_mcp(url, token, ss.get("add_name") or ""): ss.add_msg = err; return
    ss.add_name = ss.add_url = ss.add_token = ""; ss.add_msg = None

def on_save_token(url):
    """Save button of an MCP server found on this box that needs a token."""
    token = ss.get(f"tok_{url}") or ""
    if not token: ss[f"tokmsg_{url}"] = "Paste its token first."; return
    if err := add_mcp(url, token): ss[f"tokmsg_{url}"] = err; return
    ss[f"tok_{url}"] = ""; ss[f"tokmsg_{url}"] = None

def draw_backends(m, cli, where):
    """The back-end dropdown under one MCP toggle, indented beneath it (styled by .st-key-backend_*)."""
    i, slot = where
    backs = {b["id"]: b for b in (cli.status or {}).get("servers", []) if b.get("id")}
    if len(backs) < 2: return
    with slot.container(key=f"backend_{i}"):
        cur = next((i for i, b in backs.items() if b.get("current")), next(iter(backs)))
        key = f"mcpsrv_{m['url']}"
        if ss.get(key) not in backs: ss[key] = cur
        pick = st.selectbox("Server", list(backs), key=key,
                            format_func=lambda i: backs[i]["name"] + ("" if backs[i].get("reachable") else " (offline)"))
        if pick != cur:
            cli.call("use_server", {"server": pick}, timeout=STATUS_TIMEOUT)
            now = next((b for b in (backend_servers(cli, fresh=True) or {}).get("servers", []) if b.get("current")), {})
            if now.get("id") != pick:              # it didn't answer: nothing changed, put the dropdown back
                ss.mcp_note = f"{backs[pick]['name']} isn't answering; still using {now.get('name', backs[cur]['name'])}."
                ss.pop(key, None)                  # re-set from server_status on the rerun
            st.rerun()
        if ss.get("mcp_note"): st.caption(ss.pop("mcp_note"))


# ---- sidebar -----------------------------------------------------------------------------------------------------------
hello = st.empty()                                # a spinner while the box is scanned and the MCP servers connect, then the welcome
hello.markdown('<div class="loading"><span class="ring"></span>Loading…</div>', unsafe_allow_html=True)

with st.sidebar:
    LLMS, FOUND_MCP = scan()
    if not LLMS: scan.clear()                         # nothing yet: look again on the next poll, not in 30 s
    choices = {f"{s['base']}|{m['id']}": (s["base"], m) for s in LLMS for m in s["models"] if m.get("id")}
    if ss.model not in choices: ss.model = next(iter(choices), None)
    BASE, INFO = choices.get(ss.model, (None, {})); MODEL = INFO.get("id")
    ENGINE = engine_of(INFO); prof_name, PROF = thinking_profile(BASE, INFO, MODEL, ENGINE)
    PASSBACK = ENGINES[ENGINE]["passback"]                              # the field earlier reasoning goes back in
    ok = bool(choices); dot, label = ("ok", "ready") if ok else ("warn", "no inference server running on this machine yet")

    # Always on show: the box, the engine, the model (a dropdown when the box serves several) and the Thinking level.
    st.markdown(f'<div class="brand"><span class="dot {dot}" title="{label}"></span>{TITLE}</div>', unsafe_allow_html=True)
    if not ok:                                    # keep polling so the page turns green by itself when a server comes up
        st.markdown(f'<div class="model">{label}</div>', unsafe_allow_html=True)
        st.caption("checking again in 10 s")
        time.sleep(10); st.rerun()
    st.markdown(f'<div class="engine">{ENGINES[ENGINE]["label"]}</div>', unsafe_allow_html=True)
    if len(choices) > 1:                              # every model running on this box, from every server found
        pick = st.selectbox("Model", list(choices), index=list(choices).index(ss.model), key="model_ctl", label_visibility="collapsed",
                            format_func=lambda k: model_name(choices[k][1]["id"]))
        if pick != ss.model: ss.model = pick; ss.msgs = []; st.rerun()
    else: st.markdown(f'<div class="model">{html.escape(model_name(MODEL))}</div>', unsafe_allow_html=True)
    # Thinking level: the server's own default starts selected when it is known (Splash says, vLLM/SGLang/llama-server
    # show it), and nothing is selected when it isn't. Either way nothing is sent until a different level is picked;
    # clicking the selected level again clears it. "Off" = thinking disabled, where the model supports it.
    EFF_KEY = f"effort_{BASE}|{MODEL}|{prof_name}"                     # one per model: its default applies when it is first shown
    if PROF["effort"]:
        levels = (["off"] if PROF["thinking_toggle"] else []) + PROF["effort"]
        st.segmented_control("Thinking level", levels, default=PROF["effort_default"], key=EFF_KEY,
                             format_func=lambda v: EFFORT_LABEL.get(v, v.capitalize()))
    elif PROF["thinking_toggle"]: ss.thinking = st.toggle("Thinking", ss.thinking)

    with st.expander("Settings", key="settings_box"):
        ss.system = st.text_area("System prompt", ss.system, height=110)
        # Default: not sent, so the engine uses the model's recommended value. Max tokens stops at the model's context length.
        tok_opts = token_steps(INFO.get("max_model_len") or INFO.get("context_length"))
        ss.max_tokens = st.select_slider("Max tokens", tok_opts, value=ss.max_tokens if ss.max_tokens in tok_opts else DEFAULT,
                                         format_func=lambda v: v if v == DEFAULT else f"{v // 1048576}M" if v >= 1048576 else f"{v // 1024}K")
        temps = [DEFAULT] + [round(i * 0.05, 2) for i in range(31)]
        ss.temperature = st.select_slider("Temperature", temps, value=ss.temperature if ss.temperature in temps else DEFAULT,
                                          format_func=lambda v: v if v == DEFAULT else f"{v:.2f}")
        top_ps = [DEFAULT] + [round(0.1 + i * 0.05, 2) for i in range(19)]
        ss.top_p = st.select_slider("Top-p", top_ps, value=ss.top_p if ss.top_p in top_ps else DEFAULT,
                                    format_func=lambda v: v if v == DEFAULT else f"{v:.2f}")
        ss.show_meta = st.toggle("Show timing details", ss.show_meta)
        ss.raw = st.toggle("Raw view", ss.raw)

    # Tools: one toggle per usable MCP server, all on by default. Saved ones (settings.toml) plus any on this box that need
    # no token; a local one that needs a token waits at the top of the section until it is given one.
    found = {m["url"]: m for m in FOUND_MCP}
    saved = {m["url"] for m in SAVED_MCP}
    is_local = lambda u: urllib.parse.urlsplit(u).hostname in ("127.0.0.1", "localhost", "::1")
    MCP_LIST = list(SAVED_MCP) + [{"name": f["name"], "url": u} for u, f in found.items() if not f["needs_token"] and u not in saved]
    locked = [u for u, f in found.items() if f["needs_token"] and u not in saved]
    no_tools = "Tools need a recognised engine (" + ", ".join(e["label"] for e in ENGINES.values() if e["passback"]) + ")"
    why = {m["url"]: "Not running on this machine right now" if is_local(m["url"]) and m["url"] not in found else
                     None if PASSBACK else no_tools for m in MCP_LIST}
    n_on = sum(1 for m in MCP_LIST if not why[m["url"]] and ss.get(f"mcp_{m['url']}", ss.mcp_on.get(m["url"], True)))
    head = "Tools" + (f" · {n_on} on" if MCP_LIST else "") + (f" · {len(locked)} found" if locked else "")
    slots = {}
    with st.expander(head, key="tools_box", expanded=bool(locked)):
        ss.tool_rounds = st.select_slider("Tool rounds", TOOL_ROUNDS, value=ss.tool_rounds,
                                          help="Rounds of tool calls one reply may take; then it answers from what it has")
        ss.tool_chars = st.select_slider("Tool result size", TOOL_CHARS, value=ss.tool_chars, format_func=lambda v: f"{v // 1000}K",
                                         help="Characters of each tool result the model sees. Bigger means fewer repeat calls but slower replies")
        for u in locked:
            st.text_input(f"MCP server found on port {urllib.parse.urlsplit(u).port}: its token", type="password", key=f"tok_{u}")
            st.button("Save", key=f"save_{u}", on_click=on_save_token, args=(u,))
            if ss.get(f"tokmsg_{u}"): st.error(ss[f"tokmsg_{u}"])
        for i, m in enumerate(MCP_LIST):          # every toggle first, so none waits on a connection
            if why[m["url"]]: ss.mcp_on[m["url"]] = False
            with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center", key=f"mcprow_{i}"):
                ss.mcp_on[m["url"]] = st.toggle(m["name"], ss.mcp_on.get(m["url"], True), disabled=bool(why[m["url"]]),
                                                help=why[m["url"]], key=f"mcp_{m['url']}")
                if m["url"] in saved and st.button(":material/delete:", key=f"rm_{m['url']}", type="tertiary", help=f"Remove {m['name']}"):
                    save_settings([x for x in SAVED_MCP if x["url"] != m["url"]])
                    ss.mcp_pool.pop(m["url"], None); ss.mcp_on.pop(m["url"], None); st.rerun()
            slots[m["url"]] = (i, st.empty())
        st.caption("Add an MCP server")
        st.text_input("Name", key="add_name", placeholder="Example MCP")
        st.text_input("Address", key="add_url", placeholder="https://example.com/mcp")
        st.text_input("Token", type="password", key="add_token")
        st.button("Add", key="add_btn", on_click=on_add_mcp)
        if ss.get("add_msg"): st.error(ss.add_msg)
    todo = [m for m in MCP_LIST if ss.mcp_on[m["url"]] and m["url"] not in ss.mcp_pool]
    if todo:                                      # connect the enabled ones side by side; a failure is reported when sending
        def attempt(m):
            try: return m["url"], mcp_connect(m)
            except Exception: return m["url"], None
        with ThreadPoolExecutor(8) as ex:
            for url, cli in ex.map(attempt, todo):
                if cli is not None: ss.mcp_pool[url] = cli
    BACKEND_LATER = []                            # back-end dropdowns not read yet: filled in after the page is drawn
    for m in MCP_LIST:
        cli = ss.mcp_pool.get(m["url"]) if ss.mcp_on[m["url"]] else None
        if cli is None or not cli.switcher: continue
        if backend_servers(cli) is None: BACKEND_LATER.append((m, cli))
        else: draw_backends(m, cli, slots[m["url"]])

    mode = st.segmented_control("Appearance", ["light", "dark"], default=ss.mode, key="mode_ctl", label_visibility="collapsed",
                                format_func=lambda m: ":material/light_mode:" if m == "light" else ":material/dark_mode:")
    if mode and mode != ss.mode: ss.mode = mode; st.rerun()


# ---- conversation ------------------------------------------------------------------------------------------------------
def tools_html(rounds):
    box = (f'background:{P["bubble"]};color:{P["text"]};white-space:pre-wrap;word-break:break-word;font-size:0.78rem;'
           'font-family:ui-monospace,SFMono-Regular,Menlo,monospace;padding:0.5rem 0.7rem;border-radius:8px;margin:0.3rem 0 0.6rem;'
           'max-height:320px;overflow:auto')
    summ = f'cursor:pointer;color:{P["muted"]};font-size:0.85rem'
    esc = lambda t: html.escape(t).replace("\n", "<br>")
    out = []
    for r in rounds:
        if r.get("reasoning"):
            out.append(f'<details style="margin:0.15rem 0"><summary style="{summ}">Thought</summary><div style="{box};font-family:inherit">{esc(r["reasoning"])}</div></details>')
        for c in r.get("calls", []):
            sig = f"{c['name']}({', '.join(f'{k}={json.dumps(v)[:40]}' for k, v in (c['args'] or {}).items())})" + (" · cut" if c.get("cut") else "")
            body = json.dumps(c["args"], indent=1)[:1500] + "\n\n" + (c.get("result") or "…")[:3000]
            out.append(f'<details style="margin:0.15rem 0"><summary style="{summ}">🔧 {html.escape(sig)}</summary><div style="{box}">{esc(body)}</div></details>')
    return "".join(out)          # one HTML block, no blank lines: markdown must not split it

def render_tools(rounds, live=False):
    n = sum(len(r.get("calls", [])) for r in rounds)
    if n:
        with st.expander(f"Tools · {n} call{'s' if n > 1 else ''}", expanded=False): st.markdown(tools_html(rounds), unsafe_allow_html=True)
    for r in rounds:                                  # media a tool returned (comfy-mcp previews) belongs in the conversation, not inside the expander
        for c in r.get("calls", []):
            for src in c.get("images") or []: st.image(src, width=360)
            for i, f in enumerate(c.get("files") or []):          # buttons once the turn is done: the live slot redraws, a widget key can't repeat
                if not live: st.download_button(f"Download {f['name']}", f["data"], f["name"], f["mime"], key=f"dl_{c['id']}_{i}",
                                                on_click="ignore", icon=":material/download:")

def elide(body):
    """Request JSON for the raw view: base64 images shortened."""
    b = json.loads(json.dumps(body))
    for m in b.get("messages", []):
        if isinstance(m.get("content"), list):
            for p in m["content"]:
                if p.get("type") == "image_url": p["image_url"] = {"url": f"<image {len(p['image_url']['url']) * 3 // 4 // 1024} KB>"}
    return b

if ss.msgs: hello.empty()
else: hello.markdown('<div class="hello">How can I help?</div>', unsafe_allow_html=True)

for m in ss.msgs:
    with st.chat_message(m["role"]):
        if m.get("rounds"): render_tools(m["rounds"])
        if m.get("reasoning"):
            with st.expander(m.get("thought_label", "Thought"), expanded=False): st.markdown(m["reasoning"])
        c = m.get("content")
        if isinstance(c, list):
            for p in c:
                if p["type"] == "image_url": st.image(p["image_url"]["url"], width=260)
            st.markdown("\n".join(p["text"] for p in c if p["type"] == "text"))
        else: st.markdown(c)
        if m.get("limits"): st.markdown(f'<div class="turnnote">{m["limits"]}</div>', unsafe_allow_html=True)
        if m.get("meta") and ss.show_meta: st.markdown(f'<div class="turnmeta">{m["meta"]}</div>', unsafe_allow_html=True)
        if m.get("raw") and ss.raw:
            with st.expander("Raw", expanded=False):
                st.code(json.dumps(m["raw"]["request"], indent=1)[:12000], language="json")
                st.code(json.dumps(m["raw"]["response"], indent=1)[:3000], language="json")

sub = st.chat_input(f"Message {TITLE}…", accept_file="multiple", file_type=["png", "jpg", "jpeg", "webp"])
for m, cli in BACKEND_LATER:                      # the page is up; now the slow first read of each back-end list
    backend_servers(cli, fresh=True); draw_backends(m, cli, slots[m["url"]])


# ---- one turn ----------------------------------------------------------------------------------------------------------
def build_wire(pending):
    """The conversation as the server wants it: earlier reasoning passed back, tool rounds as tool_calls + tool messages."""
    w = [{"role": "system", "content": ss.system.strip()}] if ss.system.strip() else []
    for m in ss.msgs:
        if m["role"] != "assistant": w.append({"role": m["role"], "content": m["content"]}); continue
        if m is pending and not m.get("rounds"): continue        # the turn being generated: only its finished tool rounds go on the wire
        for r in m.get("rounds", []):
            am = {"role": "assistant", "content": "", "tool_calls": [{"id": c["id"], "type": "function",
                  "function": {"name": c["name"], "arguments": json.dumps(c["args"])}} for c in r["calls"]]}
            if r.get("reasoning") and PASSBACK: am[PASSBACK] = r["reasoning"]
            w.append(am); w += [{"role": "tool", "tool_call_id": c["id"], "content": c.get("result") or ""} for c in r["calls"]]
        if m is not pending and (m.get("content") or not m.get("rounds")):
            am = {"role": "assistant", "content": m.get("content") or ""}
            if m.get("reasoning") and PASSBACK: am[PASSBACK] = m["reasoning"]
            w.append(am)
    return w

def stream_once(body, pending, stats, rslot, cslot):
    """One streamed completion. Returns (reasoning, content, tool_calls, finish, usage, t_first, t_first_content)."""
    rtxt = ctxt = ""; calls = {}; finish = usage = timings = first = tfc = None
    with requests.post(f"{BASE}/v1/chat/completions", json=body, stream=True, timeout=1800) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line or not line.startswith(b"data: ") or line.strip() == b"data: [DONE]": continue
            d = json.loads(line[6:])
            if d.get("usage"): usage = d["usage"]
            if isinstance(d.get("timings"), dict): timings = d["timings"]   # NInfer, Splash, llama-server: llama.cpp-style
            ch = (d.get("choices") or [{}])[0]; de = ch.get("delta", {}) or {}
            if ch.get("finish_reason"): finish = ch["finish_reason"]
            rz = de.get("reasoning") or de.get("reasoning_content")          # vLLM: reasoning · the others: reasoning_content
            if rz: rtxt += rz; pending["reasoning"] = rtxt; rslot.markdown(rtxt)
            if de.get("content"):
                if tfc is None: tfc = time.time()
                ctxt += de["content"]; pending["content"] = ctxt; cslot.markdown(ctxt)
            for tc in de.get("tool_calls") or []:
                c = calls.setdefault(tc.get("index", 0), {"id": tc.get("id") or f"call_{tc.get('index', 0)}", "name": "", "args": ""})
                if tc.get("id"): c["id"] = tc["id"]
                fn = tc.get("function") or {}
                if fn.get("name"): c["name"] += fn["name"]
                if fn.get("arguments"): c["args"] += fn["arguments"]
            if first is None and (rz or de.get("content") or de.get("tool_calls")): first = time.time()
    if first: stats["gen_s"] = stats.get("gen_s", 0) + (time.time() - first); stats["ct"] = stats.get("ct", 0) + (usage or {}).get("completion_tokens", 0)
    cached = ((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens")   # prompt tokens served from the prefix cache
    if cached is None and timings: cached = timings.get("cache_n")
    if cached is not None and (usage or {}).get("prompt_tokens"):
        stats["cached"] = stats.get("cached", 0) + cached; stats["prompt"] = stats.get("prompt", 0) + usage["prompt_tokens"]
    return rtxt, ctxt, [calls[k] for k in sorted(calls)], finish, usage, first, tfc

def show_stop_button():
    """Swap the send arrow for a stop square while streaming. Pressing it reruns the page, which ends the stream. It sits in
    the message box's own container (st.bottom), pinned over the arrow: 34px in from the box's right, 30px up from its
    bottom, centre to centre, so it follows the box when a phone keyboard moves it."""
    st.markdown(f"""<style>[data-testid="stChatInputSubmitButton"] {{visibility: hidden;}}
[data-testid="stLayoutWrapper"]:has(> .st-key-stopbox) {{position: absolute; left: 0; right: 0; bottom: 0; height: 0;}}  /* out of the flow: no gap */
.st-key-stopbox {{position: absolute; right: calc(1rem + 17px); bottom: calc(var(--lc-pad, 0.75rem) + 13px);
  width: auto !important; z-index: 1001;}}
.st-key-stop button, .st-key-stop button:hover, .st-key-stop button:focus, .st-key-stop button:active {{width: 34px; height: 34px;
  min-height: 0; padding: 0; border-radius: 50%; border: none !important; background: {P['accent']} !important;
  color: {P['accent_fg']} !important; font-size: 0.8rem; line-height: 1; box-shadow: none !important;}}
.st-key-stop button * {{color: {P['accent_fg']} !important;}}
</style>""", unsafe_allow_html=True)
    st.button("■", key="stop", help="Stop generating")

def gather_tools():
    """Every enabled MCP server's tools in one list, and a map from tool name to (client, argument defaults, schema)."""
    tools, dispatch = [], {}
    for m in MCP_LIST:
        if not ss.mcp_on.get(m["url"]): continue
        try:
            cli = mcp_client(m)
            for t in cli.listed:
                name = t["function"]["name"]
                if cli.switcher and name == "use_server": continue             # the sidebar dropdown chooses the back end, not the model
                if name in dispatch: continue                                  # the server listed first in the sidebar wins a clash
                dispatch[name] = (cli, (m.get("tool_defaults") or {}).get(name, {}), t["function"]["parameters"])
                tools.append(t)
        except Exception as e: ss.mcp_pool.pop(m["url"], None); st.warning(f"{m['name']} unavailable: {e}")
    return tools or None, dispatch

if sub:
    hello.empty()
    text, files = (sub.text, sub.files) if hasattr(sub, "text") else (sub, [])
    if files:
        parts = [{"type": "image_url", "image_url": {"url": f"data:{f.type or 'image/png'};base64," + base64.b64encode(f.getvalue()).decode()}} for f in files]
        parts.append({"type": "text", "text": text or "Describe this."}); ss.msgs.append({"role": "user", "content": parts})
    else: ss.msgs.append({"role": "user", "content": text})
    with st.chat_message("user"):
        for f in files: st.image(f.getvalue(), width=260)
        st.markdown(text)
    if PROF["effort"]: level = None if ss.get(EFF_KEY) in (None, PROF["effort_default"]) else ss[EFF_KEY]   # the server's default: send nothing
    else: level = ("on" if ss.thinking else "off") if PROF["thinking_toggle"] else None
    think = think_params(ENGINE, level, PROF["thinking_toggle"])
    tools, dispatch = gather_tools()

    h0, q0 = cache_counters(BASE, ENGINE)
    stop_slot = st.bottom.empty()                    # beside the message box, not in the conversation
    with stop_slot.container(key="stopbox"): show_stop_button()
    pending = {"role": "assistant", "content": "", "reasoning": "", "thought_label": "Thought", "meta": "", "rounds": [], "raw": None}
    ss.msgs.append(pending); stats = {}

    with st.chat_message("assistant"):
        t0 = time.time(); first_any = tfirst_content = usage = body = finish = None; ctxt = rtxt = ""; hit_rounds = False
        tools_slot = st.empty(); think_slot = st.empty(); cslot = st.empty()
        try:
            for rnd in range(ss.tool_rounds + 1):
                last = rnd == ss.tool_rounds                  # tools stay listed so the template and parser stay in tool mode,
                body = {"model": MODEL, "messages": build_wire(pending) + ([{"role": "user", "content": LIMIT_NOTE}] if tools and last else []),
                        **sampling_params(ss.max_tokens, ss.temperature, ss.top_p),
                        "stream": True, "stream_options": {"include_usage": True}, **think,   # but the last round may not call them
                        **({"tools": tools, "tool_choice": "none" if last else "auto"} if tools else {})}
                with think_slot.container(): rslot = st.expander("Thinking…", expanded=False).empty()
                rtxt, ctxt, calls, finish, usage, first, tfc = stream_once(body, pending, stats, rslot, cslot)
                first_any = first_any or first; tfirst_content = tfirst_content or tfc
                pending["reasoning"] = rtxt; pending["content"] = ctxt
                if tools and last: hit_rounds = True          # every round used tools: this turn was told to stop
                if not calls or last: break                   # a call the server allowed anyway on the last round is not run
                round_rec = {"reasoning": rtxt, "thought_label": "Thought", "calls": []}   # run the tool calls, record the round, loop
                for c in calls:
                    try: args = json.loads(c["args"] or "{}")
                    except Exception: args = {"_raw": c["args"]}
                    cli, argdef, schema = dispatch.get(c["name"], (None, {}, None))
                    for k, v in argdef.items(): args.setdefault(k, v)
                    asked = args.get("max_chars")
                    args = fit_args(args, schema, ss.tool_chars)
                    lowered = str(asked).isdigit() and int(asked) > ss.tool_chars      # it asked for more than the result size
                    round_rec["calls"].append({"id": c["id"], "name": c["name"], "args": args, "result": None})
                    with tools_slot.container(): render_tools(pending["rounds"] + [round_rec], live=True)      # show the call while it runs
                    res, imgs, outs = cli.call(c["name"], args) if cli else (f"tool error: no MCP server offers {c['name']}", [], [])
                    cut = bool(res) and len(res) > ss.tool_chars
                    res = cut_result(res, ss.tool_chars)
                    round_rec["calls"][-1].update(result=res, images=imgs, files=outs, cut=cut or lowered)
                think_slot.empty(); cslot.empty()
                pending["rounds"].append(round_rec); pending["reasoning"] = ""; pending["content"] = ""
                with tools_slot.container(): render_tools(pending["rounds"], live=True)
        except Exception as e:
            if not (pending["content"] or pending["rounds"]): ss.msgs.remove(pending)   # nothing came back: don't leave an empty reply
            stop_slot.empty(); st.error(f"Something went wrong: {e}"); st.stop()
        ctxt, wrote_call = strip_tool_markup(ctxt)      # a tool call written as text: it wanted another round it couldn't have
        if wrote_call: ctxt = ctxt or "*No answer: it stopped at the tool limit while still looking.*"; cslot.markdown(ctxt)
        n_cut = sum(1 for r in pending["rounds"] for c in r["calls"] if c.get("cut"))
        limits = " · ".join(x for x in (
            f"Tool limit reached ({ss.tool_rounds} rounds; raise it under Tools)" if hit_rounds or wrote_call else "",
            f"{n_cut} result{'s' if n_cut > 1 else ''} cut to {ss.tool_chars // 1000}K" if n_cut else "") if x)
        if limits: st.markdown(f'<div class="turnnote">{limits}</div>', unsafe_allow_html=True)
        end = time.time(); ct = stats.get("ct", 0)
        thought_s = ((tfirst_content or end) - (first_any or t0)) if rtxt else 0
        label = (f"Thought for {thought_s:.1f}s" if thought_s < 10 else f"Thought for {thought_s:.0f}s") if rtxt else "Thought"
        h1, q1 = cache_counters(BASE, ENGINE); dq = q1 - q0
        if stats.get("prompt"): cache_pct = f" · {100 * stats['cached'] / stats['prompt']:.0f}% cached"       # from the replies' own usage
        elif dq: cache_pct = f" · {100 * (h1 - h0) / dq:.0f}% cached"                                     # vLLM without prompt token details
        else: cache_pct = ""
        n_calls = sum(len(r["calls"]) for r in pending["rounds"])
        meta = (f"{(first_any or end) - t0:.1f}s to first token · {ct / max(stats.get('gen_s', 0), 1e-6):.0f} tok/s{cache_pct}"
                + (f" · {n_calls} tool calls" if n_calls else ""))
        if ss.show_meta: st.markdown(f'<div class="turnmeta">{meta}</div>', unsafe_allow_html=True)
    pending.update({"content": ctxt, "reasoning": rtxt, "thought_label": label, "meta": meta, "limits": limits,
                    "raw": {"request": elide(body), "response": {"finish_reason": finish, "usage": usage,
                            "completion_tokens_all_rounds": ct, "rounds": len(pending["rounds"]) + 1}}})
    stop_slot.empty(); st.rerun()
