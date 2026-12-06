# Local Chat — a small, stateless Streamlit front-end for local inference servers (vLLM, Splash, NInfer, llama-server).
# https://github.com/mike-nott/local-chat
# Stateless: session memory only, no files, no telemetry. Config: servers.toml next to this file.
import base64, json, os, re, time, tomllib, urllib.parse, requests, streamlit as st
import streamlit.components.v1 as components

HERE = os.path.dirname(os.path.abspath(__file__))
CFG_PATH = os.path.join(HERE, "servers.toml")
if os.path.exists(CFG_PATH):
    with open(CFG_PATH, "rb") as f: CFG = tomllib.load(f)
else:                                   # quick start: no servers.toml → one server on localhost (VLLM_URL is the old name)
    CFG = {"servers": [{"name": "local", "base_url": os.environ.get("CHAT_URL") or os.environ.get("VLLM_URL") or "http://127.0.0.1:8000"}]}
TITLE = CFG.get("title", "Local Chat")
SERVERS = CFG["servers"]                      # [{name, base_url, optional engine, profile, reasoning_key}]
PROFILES = {                                  # what the model family understands; effort = the levels its chat template accepts
    "glm":     dict(effort=["low", "high", "max"],     effort_default="low",    thinking_toggle=False),
    "qwen":    dict(effort=["low", "medium", "xhigh"], effort_default="medium", thinking_toggle=True),   # Qwen3.8: anything else is a 400
    "qwen4":   dict(effort=["low", "high", "xhigh"],   effort_default="high",   thinking_toggle=True),   # Qwen4 template: off/low/high/xhigh
    "deepseek": dict(effort=["low", "high", "max"],    effort_default="high",   thinking_toggle=True),   # DeepSeek V4.1: budget 50/75/100; other names are aliases
    "generic": dict(effort=None,                       effort_default=None,     thinking_toggle=False),
}
# How each engine takes the thinking settings and which field prior reasoning goes back in.
#   kwargs: chat_template_kwargs {reasoning_effort, enable_thinking}   top: top-level reasoning_effort, "none" = off
ENGINES = {
    "vllm":         dict(label="vLLM",         thinking="kwargs", passback="reasoning"),
    "llama-server": dict(label="llama-server", thinking="kwargs", passback="reasoning_content"),
    "splash":       dict(label="Splash",       thinking="top",    passback="reasoning_content"),
    "ninfer":       dict(label="NInfer",       thinking="top",    passback="reasoning_content"),
    "openai":       dict(label="OpenAI API",   thinking=None,     passback=None),   # anything else: plain chat, no thinking settings
}
OWNED_BY = {"vllm": "vllm", "splash": "splash", "ninfer": "ninfer", "llamacpp": "llama-server"}   # /v1/models owned_by → engine
EFFORT_LABEL = {"xhigh": "XHigh"}             # display names where capitalize() is wrong
PASSBACK_KEY = lambda srv, eng: srv.get("reasoning_key") or ENGINES[eng]["passback"]   # servers.toml reasoning_key overrides the engine's field
def mcp_servers(cfg):
    """[[mcp]] blocks, one sidebar toggle each. A legacy single [mcp] table still works."""
    raw = cfg.get("mcp") or []
    if isinstance(raw, dict): raw = [{"name": "Web-MCP", **raw}]
    return [{**s, "name": s.get("name") or f"MCP {i + 1}"} for i, s in enumerate(raw)]
MCP_SERVERS = mcp_servers(CFG)                # name, url, token, optional timeout and [mcp.tool_defaults.<tool>]
MAX_TOOL_ROUNDS = int(CFG.get("max_tool_rounds", 10))                  # a video render polls wait_for_job across several rounds
TOOL_RESULT_MAX_CHARS = int(CFG.get("tool_result_max_chars", 12000))   # cap what goes back to the model: prompt processing is the slow part on small boxes
TOOL_ARG_DEFAULTS = {"fetch_page": {"max_chars": 10000}}               # per-tool defaults; servers.toml tool_defaults adds to these

class MCP:
    """Minimal MCP Streamable-HTTP client (JSON or SSE responses)."""
    def __init__(self, url, token, timeout=120):
        import itertools
        self.url, self.n, self.sid, self.timeout = url, itertools.count(1), None, timeout
        self.h = {"Authorization": f"Bearer {token}", "Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
        self._rpc("initialize", {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "local-chat", "version": "1"}})
        self._post({"jsonrpc": "2.0", "method": "notifications/initialized"})
    def _post(self, payload):
        h = dict(self.h)
        if self.sid: h["Mcp-Session-Id"] = self.sid
        r = requests.post(self.url, headers=h, data=json.dumps(payload), timeout=(10, self.timeout)); r.raise_for_status()   # connect fast, then wait out the render
        self.sid = r.headers.get("Mcp-Session-Id", self.sid)
        ct = r.headers.get("content-type", "")
        if "charset=" not in ct.lower(): r.encoding = "utf-8"       # requests reads a charset-less text/* as latin-1; MCP is always UTF-8
        if ct.startswith("text/event-stream"):
            msgs = [json.loads(l[6:]) for l in r.text.splitlines() if l.startswith("data: ")]
            return next((m for m in reversed(msgs) if "result" in m or "error" in m), None)
        return r.json() if r.text.strip() else None
    def _rpc(self, method, params):
        m = self._post({"jsonrpc": "2.0", "id": next(self.n), "method": method, "params": params})
        if m and "error" in m: raise RuntimeError(m["error"].get("message", str(m["error"])))
        return m["result"] if m else None
    def tools(self): return self._rpc("tools/list", {})["tools"]
    def call(self, name, args):
        """→ (text for the model, image data URLs for the page, files for download buttons).
        Image blocks are shown, not sent: the tool caller is rarely the vision model."""
        try:
            res = self._rpc("tools/call", {"name": name, "arguments": args})
            content = res.get("content", [])
            text = "\n".join(c.get("text", "") for c in content if c.get("type") == "text")
            imgs = [f"data:{c.get('mimeType', 'image/png')};base64,{c['data']}" for c in content if c.get("type") == "image" and c.get("data")]
            text, files = self.downloads(text)
            return (text or ("" if imgs else json.dumps(res)[:6000])), imgs, files
        except Exception as e: return f"tool error: {e}", [], []
    DOWNLOAD = re.compile(r"^download: comfy://result/(\S+)$", re.M)
    def downloads(self, text):
        """comfy-mcp (save_policy = "never") hands out one-shot handles. Fetch each now, with the bearer token, so the
        bytes leave the MCP server within seconds; the model sees a note instead of the handle, so it cannot echo it."""
        files, o = [], urllib.parse.urlsplit(self.url)
        def grab(m):
            try:
                r = requests.get(f"{o.scheme}://{o.netloc}/dl/{m[1]}", headers={"Authorization": self.h["Authorization"]}, timeout=(10, self.timeout)); r.raise_for_status()
                fn = re.search(r'filename="([^"]+)"', r.headers.get("content-disposition", "")); fn = fn[1] if fn else m[1]
                files.append({"name": fn, "mime": r.headers.get("content-type", "application/octet-stream"), "data": r.content})
                return f"({fn} delivered to the user as a download)"
            except Exception as e: return f"(download failed: {e})"
        return self.DOWNLOAD.sub(grab, text), files

def openai_tools(mcp_tools):
    return [{"type": "function", "function": {"name": t["name"], "description": t.get("description", "")[:1200],
             "parameters": t.get("inputSchema") or {"type": "object", "properties": {}}}} for t in mcp_tools]

def elide(body):
    """Request JSON for the raw view: base64 images shortened."""
    b = json.loads(json.dumps(body))
    for m in b.get("messages", []):
        if isinstance(m.get("content"), list):
            for p in m["content"]:
                if p.get("type") == "image_url": p["image_url"] = {"url": f"<image {len(p['image_url']['url']) * 3 // 4 // 1024} KB>"}
    return b
st.set_page_config(page_title=TITLE, page_icon="⚡", layout="centered", initial_sidebar_state="expanded")

ss = st.session_state
ss.setdefault("msgs", []); ss.setdefault("effort", None); ss.setdefault("temperature", 1.0); ss.setdefault("top_p", 0.95)   # effort: set per profile below
ss.setdefault("max_tokens", 4096); ss.setdefault("show_meta", False); ss.setdefault("server", SERVERS[0]["name"]); ss.setdefault("thinking", True); ss.setdefault("system", ""); ss.setdefault("raw", False); ss.setdefault("mcp_on", {}); ss.setdefault("mcp_pool", {})
ss.setdefault("model_pick", {})                                   # server name → chosen model id
ss.setdefault("mode", "dark" if st.query_params.get("dark") else "light")

LIGHT = dict(bg="#ffffff", side="#f7f7f8", text="#1f1f1f", muted="#8a8a8a", bubble="#f0f0f0", input="#ffffff", border="#e4e4e7", accent="#3f3f46", accent_fg="#ffffff", card="#ffffff", ctl="#9a9a9a")
DARK  = dict(bg="#1c1c1e", side="#141416", text="#e6e6e6", muted="#8b8b8f", bubble="#2a2a2e", input="#242427", border="#2e2e32", accent="#d4d4d8", accent_fg="#1c1c1e", card="#1f1f22", ctl="#6b6b70")
P = DARK if ss.mode == "dark" else LIGHT

st.markdown(f"""<style>
html, body, .stApp, [data-testid="stSidebar"], .stMarkdown, button, input, textarea, [data-testid="stMarkdownContainer"] p {{font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif !important;}}
[data-testid="stHeader"] {{background: transparent;}} [data-testid="stToolbarActions"], [data-testid="stMainMenu"], [data-testid="stAppDeployButton"], [data-testid="stStatusWidget"], [data-testid="stDecoration"], #MainMenu, footer {{display: none;}}
[data-testid="stExpandSidebarButton"] {{color: {P['muted']} !important; background: transparent !important;}} [data-testid="stExpandSidebarButton"] * {{color: inherit !important;}}
.stApp, [data-testid="stAppViewContainer"], [data-testid="stBottom"] > div, [data-testid="stBottomBlockContainer"] {{background: {P['bg']}; color: {P['text']};}}
.block-container {{max-width: 46rem; padding-top: 2.5rem; padding-bottom: 7rem;}}
[data-testid="stMarkdownContainer"], [data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li, [data-testid="stMarkdownContainer"] h1,
[data-testid="stMarkdownContainer"] h2, [data-testid="stMarkdownContainer"] h3, [data-testid="stWidgetLabel"] p, .stRadio label p, [data-testid="stExpander"] summary p {{color: {P['text']};}}
[data-testid="stMarkdownContainer"] p {{line-height: 1.65; font-size: 0.98rem;}}
/* sidebar */
[data-testid="stSidebar"], [data-testid="stSidebar"] > div {{background: {P['side']}; border-right: 1px solid {P['border']};}}
[data-testid="stSidebarUserContent"] {{padding: 0.4rem 1.2rem 1.2rem; height: 100%; margin-top: -2.4rem;}}
[data-testid="stSidebarUserContent"] > div > div {{display: flex; flex-direction: column; min-height: calc(100vh - 6.2rem);}}
.brand {{font-weight: 700; font-size: 1.6rem; letter-spacing: -0.02em; color: {P['text']}; display: flex; align-items: center; gap: 0.55rem; margin-top: -0.2rem;}}
.brand .dot {{width: 0.62rem; height: 0.62rem; border-radius: 50%; display: inline-block; box-shadow: 0 0 0 3px rgba(0,0,0,0.04);}}
.dot.ok {{background: #34c759;}} .dot.warn {{background: #ff9f0a;}} .dot.bad {{background: #ff3b30;}}
.model {{font-size: 0.72rem; color: {P['muted']}; margin: 0.25rem 0 1.6rem; word-break: break-all;}}
.section {{font-size: 0.7rem; letter-spacing: 0.08em; text-transform: uppercase; color: {P['muted']}; font-weight: 600; margin: 0.6rem 0 0.2rem;}}
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {{font-size: 0.82rem; font-weight: 500;}}
[data-testid="stSidebar"] hr {{margin: 0.6rem 0; border-color: {P['border']};}}
[data-testid="stSlider"], [data-testid="stToggle"], .stToggle {{opacity: 0.72;}}
[data-testid="stSlider"] [role="slider"] {{background: {P['ctl']} !important; border-color: {P['ctl']} !important;}}
.st-key-mode_ctl {{margin-top: auto !important;}}
[data-testid="stButtonGroup"] [role="radiogroup"] {{gap: 0.35rem; flex-wrap: nowrap;}}
[data-testid="stButtonGroup"] button[data-variant="segmented_control"] {{border-radius: 0.7rem !important; border: 1px solid {P['border']} !important; background: {P['card']} !important; color: {P['text']} !important; font-size: 0.82rem !important; padding: 0.2rem 0.75rem !important; min-height: 0 !important;}}
[data-testid="stButtonGroup"] button[data-variant="segmented_control"][aria-checked="true"] {{background: {P['bubble']} !important; color: {P['accent']} !important; border-color: {P['accent']} !important;}}
[data-testid="stButtonGroup"] button[data-variant="segmented_control"] * {{color: inherit !important; fill: currentColor !important; font-size: 0.74rem !important;}}
[data-testid="stButtonGroup"] button[data-variant="segmented_control"] {{padding: 0.15rem 0.6rem !important;}}
[data-testid="stSliderThumbValue"] p, [data-testid="stSliderTickBar"] p {{font-size: 0.72rem !important;}}
[data-testid="stSliderThumbValue"] {{color: {P['text']} !important;}}
[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"] {{background: {P['card']}; color: {P['text']}; border: 1px solid {P['border']};}}
/* chat */
[data-testid="stChatMessage"] {{background: transparent; border: none; padding: 0.3rem 0;}}
[data-testid="stChatMessageAvatarUser"], [data-testid="stChatMessageAvatarAssistant"] {{display: none;}}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {{justify-content: flex-end;}}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] {{
  background: {P['bubble']}; border-radius: 1.2rem; padding: 0.7rem 1.1rem; max-width: 78%; margin-left: auto; width: fit-content;}}
[data-testid="stExpander"] {{border: none; box-shadow: none; font-size: 0.85rem;}}
[data-testid="stExpander"] details {{border: none; background: transparent;}} [data-testid="stExpander"] summary, [data-testid="stExpander"] summary:hover, [data-testid="stExpander"] details[open] summary {{padding: 0.1rem 0; color: {P['muted']}; background: transparent !important;}}
[data-testid="stExpanderDetails"] {{color: {P['muted']}; border-left: 2px solid {P['border']}; padding-left: 0.8rem;}}
[data-testid="stSidebar"] [data-testid="stExpanderDetails"] {{border: none !important; padding-left: 0; padding-right: 0;}}
[data-testid="stTextArea"] textarea, [data-testid="stTextAreaRootElement"] {{background: {P['input']} !important; color: {P['text']} !important; border-color: {P['border']} !important;}}
[data-testid="stSidebar"] [data-testid="stExpander"] summary, [data-testid="stSidebar"] [data-testid="stExpander"] details {{border: none !important; box-shadow: none !important;}}
[data-testid="stSidebar"] [data-testid="stExpander"] summary p, [data-testid="stSidebar"] [data-testid="stExpander"] summary span {{font-size: 0.82rem !important; font-weight: 500;}}
.turnmeta {{color: {P['muted']}; font-size: 0.72rem; margin-top: -0.3rem;}}
.hello {{text-align: center; margin-top: 24vh; font-size: 1.85rem; font-weight: 600; letter-spacing: -0.02em; color: {P['text']};}}
/* composer */
[data-testid="stChatInput"], [data-testid="stChatInput"] > div {{background: {P['input']} !important; border: 1px solid {P['border']} !important; border-radius: 1.4rem !important; box-shadow: 0 4px 24px rgba(0,0,0,{'0.35' if ss.mode=='dark' else '0.06'});}}
.stChatInput textarea {{background: transparent !important; color: {P['text']} !important;}} .stChatInput textarea::placeholder {{color: {P['muted']};}}
[data-testid="stChatInputSubmitButton"] {{background: {P['accent']}; color: {P['accent_fg']}; border-radius: 50%;}} [data-testid="stChatInputSubmitButton"]:hover {{opacity: 0.85;}}
code {{background: {P['bubble']}; color: {P['text']};}} pre, [data-testid="stCode"] {{background: {P['bubble']} !important;}}
[data-testid="stCode"] pre, [data-testid="stCode"] code, [data-testid="stCode"] span, [data-testid="stText"] {{color: {P['text']} !important; opacity: 1 !important;}}
[data-testid="stExpanderDetails"] [data-testid="stText"] {{font-size: 0.8rem; white-space: pre-wrap;}}
</style>""", unsafe_allow_html=True)

@st.cache_data(ttl=30)
def model_list(base):
    """The /v1/models entries. Re-read every 30 s, so a box that swaps engines or models is picked up without a restart."""
    return requests.get(f"{base}/v1/models", timeout=5).json()["data"] or [{}]

def probe(base):
    """(state, model entries). state: ready | starting | offline. Decided from HOW the request fails, not just that it failed:
    a refused connection means the host answers but nothing listens on the port yet (vLLM only opens it after the
    engine has loaded, ~6 min on a Spark); a timeout / no route / DNS failure means the box itself is unreachable;
    an HTTP error or a read timeout means the process is up but not serving yet."""
    try:
        return "ready", model_list(base)
    except requests.exceptions.ConnectionError as e:
        return ("starting", [{}]) if "refused" in str(e).lower() else ("offline", [{}])
    except Exception:
        return "starting", [{}]

def engine_of(srv, info):
    """servers.toml engine wins (a misspelt one is ignored); otherwise what /v1/models says (owned_by), else plain OpenAI API."""
    return srv.get("engine") if srv.get("engine") in ENGINES else OWNED_BY.get(str(info.get("owned_by", "")).lower(), "openai")

def thinking_profile(srv, info, model, engine):
    """(name, profile). A Splash model lists its own effort levels in /v1/models; otherwise the profile set in
    servers.toml, else one guessed from the model id."""
    m = (model or "").lower()
    name = srv.get("profile") or next((k for k in ("glm", "qwen4", "qwen", "deepseek") if k in m), "generic")
    prof = dict(PROFILES.get(name, PROFILES["generic"]))
    r = info.get("reasoning") if engine == "splash" and not srv.get("profile") else None
    if isinstance(r, dict):
        if r.get("thinks") is False: return "splash", PROFILES["generic"]
        if r.get("efforts"):
            name, prof = "splash", dict(effort=list(r["efforts"]), effort_default=r.get("default") or r["efforts"][0], thinking_toggle=True)
    if not ENGINES[engine]["thinking"]: prof = PROFILES["generic"]   # unknown engine: send nothing it might reject
    return name, prof

STATUS = {"ready": ("ok", "server ready"), "starting": ("warn", "server starting up"), "offline": ("bad", "server offline")}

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

with st.sidebar:
    SRV = next(x for x in SERVERS if x["name"] == ss.server); BASE = SRV["base_url"].rstrip("/")
    state, MODELS = probe(BASE); ok = state == "ready"; dot, label = STATUS[state]
    ids = [x.get("id") for x in MODELS if x.get("id")]                  # a server can serve several models: one is picked per server
    if ss.model_pick.get(ss.server) not in ids: ss.model_pick[ss.server] = ids[0] if ids else None
    MODEL = ss.model_pick[ss.server]; INFO = next((x for x in MODELS if x.get("id") == MODEL), {})
    ENGINE = engine_of(SRV, INFO); prof_name, PROF = thinking_profile(SRV, INFO, MODEL, ENGINE)
    st.markdown(f'<div class="brand"><span class="dot {dot}" title="{label}"></span>{TITLE}</div>', unsafe_allow_html=True)
    if len(SERVERS) > 1:
        pick = st.selectbox("Server", [x["name"] for x in SERVERS], index=[x["name"] for x in SERVERS].index(ss.server), label_visibility="collapsed")
        if pick != ss.server: ss.server = pick; ss.msgs = []; st.rerun()
    if len(ids) > 1:
        mpick = st.selectbox("Model", ids, index=ids.index(MODEL), key=f"model_{ss.server}", label_visibility="collapsed")
        if mpick != MODEL: ss.model_pick[ss.server] = mpick; ss.msgs = []; st.rerun()
    shown = ENGINES[ENGINE]["label"] if len(ids) > 1 else f"{MODEL} · {ENGINES[ENGINE]['label']}" if MODEL else label   # the dropdown already names the model
    st.markdown(f'<div class="model">{shown}</div>', unsafe_allow_html=True)
    if not ok:                                    # keep polling so the page turns green by itself when the server comes up
        st.caption("checking again in 10 s")
        time.sleep(10); st.rerun()
    st.markdown('<div class="section">Settings</div>', unsafe_allow_html=True)
    with st.expander("System prompt" + (" ●" if ss.system.strip() else ""), expanded=False):
        ss.system = st.text_area("System prompt", ss.system, height=120, label_visibility="collapsed")
    if PROF["effort"]:
        levels = (["off"] if PROF["thinking_toggle"] else []) + PROF["effort"]   # "Off" = thinking disabled, where the family supports it
        if ss.effort not in levels: ss.effort = PROF["effort_default"]             # levels differ per profile
        eff = st.segmented_control("Thinking level", levels, default=ss.effort, key=f"effort_ctl_{prof_name}_{'_'.join(levels)}",
                                   format_func=lambda v: EFFORT_LABEL.get(v, v.capitalize()))
        if eff: ss.effort = eff
        ss.thinking = ss.effort != "off"
    elif PROF["thinking_toggle"]: ss.thinking = st.toggle("Thinking", ss.thinking)
    ss.max_tokens = st.select_slider("Max tokens", [1024, 4096, 8192, 16384, 32768], value=ss.max_tokens)
    ss.temperature = st.slider("Temperature", 0.0, 1.5, ss.temperature, 0.05)
    ss.top_p = st.slider("Top-p", 0.1, 1.0, ss.top_p, 0.01)
    ss.show_meta = st.toggle("Show timing details", ss.show_meta)
    ss.raw = st.toggle("Raw view", ss.raw)
    # One toggle per [[mcp]] server, all off by default and greyed out until they can work, with the reason in the tooltip.
    no_cfg = "Add an [[mcp]] block with name, url and token to servers.toml"
    for m in MCP_SERVERS or [{"name": "Web-MCP"}]:
        why = no_cfg if not (m.get("url") and m.get("token")) else (None if PASSBACK_KEY(SRV, ENGINE) else
              "Unknown engine: set engine (vllm, splash, ninfer or llama-server) or reasoning_key for this server in servers.toml")
        if why: ss.mcp_on[m["name"]] = False
        ss.mcp_on[m["name"]] = st.toggle(m["name"], ss.mcp_on.get(m["name"], False), disabled=bool(why), help=why, key=f"mcp_{m['name']}")
    mode = st.segmented_control("Appearance", ["light", "dark"], default=ss.mode, key="mode_ctl",
                                format_func=lambda m: ":material/light_mode:" if m == "light" else ":material/dark_mode:", label_visibility="collapsed")
    if mode and mode != ss.mode: ss.mode = mode; st.rerun()

hello = st.empty()
if not ss.msgs: hello.markdown('<div class="hello">How can I help?</div>', unsafe_allow_html=True)

def tools_html(rounds):
    import html
    box = f'background:{P["bubble"]};color:{P["text"]};white-space:pre-wrap;word-break:break-word;font-size:0.78rem;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;padding:0.5rem 0.7rem;border-radius:8px;margin:0.3rem 0 0.6rem;max-height:320px;overflow:auto'
    summ = f'cursor:pointer;color:{P["muted"]};font-size:0.85rem'
    esc = lambda t: html.escape(t).replace("\n", "<br>")
    out = []
    for r in rounds:
        if r.get("reasoning"): out.append(f'<details style="margin:0.15rem 0"><summary style="{summ}">Thought</summary><div style="{box};font-family:inherit">{esc(r["reasoning"])}</div></details>')
        for c in r.get("calls", []):
            sig = f"{c['name']}({', '.join(f'{k}={json.dumps(v)[:40]}' for k, v in (c['args'] or {}).items())})"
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
                if not live: st.download_button(f"Download {f['name']}", f["data"], f["name"], f["mime"], key=f"dl_{c['id']}_{i}", on_click="ignore", icon=":material/download:")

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
        if m.get("meta") and ss.show_meta: st.markdown(f'<div class="turnmeta">{m["meta"]}</div>', unsafe_allow_html=True)
        if m.get("raw") and ss.raw:
            with st.expander("Raw", expanded=False):
                st.code(json.dumps(m["raw"]["request"], indent=1)[:12000], language="json"); st.code(json.dumps(m["raw"]["response"], indent=1)[:3000], language="json")

sub = st.chat_input(f"Message {TITLE}…", accept_file="multiple", file_type=["png", "jpg", "jpeg", "webp"])
if sub:
    hello.empty()
    text, files = (sub.text, sub.files) if hasattr(sub, "text") else (sub, [])
    if files:
        parts = [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(f.getvalue()).decode()}} for f in files]
        parts.append({"type": "text", "text": text or "Describe this."}); ss.msgs.append({"role": "user", "content": parts})
    else: ss.msgs.append({"role": "user", "content": text})
    with st.chat_message("user"):
        for f in files: st.image(f.getvalue(), width=260)
        st.markdown(text)
    think = {}                        # thinking settings, shaped the way this engine takes them
    if ENGINES[ENGINE]["thinking"] == "kwargs":
        kw = {}
        if PROF["effort"] and ss.effort != "off": kw["reasoning_effort"] = ss.effort
        if PROF["thinking_toggle"]: kw["enable_thinking"] = ss.thinking   # a real JSON boolean; the string "false" would leave thinking ON
        if kw: think = {"chat_template_kwargs": kw}
    elif ENGINES[ENGINE]["thinking"] == "top":                             # Splash, NInfer: OpenAI's own field; enable_thinking too would conflict
        if PROF["thinking_toggle"] and not ss.thinking: think = {"reasoning_effort": "none"}
        elif PROF["effort"] and ss.effort != "off": think = {"reasoning_effort": ss.effort}
    tools, dispatch = [], {}          # every enabled server's tools in one list; dispatch maps a tool name to its client and arg defaults
    for m in MCP_SERVERS:
        if not ss.mcp_on.get(m["name"]): continue
        try:
            cli = ss.mcp_pool.get(m["name"])
            if cli is None: cli = ss.mcp_pool[m["name"]] = MCP(m["url"], m["token"], int(m.get("timeout", 120)))
            if not hasattr(cli, "listed"): cli.listed = openai_tools(cli.tools())
            for t in cli.listed:
                name = t["function"]["name"]
                if name in dispatch: continue                                  # first server named in servers.toml wins a clash
                dispatch[name] = (cli, {**TOOL_ARG_DEFAULTS.get(name, {}), **(m.get("tool_defaults") or {}).get(name, {})})
                tools.append(t)
        except Exception as e: ss.mcp_pool.pop(m["name"], None); st.warning(f"{m['name']} unavailable: {e}")
    tools = tools or None

    h0, q0 = cache_counters(BASE, ENGINE)
    stop_slot = st.empty()
    with stop_slot.container():   # swap the send arrow for a stop square while streaming
        st.markdown(f"""<style>[data-testid="stChatInputSubmitButton"] {{visibility: hidden;}}
.st-key-stop {{position: fixed; z-index: 1001; width: auto; opacity: 0;}}
.st-key-stop button, .st-key-stop button:hover, .st-key-stop button:focus, .st-key-stop button:active {{width: 34px; height: 34px; min-height: 0; padding: 0; border-radius: 50%; border: none !important; background: {P['accent']} !important; color: {P['accent_fg']} !important; font-size: 0.8rem; line-height: 1; box-shadow: none !important;}}
.st-key-stop button * {{color: {P['accent_fg']} !important;}}
</style>""", unsafe_allow_html=True)
        st.button("■", key="stop", help="Stop generating")
        components.html("""<script>
(function(){const d=window.parent.document;function place(){const a=d.querySelector('[data-testid="stChatInputSubmitButton"]');const s=d.querySelector('.st-key-stop');if(!a||!s)return;const r=a.getBoundingClientRect();
s.style.left=(r.left+r.width/2-17)+'px';s.style.top=(r.top+r.height/2-17)+'px';s.style.bottom='auto';s.style.right='auto';s.style.opacity='1';}
place();const t=setInterval(place,250);setTimeout(()=>clearInterval(t),1800000);})();</script>""", height=0)
    pending = {"role": "assistant", "content": "", "reasoning": "", "thought_label": "Thought", "meta": "", "rounds": [], "raw": None}; ss.msgs.append(pending); stats = {}

    def build_wire():
        w = [{"role": "system", "content": ss.system.strip()}] if ss.system.strip() else []
        for m in ss.msgs:
            if m["role"] == "assistant":
                if m is pending and not m.get("rounds"): continue        # the turn being generated: only its finished tool rounds go on the wire
                for r in m.get("rounds", []):
                    am = {"role": "assistant", "content": "", "tool_calls": [{"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": json.dumps(c["args"])}} for c in r["calls"]]}
                    if r.get("reasoning") and PASSBACK_KEY(SRV, ENGINE): am[PASSBACK_KEY(SRV, ENGINE)] = r["reasoning"]
                    w.append(am); w += [{"role": "tool", "tool_call_id": c["id"], "content": c.get("result") or ""} for c in r["calls"]]
                if m is not pending and (m.get("content") or not m.get("rounds")):
                    am = {"role": "assistant", "content": m.get("content") or ""}
                    if m.get("reasoning") and PASSBACK_KEY(SRV, ENGINE): am[PASSBACK_KEY(SRV, ENGINE)] = m["reasoning"]
                    w.append(am)
            else: w.append({"role": m["role"], "content": m["content"]})
        return w
    def stream_once(body, rslot, cslot):
        """One streamed completion. Returns (reasoning, content, tool_calls, finish, usage, t_first, t_first_content)."""
        rtxt = ctxt = ""; calls = {}; finish = None; usage = None; timings = None; first = None; tfc = None; stats["rounds"] = stats.get("rounds", 0) + 1
        with requests.post(f"{BASE}/v1/chat/completions", json=body, stream=True, timeout=1800) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if not line or not line.startswith(b"data: ") or line.strip() == b"data: [DONE]": continue
                d = json.loads(line[6:])
                if d.get("usage"): usage = d["usage"]
                if isinstance(d.get("timings"), dict): timings = d["timings"]   # NInfer, Splash, llama-server: llama.cpp-style
                ch = (d.get("choices") or [{}])[0]; de = ch.get("delta", {}) or {}
                if ch.get("finish_reason"): finish = ch["finish_reason"]
                rz = de.get("reasoning") or de.get("reasoning_content")          # vLLM: reasoning · llama-server: reasoning_content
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

    with st.chat_message("assistant"):
        t0 = time.time(); first_any = None; tfirst_content = None; usage = None; body = None; finish = None; ctxt = rtxt = ""; last_calls = []
        tools_slot = st.empty(); think_slot = st.empty(); cslot = st.empty()
        try:
            for rnd in range(MAX_TOOL_ROUNDS + 1):
                body = {"model": MODEL, "messages": build_wire(), "temperature": ss.temperature, "top_p": ss.top_p, "max_tokens": ss.max_tokens,
                        "stream": True, "stream_options": {"include_usage": True}, **think,
                        **({"tools": tools, "tool_choice": "auto"} if tools and rnd < MAX_TOOL_ROUNDS else {})}
                with think_slot.container(): rbox = st.expander("Thinking…", expanded=False); rslot = rbox.empty()
                rtxt, ctxt, calls, finish, usage, first, tfc = stream_once(body, rslot, cslot)
                first_any = first_any or first; tfirst_content = tfirst_content or tfc
                pending["reasoning"] = rtxt; pending["content"] = ctxt
                if not calls: break
                # execute the tool calls, record the round, loop
                round_rec = {"reasoning": rtxt, "thought_label": "Thought", "calls": []}
                for c in calls:
                    try: args = json.loads(c["args"] or "{}")
                    except Exception: args = {"_raw": c["args"]}
                    cli, argdef = dispatch.get(c["name"], (None, {}))
                    for k, v in argdef.items(): args.setdefault(k, v)
                    round_rec["calls"].append({"id": c["id"], "name": c["name"], "args": args, "result": None})
                    with tools_slot.container(): render_tools(pending["rounds"] + [round_rec], live=True)      # show the call while it runs
                    res, imgs, files = cli.call(c["name"], args) if cli else (f"tool error: no MCP server offers {c['name']}", [], [])
                    if res and len(res) > TOOL_RESULT_MAX_CHARS: res = res[:TOOL_RESULT_MAX_CHARS] + f"\n\n[truncated: {len(res)} chars, showing the first {TOOL_RESULT_MAX_CHARS}]"
                    round_rec["calls"][-1].update(result=res, images=imgs, files=files)
                think_slot.empty(); cslot.empty()
                last_calls = calls; pending["rounds"].append(round_rec); pending["reasoning"] = ""; pending["content"] = ""
                with tools_slot.container(): render_tools(pending["rounds"], live=True)
        except Exception as e:
            st.error(f"Something went wrong: {e}"); st.stop()
        end = time.time(); ct = stats.get("ct", 0)
        thought_s = ((tfirst_content or end) - (first_any or t0)) if rtxt else 0
        label = f"Thought for {thought_s:.0f}s" if rtxt else "Thought"
        h1, q1 = cache_counters(BASE, ENGINE); dq = q1 - q0
        if stats.get("prompt"): cache_pct = f" · {100 * stats['cached'] / stats['prompt']:.0f}% cached"       # from the replies' own usage
        elif dq: cache_pct = f" · {100 * (h1 - h0) / dq:.0f}% cached"                                     # vLLM without prompt token details
        else: cache_pct = ""
        meta = f"{(first_any or end) - t0:.1f}s to first token · {ct / max(stats.get("gen_s", 0), 1e-6):.0f} tok/s{cache_pct}" + (f" · {sum(len(r['calls']) for r in pending['rounds'])} tool calls" if pending["rounds"] else "")
        meta_slot = st.empty()
        if ss.show_meta: meta_slot.markdown(f'<div class="turnmeta">{meta}</div>', unsafe_allow_html=True)
    pending.update({"content": ctxt, "reasoning": rtxt, "thought_label": label, "meta": meta,
                    "raw": {"request": elide(body), "response": {"finish_reason": finish, "usage": usage, "completion_tokens_all_rounds": ct, "rounds": len(pending["rounds"]) + 1}}})
    stop_slot.empty(); st.rerun()
