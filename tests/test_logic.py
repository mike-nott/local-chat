"""Offline checks for Local Chat's logic: names, settings file, thinking settings and levels, port probing, and the MCP
client's reconnect. No inference or MCP servers needed; the probing tests start small stand-in servers on 127.0.0.1.
Run: python tests/test_logic.py   (with the Python that has streamlit and requests, e.g. the uv tool's)"""
import json, logging, os, sys, threading, tomllib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

logging.disable(logging.WARNING)                     # streamlit's "no runtime" warnings when used outside `streamlit run`
APP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "app.py")
src = open(APP).read()
app = {"__file__": APP}
exec(compile(src[:src.index("# ---- page ----")], APP, "exec"), app)   # everything above the page: pure logic, no UI

def test_names():
    t = app["tidy_name"]
    assert t("spark-1") == "Spark 1" and t("ai-server-1") == "AI Server 1" and t("MacBook Pro") == "MacBook Pro"
    assert t("dgx_spark") == "DGX Spark" and t("dgx-sparks") == "DGX Sparks" and t("rtx-box") == "RTX Box" and t("") == ""
    assert t("spark1") == "Spark1" and t("my-mac") == "My Mac"                       # words with vowels or digits stay words
    pt = app["page_title"]
    assert pt("https://dgx-sparks.tailb0722d.ts.net/", "Spark1") == "DGX Sparks"
    assert pt("https://macbook-pro.tailb0722d.ts.net/", "MacBook Pro") == "MacBook Pro"   # same name: the computer's spelling
    assert pt("http://127.0.0.1:8501/", "Spark1") == "Spark1" and pt("http://localhost:8501/", "Spark1") == "Spark1"
    assert pt("http://192.168.1.6:8501/", "Spark1") == "Spark1" and pt(None, "Spark1") == "Spark1"
    mn = app["model_name"]
    assert mn("Atomic/Qwen4-35B-A3B") == "Qwen4-35B-A3B" and mn("/models/qwen/q.gguf") == "q.gguf" and mn("gpt-oss") == "gpt-oss"
    assert mn("C:\\models\\q.gguf") == "q.gguf" and mn("org/model/") == "model" and mn(None) == ""
    m = app["mcp_name"]
    assert m("comfy") == "Comfy-MCP" and m("comfy-mcp") == "Comfy-MCP" and m("fleet_mcp") == "Fleet-MCP" and m(None) == "MCP"

def test_settings_round_trip():
    mcps = [{"name": "Comfy-MCP", "url": "http://127.0.0.1:8765/mcp", "token": 'a"b\\c', "timeout": 300,
             "tool_defaults": {"generate_image": {"steps": 20, "ok": True}, "odd name": {"x y": 1.5}}},
            {"name": "Web-MCP", "url": "https://example.com/mcp", "token": "t"}]
    back = tomllib.loads(app["settings_text"](mcps))["mcp"]
    assert back == mcps, back

def test_engines():
    e = app["engine_of"]
    assert [e({"owned_by": o}) for o in ("vllm", "splash", "ninfer", "sglang", "llamacpp", "AI-SERVER-1")] == \
           ["vllm", "splash", "ninfer", "sglang", "llama-server", "openai"]
    assert e({}) == "openai"

def test_think_params():
    tp = app["think_params"]
    assert tp("vllm", "off", True) == {"chat_template_kwargs": {"enable_thinking": False}}
    assert tp("vllm", "on", True) == {"chat_template_kwargs": {"enable_thinking": True}}
    assert tp("vllm", "high", True) == {"chat_template_kwargs": {"reasoning_effort": "high", "enable_thinking": True}}
    assert tp("vllm", "high", False) == {"chat_template_kwargs": {"reasoning_effort": "high"}}      # GLM: no toggle
    for eng in ("splash", "ninfer", "sglang"):
        assert tp(eng, "off", True) == {"reasoning_effort": "none"} and tp(eng, "on", True) == {} and tp(eng, "low", True) == {"reasoning_effort": "low"}
    assert tp("openai", "high", True) == {} and tp("vllm", None, True) == {}

def test_levels_from_renders():
    lv = app["levels_from_renders"]
    # DeepSeek V4.1 on vLLM: budgets 50/75/100, minimal = low, medium = high = xhigh, unset = 50, off renders differently
    budget = {"minimal": 50, "low": 50, "medium": 75, "high": 75, "xhigh": 75, "max": 100}
    ds = lambda level: "chat" if level == "off" else f"think-{budget.get(level, 50)}"
    assert lv(ds) == {"effort": ["low", "high", "max"], "effort_default": "low", "thinking_toggle": True}
    # GLM: no off (turning thinking off changes nothing), refuses names it doesn't know
    glm_ok = {"low": 1, "high": 2, "max": 3}
    glm = lambda level: "p2" if level in (None, "on", "off") else (f"p{glm_ok[level]}" if level in glm_ok else None)
    assert lv(glm) == {"effort": ["low", "high", "max"], "effort_default": "high", "thinking_toggle": False}
    # a model whose prompt ignores the effort: a toggle, no levels
    flat = lambda level: "off" if level == "off" else "on"
    assert lv(flat) == {"effort": None, "effort_default": None, "thinking_toggle": True}
    # a server that refuses everything: nothing detected
    assert lv(lambda level: None) is None

def test_thinking_profile_without_rendering():
    tp = app["thinking_profile"]
    splash = {"owned_by": "splash", "reasoning": {"thinks": True, "efforts": ["low", "high", "xhigh"], "default": "high"}}
    assert tp("x", splash, "m", "splash") == ("splash", {"effort": ["low", "high", "xhigh"], "effort_default": "high", "thinking_toggle": True})
    assert tp("x", {"reasoning": {"thinks": False}}, "m", "splash")[1]["effort"] is None
    name, prof = tp("x", {}, "neroued/Qwen4-35B-A3B-NInfer", "ninfer")               # NInfer can't render: family match,
    assert name == "qwen4" and prof["effort"] == ["low", "high", "xhigh"] and prof["effort_default"] is None   # default unknown
    assert tp("x", {"reasoning": {"efforts": ["low", "high"]}}, "m", "splash")[1]["effort_default"] is None     # Splash without a default
    assert tp("x", {}, "anything", "openai") == ("generic", app["PROFILES"]["generic"])

def test_sampling_defaults():
    sp, D = app["sampling_params"], app["DEFAULT"]
    assert sp(D, D, D) == {}
    assert sp(8192, D, 0.9) == {"max_tokens": 8192, "top_p": 0.9}
    assert sp(D, 0.0, D) == {"temperature": 0.0}                       # 0.0 is a real value, not "unset"
    ts = app["token_steps"]
    assert ts(262144)[-1] == 262144 and ts(16384) == [D, 1024, 4096, 8192, 16384] and ts(None)[-1] == 32768

def test_tool_limits():
    cut, fit, strip = app["cut_result"], app["fit_args"], app["strip_tool_markup"]
    assert cut("abc", 10) == "abc" and cut(None, 10) is None
    c = cut("x" * 50, 10); assert c.startswith("x" * 10 + "\n\n[Cut to 10 of 50") and "Asking again returns the same" in c
    schema = {"properties": {"url": {}, "max_chars": {}}}
    assert fit({"url": "u", "max_chars": 60000}, schema, 12000)["max_chars"] == 12000     # asked for more than the result size
    assert fit({"url": "u", "max_chars": 5000}, schema, 12000)["max_chars"] == 5000       # less is kept
    assert fit({"url": "u"}, schema, 12000)["max_chars"] == 12000                         # missing: the result size
    assert "max_chars" not in fit({"q": 1}, {"properties": {"q": {}}}, 12000)             # tools without it are left alone
    raw = "<tool_call> <function=fetch_page> <parameter=url> https://x </parameter> </function> </tool_call>"
    assert strip(raw) == ("", True)
    assert strip("Here is the table.\n" + raw) == ("Here is the table.", True)
    assert strip("Partial <tool_call><function=x>") == ("Partial", True)                  # cut off mid-call
    assert strip("<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"x\">\n</｜DSML｜ invoke>\n</｜DSML｜ calls>") == ("", True)   # DeepSeek's form
    assert strip("Plain answer, mentions tool_call in words.") == ("Plain answer, mentions tool_call in words.", False)

# ---- stand-in servers ---------------------------------------------------------------------------------------------------
def serve(handler):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler); threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, ("127.0.0.1", srv.server_address[1])

class Base(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def reply(self, code, obj=None, headers=()):
        b = json.dumps(obj).encode() if obj is not None else b""
        self.send_response(code)
        for k, v in headers: self.send_header(k, v)
        self.send_header("content-type", "application/json"); self.send_header("content-length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def body(self): return json.loads(self.rfile.read(int(self.headers.get("content-length", 0))) or b"{}")

class Chat(Base):          # an inference server: lists models, refuses an empty chat as incomplete
    posts = 0
    def do_GET(self): self.reply(200, {"data": [{"id": "m", "owned_by": "vllm"}]}) if self.path == "/v1/models" else self.reply(404, {})
    def do_POST(self): self.body(); Chat.posts += 1; self.reply(400 if self.path == "/v1/chat/completions" else 404, {"error": "bad"})

class Clef(Chat):          # lists a model but has no chat endpoint
    def do_POST(self): self.body(); self.reply(404, {"detail": "Not Found"})

class Loaded(Base):        # a model that has finished loading (its own class, so Chat's count of chat checks stays put)
    def do_GET(self): self.reply(200, {"data": [{"id": "q", "owned_by": "ninfer"}]}) if self.path == "/v1/models" else self.reply(404, {})
    def do_POST(self): self.body(); self.reply(400, {"error": "bad"})

class Locked(Base):        # an MCP server that wants a token
    def do_GET(self): self.reply(401, {}, [("WWW-Authenticate", "Bearer")])
    def do_POST(self): self.body(); self.reply(401, {}, [("WWW-Authenticate", "Bearer")])

class OpenMCP(Base):       # an MCP server with no token; forgets sessions when `restarted` is set
    sessions, restarted, made = set(), False, 0
    def do_GET(self): self.reply(405, {})
    def do_POST(self):
        msg = self.body(); sid = self.headers.get("Mcp-Session-Id")
        if msg.get("method") == "initialize":
            OpenMCP.made += 1; new = f"s{OpenMCP.made}"; OpenMCP.sessions.add(new)   # never reused, even after a restart
            return self.reply(200, {"jsonrpc": "2.0", "id": msg["id"], "result": {"serverInfo": {"name": "fleet-mcp"}}}, [("Mcp-Session-Id", new)])
        if sid not in OpenMCP.sessions: return self.reply(404, {"error": "session not found"})
        if "id" not in msg: return self.reply(202)
        if msg["method"] == "tools/list": return self.reply(200, {"jsonrpc": "2.0", "id": msg["id"], "result": {"tools": [{"name": "status"}]}})
        return self.reply(200, {"jsonrpc": "2.0", "id": msg["id"], "result": {"content": [{"type": "text", "text": f"ok from {sid}"}]}})

def test_look_at():
    look = app["look_at"]
    s1, chat = serve(Chat); s2, clef = serve(Clef); s3, locked = serve(Locked); s4, open_ = serve(OpenMCP)
    try:
        hit = look(chat); assert hit and hit[0] == "llm" and hit[2][0]["id"] == "m", hit
        assert look(chat) == hit and Chat.posts == 1, Chat.posts      # the chat check is asked once, not on every scan
        assert look(clef) is None
        assert look(locked) == ("mcp", f"http://{locked[0]}:{locked[1]}/mcp", (True, None))
        assert look(open_) == ("mcp", f"http://{open_[0]}:{open_[1]}/mcp", (False, "Fleet-MCP"))
    finally:
        for s in (s1, s2, s3, s4): s.shutdown()

def test_loading_server_is_found_soon():
    """A port that takes connections but doesn't answer yet (a model still loading) is skipped briefly, not for 10 min."""
    look, silent = app["look_at"], app["silent_ports"]()
    s, hp = serve(Loaded)
    try:
        real = app["requests"].get
        def slow(url, **kw): raise app["requests"].exceptions.ReadTimeout()
        app["requests"].get = slow
        try:
            assert look(hp) is None and silent[hp][1] == 1 and silent[hp][0] - app["time"].time() <= 10
            silent[hp] = (0, silent[hp][1]); assert look(hp) is None and silent[hp][1] == 2   # backs off: 20 s next
        finally: app["requests"].get = real
        assert look(hp) is None                                       # still in its quiet time
        silent[hp] = (0, silent[hp][1])
        hit = look(hp); assert hit and hit[0] == "llm" and hp not in silent, hit   # answered: forgotten, found
    finally: s.shutdown()

def test_mcp_reconnects_after_restart():
    s, hp = serve(OpenMCP)
    try:
        cli = app["MCP"](f"http://{hp[0]}:{hp[1]}/mcp")
        first = cli.call("status", {})[0]
        OpenMCP.sessions.clear()                    # the server restarts and forgets every session
        second = cli.call("status", {})[0]
        assert first.startswith("ok from s") and second.startswith("ok from s") and second != first, (first, second)
    finally: s.shutdown()

if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for n, f in tests:
        try: f(); print(f"ok    {n}")
        except Exception as e: failed += 1; print(f"FAIL  {n}: {e!r}")
    print(f"{len(tests) - failed}/{len(tests)} passed"); sys.exit(1 if failed else 0)
