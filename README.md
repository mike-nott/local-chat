# Local Chat

A small chat page for the inference server on the box it runs on: [vLLM](https://github.com/vllm-project/vllm),
[Splash](https://github.com/incoai/splash), [NInfer](https://github.com/Neroued/ninfer),
[SGLang](https://github.com/sgl-project/sglang), llama-server, or anything OpenAI-compatible. One Python file, no
database, no accounts, no conversations logged, nothing to configure. Install it on each inference box, open it from any
of your devices on Tailscale, talk to the model.

![dark](docs/shot-dark.png)

Built for testing models on home inference boxes (DGX Spark, RTX rigs, a Mac) where you want a quick, clean UI rather
than a full platform.

## Features

- Finds everything by itself. It names itself after the address you open it with, its Tailscale name
  (`dgx-sparks.….ts.net` → **DGX Sparks**), or the machine's name when opened by IP; and every 30 seconds it
  checks every port open on the box for inference servers (`/v1/models`) and MCP servers (`/mcp`). A box that swaps
  engines or models is picked up without a restart
- A model picker when the box is running more than one model, across all the servers it found
- Engine detection from `/v1/models`: vLLM, Splash, NInfer, SGLang, llama-server. Each gets its thinking settings and
  reasoning passback in the shape it expects. A server that lists models but can't chat (a decision model such as
  Clef) is left out
- A Thinking level control with the levels the model actually takes. Splash models list them; vLLM, SGLang and
  llama-server show the prompt each level builds, and levels that build the same prompt are merged (DeepSeek's
  `minimal` is `low`). NInfer can't show its prompt, so its models are matched by family on the model id. Where the
  server's own default level is known (Splash says it; vLLM, SGLang and llama-server show it) it starts selected; where
  it isn't (NInfer), nothing is. Either way nothing is sent until you pick a different level, so a server started with
  its own thinking setting keeps it. Click the selected level again to clear it
- Streaming replies with a stop button in the composer, a "Thought for 0.4s" expander for reasoning models (tenths
  under 10 seconds), and a small "Loading…" spinner while the page first scans the box and connects its tools
- Image attachments (＋ in the composer) for vision models
- Max tokens, temperature and top-p start at **Default**: they're left off the request, so each engine uses the
  model's own recommended values (NInfer switches Qwen4 between its thinking and non-thinking presets; vLLM uses the
  model's generation config). Move a slider to send a value; Max tokens goes up to the model's context length.
  Optional system prompt
- Timing line per reply: time to first token, tok/s, prefix-cache hit % (from the reply's `cached_tokens`, or vLLM's
  `/metrics` when the reply doesn't carry them)
- Raw view: the exact request JSON and response summary under each reply
- Optional tool calling against MCP servers ([web-mcp](https://github.com/mike-nott/web-mcp) for the web,
  [comfy-mcp](https://github.com/mike-nott/comfy-mcp) for image and video generation); one sidebar toggle each, all
  on by default, and a dropdown for MCP servers with several back ends (comfy-mcp's ComfyUI servers). Images a tool
  returns show as previews, and comfy-mcp's full-size results arrive as a Download button
- Reachable on your tailnet only: it listens on 127.0.0.1 and `install.sh` publishes it with Tailscale serve, so the
  home network can't reach it
- A tidy sidebar: the box, its engine, the model and the Thinking level always on show; everything else under
  collapsed **Settings** and **Tools** headings. Each MCP server has its toggle and a small bin to remove it; a server
  with several back ends (comfy-mcp) shows its Server dropdown indented beneath its toggle
- [Everforest](https://github.com/sainnhe/everforest) dark and light themes, dark by default; a status dot that says
  whether a server is up
- Conversations live in the browser session only. Refresh to start over

## Install

```bash
git clone https://github.com/mike-nott/local-chat ~/local-chat
cd ~/local-chat
bash install.sh                # → open https://<this-box>.<tailnet>.ts.net/
```

`install.sh` installs streamlit (via `uv` if present, else `pip --user`), starts the app as a service listening on
`127.0.0.1:8501` only, and publishes it on your tailnet with `tailscale serve` over HTTPS, on 443 (or 8443 if 443
already serves something else on that box). It prints the address. The home network can't reach the app at all;
that matters because anyone who can open the page can use the model and its MCP tools, and the page has no login.

- **Linux**: renders `local-chat.service` for your user and directory and enables it with systemd (sudo). A service
  left over from the old name, `vllm-chat`, is stopped and removed first.
- **macOS**: renders `local-chat.plist` into `~/Library/LaunchAgents` and loads it. No sudo: it runs as you, starts at
  login and restarts if it stops. Log: `~/Library/Logs/local-chat.log`; stop it with
  `launchctl bootout gui/$(id -u)/com.github.mike-nott.local-chat`.
- **Windows boxes with WSL**: run `install.sh` inside WSL. Tailscale runs on Windows, so the script prints the one
  `tailscale serve` command to run in PowerShell; Windows passes `127.0.0.1` through to WSL.
- **No Tailscale**: the app stays on `http://127.0.0.1:8501/`, this machine only.

`PORT=8600 bash install.sh` picks another local port. `LISTEN=0.0.0.0 bash install.sh` also opens it to the home
network, which is not recommended.

Updating later is `git pull`: streamlit hot-reloads `app.py` (that is what `watchdog` is for), so no restart is
needed. If you move the folder, run `install.sh` again so the service points at the new place.

To try it without installing: `pip install -r requirements.txt` (or `uv tool install --with requests --with watchdog
streamlit`), then `bash run.sh`, which serves `http://127.0.0.1:8501/` on this machine only.

## On a phone

Open the box's tailnet address in Safari on an iPhone (with the Tailscale app on). On a narrow screen the sidebar
starts closed, so you land on the chat; tap » for it. Text boxes use 16 px type so iOS doesn't zoom, and buttons,
switches and bins are about 40 px to tap. The message box rides on top of the keyboard while you type, and sending
closes the keyboard.

**Add to Home Screen** (Safari's Share menu) makes it an app: the Local Chat icon (`static/`, served by Streamlit at
`/app/static/`), named after the box, opening full screen with no browser bars and clear of the notch and home bar.
Add each box separately and each gets its own icon and name.

## How it finds servers

Every 30 seconds it lists the TCP ports something on the box is listening on (Linux: `/proc/net/tcp`; macOS: `lsof`
and `netstat`) and asks each one, in parallel:

- `GET /v1/models`: a JSON model list, plus an empty `POST /v1/chat/completions` that the server rejects as
  incomplete (400) rather than unknown (404), makes it an inference server. Its models go in the model picker.
- `GET /mcp`: a `401` asking for a bearer token makes it an MCP server that needs a token. One that wants a POST and
  answers an MCP `initialize` without a token is an open MCP server, and its toggle appears straight away.

The empty chat request is made once per server and model list, not on every scan, since servers log the refusal;
Local Chat's own port is skipped. Ports that take a connection but never answer are skipped for 10 minutes. Nothing
leaves the box, and nothing is changed: the empty chat request is always refused.

The engine is read from `owned_by` in `/v1/models` and decides how the thinking settings are sent and which field
earlier reasoning goes back in:

| engine | `owned_by` | thinking settings | reasoning passed back as |
|---|---|---|---|
| vLLM | `vllm` | `chat_template_kwargs.reasoning_effort` / `enable_thinking` | `reasoning` |
| Splash | `splash` | top-level `reasoning_effort`, `none` = Off | `reasoning_content` |
| NInfer | `ninfer` | top-level `reasoning_effort`, `none` = Off | `reasoning_content` |
| SGLang | `sglang` | top-level `reasoning_effort`, `none` = Off | `reasoning_content` |
| llama-server | `llamacpp` | `chat_template_kwargs` | `reasoning_content` |
| anything else | | none | none, and MCP tools stay off |

## Tools (MCP)

Everything about tools sits under the **Tools** heading in the sidebar ("Tools · 5 on"). MCP servers on the same box
are found by the scan; one that needs a token shows at the top as "MCP server found on port N": paste its token and
press Save. Servers elsewhere, such as web-mcp on Cloudflare, are added with **Add an MCP server**: an address and a
token, and a name if you want one (otherwise the server's own, as in `comfy-mcp` → **Comfy-MCP**). The token is
checked before it is saved. Each saved server has a small bin after its toggle to remove it.

Saved servers go in `settings.toml` next to `app.py`, written by the app, readable by your user only, and
git-ignored. It is the only file the app writes. A `servers.toml` from an earlier version has its MCP entries carried
across the first time the app runs; after that it is no longer read and can be deleted. `timeout` and
`[mcp.tool_defaults.<tool>]` from it are kept:

```toml
[[mcp]]
name = "Comfy-MCP"
url = "http://127.0.0.1:8765/mcp"
token = "..."
timeout = 300                  # seconds one tool call may take; default 300

[mcp.tool_defaults.generate_image]
steps = 20                     # filled in when the model omits the argument
```

An MCP server that can switch between back ends gets a dropdown under its toggle once it is on: with comfy-mcp,
the ComfyUI servers in its config, marked "(offline)" when they don't answer. It is recognised by offering both
`server_status` and `use_server`. The choice applies to your browser session only, and the model is not given
`use_server`, so it can't change the server behind the dropdown; it can still call `server_status`. Picking a
server that doesn't answer changes nothing and says so.

Every toggle starts on. A saved local server that isn't running is greyed out, and all of them are when the engine
is not recognised. Turn on as many as you like: their tools are merged into one list and passed as OpenAI `tools`
with `tool_choice: auto`; if two servers export the same tool name, the one higher in the sidebar wins. Streamed tool
calls go back over MCP Streamable HTTP as `role: tool` messages. Every call, its arguments and its result sit in one
collapsed **Tools · N calls** row above the reply.

Two settings at the top of **Tools** set the limits:

- **Tool rounds** (1–30, default 20): rounds of tool calls one reply may take; a video render polls `wait_for_job`
  over several. After the last, the model gets one more turn with the tools still listed but `tool_choice: none` and a note
  to answer from what it has, so it ends with an answer rather than a half-made call. If a model writes a tool call as
  plain text anyway, it is removed from the answer and a note says the limit was reached.
- **Tool result size** (4K–128K characters, default 64K): how much of each tool result the model sees, as prompt
  processing is the slow part on small boxes. A tool that takes `max_chars` (web-mcp's `fetch_page`) is asked for no
  more than this, so it trims cleanly; anything longer is cut with a note that asking again returns the same.

When either limit is hit, a short note under the answer says so ("Tool limit reached (20 rounds…) · 2 results cut
to 64K"), and each cut call is marked "cut" in the Tools row.

Tool results that carry images — a [comfy-mcp](https://github.com/mike-nott/comfy-mcp) render, say — show up as
previews under that row. They are displayed, not sent back to the model: the model gets the text part, which for
comfy-mcp includes the path the full-size file was saved to **on the machine running the MCP server**.

To keep full-size files off that machine entirely, run comfy-mcp 0.2.2+ with `save_policy = "never"`. It then returns
a one-shot `download: comfy://result/<token>` handle instead of saving. Local Chat fetches each file straight away
(`GET <mcp origin>/dl/<token>`, with the same bearer token), keeps the bytes in the browser session only, and shows a
**Download** button under the preview. The model sees a "delivered to the user as a download" note, never the handle.
Nothing reaches disk on either server; refresh the page and the files are gone.

## Privacy

Conversations are Streamlit session state in the browser tab and are never written to disk. Local Chat's own log
(`~/Library/Logs/local-chat.log` on macOS, `journalctl -u local-chat` on Linux) has one line per web request: time,
address, path and status. Streamlit usage statistics are off. Inference servers log requests too, usually sizes and
timings rather than text (Splash's log, for one, has token counts and speeds only). When the model calls a tool, what
it sends goes to that tool's server: search terms to web-mcp and its search providers, a question to council-mcp's
AI providers, an image prompt to ComfyUI.
MCP tokens you save live in plain text in `settings.toml`, readable by your user only and git-ignored. The page has
no login: anyone who can open it can use the model and its MCP tools and add or remove MCP servers. That is why it
listens on `127.0.0.1` and is published on your tailnet only.

## Files

| file | purpose |
|---|---|
| `app.py` | the whole app |
| `.streamlit/config.toml` | Streamlit's base theme (Everforest dark, so the first paint is dark) and static file serving |
| `static/` | the app icon: `icon.svg`, and the 180 px and 512 px PNGs phones use; `favicon.svg` and `favicon.png`, the browser-tab icon with no background |
| `local-chat.service` | systemd unit template, rendered by `install.sh` |
| `local-chat.plist` | macOS launch agent template, rendered by `install.sh` |
| `install.sh` / `run.sh` | service install / quick start |
| `requirements.txt` | streamlit, requests, watchdog |
| `tests/test_logic.py` | offline checks: `python tests/test_logic.py` |

## Troubleshooting

- Amber dot, "no inference server running on this machine yet": nothing on the box answers `/v1/models`. The page
  checks again every 10 seconds and turns green by itself once a server is up.
- A server is running but not found: `curl http://127.0.0.1:<port>/v1/models` on the box. On macOS, a server run by
  another user account may not be visible without root.
- No Thinking level control: the engine wasn't recognised (the small line above the model name says which engine it
  detected), or the model takes no levels.
- An MCP toggle greyed out: hover it for the reason. "<name> unavailable": the token is no longer valid or the server
  is not running; remove it and add it again.
- A tool call times out: set `timeout` on that server in `settings.toml`. Long renders should be started with a tool
  that returns a job id and polled instead.
- "port 8501 is in use": `PORT=8600 bash install.sh`, or `bash run.sh 8600`.
- The tailnet address doesn't load: `tailscale serve status` on the box should show `/ proxy http://127.0.0.1:8501`.
  HTTPS certificates must be enabled for the tailnet (admin console → DNS → HTTPS Certificates).
- Edits to `app.py` not showing: `watchdog` is not installed in the streamlit environment; install it and restart.

## Version

`VERSION` in `app.py` (bumped for notable changes, tagged `v1.1` etc. on GitHub); on a box, `git -C ~/local-chat
describe --tags` says which it runs. It is also what Local Chat sends MCP servers as its client version.

## Notes

Streamlit 1.68. The look is plain CSS on Streamlit's test ids, so a Streamlit upgrade can move things. It opens in
dark mode; light is `?light=1` or the switch at the bottom of the sidebar.
