# Local Chat

A small, stateless chat front-end for local inference servers: [vLLM](https://github.com/vllm-project/vllm),
[Splash](https://github.com/incoai/splash), [NInfer](https://github.com/Neroued/ninfer) and llama-server. One Python
file, no database, no accounts, nothing logged. Install it on each inference box and it gives that box's model a
web page: open it in a browser, talk to the model.

![light](docs/shot-light.png)

Built for testing models on home inference boxes (DGX Spark, RTX rigs, a Mac) where you want a quick, clean UI rather
than a full platform. Works with any OpenAI-compatible `/v1/chat/completions` endpoint; the extras (Thinking level,
reasoning passback, cache-hit %, tools) light up when it recognises the engine.

## Features

- Streaming replies with a stop button in the composer, "Thought for Ns" expander for reasoning models
- Image attachments (＋ in the composer) for vision models
- Engine detection from the server's `/v1/models`: vLLM, Splash, NInfer, llama-server. Each gets its thinking
  settings and reasoning passback in the shape it expects. A box that swaps engines is picked up within 30 seconds
- A Thinking level control per model family: GLM Low/High/Max, Qwen Off/Low/Medium/XHigh, Qwen4 Off/Low/High/XHigh,
  DeepSeek Off/Low/High/Max. Splash models report their own levels, which are used as-is. Guessed from the model id, or set in `servers.toml`
- Max tokens, temperature, top-p, optional system prompt
- Timing line per reply: time to first token, tok/s, prefix-cache hit % (from the reply's `cached_tokens`, or vLLM's
  `/metrics` when the reply doesn't carry them)
- Raw view: the exact request JSON and response summary under each reply
- Optional tool calling against any number of MCP servers ([web-mcp](https://github.com/mike-nott/web-mcp) for the
  web, [comfy-mcp](https://github.com/mike-nott/comfy-mcp) for image and video generation); one sidebar toggle each, all off by default.
  Images a tool returns show as previews, and comfy-mcp's full-size results arrive as a Download button in the browser
- A model picker when the server is running more than one model, found by itself; light and dark; a status dot that
  says whether the server is up
- Zero persistence: conversation lives in the browser session only. Refresh to start over

## Quick start

```bash
git clone https://github.com/mike-nott/local-chat ~/local-chat
cd ~/local-chat
pip install -r requirements.txt        # or: uv tool install --with requests --with watchdog streamlit
bash run.sh                            # http://<this-host>/ → talks to http://127.0.0.1:8000
```

`run.sh` takes port 80, or 8501 when 80 is in use or not allowed (Linux keeps ports below 1024 for root, so
there it lands on 8501 unless you use `install.sh`). It prints the port it chose. `bash run.sh 9000` picks one.

A server on another port, such as Splash, NInfer or llama-server on 8080: `CHAT_URL=http://127.0.0.1:8080 bash run.sh`,
or set `base_url` in `servers.toml` (next section). The old `VLLM_URL` still works.

## Configure

```bash
cp servers.example.toml servers.toml
```

```toml
title = "Local Chat"
base_url = "http://127.0.0.1:8080"   # the inference server on this box
engine = "ninfer"        # vllm | splash | ninfer | llama-server | openai — optional, detected if omitted
profile = "qwen4"        # glm | qwen | qwen4 | deepseek | generic — optional, guessed from the model id if omitted
```

Every model the server lists in `/v1/models` appears in the sidebar's model picker, re-read every 30 seconds.
Switching model starts a new conversation. A `servers.toml` from before this change, with `[[servers]]` blocks, still
works: the first block is used.

The engine decides how the thinking settings are sent and which field earlier reasoning goes back in:

| engine | detected by (`owned_by`) | thinking settings | reasoning passed back as |
|---|---|---|---|
| `vllm` | `vllm` | `chat_template_kwargs.reasoning_effort` / `enable_thinking` | `reasoning` |
| `splash` | `splash` | top-level `reasoning_effort`, `none` = Off | `reasoning_content` |
| `ninfer` | `ninfer` | top-level `reasoning_effort`, `none` = Off | `reasoning_content` |
| `llama-server` | `llamacpp` | `chat_template_kwargs` | `reasoning_content` |
| `openai` | anything else | none | none, and MCP tools stay off |

The profile decides which Thinking levels the sidebar offers:

| profile | Thinking level |
|---|---|
| `glm` | Low / High / Max |
| `qwen` | Off / Low / Medium / XHigh (Qwen3.8) |
| `qwen4` | Off / Low / High / XHigh |
| `deepseek` | Off / Low / High / Max (DeepSeek V4.1) |
| `generic` | none |

On Splash, the levels the model lists in `/v1/models` replace the profile's, unless `profile` is set explicitly.

`reasoning_key` overrides the field earlier reasoning is passed back in. Incoming streams are read from either
`reasoning` or `reasoning_content`, so this only matters for the passback.

`tool_result_max_chars` at the top level caps how much of a tool result is fed back to the model (default 12000);
anything longer is truncated with a note. Prompt processing is the slow part on small boxes, so a long page fetch
costs more than it is worth.

`servers.toml` is git-ignored, so `git pull` never overwrites it. The app re-reads it on every page load.

## Run as a service (port 80)

```bash
bash install.sh              # or PORT=9000 bash install.sh
```

Installs streamlit (via `uv` if present, else `pip --user`), creates `servers.toml` from the example if missing, then
sets the app up to start by itself:

- **Linux**: renders `local-chat.service` for your user and directory and enables it with systemd. A service left over
  from the old name, `vllm-chat`, is stopped and removed first. Port 80 works without root through
  `AmbientCapabilities=CAP_NET_BIND_SERVICE`.
- **macOS**: renders `local-chat.plist` into `~/Library/LaunchAgents` and loads it. No sudo: it runs as you, starts at
  login and restarts if it stops. macOS lets a normal user take port 80. Log: `~/Library/Logs/local-chat.log`; stop it
  with `launchctl bootout gui/$(id -u)/com.github.mike-nott.local-chat`.

Updating later is `git pull`: streamlit hot-reloads `app.py` (that is what `watchdog` is for), so no restart is
needed. If you move the folder, run `install.sh` again so the service points at the new place.

## Tools (MCP)

One `[[mcp]]` block per server in `servers.toml`, each with its own sidebar toggle named after it:

```toml
[[mcp]]
name = "Web-MCP"
url = "https://your-worker.example.workers.dev/mcp"
token = "your-bearer-token"

[[mcp]]
name = "Comfy-MCP"
url = "http://127.0.0.1:8765/mcp"
token = "your-bearer-token"
timeout = 300                  # seconds one tool call may take; default 120

[mcp.tool_defaults.generate_image]
steps = 20                     # filled in when the model omits the argument
```

Every toggle starts off. One with no `url`/`token` is greyed out with a tooltip saying what to add, and they all stay
greyed out when the engine is not recognised (set `engine` or `reasoning_key`). Turn on as many as you like: their tools are merged into one list and passed as
OpenAI `tools` with `tool_choice: auto`, and if two servers export the same tool name the one listed first in
`servers.toml` wins. Streamed tool calls go back over MCP Streamable HTTP as `role: tool` messages, up to
`max_tool_rounds` rounds (default 10 — a video render polls `wait_for_job` over several of them). Every call, its
arguments and its result sit in one collapsed **Tools · N calls** row above the reply.

Tool results that carry images — a [comfy-mcp](https://github.com/mike-nott/comfy-mcp) render, say — show up as
previews under that row. They are displayed, not sent back to the model: the model gets the text part, which for
comfy-mcp includes the path the full-size file was saved to **on the machine running the MCP server**.

To keep full-size files off that machine entirely, run comfy-mcp 0.2.2+ with `save_policy = "never"`. It then returns
a one-shot `download: comfy://result/<token>` handle instead of saving. Local Chat fetches each file straight away
(`GET <mcp origin>/dl/<token>`, with the same bearer token), keeps the bytes in the browser session only, and shows a
**Download** button under the preview. The model sees a "delivered to the user as a download" note, never the handle.
Nothing reaches disk on either server; refresh the page and the files are gone. Since the fetch is server-side,
comfy-mcp can stay on `127.0.0.1` when it runs on the same box as Local Chat.

Two servers it was built against: [web-mcp](https://github.com/mike-nott/web-mcp) (Reddit, X, YouTube, web search,
page fetch) and [comfy-mcp](https://github.com/mike-nott/comfy-mcp) (Qwen Image 2.1, MiniMax H3 video), the latter
started with `COMFY_MCP_HTTP_TOKEN=... comfy-mcp --http`. Any Streamable HTTP endpoint with bearer auth works.

A single legacy `[mcp]` table still works and shows up as **Web-MCP**.

## Privacy

Nothing is written to disk. Conversation state is Streamlit session state in the browser tab. Streamlit usage
statistics are off. The inference server's access log normally records method, path and status, not prompt content. The MCP token, if you
use one, lives in plain text in `servers.toml`, which is git-ignored for that reason.

## Files

| file | purpose |
|---|---|
| `app.py` | the whole app |
| `servers.example.toml` | template for `servers.toml` |
| `.streamlit/config.toml` | base theme (greys) |
| `local-chat.service` | systemd unit template, rendered by `install.sh` |
| `local-chat.plist` | macOS launch agent template, rendered by `install.sh` |
| `install.sh` / `run.sh` | service install / quick start |
| `requirements.txt` | streamlit, requests, watchdog |

## Troubleshooting

- Red dot, "server offline": `curl <base_url>/v1/models` from the box running Local Chat. An amber dot ("server
  starting up") means the port is refusing connections or the model is still loading — give it a moment.
- No Thinking level control: the profile was guessed as `generic`, or the engine as `openai`. Set `profile` or
  `engine` explicitly. The model line under the title shows the model and the engine it was detected as.
- Reasoning shows while streaming but the model loses it next turn: the engine was detected wrongly. Set `engine`,
  or `reasoning_key` to the field the server expects.
- An MCP toggle greyed out: that `[[mcp]]` block has no url or token (hover it for the hint), or the engine is
  not recognised. "<name> unavailable": bad url or token, or the server is not running.
- A tool call times out: raise `timeout` on that `[[mcp]]` block. Long renders should be started with a tool that
  returns a job id and polled instead.
- Port 80 already in use: `install.sh` and `run.sh` fall back to 8501 by themselves; `PORT=9000 bash install.sh` or
  `bash run.sh 9000` for another port. A reinstall keeps the port the installed service already uses.
- Edits to `app.py` not showing: `watchdog` is not installed in the streamlit environment; install it and restart.

## Notes

Streamlit 1.63. The look is plain CSS on Streamlit's test ids, so a Streamlit upgrade can move things. Dark mode is
`?dark=1` or the switch at the bottom of the sidebar.
