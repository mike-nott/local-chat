#!/usr/bin/env bash
# Install Local Chat as a service on this box (systemd on Linux, a launch agent on macOS) and publish it on your
# tailnet with Tailscale serve, as https://<this-box>.<tailnet>.ts.net/. The app itself listens on 127.0.0.1 only,
# so nobody on the home network can reach it: it can drive your MCP servers, and the page has no login.
#   bash install.sh                  # app on 127.0.0.1:8501, published over Tailscale
#   PORT=8600 bash install.sh        # another local port
#   LISTEN=0.0.0.0 bash install.sh   # also open it to the home network (not recommended)
# Nothing to configure: the app finds the inference and MCP servers on this box by itself.
set -e
DIR=$(cd "$(dirname "$0")" && pwd); UNIT=local-chat; PORT=${PORT:-8501}; LISTEN=${LISTEN:-127.0.0.1}
MAC_LABEL=com.github.mike-nott.local-chat; MAC_PLIST="$HOME/Library/LaunchAgents/$MAC_LABEL.plist"; MAC_LOG="$HOME/Library/Logs/local-chat.log"
[ "$(uname)" = Darwin ] && MAC=1 || MAC=
grep -qi microsoft /proc/version 2>/dev/null && WSL=1 || WSL=

if command -v uv >/dev/null; then
  uv tool install --force --with requests --with watchdog streamlit >/dev/null
else
  python3 -m pip install --user -r "$DIR/requirements.txt" >/dev/null
fi
STREAMLIT=$(command -v streamlit || echo "$HOME/.local/bin/streamlit")
echo "streamlit: $STREAMLIT"

# Stop a copy that is already installed (a reinstall), so its port is free again.
if [ -n "$MAC" ]; then
  launchctl bootout "gui/$(id -u)/$MAC_LABEL" 2>/dev/null || true
else
  echo "stopping any installed copy (sudo):"
  for u in $UNIT vllm-chat; do                  # vllm-chat: the app's old name
    if [ -f /etc/systemd/system/$u.service ]; then sudo systemctl disable --now $u; fi
  done
  sudo rm -f /etc/systemd/system/vllm-chat.service
fi
sleep 1
if ! python3 -c "import socket; socket.socket().bind(('$LISTEN', $PORT))" 2>/dev/null; then
  echo "port $PORT is in use; run again with PORT=<another port>"; exit 1
fi

if [ -n "$MAC" ]; then
  mkdir -p "$HOME/Library/LaunchAgents" "$HOME/Library/Logs"
  sed -e "s|__DIR__|$DIR|g" -e "s|__STREAMLIT__|$STREAMLIT|g" -e "s|__PORT__|$PORT|g" -e "s|__ADDR__|$LISTEN|g" -e "s|__LOG__|$MAC_LOG|g" \
      "$DIR/$UNIT.plist" > "$MAC_PLIST"
  plutil -lint -s "$MAC_PLIST"
  launchctl bootstrap "gui/$(id -u)" "$MAC_PLIST"
else
  sed -e "s|__USER__|$USER|g" -e "s|__DIR__|$DIR|g" -e "s|__STREAMLIT__|$STREAMLIT|g" -e "s|__PORT__|$PORT|g" -e "s|__ADDR__|$LISTEN|g" \
      "$DIR/$UNIT.service" > "/tmp/$UNIT.service"
  echo "installing service (sudo):"
  sudo install -m644 "/tmp/$UNIT.service" /etc/systemd/system/$UNIT.service
  sudo systemctl daemon-reload
  sudo systemctl enable --now $UNIT
fi
for i in $(seq 1 15); do curl -s -o /dev/null -m 2 "http://127.0.0.1:$PORT/" && break; sleep 1; done
if curl -s -o /dev/null -m 2 "http://127.0.0.1:$PORT/"; then echo "running on 127.0.0.1:$PORT"
else echo "not answering yet; see $([ -n "$MAC" ] && echo "$MAC_LOG" || echo "journalctl -u $UNIT")"; fi

# Publish it on the tailnet: https on 443, or 8443 when 443 already serves something else on this box.
TS=$(command -v tailscale || true)
[ -z "$TS" ] && [ -x /Applications/Tailscale.app/Contents/MacOS/Tailscale ] && TS=/Applications/Tailscale.app/Contents/MacOS/Tailscale
if [ -z "$TS" ] || ! "$TS" status >/dev/null 2>&1; then
  echo
  if [ -n "$WSL" ]; then
    echo "Tailscale runs on Windows, not in WSL. In Windows PowerShell, run:"
    echo "  tailscale serve --bg --https=443 http://127.0.0.1:$PORT"
  else
    echo "Tailscale not found or not logged in: Local Chat is reachable on this machine only, http://127.0.0.1:$PORT/"
  fi
  exit 0
fi
SUDO=; [ -z "$MAC" ] && SUDO=sudo
HTTPS=443
if "$TS" serve status --json 2>/dev/null | python3 -c "import sys,json; d=json.loads(sys.stdin.read() or '{}') or {}; \
   used=[h for h,v in (d.get('Web') or {}).items() if h.endswith(':443') and 'http://127.0.0.1:$PORT' not in json.dumps(v)]; \
   sys.exit(0 if used else 1)"; then
  HTTPS=8443
fi
$SUDO "$TS" serve --bg --https=$HTTPS "http://127.0.0.1:$PORT" >/dev/null
NAME=$("$TS" status --json | python3 -c "import sys,json; print(json.load(sys.stdin)['Self']['DNSName'].rstrip('.'))")
echo; echo "open https://$NAME$([ "$HTTPS" = 443 ] || echo ":$HTTPS")/   (your tailnet only)"
[ -n "$MAC" ] && echo "log: $MAC_LOG · stop: launchctl bootout gui/$(id -u)/$MAC_LABEL"
exit 0
