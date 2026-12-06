#!/usr/bin/env bash
# Install Local Chat as a service on this box: systemd on Linux, a launch agent on macOS.
#   bash install.sh            # port 80, or 8501 if 80 is taken
#   PORT=9000 bash install.sh  # any other port
# Steps: install streamlit (uv if present, else pip --user), create servers.toml from the example if missing,
# then render the service for this user/dir and start it. Linux: the sudo part is printed as it runs.
# macOS: no sudo; the agent runs as you, starts at login and restarts if it stops.
set -e
DIR=$(cd "$(dirname "$0")" && pwd); UNIT=local-chat
MAC_LABEL=com.github.mike-nott.local-chat; MAC_PLIST="$HOME/Library/LaunchAgents/$MAC_LABEL.plist"; MAC_LOG="$HOME/Library/Logs/local-chat.log"
[ "$(uname)" = Darwin ] && MAC=1 || MAC=

# Port: 80, or 8501 if something else holds 80. A reinstall keeps the port the installed service uses.
if [ -z "$PORT" ]; then
  if [ -n "$MAC" ]; then
    [ -f "$MAC_PLIST" ] && PORT=$(plutil -extract ProgramArguments.4 raw "$MAC_PLIST" 2>/dev/null || true)
    if [ -z "$PORT" ]; then lsof -nP -iTCP:80 -sTCP:LISTEN >/dev/null 2>&1 && PORT=8501 || PORT=80; fi
  else
    for f in /etc/systemd/system/$UNIT.service /etc/systemd/system/vllm-chat.service; do
      [ -f "$f" ] && PORT=$(grep -o -- '--server.port [0-9]*' "$f" | awk '{print $2}') && break
    done
    if [ -z "$PORT" ]; then
      if ss -Hltn 'sport = :80' 2>/dev/null | grep -q .; then PORT=8501; else PORT=80; fi
    fi
  fi
fi

if command -v uv >/dev/null; then
  uv tool install --force --with requests --with watchdog streamlit >/dev/null
else
  python3 -m pip install --user -r "$DIR/requirements.txt" >/dev/null
fi
STREAMLIT=$(command -v streamlit || echo "$HOME/.local/bin/streamlit")
[ -f "$DIR/servers.toml" ] || cp "$DIR/servers.example.toml" "$DIR/servers.toml"
echo "streamlit: $STREAMLIT"; echo "config:    $DIR/servers.toml  (edit this for your servers)"; echo

if [ -n "$MAC" ]; then
  mkdir -p "$HOME/Library/LaunchAgents" "$HOME/Library/Logs"
  launchctl bootout "gui/$(id -u)/$MAC_LABEL" 2>/dev/null || true           # a reinstall: stop the running copy first
  sed -e "s|__DIR__|$DIR|g" -e "s|__STREAMLIT__|$STREAMLIT|g" -e "s|__PORT__|$PORT|g" -e "s|__LOG__|$MAC_LOG|g" \
      "$DIR/$UNIT.plist" > "$MAC_PLIST"
  plutil -lint -s "$MAC_PLIST"
  launchctl bootstrap "gui/$(id -u)" "$MAC_PLIST"
  for i in 1 2 3 4 5 6 7 8 9 10; do curl -s -o /dev/null -m 2 "http://127.0.0.1:$PORT/" && break; sleep 1; done
  if curl -s -o /dev/null -m 2 "http://127.0.0.1:$PORT/"; then
    echo "running: open http://$(ipconfig getifaddr en0 2>/dev/null || echo localhost)$([ "$PORT" = 80 ] || echo ":$PORT")/"
  else
    echo "not answering yet; see $MAC_LOG"
  fi
  echo "log: $MAC_LOG · stop: launchctl bootout gui/$(id -u)/$MAC_LABEL"
  exit 0
fi

sed -e "s|__USER__|$USER|g" -e "s|__DIR__|$DIR|g" -e "s|__STREAMLIT__|$STREAMLIT|g" -e "s|__PORT__|$PORT|g" \
    "$DIR/$UNIT.service" > "/tmp/$UNIT.service"
echo "installing service (sudo):"
set -x
if [ -f /etc/systemd/system/vllm-chat.service ]; then   # the app's old name: free its port before the new unit starts
  sudo systemctl disable --now vllm-chat; sudo rm /etc/systemd/system/vllm-chat.service
fi
sudo install -m644 "/tmp/$UNIT.service" /etc/systemd/system/$UNIT.service
sudo systemctl daemon-reload
sudo systemctl enable --now $UNIT
set +x
sleep 3; systemctl is-active $UNIT && echo "open http://$(hostname -I | awk '{print $1}'):$PORT/"
