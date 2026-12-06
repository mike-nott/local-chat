#!/usr/bin/env bash
# Quick start without a service: bash run.sh [port]   (needs streamlit on PATH — see install.sh)
# With no port given it takes 80, or 8501 when 80 is in use or not allowed (Linux keeps ports below 1024 for root).
cd "$(dirname "$0")"
free() { python3 -c "import socket; socket.socket().bind(('0.0.0.0', $1))" 2>/dev/null; }
if [ -n "$1" ]; then PORT=$1; elif free 80; then PORT=80; else PORT=8501; fi
echo "Local Chat on port $PORT"
exec streamlit run app.py --server.port "$PORT" --server.address 0.0.0.0 --server.headless true --browser.gatherUsageStats false
