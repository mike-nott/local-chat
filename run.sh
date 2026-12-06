#!/usr/bin/env bash
# Quick start without a service: bash run.sh [port]   (default 8501; needs streamlit on PATH — see install.sh)
# Listens on this machine only. LISTEN=0.0.0.0 bash run.sh also opens it to the home network (not recommended:
# the page has no login and can drive your MCP servers). install.sh publishes it on your tailnet instead.
cd "$(dirname "$0")"
PORT=${1:-8501}; LISTEN=${LISTEN:-127.0.0.1}
echo "Local Chat on http://$LISTEN:$PORT/"
exec streamlit run app.py --server.port "$PORT" --server.address "$LISTEN" --server.headless true --browser.gatherUsageStats false
