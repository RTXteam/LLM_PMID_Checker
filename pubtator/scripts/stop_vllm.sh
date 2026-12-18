#!/usr/bin/env bash
# Stop a server started by start_vllm.sh (only the PID that script recorded).
cd "$(dirname "$0")/.."
PIDFILE=logs/vllm/port$1.pid
[ -f "$PIDFILE" ] && kill "$(cat "$PIDFILE")" && rm "$PIDFILE"
