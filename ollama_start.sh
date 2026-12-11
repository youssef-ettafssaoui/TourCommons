#!/usr/bin/env bash
# (Re)start the Ollama server on a vast.ai instance with a given number of parallel slots.
# Usage: bash ollama_start.sh [PARALLEL]     (default 16)
# The settings are written to /workspace/ollama_env.json; run_full.sh copies them next to the results.
set -euo pipefail
P="${1:-16}"
FA="${OLLAMA_FLASH_ATTENTION:-1}"
export OLLAMA_MODELS=/workspace/ollama-models
mkdir -p "$OLLAMA_MODELS"
# A template may already run its own Ollama (supervisor): stop it, so that only this configuration serves.
if command -v supervisorctl >/dev/null 2>&1; then supervisorctl stop ollama >/dev/null 2>&1 || true; fi
pkill -x ollama 2>/dev/null || true
for i in $(seq 1 20); do pgrep -x ollama >/dev/null || break; sleep 1; done
OLLAMA_HOST=127.0.0.1:11434 OLLAMA_NUM_PARALLEL="$P" OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_KEEP_ALIVE=-1 \
OLLAMA_FLASH_ATTENTION="$FA" OLLAMA_MAX_QUEUE=4096 \
  nohup ollama serve > "/workspace/ollama-P$P.log" 2>&1 &
for i in $(seq 1 90); do curl -sf http://127.0.0.1:11434/api/version >/dev/null && break; sleep 1; done
if ! curl -sf http://127.0.0.1:11434/api/version >/dev/null; then
  echo "Ollama ne démarre pas : voir /workspace/ollama-P$P.log"; exit 1
fi
VERSION=$(curl -s http://127.0.0.1:11434/api/version)
cat > /workspace/ollama_env.json <<JSON
{"OLLAMA_NUM_PARALLEL": $P, "OLLAMA_FLASH_ATTENTION": $FA, "OLLAMA_KEEP_ALIVE": -1,
 "OLLAMA_MAX_LOADED_MODELS": 1, "server": $VERSION}
JSON
echo "Ollama prêt : $P requêtes parallèles, flash attention=$FA, $VERSION"
