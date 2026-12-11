#!/usr/bin/env bash
# One-time setup of a fresh vast.ai instance (Ubuntu + NVIDIA driver, user root).
# Run it from the TourCommons folder:   bash setup_vast.sh
# Installs: Ollama (same version as the Mac pilot), qwen2.5:7b (digest checked), Python 3.12 environment
# with the Mac pilot's numpy/pandas/scipy versions in /workspace/tcenv, then runs the test suite.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
OLLAMA_VERSION="${OLLAMA_VERSION:-0.35.0}"
MODEL="${MODEL:-qwen2.5:7b}"
EXPECTED_DIGEST="845dbda0ea48ed749caafd9e6037047aa19acfcfd82e704d7ca97d631a0b697e"   # Mac pilot (check702)
PY=/workspace/tcenv/bin/python

echo "== Carte graphique"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
echo "== Paquets système"
apt-get update -qq
DEBIAN_FRONTEND=noninteractive apt-get install -y -qq curl zstd tmux pciutils procps rsync unzip >/dev/null

echo "== Ollama $OLLAMA_VERSION"
if ! command -v ollama >/dev/null || ! ollama --version 2>/dev/null | grep -q "$OLLAMA_VERSION"; then
  curl -fsSL https://ollama.com/install.sh | OLLAMA_VERSION="$OLLAMA_VERSION" sh
fi
bash "$HERE/ollama_start.sh" 16

echo "== Environnement Python 3.12 dans /workspace/tcenv"
if ! command -v uv >/dev/null; then curl -LsSf https://astral.sh/uv/install.sh | sh; fi
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
[ -x "$PY" ] || uv venv /workspace/tcenv --python 3.12
if ! uv pip install --python "$PY" "numpy==2.5.5" "pandas==3.1.2" "scipy==1.18.1" matplotlib seaborn pytest; then
  echo "ATTENTION : versions du Mac indisponibles, installation des versions courantes (notez-le)."
  uv pip install --python "$PY" numpy pandas scipy matplotlib seaborn pytest
fi

echo "== Modèle $MODEL"
ollama pull "$MODEL"
DIGEST=$(curl -s http://127.0.0.1:11434/api/tags | "$PY" -c \
  "import sys,json; m=[x for x in json.load(sys.stdin)['models'] if x['name']=='$MODEL']; print(m[0]['digest'] if m else '')")
if [ "$DIGEST" = "$EXPECTED_DIGEST" ]; then
  echo "Empreinte du modèle identique au pilote Mac."
else
  echo "ATTENTION : empreinte différente du pilote Mac ($DIGEST). Le modèle publié a changé : prévenez-moi avant la campagne."
  exit 1
fi

echo "== Tests"
cd "$HERE" && "$PY" -m pytest -q tests
echo
echo "Installation terminée. Étape suivante :"
echo "  $PY bench_vast.py bench1 --price <prix horaire de l'instance en dollars>"
