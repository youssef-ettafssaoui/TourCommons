#!/usr/bin/env bash
# Full plan: 8 conditions x 30 replications x 365 days, with the setting chosen by bench_vast.py.
# Usage (inside tmux):  bash run_full.sh PARALLEL WORKERS [OUTDIR]
# Rerunning the same command resumes: finished replications are checked and skipped. Never change
# PARALLEL, WORKERS or the code during a campaign.
set -euo pipefail
P="${1:?PARALLEL}"; W="${2:?WORKERS}"; OUT="${3:-full365}"
HERE="$(cd "$(dirname "$0")" && pwd)"; PY=/workspace/tcenv/bin/python
cd "$HERE"
[[ "$P" =~ ^[1-9][0-9]*$ && "$W" =~ ^[1-9][0-9]*$ ]] || exit 2
C=21
if [[ "$P" == 1 && "$W" == 1 ]]; then C=1; fi
mkdir -p "$OUT"
exec 9>"$OUT/run.lock"
flock -n 9 || { echo "Dossier déjà utilisé"; exit 1; }
if [[ -f "$OUT/plan.json" && ! -f "$OUT/settings.txt" ]]; then echo "Ancien plan, choisir un nouveau dossier"; exit 1; fi
SETTINGS="$P $W $C 4096 40042"
if [[ -f "$OUT/settings.txt" && "$(cat "$OUT/settings.txt")" != "$SETTINGS" ]]; then echo "Réglages différents"; exit 1; fi
echo "$SETTINGS" > "$OUT/settings.txt"
bash ollama_start.sh "$P" 9>&-
curl -fsS http://127.0.0.1:11434/api/tags | "$PY" -c 'import sys,json
if not any(x["name"]=="qwen2.5:7b" and x["digest"]=="845dbda0ea48ed749caafd9e6037047aa19acfcfd82e704d7ca97d631a0b697e" for x in json.load(sys.stdin)["models"]): sys.exit("Modèle incompatible")'
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
cp /workspace/ollama_env.json "$OUT/ollama_env_$STAMP.json"
nvidia-smi > "$OUT/nvidia_smi_$STAMP.txt"
"$PY" campaign.py "$OUT" --model qwen2.5:7b --arms C1 C2 C3 C4 C5 C6 C7 C8 --days 365 --reps 30 --seed 40042 \
  --workers "$W" --concurrency "$C" --num-ctx 4096
"$PY" analyse_primaire_365.py "$OUT"
"$PY" quality.py "$OUT"
"$PY" analysis.py "$OUT"
echo "Campagne terminée : $OUT"
