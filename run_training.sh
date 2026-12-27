#!/usr/bin/env bash
# Trains the two remaining models one after the other. Logs go to logs/.
cd "$(dirname "$0")" || exit 1
export PYTHONPATH=src MLFLOW_DISABLE_AGENT_HINT=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
PY="${PYTHON:-python}"
mkdir -p logs
MODEL="${MODEL:-minilm}"   # MODEL=distilbert needs about 6 GB of free system memory
[ "$SKIP_BASELINE" = 1 ] || { "$PY" -m complaints.baseline > logs/baseline.log 2>&1; echo "baseline exit $?"; }
"$PY" -m complaints.neural "$MODEL" --limit 600 --epochs 1 --batch 8 > logs/trial.log 2>&1
code=$?; echo "trial exit $code"
[ "$code" -eq 0 ] || exit "$code"
"$PY" -m complaints.neural "$MODEL" --epochs 2 --batch 8 > "logs/$MODEL.log" 2>&1; code=$?
echo "$MODEL exit $code"; exit "$code"
