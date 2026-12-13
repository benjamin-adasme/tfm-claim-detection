#!/usr/bin/env bash
# analysis/scripts/run_all.sh
# Ejecuta el bootstrap y el pipeline completo para ambos runs.
# Uso:
#   ./scripts/run_all.sh                 # B=5000 (por defecto)
#   TFM_BOOTSTRAP_B=200 ./scripts/run_all.sh

set -euo pipefail

cd "$(dirname "$0")/.."

B="${TFM_BOOTSTRAP_B:-5000}"
ROBUSTNESS_B="${TFM_ROBUSTNESS_B:-$B}"

export TFM_BOOTSTRAP_B="$B"
export TFM_ROBUSTNESS_B="$ROBUSTNESS_B"

# Salidas reproducibles: se regeneran por completo en cada ejecución.
rm -rf outputs/full outputs/robustness

for run in full robustness; do
  echo "== Bootstrap: $run (B=$B)"
  TFM_RUN_ID="$run" Rscript scripts/run_bootstrap.R
done

# Robustez primero: su informe consume tablas del run principal.
for run in robustness full; do
  echo "== Análisis: $run"
  TFM_RUN_ID="$run" Rscript scripts/run_analysis.R
done

echo "== Listo: análisis/outputs/{full,robustness}"
