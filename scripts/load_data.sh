#!/usr/bin/env bash
# Descarga el split de AVeriTeC usado por el proyecto.
# Uso: bash scripts/load_data.sh
set -Eeuo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"

hf download chenxwh/AVeriTeC \
    --include "data/*" \
    --local-dir ./_tmp_hf

mkdir -p ./data/raw
mv ./_tmp_hf/data/* ./data/raw
rm -rf ./_tmp_hf
