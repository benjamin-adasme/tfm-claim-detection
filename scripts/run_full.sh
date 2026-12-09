#!/usr/bin/env bash
# Lanza scripts/run_experiments.py en una sesión tmux "detached" con log
# persistente. Sobrevive a la caída de la conexión SSH.
#
# Uso:
#   ./scripts/run_full.sh
#   ./scripts/run_full.sh --out-dir results/full
#   ./scripts/run_full.sh --out-dir results/pilot --claims-per-class 10
#   ./scripts/run_full.sh --models qwen_2b,granite_8b --seed 7
#   ./scripts/run_full.sh --dry-run
#
# Opciones propias del wrapper (el resto se pasa tal cual al runner):
#   --out-dir / --out_dir DIR   Directorio de resultados (def. results/full)
#   --session NAME              Nombre de la sesión tmux
#   --log FILE                  Ruta del log (def. <out-dir>/run.log)
#   --dry-run                   No lanza nada, imprime el comando exacto
#   -h, --help                  Ayuda
#
# Variables de entorno:
#   LAUNCHER=auto|uv|venv       Cómo lanzar Python (def. auto: uv si existe)
#   UV_ARGS="--no-sync"         Argumentos extra para `uv run`
#                               (def. --no-sync: no toca el entorno ni la red)

set -Eeuo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"

RUNNER="$ROOT/scripts/run_experiments.py"
VENV_PY="$ROOT/.venv/bin/python"

# El repo primero; conservamos lo que hubiera por si hace falta.
PYTHONPATH_LAUNCH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

OUT_DIR="results/full"
SESSION=""
LOG_FILE=""
DRY_RUN=0
LAUNCHER="${LAUNCHER:-auto}"
UV_ARGS="${UV_ARGS:---no-sync}"
passthrough=()

usage() {
  sed -n '2,22p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --out-dir|--out_dir)
      OUT_DIR="${2:?falta valor para $1}"; shift 2 ;;
    --out-dir=*|--out_dir=*)
      OUT_DIR="${1#*=}"; shift ;;
    --session)
      SESSION="${2:?falta valor para $1}"; shift 2 ;;
    --session=*)
      SESSION="${1#*=}"; shift ;;
    --log|--log-file)
      LOG_FILE="${2:?falta valor para $1}"; shift 2 ;;
    --log=*|--log-file=*)
      LOG_FILE="${1#*=}"; shift ;;
    --dry-run)
      DRY_RUN=1; shift ;;
    -h|--help)
      usage; exit 0 ;;
    --)
      shift; passthrough+=("$@"); break ;;
    *)
      passthrough+=("$1"); shift ;;
  esac
done

# --- Comprobaciones previas ---------------------------------------------

TMUX_BIN=$(command -v tmux || true)
if [[ -z "$TMUX_BIN" && -x "$HOME/.local/sys-tools/bin/tmux" ]]; then
  TMUX_BIN="$HOME/.local/sys-tools/bin/tmux"
fi
[[ -n "$TMUX_BIN" ]] || { echo "ERROR: no se encontró tmux." >&2; exit 1; }
[[ -f "$RUNNER" ]]   || { echo "ERROR: no existe $RUNNER" >&2; exit 1; }

case "$LAUNCHER" in
  auto)
    if command -v uv >/dev/null 2>&1; then LAUNCHER=uv; else LAUNCHER=venv; fi ;;
  uv)
    command -v uv >/dev/null 2>&1 || { echo "ERROR: LAUNCHER=uv y uv no está en PATH." >&2; exit 1; } ;;
  venv)
    [[ -x "$VENV_PY" ]] || { echo "ERROR: no existe $VENV_PY. Ejecuta: uv sync" >&2; exit 1; } ;;
  *)
    echo "ERROR: LAUNCHER debe ser auto, uv o venv." >&2; exit 1 ;;
esac

cd "$ROOT"
if [[ -z "$SESSION" ]]; then
  slug=$(basename -- "$OUT_DIR")
  slug=${slug//[^[:alnum:]_-]/-}
  SESSION="tfm-${slug:-run}"
fi
[[ -n "$LOG_FILE" ]] || LOG_FILE="$OUT_DIR/run.log"

if "$TMUX_BIN" has-session -t "=$SESSION" 2>/dev/null; then
  echo "La sesión tmux '$SESSION' ya existe." >&2
  echo "  Adjuntar: tmux attach -t $SESSION" >&2
  echo "  Parar:    tmux kill-session -t $SESSION" >&2
  exit 1
fi

# Aviso (no bloqueante) sobre CUDA.
if command -v nvidia-smi >/dev/null 2>&1; then
  if ! nvidia-smi -L >/dev/null 2>&1; then
    echo "AVISO: nvidia-smi no responde (¿desajuste driver/kernel?)." >&2
    echo "       Verifica: nvidia-smi && $VENV_PY -c 'import torch; print(torch.cuda.is_available())'" >&2
  fi
else
  echo "AVISO: no se encontró nvidia-smi; el runner podría caer a CPU." >&2
fi

# --- Construcción del comando -------------------------------------------
# `env PYTHONPATH=...` viaja DENTRO del comando de tmux: no dependemos de
# que el servidor tmux tenga tu entorno. Rutas absolutas para uv/sesión.

base=( env "PYTHONPATH=$PYTHONPATH_LAUNCH" )

if [[ "$LAUNCHER" == "uv" ]]; then
  UV_BIN=$(command -v uv)
  read -r -a uv_args <<< "$UV_ARGS"
  cmd=( "${base[@]}" "$UV_BIN" run --project "$ROOT" "${uv_args[@]}" \
        python "$RUNNER" --out_dir "$OUT_DIR" )
else
  cmd=( "${base[@]}" "$VENV_PY" "$RUNNER" --out_dir "$OUT_DIR" )
fi

if (( ${#passthrough[@]} )); then
  cmd+=("${passthrough[@]}")
fi

quoted=$(printf '%q ' "${cmd[@]}")
inner="$quoted 2>&1 | tee -a $(printf '%q' "$LOG_FILE")"
inner+="; status=\$?; printf '\\n[run_full] fin: exit=%s %s\\n' \"\$status\" \"\$(date -Is)\" | tee -a $(printf '%q' "$LOG_FILE")"

if (( DRY_RUN )); then
  printf 'Launcher: %s\n' "$LAUNCHER"
  printf 'Sesión:   %s\n' "$SESSION"
  printf 'Log:      %s\n' "$LOG_FILE"
  printf 'Comando:  %s\n' "$inner"
  exit 0
fi

# --- Crear salida y lanzar ----------------------------------------------

mkdir -p "$OUT_DIR"
mkdir -p "$(dirname "$LOG_FILE")"
touch "$LOG_FILE"

# --- Lanzar en tmux -----------------------------------------------------

BASH_BIN=$(command -v bash || echo /bin/bash)
"$TMUX_BIN" new-session -d -s "$SESSION" -c "$ROOT" \
  "$BASH_BIN -o pipefail -c $(printf '%q' "$inner")"

sleep 1
if ! "$TMUX_BIN" has-session -t "=$SESSION" 2>/dev/null; then
  echo "ERROR: la sesión tmux '$SESSION' no llegó a arrancar." >&2
  echo "Revisa el log: $LOG_FILE" >&2
  exit 1
fi

cat <<EOF
Lanzado en segundo plano.

  Launcher: $LAUNCHER
  Sesión:   $SESSION
  Log:      $LOG_FILE
  Adjuntar: tmux attach -t $SESSION
  Ver log:  tail -f $LOG_FILE
  Parar:    tmux kill-session -t $SESSION

Al reconectar por SSH: tmux ls && tmux attach -t $SESSION
Para reanudar tras un corte, relanza el mismo comando (sin --overwrite).
EOF
