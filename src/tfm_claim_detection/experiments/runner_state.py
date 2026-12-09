"""Estado y utilidades del runner de experimentos.

Incluye la carga/reparación del JSONL para resume, el muestreo
estratificado por clase y la agregación de resultados.
"""

import json
from pathlib import Path


def load_completed_ids(path):
    """Devuelve los experiment_id completados y repara el JSONL.

    Se consideran completadas solo las filas sin error de ejecución. Las
    filas de error se eliminan del archivo para que se reintenten, y las
    líneas corruptas (p. ej. por una interrupción) se descartan.
    """
    path = Path(path)

    if not path.exists():
        return set()

    completed_ids = set()
    kept_lines = []

    with open(path, encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError:
                continue

            experiment_id = record.get("experiment_id")
            if not experiment_id:
                continue
            if record.get("error_type") is not None:
                continue

            completed_ids.add(experiment_id)
            kept_lines.append(line)

    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        for line in kept_lines:
            f.write(line + "\n")
    tmp_path.replace(path)

    return completed_ids


def sample_claims_by_class(prompts_df, n_per_class, seed):
    """Selecciona hasta n_per_class claims distintos por etiqueta real."""
    claim_table = prompts_df[["claim_id", "label"]].drop_duplicates(
        "claim_id"
    )

    selected_ids = []
    for _, group in claim_table.groupby("label", sort=True):
        n = min(n_per_class, len(group))
        selected = group.sample(n=n, random_state=seed)
        selected_ids.extend(selected["claim_id"].tolist())

    return prompts_df[
        prompts_df["claim_id"].isin(set(selected_ids))
    ].copy()


def summarize_results(path, model_ids):
    """Agrega métricas leyendo el JSONL final (incluye runs previos)."""
    per_model = {
        model_id: {
            "total": 0,
            "valid": 0,
            "errors": 0,
            "input_tokens": 0.0,
            "output_tokens": 0.0,
            "latency": 0.0,
            "timed": 0,
        }
        for model_id in model_ids
    }

    with open(path, encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError:
                continue

            model_id = record.get("model_id")
            if model_id not in per_model:
                continue

            stats = per_model[model_id]
            stats["total"] += 1
            if record.get("valid_output"):
                stats["valid"] += 1
            if record.get("error_type") is not None:
                stats["errors"] += 1

            if record.get("latency") is not None:
                stats["latency"] += record["latency"]
                stats["input_tokens"] += record.get("input_tokens") or 0
                stats["output_tokens"] += record.get("output_tokens") or 0
                stats["timed"] += 1

    return per_model
