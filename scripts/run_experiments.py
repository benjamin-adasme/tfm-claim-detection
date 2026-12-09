"""Runner de los 6 modelos SLM con las ~500 afirmaciones, 5 condiciones
de evidencia (E0-E4) y dos adaptaciones (zero-shot / few-shot).

Características:
- Escritura incremental en JSONL (cada predicción se persiste al momento).
- Resume automático: al reiniciar se saltan las predicciones ya completadas.
- Las filas con error de ejecución se persisten y se reintentan al reanudar.
- Esquema completo con y_true, logits y probabilidades de clase.
- Muestreo estratificado opcional por clase para pilotos.
"""

import argparse
import gc
import json
from pathlib import Path

import pandas as pd
import torch

from tfm_claim_detection.config import load_config, project_path
from tfm_claim_detection.experiments.records import (
    build_error_record,
    build_prediction_record,
)
from tfm_claim_detection.experiments.run_manifest import (
    build_run_manifest,
    write_run_manifest,
)
from tfm_claim_detection.experiments.runner_state import (
    load_completed_ids,
    sample_claims_by_class,
    summarize_results,
)
from tfm_claim_detection.models.generation import generate_response
from tfm_claim_detection.models.loader import load_model
from tfm_claim_detection.models.parser import parse_response
from tfm_claim_detection.models.registry import load_model_registry
from tfm_claim_detection.models.validation import validate_prediction

OUTPUT_FILENAME = "experiments_results.jsonl"
ERRORS_FILENAME = "experiments_errors.json"


def print_summary(per_model):
    total = sum(s["total"] for s in per_model.values())
    valid = sum(s["valid"] for s in per_model.values())
    errors = sum(s["errors"] for s in per_model.values())

    print("\n\U0001f3af  RESUMEN GLOBAL")
    print(f"  Total predicciones:  {total}")
    if total:
        print(f"  Válidas:             {valid}/{total} ({100*valid/total:.1f}%)")
    print(f"  Errores de ejecución: {errors}")

    print("\n\u2b80\ufe0f  Desglose por modelo:")
    for model_id, s in per_model.items():
        n = s["total"]
        if n:
            print(
                f"  {model_id}: {s['valid']}/{n} "
                f"({100*s['valid']/n:.1f}%) | errores={s['errors']}"
            )
        else:
            print(f"  {model_id}: 0/0 (modelo falló / sin prompts)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--model-config",
        default=str(project_path("configs/models.yaml")),
    )
    ap.add_argument(
        "--prompts",
        default=str(project_path("data/experiments/prompts.parquet")),
    )
    ap.add_argument(
        "--out_dir",
        default=str(project_path("results")),
    )
    ap.add_argument(
        "--models",
        default=None,
        help="Lista de model_id separados por coma (por defecto: todos).",
    )
    ap.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Máximo de prompts por modelo (útil para smoke tests).",
    )
    ap.add_argument(
        "--claims-per-class",
        type=int,
        default=None,
        help="Muestrea N claims distintos por clase para un piloto.",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=load_config("project.yaml")["project"]["random_seed"],
    )
    ap.add_argument(
        "--overwrite",
        action="store_true",
        help="Borra los resultados previos en lugar de reanudar.",
    )
    args = ap.parse_args()

    generation_config = load_config("inference.yaml")["generation"]

    registry = load_model_registry(args.model_config)

    if args.models:
        requested = {
            m.strip() for m in args.models.split(",") if m.strip()
        }
        known = {entry["model_id"] for entry in registry}
        unknown = requested - known
        if unknown:
            raise ValueError(f"Modelos desconocidos: {sorted(unknown)}")
        registry = [
            entry for entry in registry
            if entry["model_id"] in requested
        ]

    print(f"Modelos a ejecutar: {[m['model_id'] for m in registry]}\n")

    prompts_df = pd.read_parquet(args.prompts)

    if args.claims_per_class:
        prompts_df = sample_claims_by_class(
            prompts_df,
            n_per_class=args.claims_per_class,
            seed=args.seed,
        )
        distribution = (
            prompts_df.drop_duplicates("claim_id")["label"]
            .value_counts()
            .to_dict()
        )
        print(
            f"Piloto estratificado: {prompts_df['claim_id'].nunique()} "
            f"claims | distribución={distribution}\n"
        )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = build_run_manifest(
        command="run_experiments",
        args=vars(args),
        input_paths=(
            args.model_config,
            args.prompts,
            "data/processed/manifest.json",
        ),
        extra={
            "models": [entry["model_id"] for entry in registry],
            "generation_config": generation_config,
            "n_prompts": int(len(prompts_df)),
        },
    )
    manifest_path = write_run_manifest(out_dir, manifest)
    print(f"Manifiesto de ejecución: {manifest_path}\n")

    output_path = out_dir / OUTPUT_FILENAME
    errors_path = out_dir / ERRORS_FILENAME

    if args.overwrite and output_path.exists():
        output_path.unlink()
        print(f"Resultados previos borrados: {output_path}")

    completed_ids = load_completed_ids(output_path)
    print(
        f"Predicciones ya completadas en {output_path}: "
        f"{len(completed_ids)}\n"
    )

    model_load_errors = []

    with open(output_path, "a", encoding="utf-8") as output_file:
        for model_entry in registry:
            model_id = model_entry["model_id"]
            print("=" * 60)
            print(f"EJECUTANDO MODELO: {model_id}")
            print(
                f"  Familia: {model_entry['family']}, "
                f"Tamaño: {model_entry['size']}"
            )
            print(f"  HF ID: {model_entry['hf_id']}\n")

            model_prompts = prompts_df[
                prompts_df["model_id"] == model_id
            ].copy()

            if args.limit:
                model_prompts = model_prompts.head(args.limit)

            if len(model_prompts) == 0:
                print(f"  \u274e  No hay prompts para {model_id}, se omite.\n")
                continue

            pending = model_prompts[
                ~model_prompts["experiment_id"].isin(completed_ids)
            ]

            print(
                f"  Prompts totales: {len(model_prompts)} | "
                f"pendientes: {len(pending)}\n"
            )

            if len(pending) == 0:
                print("  \u2705 Nada pendiente para este modelo.\n")
                continue

            try:
                model, tokenizer = load_model(model_entry)
            except Exception as e:  # noqa: BLE001 - se persiste y se continúa
                message = f"{type(e).__name__}: {e}"
                print(f"  \u274e  ERROR cargando modelo: {message[:200]}")
                print("  \u274e  Se omite este modelo.\n")
                model_load_errors.append({
                    "model_id": model_id,
                    "error_type": type(e).__name__,
                    "error_message": str(e),
                })
                continue

            model_valid = 0
            model_errors = 0

            try:
                for position, (_, row) in enumerate(
                    pending.iterrows(), start=1
                ):
                    experiment_id = row["experiment_id"]
                    print(
                        f"  [{position}/{len(pending)}] {experiment_id}"
                        f" (condition={row['evidence_condition']}, "
                        f"adapt={row['adaptation']})",
                        end=" ",
                    )

                    try:
                        gen_result = generate_response(
                            model,
                            tokenizer,
                            row["messages"],
                            generation_config=generation_config,
                        )
                        parsed = parse_response(
                            gen_result["raw_response"]
                        )
                        validation = validate_prediction(parsed)
                        record = build_prediction_record(
                            row,
                            model_id,
                            gen_result,
                            parsed,
                            validation,
                        )

                        status = "OK" if validation["valid_output"] else "FAIL"
                        print(f"{status} label={parsed['label']}", end="")
                        if validation["valid_output"]:
                            model_valid += 1
                    except Exception as e:  # noqa: BLE001 - se persiste y se continúa
                        record = build_error_record(row, model_id, e)
                        model_errors += 1
                        print(
                            f"\u274c ERROR {type(e).__name__}: "
                            f"{str(e)[:120]}",
                            end="",
                        )

                    output_file.write(
                        json.dumps(record, ensure_ascii=False) + "\n"
                    )
                    output_file.flush()
                    completed_ids.add(experiment_id)
                    print()

            finally:
                del model, tokenizer
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            n_run = len(pending)
            print(
                f"  \u27a4 {model_valid}/{n_run} válidas | "
                f"errores={model_errors}\n"
            )

    with open(errors_path, "w", encoding="utf-8") as f:
        json.dump(model_load_errors, f, ensure_ascii=False, indent=2)

    print(f"\n\u2b80\ufe0f  Resultados guardados en: {output_path}")
    if model_load_errors:
        print(
            f"\u26a0\ufe0f  Errores de carga de modelo en: {errors_path}"
        )

    per_model = summarize_results(
        output_path,
        [entry["model_id"] for entry in registry],
    )
    print_summary(per_model)


if __name__ == "__main__":
    main()
