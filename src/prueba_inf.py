"""Prueba de inferencia: 6 modelos, 20 prompts cada uno.

Itera sobre los 6 modelos definidos en configs/models.yaml y ejecuta
inferencia sobre los 20 primeros prompts disponibles por modelo.
Persiste errores como filas y libera memoria GPU entre modelos.
"""

import gc
import json
import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.experiments.records import (
    build_error_record,
    build_prediction_record,
)
from src.models.generation import generate_response
from src.models.loader import load_model
from src.models.parser import parse_response
from src.models.registry import load_model_registry
from src.models.validation import validate_prediction

N_PROMPTS_PER_MODEL = 20
OUTPUT_PATH = Path("data/inference/six_models_test.jsonl")


def main():
    registry = load_model_registry("configs/models.yaml")
    print(f"Modelos registrados: {[m['model_id'] for m in registry]}\n")

    prompts_df = pd.read_parquet("data/experiments/prompts.parquet")

    all_results = []

    for model_entry in registry:
        model_id = model_entry["model_id"]
        print("=" * 60)
        print(f"PROBANDO MODELO: {model_id}")
        print(
            f"  Familia: {model_entry['family']}, "
            f"Tamaño: {model_entry['size']}"
        )
        print(f"  HF ID: {model_entry['hf_id']}\n")

        model_prompts = prompts_df[
            prompts_df["model_id"] == model_id
        ].copy()

        if len(model_prompts) == 0:
            print(f"  \u274e  No hay prompts para {model_id}, se omite.\n")
            continue

        subset = model_prompts.head(N_PROMPTS_PER_MODEL).copy()

        print(
            f"  Ejecutando inferencia sobre {len(subset)} prompts...\n"
        )

        try:
            model, tokenizer = load_model(model_entry)
        except Exception as e:  # noqa: BLE001 - se persiste y se continúa
            print(
                f"  \u274e  ERROR cargando modelo: "
                f"{type(e).__name__}: {str(e)[:80]}"
            )
            print("  \u274e  Se omite este modelo.\n")
            continue

        results = []

        try:
            for position, (_, row) in enumerate(
                subset.iterrows(), start=1
            ):
                experiment_id = row["experiment_id"]
                print(
                    f"  [{position}/{len(subset)}] {experiment_id}"
                    f" (condition={row['evidence_condition']}, "
                    f"adapt={row['adaptation']})",
                    end=" ",
                )

                try:
                    gen_result = generate_response(
                        model,
                        tokenizer,
                        row["messages"],
                        generation_config={
                            "max_new_tokens": 256,
                            "temperature": 0,
                        },
                    )
                    parsed = parse_response(gen_result["raw_response"])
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
                except Exception as e:  # noqa: BLE001 - se persiste y se continúa
                    record = build_error_record(row, model_id, e)
                    print(
                        f"\u274c ERROR {type(e).__name__}: "
                        f"{str(e)[:80]}",
                        end="",
                    )

                results.append(record)
                print()
        finally:
            del model, tokenizer
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        all_results.extend(results)

        valid_count = sum(
            1 for r in results if r["valid_output"]
        )
        errors = sum(
            1 for r in results if r["error_type"] is not None
        )
        print(
            f"  \u27a4 {valid_count}/{len(results)} válidas | "
            f"errores={errors}\n"
        )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        for record in all_results:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"\n\u2b80\ufe0f  Todos los resultados guardados en: {OUTPUT_PATH}\n")

    total = len(all_results)
    valid = sum(1 for r in all_results if r["valid_output"])
    errors = sum(
        1 for r in all_results if r["error_type"] is not None
    )
    timed = [r for r in all_results if r["latency"] is not None]

    if total > 0:
        print("\U0001f3af  RESUMEN GLOBAL")
        print(f"  Total predicciones:   {total}")
        print(f"  Válidas:              {valid}/{total} ({100*valid/total:.1f}%)")
        print(f"  Errores de ejecución: {errors}")
        if timed:
            print(
                "  Tokens input promedio:  "
                f"{sum(r['input_tokens'] for r in timed)/len(timed):.1f}"
            )
            print(
                "  Tokens output promedio: "
                f"{sum(r['output_tokens'] for r in timed)/len(timed):.1f}"
            )
            print(
                "  Latencia media:         "
                f"{sum(r['latency'] for r in timed)/len(timed):.2f}s"
            )
    else:
        print("  No hay resultados para resumir.")

    print("\n\u2b80\ufe0f  Desglose por modelo:")
    for model_entry in registry:
        model_id = model_entry["model_id"]
        model_results = [
            r for r in all_results if r["model_id"] == model_id
        ]
        if model_results:
            v = sum(1 for r in model_results if r["valid_output"])
            print(
                f"  {model_id}: {v}/{len(model_results)} "
                f"({100*v/len(model_results):.1f}%)"
            )
        else:
            print(f"  {model_id}: 0/0 (modelo falló / sin prompts)")


if __name__ == "__main__":
    main()
