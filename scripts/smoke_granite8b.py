#!/usr/bin/env python3
"""Smoke test de inferencia: granite_8b sobre los primeros 20 prompts.

It iterates over the prompts available for ``granite_8b`` and runs inference
on the first 20 instances, persisting the results as JSONL.
"""

import json

import pandas as pd

from tfm_claim_detection.config import load_config, project_path
from tfm_claim_detection.models.generation import generate_response
from tfm_claim_detection.models.loader import load_model
from tfm_claim_detection.models.parser import parse_response
from tfm_claim_detection.models.registry import load_model_registry
from tfm_claim_detection.models.validation import validate_prediction

MODEL_ID = "granite_8b"
N_PROMPTS = 20


def main():
    registry = load_model_registry(str(project_path("configs/models.yaml")))
    print(f"Modelos registrados: {[m['model_id'] for m in registry]}\n")

    prompts_df = pd.read_parquet(
        project_path("data/experiments/prompts.parquet")
    )

    model_prompts = prompts_df[prompts_df["model_id"] == MODEL_ID].copy()
    model_prompts_subset = model_prompts.head(N_PROMPTS).copy()

    if model_prompts_subset.empty:
        print(f"\u274e  No hay prompts para {MODEL_ID}, se omite.\n")
        return

    print(
        f"Probando modelo {MODEL_ID} sobre {len(model_prompts_subset)} "
        "prompts...\n"
    )

    model_entry = next(
        entry for entry in registry if entry["model_id"] == MODEL_ID
    )
    try:
        model, tokenizer = load_model(model_entry)
    except Exception as error:  # noqa: BLE001 - smoke test
        print(f"\u274e  ERROR cargando modelo: {type(error).__name__}: {error}")
        print("\u274e  Se omite este modelo.\n")
        return

    generation_config = load_config("inference.yaml")["generation"]
    all_results = []

    for position, (_, row) in enumerate(
        model_prompts_subset.iterrows(), start=1
    ):
        print(
            f"  [{position}/{len(model_prompts_subset)}] "
            f"{row['experiment_id']} "
            f"(condition={row['evidence_condition']}, "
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
            parsed = parse_response(gen_result["raw_response"])
            validation = validate_prediction(parsed)

            all_results.append({
                "experiment_id": row["experiment_id"],
                "claim_id": row["claim_id"],
                "model_id": model_entry["model_id"],
                "family": row["family"],
                "size": row["size"],
                "adaptation": row["adaptation"],
                "evidence_condition": row["evidence_condition"],
                "raw_response": gen_result["raw_response"],
                "input_tokens": gen_result["input_tokens"],
                "output_tokens": gen_result["output_tokens"],
                "latency": gen_result["latency"],
                "class_logits": gen_result["class_logits"],
                "class_probabilities_raw": (
                    gen_result["class_probabilities_raw"]
                ),
                "predicted_class_from_logits": (
                    gen_result["predicted_class_from_logits"]
                ),
                "generated_token_ids": gen_result["generated_token_ids"],
                "first_generated_token_id": (
                    gen_result["first_generated_token_id"]
                ),
                "class_token_ids": gen_result["class_token_ids"],
                "first_token_matches_class": (
                    gen_result["first_token_matches_class"]
                ),
                "first_token_matches_logits_argmax": (
                    gen_result["first_token_matches_logits_argmax"]
                ),
                "constrain_first_token": (
                    gen_result["constrain_first_token"]
                ),
                "allowed_first_token_ids": (
                    gen_result["allowed_first_token_ids"]
                ),
                "scoring_latency": gen_result["scoring_latency"],
                "label_parsed": parsed["label"],
                "parse_valid": parsed["parse_valid"],
                "parse_error": parsed.get("parse_error"),
                "valid_output": validation["valid_output"],
            })

            status = "OK" if validation["valid_output"] else "FAIL"
            print(f"{status} label={parsed['label']}", end="")
        except Exception as error:  # noqa: BLE001 - smoke test
            print(f"\u274c ERROR {type(error).__name__}: {error}", end="")

        print()

    output_path = project_path("data/inference/granite_8b_test.jsonl")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        "".join(
            json.dumps(result, ensure_ascii=False) + "\n"
            for result in all_results
        ),
        encoding="utf-8",
    )

    print(f"\n\u2b80\ufe0f  Resultados guardados en: {output_path}\n")

    total = len(all_results)
    if total == 0:
        print("  No hay resultados para resumir.")
        return

    valid = sum(1 for result in all_results if result["valid_output"])
    print("\U0001f3af  RESUMEN GLOBAL")
    print(f"  Total predicciones:     {total}")
    print(f"  Válidas:                {valid}/{total} ({100 * valid / total:.1f}%)")
    print(
        "  Tokens input promedio:  "
        f"{sum(r['input_tokens'] for r in all_results) / total:.1f}"
    )
    print(
        "  Tokens output promedio: "
        f"{sum(r['output_tokens'] for r in all_results) / total:.1f}"
    )
    print(
        "  Latencia media:         "
        f"{sum(r['latency'] for r in all_results) / total:.2f}s"
    )


if __name__ == "__main__":
    main()
