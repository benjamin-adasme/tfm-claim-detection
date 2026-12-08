#!/usr/bin/env python3
"""Prueba de inferencia: 6 modelos, 20 claims cada uno.

Itera sobre los 6 modelos definidos en configs/models.yaml y ejecuta
inferencia sobre las 20 primeras instancias de prompts disponibles.
Maneja errores de modelos incompatibles y continúa con los siguientes.
"""

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.loader import load_model
from src.models.registry import load_model_registry
from src.models.generation import generate_response
from src.models.parser import parse_response
from src.models.validation import validate_prediction


def main():
    # Cargar registro de modelos (lista de dicts)
    registry = load_model_registry("configs/models.yaml")
    print(f"Modelos registrados: {[m['model_id'] for m in registry]}\n")

    # Cargar prompts una sola vez
    prompts_df = pd.read_parquet("data/experiments/prompts.parquet")

    # Resultados acumulados
    all_results = []

    # Probar cada modelo del registry
    for model_entry in registry:
        model_id = model_entry["model_id"]
        print(f"=" * 60)
        print(f"PROBANDO MODELO: {model_id}")
        print(f"  Familia: {model_entry['family']}, Tamaño: {model_entry['size']}")
        print(f"  HF ID: {model_entry['hf_id']}\n")

        # Filtrar prompts para este modelo
        model_prompts = prompts_df[prompts_df["model_id"] == model_id].copy()

        if len(model_prompts) == 0:
            print(f"  \u274e  No hay prompts para {model_id}, se omite.\n")
            continue

        # Tomar las 20 primeras instancias (o todas si hay menos)
        n_claims = min(20, len(model_prompts))
        model_prompts_subset = model_prompts.head(n_claims).copy()

        print(f"  Ejecutando inferencia sobre {len(model_prompts_subset)} prompts...\n")

        # Cargar modelo y tokenizer (con manejo de errores)
        try:
            model, tokenizer = load_model(model_entry)
        except Exception as e:
            print(f"  \u274e  ERROR cargando modelo: {type(e).__name__}: {str(e)[:80]}")
            print(f"  \u274e  Se omite este modelo y se continua con el siguiente.\n")
            continue

        results = []

        for idx, row in model_prompts_subset.iterrows():
            experiment_id = row["experiment_id"]
            messages = row["messages"]
            claim_id = row["claim_id"]
            evidence_condition = row["evidence_condition"]
            adaptation = row["adaptation"]

            print(f"  [{idx + 1}/{len(model_prompts_subset)}] {experiment_id}"
                  f" (condition={evidence_condition}, adapt={adaptation})", end=" ")

            try:
                # Generar respuesta del modelo
                gen_result = generate_response(
                    model,
                    tokenizer,
                    messages,
                    generation_config={
                        "max_new_tokens": 256,
                        "temperature": 0,
                    },
                )

                # Parsear la respuesta
                parsed = parse_response(gen_result["raw_response"])

                # Validar
                validation = validate_prediction(parsed)

                result = {
                    "experiment_id": experiment_id,
                    "claim_id": claim_id,
                    "model_id": model_id,
                    "family": row["family"],
                    "size": row["size"],
                    "adaptation": adaptation,
                    "evidence_condition": evidence_condition,
                    "raw_response": gen_result["raw_response"],
                    "input_tokens": gen_result["input_tokens"],
                    "output_tokens": gen_result["output_tokens"],
                    "latency": gen_result["latency"],
                    "class_logits": gen_result["class_logits"],
                    "class_probabilities_raw": gen_result["class_probabilities_raw"],
                    "predicted_class_from_logits": gen_result["predicted_class_from_logits"],
                    "generated_token_ids" : gen_result["generated_token_ids"], 
                    "first_generated_token_id": gen_result["first_generated_token_id"],
                    "class_token_ids" : gen_result["class_token_ids"],
                    "first_token_matches_class" : gen_result["first_token_matches_class"],
                    "scoring_latency" : gen_result["scoring_latency"],
                    "label_parsed": parsed["label"],
                    "parse_valid": parsed["parse_valid"],
                    "parse_error": parsed.get("parse_error"),
                    "valid_output": validation["valid_output"],
                }
                results.append(result)

                # Resultado resumido
                status = "OK" if validation["valid_output"] else "FAIL"
                print(f"{status} label={parsed['label']}", end="")
            except Exception as e:
                print("\u274c ERROR", end="")

            print()  # nueva lnea despus de cada prompt

        # Acumular resultados (aunque est vaco)
        all_results.extend(results)

        # Resumen por modelo (manejar caso de results vaco)
        valid_count = sum(1 for r in results if r["valid_output"]) if results else 0
        n_results = len(results) if results else 0
        summary = f"  \u27a4 {valid_count}/{n_results} v\u00e1lidas"
        if n_results > 0:
            summary += f" ({100*valid_count/n_results:.1f}%)"
        summary += "\n"
        print(summary, end="")
        if results and len(results) > 0:
            print(f"    | tokens in prom: {sum(r['input_tokens'] for r in results)/len(results):.1f}")
            print(f"    | tokens out prom: {sum(r['output_tokens'] for r in results)/len(results):.1f}")
            print(f"    | lat prom: {sum(r['latency'] for r in results)/len(results):.2f}s\n")
        else:
            print("\n")

    # Guardar todos los resultados
    Path("data/inference").mkdir(parents=True, exist_ok=True)
    output_path = Path("data/inference/six_models_test.jsonl")
    with open(output_path, "w", encoding="utf-8") as f:
        for r in all_results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"\n\u2b80\ufe0f  Todos los resultados guardados en: {output_path}\n")

    # Resumen global
    total = len(all_results)
    valid = sum(1 for r in all_results if r["valid_output"])
    if total > 0:
        print("\U0001f3af  RESUMEN GLOBAL")
        print(f"  Total predicciones:     {total}")
        print(f"  V\u00e1lidas:            {valid}/{total} ({100*valid/total:.1f}%)")
        print(f"  Tokens input promedio:  {sum(r['input_tokens'] for r in all_results) / total:.1f}")
        print(f"  Tokens output promedio: {sum(r['output_tokens'] for r in all_results) / total:.1f}")
        print(f"  Latencia media:         {sum(r['latency'] for r in all_results) / total:.2f}s")
    else:
        print("  No hay resultados para resumir.")

    # Desglose por modelo
    print("\n\u2b80\ufe0f  Desglose por modelo:")
    for model_entry in registry:
        model_id = model_entry["model_id"]
        model_results = [r for r in all_results if r["model_id"] == model_id]
        if model_results:
            v = sum(1 for r in model_results if r["valid_output"])
            print(f"  {model_id}: {v}/{len(model_results)} ({100*v/len(model_results):.1f}%)")
        else:
            print(f"  {model_id}: 0/0 (modelo fall\u00f3 / sin prompts)")


if __name__ == "__main__":
    main()
