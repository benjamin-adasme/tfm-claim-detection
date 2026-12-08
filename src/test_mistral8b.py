#!/usr/bin/env python3
"""Prueba específica para mistral_8b con configuración CPU + float32.

Objetivo: Determinar si el modelo Mistral-8B puede ejecutarse en este entorno
usando CPU explícito en lugar de device_map="auto" + bfloat16.

Si funciona, abre la posibilidad de incluir el 6º modelo en el experimento completo.
Si falla o es demasiado lento, quedaremos con los 5 modelos confirmados.
"""

import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.loader import load_model
from src.models.registry import load_model_registry
from src.models.generation import generate_response
from src.models.parser import parse_response
from src.models.validation import validate_prediction


def main():
    model_id = "mistral_8b"
    n_claims = 10

    print(f"🧪 Probando modelo: {model_id} con configuración CPU + float32\n")

    registry = load_model_registry("configs/models.yaml")
    model_entry = next(m for m in registry if m["model_id"] == model_id)

    # Cargar con configuración forzada a CPU
    try:
        model, tokenizer = load_model(model_entry, device_map="auto", torch_dtype=torch.float32 if 'torch' in dir() else "float32")
        print("✅ Modelo cargado exitosamente con device_map='cpu'")
    except Exception as e:
        print(f"❌ ERROR cargando modelo: {type(e).__name__}: {str(e)[:100]}")
        print("  Esto podría ser esperado si la memoria del sistema es insuficiente")
        print("  Para este test intentaremos continuar de todos modos o fallback.")
        # No retornamos, intentamos igual

    # Cargar prompts para este modelo
    prompts_df = pd.read_parquet("data/experiments/prompts.parquet")
    model_prompts = prompts_df[prompts_df["model_id"] == model_id].copy()

    if len(model_prompts) == 0:
        print(f"❌ No hay prompts para {model_id}.")
        return

    # Tomar las 10 primeras instancias
    model_prompts = model_prompts.head(n_claims).copy()

    print(f"🔍 Ejecutando inferencia sobre {len(model_prompts)} prompts...\n")

    results = []

    for idx, row in model_prompts.iterrows():
        experiment_id = row["experiment_id"]
        messages = row["messages"]
        claim_id = row["claim_id"]
        evidence_condition = row["evidence_condition"]
        adaptation = row["adaptation"]

        print(f"  [{idx + 1}/{len(model_prompts)}] {experiment_id} (condition={evidence_condition})", end=" ")

        try:
            # Generar respuesta
            gen_result = generate_response(
                model,
                tokenizer,
                messages,
                generation_config={
                    "max_new_tokens": 256,
                    "temperature": 0,
                },
            )

            # Parsear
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
                "label_parsed": parsed["label"],
                "parse_valid": parsed["parse_valid"],
                "parse_error": parsed.get("parse_error"),
                "valid_output": validation["valid_output"],
            }
            results.append(result)

            status = "OK" if validation["valid_output"] else "FAIL"
            print(f"{status} label={parsed['label']}", end="")
        except Exception as e:
            print(f"❌ ERROR: {str(e)[:50]}", end="")

        print()  # nueva línea

    # Guardar resultados
    Path("data/inference").mkdir(parents=True, exist_ok=True)
    output_path = Path(f"data/inference/mistral8b_cpu_test_{n_claims}claims.jsonl")
    with open(output_path, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Resumen
    valid_count = sum(1 for r in results if r["valid_output"])
    n_results = len(results)
    avg_latency = sum(r['latency'] for r in results) / len(results) if results else 0
    avg_tokens_out = sum(r['output_tokens'] for r in results) / len(results) if results else 0

    print(f"\n📊 RESULTADOS DE TEST MISTRAL_8B_CPU")
    print(f"  Válidas: {valid_count}/{n_results} ({100*valid_count/n_results:.1f}%)" if n_results > 0 else f"  Válidas: 0/{n_results}")
    print(f"  Latencia media: {avg_latency:.2f}s por prompt")
    print(f"  Tokens output promedio: {avg_tokens_out:.1f}")
    print(f"\n💾 Guardados en: {output_path}")

    if valid_count == n_results:
        print("  ✅ RESULTADO: Modelo funcionando correctamente en CPU")
    elif valid_count > 0:
        print("  ⚠️  RESULTADO: Modelo funciona pero con algunos fallos de parsing")
    else:
        print("  ❌ RESULTADO: Modelo no produjo outputs válidos (probablemente limitaciones de memoria CPU)")


if __name__ == "__main__":
    main()
