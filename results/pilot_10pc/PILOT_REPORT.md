# Piloto estratificado — 10 claims por clase

## Configuración

- 40 claims distintos: 10 por cada clase (`Supported`, `Refuted`, `Not Enough Evidence`, `Conflicting Evidence/Cherrypicking`).
- 6 modelos (`qwen_2b`, `qwen_9b`, `mistral_3b`, `mistral_8b`, `granite_2b`, `granite_8b`).
- 5 condiciones de evidencia (E0–E4) y 2 adaptaciones (zero-shot / few-shot).
- 2.400 predicciones, **100% válidas y 0 errores de ejecución**.
- Prompts finales: near-duplicates excluidos en E3/E4 y system prompt flexibilizado en E0/E2.

Artefactos:

- `experiments_results.jsonl` — esquema completo (`y_true`, `class_logits`, `class_probabilities_raw`, etc.).
- `summary_condition.csv` — métricas por condición.
- `summary_model_condition_adaptation.csv` — métricas por modelo × condición × adaptación.

## Resultados por condición

| Condición | n | Accuracy | Macro-F1 | % predicciones C |
|-----------|---|----------|----------|------------------|
| E0 (sin evidencia) | 480 | 0.312 | 0.279 | 65.6% |
| E1 (gold) | 480 | 0.529 | 0.523 | 25.6% |
| E2 (gold sin respuestas) | 480 | 0.348 | 0.345 | 44.2% |
| E3 (irrelevante) | 480 | 0.292 | 0.213 | 74.0% |
| E4 (gold + irrelevante) | 480 | 0.492 | 0.485 | 34.0% |

## Resultados por modelo

| Modelo | Accuracy | Macro-F1 | F1-A | F1-B | F1-C | F1-D |
|--------|----------|----------|------|------|------|------|
| granite_2b | 0.297 | 0.253 | 0.380 | 0.038 | 0.240 | 0.354 |
| granite_8b | 0.490 | 0.492 | 0.551 | 0.571 | 0.495 | 0.350 |
| mistral_3b | 0.407 | 0.383 | 0.467 | 0.456 | 0.439 | 0.169 |
| mistral_8b | 0.403 | 0.379 | 0.379 | 0.408 | 0.461 | 0.268 |
| qwen_2b | 0.338 | 0.282 | 0.391 | 0.058 | 0.440 | 0.237 |
| qwen_9b | 0.432 | 0.383 | 0.588 | 0.420 | 0.466 | 0.057 |

## Accuracy por modelo × condición

| Modelo | E0 | E1 | E2 | E3 | E4 |
|--------|----|----|----|----|----|
| granite_2b | 0.250 | 0.362 | 0.275 | 0.262 | 0.338 |
| granite_8b | 0.425 | 0.688 | 0.362 | 0.325 | 0.650 |
| mistral_3b | 0.300 | 0.512 | 0.400 | 0.350 | 0.475 |
| mistral_8b | 0.325 | 0.562 | 0.300 | 0.288 | 0.538 |
| qwen_2b | 0.250 | 0.488 | 0.300 | 0.275 | 0.375 |
| qwen_9b | 0.325 | 0.562 | 0.450 | 0.250 | 0.575 |

## Hallazgos

1. **E1 es la mejor condición** (0.529 / 0.523) y **E4 queda cerca** (0.492 / 0.485): la evidencia irrelevante añadida interfiere poco cuando también está la evidencia gold.
2. **E3 es la peor condición** (0.292 / 0.213): la evidencia irrelevante empuja fuertemente hacia C (74,0%), incluso por debajo de E0. Es un resultado relevante para la hipótesis de dependencia de evidencia pertinente.
3. **E2 mejora a E0** (0.348 vs 0.312; C 44,2% vs 65,6%): las preguntas sin respuestas aportan estructura y reducen parcialmente el colapso a C.
4. **E0 sigue siendo C-heavy** (65,6%), pero no está forzado: 34,4% de las predicciones son A/B/D. El prompt flexibilizado no elimina el prior hacia C de los modelos pequeños; esto parece una limitación del modelo más que del formato.
5. **Escala**: los modelos 8B superan a los pequeños. `granite_8b` es el mejor (0.490 / 0.492). `granite_2b` y `qwen_2b` son los más débiles (~0.30–0.34).
6. **Colapsos por clase**: los modelos pequeños casi nunca predicen B (`granite_2b` F1-B = 0.038; `qwen_2b` = 0.058) y `qwen_9b` casi nunca predice D (F1-D = 0.057).
7. **Few-shot vs zero-shot**: diferencias pequeñas. Few-shot ayuda en E1 (+1,6 pp) y E2 (+2,0 pp; C 40,0% vs 48,3%), pero no en E4 (−3,3 pp).

## Limitaciones del piloto

- 10 claims por clase y 20 predicciones por celda modelo × condición → alta varianza. Las diferencias de pocos puntos porcentuales no deben interpretarse como concluyentes.
- El run completo (491 claims, 29.460 predicciones) dará estimaciones estables.

## Recomendación

Continuar con el run completo ya lanzado. Si el run completo confirma el colapso a C en E0/E2/E3, la siguiente línea de trabajo es una ablación específica del system prompt para E0/E2 (instrucción más explícita de ignorar la ausencia de evidencia y responder con conocimiento general), sin tocar las condiciones con evidencia.
