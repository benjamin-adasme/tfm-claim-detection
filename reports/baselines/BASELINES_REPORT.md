# Informe de baselines BERT

Generado automáticamente a partir de `results/baselines/predictions.jsonl`.

## Protocolo

- Rama paralela al experimento principal: no modifica splits, prompts ni el
  runner de los SLM.
- Condiciones evaluadas: E0 (claim) y E1 (claim + evidencia gold).
- Entrenamiento con `data/processed/train.json`; selección de checkpoint por
  macro-F1 en `data/processed/calib.json`; evaluación final única sobre los
  491 claims de `data/processed/dev.json`.
- Una sola semilla: `42` (la semilla global del proyecto), propagada a
  Python, NumPy, PyTorch, CUDA, inicialización de la cabeza y orden de lotes.
- Pérdida: cross-entropy ponderada por frecuencia inversa de clase calculada
  solo con `train`.
- Entrada BERT: par `(claim, evidencia)`; en E1 se trunca primero la evidencia
  con `only_second`. ModernBERT usa `max_length=4096`.
- El baseline mayoritario predice la etiqueta más frecuente de `train`
  (`Refuted`) y se incluye como referencia trivial.

## Auditoría de tokens

| model_id | split | evidence_condition | n | median | p95 | p99 | max | max_length | n_truncated | pct_truncated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bert_base_uncased | train | E0 | 2540 | 22.0 | 46.0 | 64.0 | 98 | 512 | 0 | 0.0 |
| bert_base_uncased | train | E1 | 2540 | 134.0 | 440.0 | 774.8 | 1590 | 512 | 82 | 3.2 |
| bert_base_uncased | calib | E0 | 449 | 21.0 | 47.0 | 60.5 | 73 | 512 | 0 | 0.0 |
| bert_base_uncased | calib | E1 | 449 | 124.0 | 395.2 | 742.2 | 1320 | 512 | 12 | 2.7 |
| bert_base_uncased | dev | E0 | 491 | 22.0 | 43.0 | 59.0 | 83 | 512 | 0 | 0.0 |
| bert_base_uncased | dev | E1 | 491 | 130.0 | 474.0 | 700.0 | 2713 | 512 | 21 | 4.3 |
| modernbert_base | train | E0 | 2540 | 22.0 | 46.0 | 66.0 | 98 | 4096 | 0 | 0.0 |
| modernbert_base | train | E1 | 2540 | 140.0 | 457.0 | 811.5 | 1625 | 4096 | 0 | 0.0 |
| modernbert_base | calib | E0 | 449 | 22.0 | 48.0 | 63.0 | 78 | 4096 | 0 | 0.0 |
| modernbert_base | calib | E1 | 449 | 129.0 | 413.8 | 770.0 | 1304 | 4096 | 0 | 0.0 |
| modernbert_base | dev | E0 | 491 | 23.0 | 42.0 | 58.0 | 85 | 4096 | 0 | 0.0 |
| modernbert_base | dev | E1 | 491 | 133.0 | 495.5 | 730.2 | 2836 | 4096 | 0 | 0.0 |

## Resumen de entrenamientos

| run_id | model_id | evidence_condition | best_epoch | best_calibration_macro_f1 | best_calibration_loss | dev_accuracy | dev_balanced_accuracy | dev_macro_f1 | dev_loss | n_predictions | duration_seconds | completed_at | checkpoint |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bert_base_uncased__E0 | bert_base_uncased | E0 | 4 | 0.390 | 1.130 | 0.536 | 0.358 | 0.362 | 1.093 | 491 | 50.040 | 2026-12-26T15:36:43.024660+00:00 | results/baselines/runs/bert_base_uncased__E0/best_model.pt |
| bert_base_uncased__E1 | bert_base_uncased | E1 | 5 | 0.613 | 0.776 | 0.654 | 0.558 | 0.554 | 0.850 | 491 | 132.170 | 2026-12-26T15:38:57.957081+00:00 | results/baselines/runs/bert_base_uncased__E1/best_model.pt |
| modernbert_base__E0 | modernbert_base | E0 | 2 | 0.392 | 1.101 | 0.540 | 0.385 | 0.385 | 1.090 | 491 | 90.040 | 2026-12-26T15:42:19.340869+00:00 | results/baselines/runs/modernbert_base__E0/best_model.pt |
| modernbert_base__E1 | modernbert_base | E1 | 3 | 0.570 | 0.752 | 0.668 | 0.474 | 0.491 | 0.836 | 491 | 408.960 | 2026-12-26T15:49:11.119348+00:00 | results/baselines/runs/modernbert_base__E1/best_model.pt |

### Historial por época

| run_id | epoch | train_loss | calibration_loss | calibration_macro_f1 | seconds | is_best |
| --- | --- | --- | --- | --- | --- | --- |
| bert_base_uncased__E0 | 1 | 1.375 | 1.216 | 0.327 | 10.210 | True |
| bert_base_uncased__E0 | 2 | 1.264 | 1.177 | 0.381 | 10.550 | True |
| bert_base_uncased__E0 | 3 | 1.073 | 1.071 | 0.353 | 9.800 | False |
| bert_base_uncased__E0 | 4 | 0.856 | 1.130 | 0.390 | 9.600 | True |
| bert_base_uncased__E0 | 5 | 0.684 | 1.120 | 0.386 | 9.460 | False |
| bert_base_uncased__E1 | 1 | 1.334 | 1.120 | 0.446 | 25.720 | True |
| bert_base_uncased__E1 | 2 | 1.027 | 0.836 | 0.605 | 25.960 | True |
| bert_base_uncased__E1 | 3 | 0.809 | 0.798 | 0.576 | 26.470 | False |
| bert_base_uncased__E1 | 4 | 0.580 | 0.778 | 0.606 | 26.220 | True |
| bert_base_uncased__E1 | 5 | 0.440 | 0.776 | 0.613 | 26.180 | True |
| modernbert_base__E0 | 1 | 1.393 | 1.209 | 0.317 | 21.830 | True |
| modernbert_base__E0 | 2 | 1.187 | 1.101 | 0.392 | 22.380 | True |
| modernbert_base__E0 | 3 | 0.733 | 1.163 | 0.377 | 22.300 | False |
| modernbert_base__E0 | 4 | 0.260 | 1.332 | 0.373 | 22.720 | False |
| modernbert_base__E1 | 1 | 1.291 | 1.025 | 0.528 | 78.830 | True |
| modernbert_base__E1 | 2 | 0.989 | 0.947 | 0.558 | 80.170 | True |
| modernbert_base__E1 | 3 | 0.744 | 0.752 | 0.570 | 82.710 | True |
| modernbert_base__E1 | 4 | 0.445 | 0.866 | 0.537 | 79.150 | False |
| modernbert_base__E1 | 5 | 0.222 | 0.879 | 0.555 | 80.340 | False |

## Rendimiento en dev

| model_id | evidence_condition | adaptation | n | accuracy | balanced_accuracy | macro_f1 | f1_A | f1_B | f1_C | f1_D |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bert_base_uncased | E0 | fine_tuned | 491 | 0.536 | 0.358 | 0.362 | 0.383 | 0.677 | 0.222 | 0.164 |
| bert_base_uncased | E1 | fine_tuned | 491 | 0.654 | 0.558 | 0.554 | 0.569 | 0.749 | 0.603 | 0.295 |
| majority | E0 | majority | 491 | 0.621 | 0.250 | 0.192 | 0.000 | 0.766 | 0.000 | 0.000 |
| majority | E1 | majority | 491 | 0.621 | 0.250 | 0.192 | 0.000 | 0.766 | 0.000 | 0.000 |
| modernbert_base | E0 | fine_tuned | 491 | 0.540 | 0.385 | 0.385 | 0.373 | 0.680 | 0.237 | 0.250 |
| modernbert_base | E1 | fine_tuned | 491 | 0.668 | 0.474 | 0.491 | 0.510 | 0.779 | 0.469 | 0.207 |

## Calibración en dev

| model_id | evidence_condition | adaptation | n | brier | ece | entropy | log_loss |
| --- | --- | --- | --- | --- | --- | --- | --- |
| bert_base_uncased | E0 | fine_tuned | 491 | 0.600 | 0.060 | 1.041 | 1.093 |
| bert_base_uncased | E1 | fine_tuned | 491 | 0.466 | 0.099 | 0.659 | 0.850 |
| majority | E0 | majority | 491 | 0.553 | 0.044 | 1.062 | 1.026 |
| majority | E1 | majority | 491 | 0.553 | 0.044 | 1.062 | 1.026 |
| modernbert_base | E0 | fine_tuned | 491 | 0.593 | 0.055 | 1.161 | 1.090 |
| modernbert_base | E1 | fine_tuned | 491 | 0.454 | 0.066 | 0.695 | 0.836 |

## Diagnóstico de truncado en E1

| model_id | evidence_condition | truncated | n | accuracy | balanced_accuracy | macro_f1 |
| --- | --- | --- | --- | --- | --- | --- |
| bert_base_uncased | E1 | False | 470 | 0.668 | 0.560 | 0.558 |
| bert_base_uncased | E1 | True | 21 | 0.333 | 0.391 | 0.275 |
| modernbert_base | E1 | False | 491 | 0.668 | 0.474 | 0.491 |

## Comparación con SLM en E0/E1

| source | model_id | adaptation | evidence_condition | n | accuracy | balanced_accuracy | macro_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | bert_base_uncased | fine_tuned | E0 | 491 | 0.536 | 0.358 | 0.362 |
| baseline | majority | majority | E0 | 491 | 0.621 | 0.250 | 0.192 |
| baseline | modernbert_base | fine_tuned | E0 | 491 | 0.540 | 0.385 | 0.385 |
| slm | granite_2b | few_shot | E0 | 491 | 0.077 | 0.250 | 0.036 |
| slm | granite_2b | zero_shot | E0 | 491 | 0.077 | 0.250 | 0.037 |
| slm | granite_8b | few_shot | E0 | 491 | 0.242 | 0.384 | 0.238 |
| slm | granite_8b | zero_shot | E0 | 491 | 0.185 | 0.320 | 0.201 |
| slm | mistral_3b | few_shot | E0 | 491 | 0.399 | 0.339 | 0.271 |
| slm | mistral_3b | zero_shot | E0 | 491 | 0.267 | 0.316 | 0.212 |
| slm | mistral_8b | few_shot | E0 | 491 | 0.141 | 0.298 | 0.138 |
| slm | mistral_8b | zero_shot | E0 | 491 | 0.259 | 0.328 | 0.209 |
| slm | qwen_2b | few_shot | E0 | 491 | 0.069 | 0.250 | 0.032 |
| slm | qwen_2b | zero_shot | E0 | 491 | 0.069 | 0.250 | 0.032 |
| slm | qwen_9b | few_shot | E0 | 491 | 0.120 | 0.292 | 0.108 |
| slm | qwen_9b | zero_shot | E0 | 491 | 0.171 | 0.316 | 0.156 |
| baseline | bert_base_uncased | fine_tuned | E1 | 491 | 0.654 | 0.558 | 0.554 |
| baseline | majority | majority | E1 | 491 | 0.621 | 0.250 | 0.192 |
| baseline | modernbert_base | fine_tuned | E1 | 491 | 0.668 | 0.474 | 0.491 |
| slm | granite_2b | few_shot | E1 | 491 | 0.248 | 0.325 | 0.157 |
| slm | granite_2b | zero_shot | E1 | 491 | 0.261 | 0.425 | 0.294 |
| slm | granite_8b | few_shot | E1 | 491 | 0.646 | 0.660 | 0.573 |
| slm | granite_8b | zero_shot | E1 | 491 | 0.707 | 0.571 | 0.498 |
| slm | mistral_3b | few_shot | E1 | 491 | 0.568 | 0.512 | 0.408 |
| slm | mistral_3b | zero_shot | E1 | 491 | 0.591 | 0.505 | 0.448 |
| slm | mistral_8b | few_shot | E1 | 491 | 0.432 | 0.567 | 0.411 |
| slm | mistral_8b | zero_shot | E1 | 491 | 0.633 | 0.584 | 0.510 |
| slm | qwen_2b | few_shot | E1 | 491 | 0.187 | 0.449 | 0.226 |
| slm | qwen_2b | zero_shot | E1 | 491 | 0.301 | 0.453 | 0.306 |
| slm | qwen_9b | few_shot | E1 | 491 | 0.682 | 0.672 | 0.575 |
| slm | qwen_9b | zero_shot | E1 | 491 | 0.690 | 0.611 | 0.520 |

Las matrices de confusión completas están en `confusion_dev.csv`.

## Limitaciones

- Una sola semilla: no se estima variabilidad de entrenamiento entre semillas.
- `bert-base-uncased` trunca una fracción pequeña de E1; el diagnóstico por
  truncado es descriptivo y no modifica la partición oficial.
- Los baselines son externos: no responden a las hipótesis H1-H10 ni entran en
  las 60 celdas del diseño factorial de los SLM.
- La comparación con SLM reutiliza los resultados ya existentes de E0/E1 y no
  los reentrena.
