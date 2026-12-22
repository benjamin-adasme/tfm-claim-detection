# Calibración post-hoc: temperature scaling

Resumen curado de la etapa de temperature scaling (`calib` → `dev`). Los
artefactos crudos se regeneran en `results/calibration/` y
`analysis/outputs/full/` (ignorados por git); este documento fija las cifras y
decisiones que deben citarse en la memoria.

## 1. Protocolo

- Se ajusta **un único escalar `T` por modelo** minimizando la NLL multiclase
  sobre `calib`.
- Para cada modelo se usan sus 10 celdas condición × adaptación (5 evidencias
  E0–E4 × zero/few-shot): 449 claims × 10 = **4 490 predicciones por modelo**;
  **26 940** en total. Se valida cobertura completa, recuentos balanceados y
  ausencia de claims compartidos entre `calib` y `dev`.
- El optimizador es *bounded Brent* sobre `log(T)`, con
  `T ∈ [0,01; 1000]` (`configs/calibration.yaml`) y 10 bins de ECE.
- Se aplica el mismo `T_m` a las 10 condiciones de cada modelo en `dev`
  (491 claims × 10 = **4 910 predicciones por modelo**; **29 460** en total),
  sin reajustar con datos de `dev`.
- `T > 0` hace el escalado monótono: `argmax`, accuracy, Macro-F1 y las
  predicciones son idénticas antes y después (`argmax_changes = 0` en todas las
  celdas). Solo cambian probabilidades, confianza, entropía y métricas de
  calibración.

## 2. Temperaturas estimadas

| Modelo | T | Condición del óptimo | NLL calib raw | NLL calib escalada |
|---|---:|---|---:|---:|
| `granite_2b` | 1000,00 | **Límite superior (`at_bound`)** | 3,191 | 1,387 |
| `granite_8b` | 4,85 | Óptimo interior | 1,964 | 1,314 |
| `mistral_3b` | 1,60 | Óptimo interior | 1,276 | 1,236 |
| `mistral_8b` | 11,74 | Óptimo interior | 1,941 | 1,380 |
| `qwen_2b` | 1000,00 | **Límite superior (`at_bound`)** | 2,591 | 1,387 |
| `qwen_9b` | 10,48 | Óptimo interior | 2,686 | 1,368 |

### Interpretación de `T = 1000` en `granite_2b` y `qwen_2b`

`T = 1000` **no es una temperatura óptima estimada**, sino el **valor alcanzado
en el límite superior predefinido** (`log_temperature_bounds`). Para estos dos
modelos la NLL en `calib` decrece monótonamente hacia `log(4) = 1,3863`
(probabilidad uniforme); ampliar el rango no produce un óptimo interior (con
`T = 1e6` la NLL ya es 1,386295). En `dev`, las probabilidades a `T = 1000`
son prácticamente uniformes: confianza media 0,2506 (`granite_2b`) y 0,2504
(`qwen_2b`), con desviación máxima de 0,25 inferior a 0,002. El resultado debe
leerse como **saturación hacia uniforme**: en `calib` estos modelos no aportan
información utilizable y la corrección elimina la sobreconfianza.

## 3. Resultados en `dev` antes y después

Métricas principales por modelo (probabilidades raw → calibradas):

| Modelo | NLL raw | NLL cal | Brier raw | Brier cal | ECE raw | ECE cal | Confianza media raw → cal |
|---|---:|---:|---:|---:|---:|---:|---|
| `granite_2b` | 3,103 | 1,387 | 1,255 | 0,750 | 0,551 | 0,093 | 0,709 → 0,251 |
| `granite_8b` | 1,872 | 1,296 | 0,849 | 0,691 | 0,316 | 0,082 | 0,717 → 0,382 |
| `mistral_3b` | 1,243 | 1,219 | 0,681 | 0,668 | 0,081 | 0,027 | 0,527 → 0,432 |
| `mistral_8b` | 1,882 | 1,377 | 0,932 | 0,745 | 0,331 | 0,058 | 0,617 → 0,284 |
| `qwen_2b` | 2,546 | 1,387 | 1,204 | 0,750 | 0,523 | 0,119 | 0,654 → 0,250 |
| `qwen_9b` | 2,674 | 1,374 | 1,102 | 0,744 | 0,487 | 0,022 | 0,824 → 0,322 |

- La calibración global mejora en los 6 modelos: NLL, Brier y ECE bajan, y la
  confianza media deja de ser extrema.
- `mistral_3b` es el caso de mejora más pequeña (ya partía de ECE 0,081 y
  NLL 1,243); el sobreajuste de confianza era menor.
- Accuracy, Macro-F1 y predicciones **no cambian** en ninguna condición
  (`argmax_changes = 0`); la mejora es exclusivamente probabilística.
- Entropía y confianza pasan a ser comparables entre modelos y condiciones.

## 4. Limitaciones observadas

### 4.1 Un `T` global por modelo degrada algunas condiciones

El ajuste por modelo sobre las 10 condiciones **mejora la NLL en 46 de las 60
condiciones** (76,7 %) y la empeora en 14. Por modelo:

| Modelo | Condiciones con NLL mejorada |
|---|---:|
| `granite_2b` | 10/10 |
| `granite_8b` | 8/10 |
| `mistral_3b` | 4/10 |
| `mistral_8b` | 8/10 |
| `qwen_2b` | 10/10 |
| `qwen_9b` | 6/10 |

Los mayores empeoramientos están en condiciones E1 donde el modelo ya estaba
poco sobreconfiado y el `T` global lo sobre-suaviza:

| Modelo | Condición | Adaptación | NLL raw | NLL cal | ΔNLL |
|---|---|---|---:|---:|---:|
| `qwen_9b` | E1 | few-shot | 0,832 | 1,213 | +0,381 |
| `mistral_8b` | E1 | zero-shot | 0,915 | 1,280 | +0,365 |
| `qwen_9b` | E1 | zero-shot | 0,874 | 1,224 | +0,350 |
| `granite_8b` | E1 | zero-shot | 0,856 | 0,951 | +0,095 |

Por tanto, la conclusión correcta es que **temperature scaling mejora la
calibración global en `dev`, con heterogeneidad por condición**, no que mejore
uniformemente todas las celdas. Un `T` por condición sería una alternativa
futura, pero no forma parte de este protocolo preespecificado.

### 4.2 Persiste el sesgo direccional por clase

La brecha media absoluta por clase (`prevalencia − probabilidad media`) baja de
0,256 a 0,181, pero no desaparece. Tras el escalado:

- `Refuted` (B) sigue infravalorada en todos los modelos (brecha 0,30–0,38).
- `Not Enough Evidence` (C) sigue sobrevalorada (brecha hasta −0,23 en
  `qwen_9b`).

Temperature scaling es un reescalado global y no corrige sesgos específicos de
clase; eso requeriría vector scaling, Dirichlet calibration o correcciones de
prior fuera de alcance.

### 4.3 Sin incertidumbre bootstrap

No se calcularon intervalos de confianza para `T_m` ni para las diferencias de
métricas antes/después. La etapa se cierra como ejercicio descriptivo de
calibración post-hoc con sus limitaciones documentadas; no se incluye bootstrap
agregado por claim/cluster en este alcance.

## 5. Artefactos

- Crudos (`results/calibration/`): `tables/*.csv` (temperaturas, evaluación por
  modelo/condición/clase, bins de fiabilidad), `dev_predictions_calibrated.parquet`
  y `calibration_manifest.json` con hashes y validaciones.
- Integración R (`analysis/outputs/full/`): tablas `08_calibration_*` y figuras
  `08_fig_01_temperatures.png`, `08_fig_02_reliability_before_after.png`,
  `08_fig_03_nll_delta_by_condition.png`,
  `08_fig_04_class_gaps_before_after.png`; manifiesto en
  `logs/08_calibration_manifest.json`.
- Curated: `reports/calibration/temperatures.csv`,
  `summary_dev_before_after.csv`, `summary_dev_by_condition.csv`.

## 6. Reproducción

```bash
# 1. Inferencia de calibración (26 940 predicciones; una vez)
./scripts/run_full.sh --out-dir results/calib \
  --session tfm-calib \
  --prompts data/experiments/calib/prompts.parquet

# 2. Ajuste en calib y evaluación en dev
uv run tfm-claim-detection calibrate \
  --calib-results results/calib/experiments_results.jsonl \
  --dev-results results/full/experiments_results.jsonl \
  --out-dir results/calibration

# 3. Tablas y figuras en R (run full)
cd analysis && TFM_RUN_ID=full Rscript scripts/run_calibration.R
```
