# Estado del proyecto y principales resultados

**TFM — Verificación de claims con SLMs sobre AVeriTeC**  
Última actualización: 23 de diciembre de 2026

Documento de síntesis para dar cuenta de cómo el diseño metodológico se tradujo en un framework ejecutable y qué resultados produce. No reemplaza el detalle de [`diseno-metodologico.md`](diseno-metodologico.md) ni de [`pipeline.md`](pipeline.md); los resume y los conecta con la evidencia empírica disponible. Esta versión incorpora los avances del 21–23 de diciembre: extracción de features de claim/evidencia gold, implementación y evaluación de temperature scaling (`calib` → `dev`) y plan de análisis exploratorio con features de claim.

> **Cifras de referencia:** run principal `full` (60 condiciones, 29.460 predicciones), run de robustez `robustness` (48 condiciones, 23.568 predicciones) y run de calibración `calib` (60 condiciones, 26.940 predicciones). Análisis estadístico principal generado el 13-12-2026 con bootstrap de 5.000 réplicas por cluster. Temperature scaling quedó ejecutado y evaluado en `dev` (§2.6 y §4.5); no se calculó incertidumbre bootstrap para las temperaturas.

---

## 1. Diseño metodológico implementado

### 1.1 Pregunta y alcance

El proyecto estudia cómo los modelos de lenguaje pequeños (SLM) predicen la veracidad de un claim cuando se les proporciona evidencia, y cómo esa predicción varía por **tipo de evidencia, escala, familia, prompting y perturbaciones**. Se mantiene fijo el escenario AVeriTeC y se descarta explícitamente la recuperación de evidencia y la detección de claims: el foco es la clasificación en las cuatro etiquetas canónicas.

| Código | Etiqueta |
|---|---|
| A | Supported |
| B | Refuted |
| C | Not Enough Evidence |
| D | Conflicting Evidence/Cherrypicking |

### 1.2 Del diseño al framework

| Dimensión | Diseño metodológico | Implementación |
|---|---|---|
| Unidad de análisis | Claim como unidad; dependencia por claims duplicados y near-duplicates | `claim_id` como unidad y `cluster_id` para remuestreo/modelo mixto |
| Datos | Re-partir train+dev; descartar test sin anotar | Train 2.540 / calib 449 / dev 491, con deduplicación exacta y limpieza de solapamientos |
| Condiciones de evidencia | E0–E4 | Implementadas las cinco, con evidencia construida y trazabilidad de donantes |
| Modelos | 3 familias × 2 escalas | 6 SLM: Qwen 2B/9B, Ministral 3B/8B, Granite 2B/8B |
| Prompting | Zero-shot y few-shot; 1 ejemplo por clase | Sistema común + 4 ejemplos fijos balanceados; variante de instrucción para E0/E2 |
| Robustez | Orden y cantidad de evidencia | 2 perturbaciones de orden + 2 de cantidad sobre E1 = 48 condiciones |
| Salida del modelo | Etiqueta estructurada y determinista | Primer token restringido a A–D; probabilidades desde logits del primer token |
| Métricas | Macro-F1 principal; F1 por clase, calibración y estabilidad | Implementadas en Python y replicadas/extensionadas en R |

### 1.3 Particiones y control de duplicados

AVeriTeC solo tiene train y dev completamente anotados, por lo que el test original queda fuera. La preparación:

- normaliza los claims para detectar duplicados exactos;
- elimina duplicados internos y claims de train que aparecen en dev;
- estratifica train+dev en **train (85 %)** y **calib (15 %)** con semilla 42;
- conserva **dev (491 claims)** como conjunto de evaluación.

El resultado son 2.540 claims de train, 449 de calib y 491 de dev. Sobre dev se construyó además un índice de **near-duplicates** con embeddings (`all-mpnet-base-v2`, similitud coseno ≥ 0,95), que agrupa los 491 claims en 479 clusters. Ese `cluster_id` se usa para excluir donantes en E3/E4 y para el bootstrap y el modelo mixto.

### 1.4 Condiciones experimentales

| Código | Condición | Entrada | Propósito |
|---|---|---|---|
| E0 | Sin evidencia | Claim | Línea base de conocimiento paramétrico |
| E1 | Evidencia gold | Claim + QA completo | Condición de referencia |
| E2 | Evidencia gold sin respuestas | Claim + preguntas | Efecto de la estructura QA |
| E3 | Evidencia irrelevante | Claim + QA de otro claim | Dependencia de evidencia pertinente |
| E4 | Gold + irrelevante | Claim + QA gold + QA irrelevante | Interferencia |

La evidencia irrelevante se selecciona con una semilla estable por claim: se excluyen el claim objetivo, sus duplicados exactos y sus near-duplicates; se muestrean claims donantes y se toman pares QA hasta igualar la cantidad de evidencia relevante (E3) o hasta el 50 % de ella (E4). Esto hace que E3/E4 sean comparables en volumen con E1.

### 1.5 Modelos

| Familia | Escala | Modelo | Parámetros |
|---|---|---|---|
| IBM | small | `granite-3.3-2b-instruct` | 2B |
| IBM | large | `granite-3.3-8b-instruct` | 8B |
| Mistral | small | `Ministral-3-3B-Instruct-2512` | 3B |
| Mistral | large | `Ministral-3-8B-Instruct-2512` | 8B |
| Qwen | small | `Qwen3.5-2B` | 2B |
| Qwen | large | `Qwen3.5-9B` | 9B |

Todos se ejecutan en `bfloat16`, con `do_sample=false`, temperatura 0 y el modo *thinking* desactivado cuando está disponible. La escala se usa como eje de comparación, no como explicación única: familia y arquitectura también varían.

### 1.6 Prompting y robustez

- **Zero-shot:** instrucción de sistema con definiciones A–D, reglas de clasificación y claim + evidencia.
- **Few-shot:** los mismos elementos más 4 ejemplos etiquetados, uno por clase.
- **Salida:** se pide una única letra A–D como primer token; se prohíbe razonamiento explícito en la respuesta.
- **E0/E2:** el system prompt se flexibiliza para no empujar al modelo hacia C por la mera ausencia de evidencia; se le permite usar conocimiento general.
- **Robustez:** sobre E1 se perturban (i) el orden de los pares QA (original, inverso, aleatorio) y (ii) la cantidad (100 %, 50 %, 25 %), con semilla fija.

### 1.7 Métricas e hipótesis

La métrica principal es **Macro-F1**, por el desbalance de clases. Se reportan además accuracy, balanced accuracy, precision/recall/F1 por clase, matrices de confusión, distribución de etiquetas predichas, Brier multiclase, log-loss, ECE, entropía predictiva y métricas de estabilidad. El diseño operacionaliza diez hipótesis (H1–H10) que cubren efectos de evidencia, prompting, familia, escala, orden, cantidad y calibración.

---

## 2. Implementación técnica

### 2.1 Arquitectura

El proyecto se organiza en dos piezas independientes y reproducibles:

- **Python** (`src/tfm_claim_detection/`): preparación de datos, extracción de features de claim, construcción de experimentos, prompts, inferencia, evaluación, export analítico y calibración post-hoc. Configuración centralizada en `configs/*.yaml` y CLI con subcomandos.
- **R** (`analysis/`): proyecto anclado con `renv`, que consume las tablas exportadas y produce descriptivas, bootstrap, modelos mixtos, robustez, figuras y el informe `07_report.md`.

La separación evita mezclar la lógica de generación con la de inferencia estadística y permite reejecutar el análisis sin repetir la inferencia.

### 2.2 Pipeline

| Etapa | Comando / módulo | Decisión principal | Salida |
|---|---|---|---|
| 1. Datos | `data/prepare.py` | Dedup exacta, limpieza y split estratificado 85/15 | `data/processed/{train,calib,dev}.json` + `manifest.json` |
| 2. Features de claim | `scripts/build_claim_features.py`, `data/claim_features.py` | Separar `claim_only` de `evidence_gold`; join por `orig_index`; esquema v1 | `data/features/<split>_{claim_only,evidence_gold}.parquet` + manifiesto |
| 3. Near-duplicates | `experiments/near_duplicates.py` | Embeddings MPNet, coseno ≥ 0,95, union-find | `near_duplicates_dev.json` |
| 4. Few-shot | `prompts/examples.py` | 4 ejemplos fijos, 1 por clase, semilla 42 | `few_shot_examples.{json,txt}` |
| 5. Instancias y evidencia | `experiments/instances.py`, `evidence.py`, `irrelevant_qa.py` | E0–E4 con evidencia trazable; donantes sembrados por claim | `experiment_instances.parquet`, `constructed_evidence.json` |
| 6. Prompts | `prompts/composer.py` | Plantilla común; variante para E0/E2; formato chat del tokenizer | `prompts.parquet`, `prompts_robustness.parquet` |
| 7. Inferencia | `scripts/run_experiments.py` | Primer token restringido a A–D; JSONL incremental y reanudable | `results/<run>/experiments_results.jsonl` |
| 8. Evaluación | `experiments/evaluation.py` | Métricas por condición y modelo; matrices y calibración | `summary_*.csv` |
| 9. Export | `experiments/export.py` | Proyección plana y tipada para R | `predictions.csv`, `claims.csv`, `clusters.csv` |
| 10. Temperature scaling | `experiments/temperature_scaling.py`, `scripts/calibrate_temperature.py` | Un `T` por modelo ajustado en calib y evaluado en dev | `results/calibration/` |
| 11. Análisis | `analysis/scripts/run_all.sh` | Bootstrap, mixtos, robustez, figuras e informe | `analysis/outputs/<run>/` |

### 2.3 Decisiones técnicas relevantes

- **Evidencia gold, no recuperada.** Se aísla el efecto de la evidencia eliminando la recuperación; el costo es que los resultados no describen un pipeline completo de fact-checking.
- **E3/E4 con donantes controlados.** La evidencia irrelevante no es aleatoria pura: se controla el número de pares QA y se evitan duplicados/near-duplicates del claim objetivo. Así la comparación E1 vs. E3/E4 no se confunde con cambios de longitud.
- **Etiqueta por primer token.** En lugar de depender del parseo de texto libre, se restringe el primer token a A–D y se calculan probabilidades con los logits de esas cuatro alternativas. El parser textual queda como respaldo. Esto entrega una distribución predictiva comparable entre modelos.
- **Determinismo.** Temperatura 0, sin muestreo y semilla global 42. La contrapartida es que no se estima variabilidad entre semillas de generación; la incertidumbre se estima por bootstrap sobre claims/clusters.
- **Trazabilidad.** Cada run debía dejar `run_manifest.json` con commit, configs, hashes y versiones; el runner es reanudable por `experiment_id`. El run de robustez conserva su manifiesto; **el run principal no lo conserva actualmente** (limitación de reproducibilidad a subsanar).
- **Desviaciones respecto al diseño:** dev quedó en 491 claims (no 500) tras la deduplicación; no se aplicó el tope orientativo de ~10 pares QA (se usa toda la evidencia disponible); el temperature scaling está implementado, ejecutado y evaluado en dev (§2.6 y §4.5), pero no se calculó su incertidumbre bootstrap; los baselines (etiqueta mayoritaria y BERT fine-tuned) aún no existen.
- **Features con separación por procedencia (§2.5).** Las features del claim se guardan aparte de las derivadas de la evidencia gold para evitar fugas de información en E0/E2.

### 2.4 Calidad y reproducibilidad

- **97 tests** unitarios pasan, incluidos 11 de features de claim y 16 de temperature scaling; `ruff`, `pre-commit` y CI configurados.
- Semilla global 42, hashes de entradas y manifiestos de análisis.
- `renv.lock` fija el entorno R.
- Los artefactos crudos (`data/`, `results/`, `analysis/outputs/`) no se versionan; los resúmenes curados de `reports/` sí.

### 2.5 Features de claim y evidencia gold (implementado)

Disponible desde el commit `12fc702` (21-12-2026). El comando `uv run tfm-claim-detection build-claim-features --split dev` ejecuta `scripts/build_claim_features.py` y escribe dos tablas separadas por procedencia:

| Archivo | Filas × columnas | Contenido |
|---|---:|---|
| `data/features/dev_claim_only.parquet` | 491 × 58 | Texto y longitud del claim, cifras/fechas por regex, spaCy (POS, NER, profundidad sintáctica, distancia de dependencias), metadatos (fecha, speaker, fuente, localización), `claim_types`, `fact_checking_strategies`, `required_reannotation` y `label` |
| `data/features/dev_evidence_gold.parquet` | 491 × 26 | Features `qa_*_gold`: número de preguntas/respuestas, cobertura, longitudes, URLs únicas, tipos de respuesta y medios de fuente |
| `data/features/dev_claim_features_manifest.json` | — | Hash de entradas/salidas, esquema v1, versión de spaCy (`en_core_web_sm`), git/entorno y validaciones |

El join con `data/raw` se hace por `orig_index` (verificando claim normalizado y etiqueta): 491/491 claims enlazados, 1.376 respuestas con fuente recuperadas. Por ahora solo existe el split `dev`, que coincide exactamente con la población del run principal.

**Reglas de uso acordadas:** `claim_only` es la fuente principal de características; `evidence_gold` no debe usarse como predictor en E0/E2 (ni mezclarse en los modelos con todas las condiciones) y solo se admite como variable suplementaria en FAMD o sensibilidad restringida a E1/E4; `label` es el objetivo y no un predictor operativo; `required_reannotation` queda fuera de los predictores principales; la unidad independiente es el claim/cluster (~491), no la predicción (29.460). La extracción está cubierta por `tests/test_claim_features.py` (11 tests).

### 2.6 Temperature scaling (implementado y ejecutado)

Se implementó calibración post-hoc de las probabilidades de clase sin cambiar las predicciones:

- **Protocolo** (`configs/calibration.yaml`): se ajusta un único escalar `T` por modelo minimizando la NLL multiclase sobre `calib`, usando las 449 claims y las 10 celdas condición × adaptación de cada modelo (4.490 predicciones por modelo; 26.940 en total), con `log(T)` acotado a `T ∈ [0,01; 1000]`, optimizador *bounded Brent* y 10 bins de ECE. Se evalúa en `dev` sin reajustar.
- **Implementación**: `src/tfm_claim_detection/experiments/temperature_scaling.py`, `scripts/calibrate_temperature.py` y comando CLI `calibrate`; 16 tests en `tests/test_temperature_scaling.py`. Valida que calib y dev no compartan claims, cobertura completa del diseño (6 modelos × 5 condiciones × 2 adaptaciones) y que el `argmax` no cambie (al ser `T > 0`, el escalado es monótono).
- **Salidas generadas**: `results/calibration/tables/{temperatures,dev_calibration_by_model,dev_calibration_by_condition,dev_calibration_by_class,dev_reliability_bins}.csv`, `dev_predictions_calibrated.parquet` y `calibration_manifest.json` con hashes, git, entorno y validaciones. El detalle curado está en [`reports/calibration/CALIBRATION_REPORT.md`](../reports/calibration/CALIBRATION_REPORT.md).
- **Estado:** `results/calib` completó 26.940/26.940 predicciones válidas (0 errores) y `calibrate` generó la evaluación completa en `dev`, con 0 cambios de `argmax`. La integración en R (`analysis/R/08_calibration.R`) produce tablas `08_calibration_*` y cuatro figuras.
- **Frontera en dos modelos:** `granite_2b` y `qwen_2b` alcanzan el límite superior `T = 1000` (`at_bound = true`). No es un óptimo finito: la NLL en `calib` decrece monótonamente hacia `log(4)` y se documenta como **saturación hacia probabilidad uniforme**. No se amplió el rango porque el óptimo es asintótico.
- **Configuración alineada:** `configs/inference.yaml` corrige `scoring.method` a `first_token_class_logits`, que es el mecanismo realmente usado.

---

## 3. Artefactos obtenidos

### 3.1 Volumen de evidencia empírica

| Run | Condiciones | Predicciones | Válidas | Errores |
|---|---:|---:|---:|---:|
| Piloto (10 claims/clase) | 60 | 2.400 | 2.400 (100 %) | 0 |
| Principal (`full`) | 60 | 29.460 | 29.460 (100 %) | 0 |
| Robustez (`robustness`) | 48 | 23.568 | 23.568 (100 %) | 0 |
| Calibración (`calib`) | 60 | 26.940 | 26.940 (100 %) | 0 |

El run de calibración (`results/calib`) completó las 449 claims × 60 celdas = **26.940 predicciones válidas**, sin errores.

### 3.2 Artefactos por etapa

| Etapa | Artefactos principales |
|---|---|
| Datos | `data/processed/{train,calib,dev}.json`, `manifest.json` (hashes, conteos, distribución, stats de limpieza) |
| Features de claim | `data/features/dev_claim_only.parquet` (491 × 58), `dev_evidence_gold.parquet` (491 × 26), `dev_claim_features_manifest.json` (hashes, esquema v1, validación del join) |
| Diseño experimental | `experiment_instances.parquet`, `experiment_robustness_instances.parquet`, `constructed_evidence*.json`, `near_duplicates_dev.json` |
| Prompts | `prompts.parquet`, `prompts_robustness.parquet`, `few_shot_examples.{json,txt}` |
| Inferencia | `results/full/experiments_results.jsonl`, `results/robustness/experiments_results.jsonl`, `experiments_errors.json` |
| Calibración | `results/calib/experiments_results.jsonl` (26.940 válidas), `run_manifest.json`; `results/calibration/tables/*.csv`, `dev_predictions_calibrated.parquet`, `calibration_manifest.json` (§2.6) |
| Export analítico | `results/{full,robustness}/analysis/{predictions,claims,clusters}.csv`, `analysis_manifest.json` |
| Análisis R (full) | 30+ tablas `02_*`–`07_*`, tablas `08_calibration_*`, 14 figuras PNG (4 de calibración), `07_report.md` |
| Análisis R (robustez) | Tablas `05_*`/`07_*`, 15 figuras PNG, `07_report.md` |
| Informes curados | `reports/pilot_10pc/PILOT_REPORT.md`, `reports/analysis/B1_4_B1_8_resumen.md`, `reports/calibration/CALIBRATION_REPORT.md` |
| Código | Paquete instalable, CLI, configs YAML, tests y CI |

Las figuras cubren distribución de etiquetas, heatmap y perfil de Macro-F1, F1 por clase, matrices de confusión, fiabilidad/calibración, intervalos bootstrap, distribución de etiquetas predichas, estabilidad, degradación, transiciones y sensibilidad a `n_qa`, además de cuatro figuras de temperature scaling (`08_fig_01`–`08_fig_04`). Los artefactos previstos para los bloques exploratorios (tablas exploratorias y `12_claim_report.md`) todavía no existen; se detallan en §5.

---

## 4. Análisis estadístico y principales resultados

### 4.1 Estrategia

El análisis combina tres aproximaciones para que las conclusiones no dependan de una sola técnica:

1. **Descriptivas y métricas por celda** (modelo × evidencia × adaptación), incluyendo calibración y distribución de etiquetas.
2. **Bootstrap pareado por cluster** (`B = 5.000`, IC percentiles al 95 %), que preserva el emparejamiento entre condiciones y la dependencia entre claims del mismo cluster. Es la base de los contrastes de Macro-F1.
3. **Regresión logística de efectos mixtos** (`glmer` binomial, intercepto aleatorio por `cluster_id`) sobre el acierto por observación, con efectos de evidencia, adaptación, familia, escala e interacciones. El ICC ajustado es **0,251**: una parte relevante de la variación se explica por el claim.

La multiplicidad se controla con Holm dentro de cada familia de contrastes y con un Holm global sobre los contrastes confirmatorios; H6/H7, de carácter exploratorio, se ajustan con Benjamini–Hochberg. H3 se evalúa con TOST (margen principal ±0,05).

### 4.2 Rendimiento global

Al agrupar todas las predicciones, el run principal obtiene **Macro-F1 = 0,277**, accuracy = 0,294 y balanced accuracy = 0,380. El promedio simple de las 60 celdas es 0,239; en ambos casos el agregado esconde una fuerte variación por condición:

| Condición | Macro-F1 medio | Mejor celda (modelo, adaptación) |
|---|---:|---|
| E0 | 0,139 | Mistral-3B few-shot (0,271) |
| E1 | **0,411** | Qwen-9B few-shot (0,575) |
| E2 | 0,225 | Mistral-3B zero-shot (0,367) |
| E3 | **0,090** | Mistral-3B few-shot (0,248) |
| E4 | 0,330 | Granite-8B few-shot (0,501) |

E1 es la mejor condición y E3 la peor, incluso por debajo de E0: la evidencia irrelevante no es neutra, induce error. E4 recupera buena parte del rendimiento de E1, lo que sugiere que la evidencia gold “protege” parcialmente frente a la interferencia.

Macro-F1 en E1 por modelo (few-shot / zero-shot):

| Modelo | Few-shot | Zero-shot |
|---|---:|---:|
| Granite-2B | 0,157 | 0,294 |
| Granite-8B | 0,573 | 0,498 |
| Ministral-3B | 0,408 | 0,448 |
| Ministral-8B | 0,411 | 0,510 |
| Qwen-2B | 0,226 | 0,306 |
| Qwen-9B | **0,575** | 0,520 |

El patrón no es monotónico: los 8B suelen superar a los pequeños, pero Ministral-8B apenas mejora a Ministral-3B en Macro-F1 (0,411 vs. 0,408 en few-shot; 0,510 vs. 0,448 en zero-shot) y en el modelo mixto el efecto de escala resulta negativo en accuracy (−0,058). Además, few-shot no siempre ayuda: Ministral-3B y Ministral-8B rinden más en zero-shot.

### 4.3 Contraste de hipótesis

| H | Contraste | Estimación [IC 95 %] | Lectura |
|---|---|---|---|
| H1 | E1 − E2 (Macro-F1) | +0,185 [0,162; 0,207] | **Soportada**: las respuestas importan |
| H2 | E1 − E3 (Macro-F1) | +0,320 [0,297; 0,342] | **Soportada**: la pertinencia es el factor dominante |
| H3 | E1 − E4 (TOST ±0,05) | +0,080 [0,066; 0,095] | **No equivalencia**: E4 degrada; solo sería equivalente con margen ≥0,10 (bootstrap) o ≥0,125 (mixto) |
| H4 | Few-shot − zero-shot en E1 | −0,038 [−0,056; −0,020] | **Rechazada en agregado**: few-shot no mejora de media; hay heterogeneidad por modelo |
| H5 | Diferencias entre familias en E1 | IBM−Mistral (grande) +0,075; Mistral−Qwen (pequeño) +0,161; IBM−Mistral (pequeño) −0,202 | **Soportada**: hay diferencias, no un orden único |
| H6 | Orden inverso/aleatorio vs. original | ΔF1 −0,001 [−0,012; 0,012] / −0,003 [−0,013; 0,008] | **Soportada**: sin cambio sistemático de rendimiento; estabilidad 0,814 / 0,836 |
| H7 | Cantidad 50 % / 25 % vs. 100 % | ΔF1 −0,057 [−0,074; −0,039] / −0,070 [−0,089; −0,051] | **Parcial**: degrada el rendimiento, pero **no** aumenta la entropía de forma significativa |
| H8 | Escala grande − pequeña en E1 | +0,208 [0,183; 0,232] | **Soportada** en promedio; el efecto no es homogéneo (en Mistral la accuracy no mejora: −0,058) |
| H9 | Interacción familia × escala | IBM−Mistral +0,138; Mistral−Qwen −0,124; IBM−Qwen ≈0 | **Soportada**: el efecto de escala depende de la familia |
| H10 | Interacción escala × evidencia (DID) | +0,068 [0,053; 0,083] | **Soportada**: la escala modera el efecto de la evidencia |

Las estimaciones son diferencias de Macro-F1 del bootstrap pareado, salvo la excepción de Mistral en H8, que proviene del modelo mixto (diferencia de probabilidad de acierto). El modelo mixto coincide en la dirección de los efectos principales y añade los tests globales de familia, escala e interacciones.

### 4.4 Modelo mixto

El modelo primario converge sin singularidad, con sobredispersión de Pearson 0,93 y VIF aceptable en efectos principales. Los coeficientes más informativos (odds ratios):

- **E3 vs. E1: OR = 0,113**; **E0 vs. E1: OR = 0,185**; **E2 vs. E1: OR = 0,544**. La probabilidad de acierto cae drásticamente cuando la evidencia es irrelevante o ausente.
- **Escala grande vs. pequeña: OR = 13,1**, pero con interacción familia × escala muy fuerte (`mistral:large` OR = 0,073). El efecto de escala no es transferible entre familias.
- La interacción evidencia × escala es significativa: la ventaja de los modelos grandes se amplifica cuando hay evidencia gold.

### 4.5 Calibración y errores

| Modelo | ECE | Brier |
|---|---:|---:|
| Ministral-3B | **0,081** | 0,681 |
| Granite-8B | 0,316 | 0,849 |
| Ministral-8B | 0,331 | 0,932 |
| Qwen-9B | 0,487 | 1,102 |
| Qwen-2B | 0,523 | 1,204 |
| Granite-2B | 0,551 | 1,255 |

La calibración es en general pobre: el ECE va de 0,081 a 0,551 y el Brier de 0,68 a 1,26. La confianza apenas distingue aciertos de errores; en Qwen-2B y Qwen-9B los errores reciben incluso más confianza media que los aciertos (0,654 vs. 0,652; 0,831 vs. 0,812), y en Qwen-9B el 66 % de los errores son de alta confianza. Ministral-3B es la excepción, con un ECE muy por debajo del resto.

Los errores también se concentran por clase: los modelos pequeños casi no predicen B (recall de B: 0,018 en Granite-2B y 0,030 en Qwen-2B) y Qwen-9B casi no predice D (recall 0,063). Ministral-8B sobrepredice C (62 % de sus predicciones). El colapso hacia C no es un rasgo de todos los modelos, sino de configuraciones específicas.

Estos valores corresponden a las probabilidades raw del run `full`. La corrección post-hoc mediante temperature scaling (§2.6) se ajustó en `calib` y se evaluó sin reajuste en `dev`:

| Modelo | T | NLL raw → cal | Brier raw → cal | ECE raw → cal | Confianza media raw → cal |
|---|---:|---|---|---|---|
| Granite-2B | 1000,00* | 3,103 → 1,387 | 1,255 → 0,750 | 0,551 → 0,093 | 0,709 → 0,251 |
| Granite-8B | 4,85 | 1,872 → 1,296 | 0,849 → 0,691 | 0,316 → 0,082 | 0,717 → 0,382 |
| Mistral-3B | 1,60 | 1,243 → 1,219 | 0,681 → 0,668 | 0,081 → 0,027 | 0,527 → 0,432 |
| Mistral-8B | 11,74 | 1,882 → 1,377 | 0,932 → 0,745 | 0,331 → 0,058 | 0,617 → 0,284 |
| Qwen-2B | 1000,00* | 2,546 → 1,387 | 1,204 → 0,750 | 0,523 → 0,119 | 0,654 → 0,250 |
| Qwen-9B | 10,48 | 2,674 → 1,374 | 1,102 → 0,744 | 0,487 → 0,022 | 0,824 → 0,322 |

\* `T = 1000` es el límite superior del optimizador (`at_bound = true`), no un óptimo finito: para `granite_2b` y `qwen_2b` la NLL en `calib` decrece monótonamente hacia `log(4)` y la solución representa saturación hacia probabilidad uniforme (confianza ≈ 0,25).

- **Mejora global de calibración en los 6 modelos**, sin cambiar ninguna predicción (`argmax_changes = 0`; accuracy y Macro-F1 idénticas). La mejora es menor en Mistral-3B, que ya era el modelo mejor calibrado.
- **Heterogeneidad por condición:** la NLL mejora en **46 de las 60 condiciones** (76,7 %) y empeora en 14. Los casos más claros son E1 en `qwen_9b` few-shot (NLL 0,832 → 1,213) y zero-shot (0,874 → 1,224), y `mistral_8b` E1 zero-shot (0,915 → 1,280): el `T` global por modelo sobre-suaviza condiciones que ya estaban razonablemente calibradas.
- **Sesgo residual por clase:** la brecha media absoluta por clase baja de 0,256 a 0,181, pero `Refuted` sigue infravalorada (brecha 0,30–0,38) y `Not Enough Evidence` sobrevalorada. Temperature scaling es un reescalado global y no corrige sesgos específicos de clase.
- **Alcance:** no se calcularon intervalos de confianza bootstrap para `T` ni para las diferencias antes/después; la etapa se cierra como ejercicio descriptivo con esta limitación. El detalle completo y las figuras están en [`reports/calibration/CALIBRATION_REPORT.md`](../reports/calibration/CALIBRATION_REPORT.md).

### 4.6 Robustez

| Perturbación | Estabilidad de etiqueta | Δ Macro-F1 | % ambos correctos |
|---|---:|---:|---:|
| Orden inverso | 0,814 | −0,001 | 0,433 |
| Orden aleatorio | 0,836 | −0,003 | 0,440 |
| Cantidad 50 % | 0,741 | −0,057 | 0,380 |
| Cantidad 25 % | 0,697 | −0,070 | 0,357 |

- **El orden no cambia el rendimiento de forma sistemática**, pero sí la etiqueta en ~16–19 % de los casos. La estabilidad es alta pero no total.
- **La cantidad sí degrada**: con 50 % de evidencia se pierden ~5,7 puntos de Macro-F1; con 25 %, ~7,0. En el caso del 25 %, la caída persiste e incluso se acentúa en claims con más evidencia original (−0,058 con `n_qa ≥ 3` y −0,100 con `n_qa ≥ 4`).
- **La incertidumbre no acompaña a la degradación**: los cambios de entropía por cantidad no son significativos. El modelo se equivoca más sin “sentirse” menos seguro, lo que refuerza el problema de calibración.

### 4.7 Lectura de conjunto

1. **La evidencia pertinente es el factor más importante** (H1, H2, H10): pasar de evidencia irrelevante a gold es el mayor salto observado. La evidencia irrelevante es peor que no tener evidencia.
2. **La escala ayuda, pero no de forma universal** (H8, H9): el promedio favorece a los 8B, con excepciones claras como Ministral. La familia modera el efecto.
3. **Few-shot no es una mejora general** (H4): funciona en algunos modelos (Qwen-9B, Granite-8B) y perjudica en otros; el promedio es negativo. Debe tratarse como una decisión condicionada al modelo.
4. **El orden es una perturbación menor; la cantidad es una perturbación real** (H6, H7): la primera afecta la etiqueta sin degradar el agregado; la segunda degrada rendimiento sin aumentar la entropía.
5. **La calibración es el flanco débil, y el reescalado global solo la corrige parcialmente**: los modelos son sobreconfiados y los errores de alta confianza son frecuentes, especialmente en Qwen-9B y en los modelos pequeños. Temperature scaling reduce drásticamente NLL, Brier y ECE sin alterar predicciones, pero satura en dos modelos (`granite_2b`, `qwen_2b`), empeora 14/60 condiciones y no elimina el sesgo por clase.

---

## 5. Plan de análisis exploratorio con features de claim (no ejecutado)

La guía [`2026-12-21-guia-bloques-claims.md`](2026-12-21-guia-bloques-claims.md) (21-12-2026) define tres bloques complementarios al análisis confirmatorio H1–H10. Usa las features de §2.5 y está **planificada, no ejecutada**: todavía no existen `scripts/export_claim_features.py` ni los scripts R de esos bloques (`08`–`12` en la guía original, a renumerar como `09`–`13` porque `08_calibration.R` ya cubre temperature scaling).

| Bloque | Pregunta / objetivo | Técnicas previstas | Salidas |
|---|---|---|---|
| 1. Confirmatorio con covariables de claim | ¿Las características del claim explican el acierto más allá del diseño y moderan la sensibilidad a la evidencia? (C1–C4) | Escalera de modelos mixtos M0–M5; M3 añade covariables del claim, M4 interacción tipo × evidencia, M5 etiqueta × evidencia (secundario). LRT + AIC/BIC + OR por SD + contrastes con Holm y bootstrap por cluster | `08_*`, `09_*` |
| 2. Exploratorio: árboles | ¿Qué subgrupos de claims concentran errores y qué features aportan capacidad incremental? (E1–E2) | `glmtree`/`mob` sobre predicciones (diseño en el GLM, features como particionadores); `ctree` a nivel de claim (491 filas); `ranger` con CV agrupada por `cluster_id`, 3 especificaciones e importancia por permutación; PDP opcional | `10_*` |
| 3. Multivariante: FAMD + clustering | ¿Existen arquetipos de claims y se asocian a distinto acierto o sensibilidad? (M1–M2) | FAMD (FactoMineR) + HCPC; comparación Ward/k-means; silueta y estabilidad bootstrap (ARI); perfiles de clúster y accuracy con IC | `11_*` |

Las cuatro hipótesis confirmatorias del bloque 1 son: **C1**, las características del claim explican el acierto más allá del diseño experimental; **C2**, la sensibilidad a la evidencia depende del tipo de claim; **C3**, existe un gradiente de dificultad asociado a la complejidad del claim; **C4** (secundaria), la dificultad difiere por etiqueta verdadera y modera el efecto de la evidencia. Los bloques 2 y 3 son exploratorios/descriptivos y no se presentan como pruebas confirmatorias.

Criterios transversales:

- **Fugas de información:** `evidence_gold` queda fuera de los modelos principales (solo suplementaria en FAMD o sensibilidad restringida a E1/E4); `label` no es predictor operativo (solo M5 descriptivo o suplementaria en FAMD); `required_reannotation` queda fuera de los predictores principales.
- **Unidad y dependencia:** toda inferencia con features de claim se hace a nivel claim/cluster (~491), con CV agrupada, bootstrap por `cluster_id` o efectos aleatorios; no se remuestrean las 29.460 filas como independientes.
- **Confirmatorio vs. exploratorio:** C1–C4 llevan corrección de multiplicidad (Holm); árboles y clustering se reportan como exploratorios/descriptivos.
- **Datos faltantes y salvaguardas:** metadatos ausentes como categoría `Unknown` explícita; hojas de árbol ≥30–50 clusters; diagnóstico de colinealidad/VIF y correlación de features; semillas y versión de features registradas.
- **Implementación pendiente:** añadir `scripts/export_claim_features.py` + comando `export-claim-features`, scripts R `01b_load_claim_features.R` y `09`–`13` (la numeración de la guía `08`–`12` debe desplazarse porque `08_calibration.R` ya existe), paquetes R (`glmmTMB`, `partykit`, `ranger`, `rsample`, `FactoMineR`, etc.) a `renv`, y ejecutar solo en `full` (sin afectar `robustness`). Los hitos H0–H4 de la guía están sin marcar. Este plan extiende el modelo mixto de §4.4; no reemplaza los resultados H1–H10 ya reportados.

---

## 6. Estado y pendientes

| Bloque | Estado |
|---|---|
| Datos, particiones y deduplicación | ✅ Completo |
| Features de claim y evidencia gold (dev) | ✅ Implementado (491/491 claims; 11 tests) |
| Diseño experimental y prompts | ✅ Completo |
| Runner de inferencia | ✅ Completo |
| Run principal y de robustez | ✅ Ejecutados, 100 % válidos |
| Evaluación descriptiva y export | ✅ Completo |
| Análisis R (bootstrap, mixtos, robustez, figuras) | ✅ Completo |
| Informe de resultados `07_report.md` | ✅ Generado para ambos runs |
| Temperature scaling (código, protocolo y 16 tests) | ✅ Implementado y ejecutado |
| Run de calibración (`results/calib`) | ✅ Completo (26.940/26.940 válidas, 0 errores) |
| Evaluación de temperature scaling en `dev` | ✅ Completa (6 `T`; 46/60 condiciones mejoran NLL; 0 cambios de `argmax`) |
| Integración de calibración en R (`08_calibration.R`) | ✅ Tablas y figuras generadas para `full` |
| Incertidumbre bootstrap de `T` y Δ métricas | ❌ Fuera de alcance acordado (limitación documentada) |
| Plan exploratorio: confirmatorio C1–C4, árboles y FAMD | ⏳ Planificado (guía 21-12) |
| Baselines (mayoritaria, BERT fine-tuned) | ⏳ Pendiente |
| Ablación de prompt en E0/E2 | ⏳ Recomendada |
| Tope de evidencia (~10 QA) | ⏳ Decisión pendiente |
| Manifiesto del run principal | ⏳ Recuperar/regenerar |
| Redacción de la tesis | ⏳ Pendiente |

**Conclusión:** el diseño metodológico está traducido a un framework reproducible y ejecutado de punta a punta, con el análisis estadístico principal cerrado. Los resultados sostienen las hipótesis centrales sobre evidencia, escala e interacciones, con dos matices: el few-shot no mejora de forma general y la calibración/incertidumbre no acompañan a la degradación por cantidad de evidencia. En la última semana se añadieron la extracción de features de claim/evidencia gold, el plan de análisis exploratorio con esas features y el temperature scaling, ya ejecutado y evaluado en `dev`: mejora la calibración global sin cambiar predicciones, pero con saturación en dos modelos, heterogeneidad por condición, sesgo por clase persistente y sin incertidumbre bootstrap. El trabajo restante es desarrollar los bloques exploratorios, sumar baselines y redactar la tesis.

### Fuentes de las cifras

- Diseño: [`diseno-metodologico.md`](diseno-metodologico.md).
- Pipeline y contratos: [`pipeline.md`](pipeline.md).
- Plan de bloques exploratorios: [`2026-12-21-guia-bloques-claims.md`](2026-12-21-guia-bloques-claims.md).
- Features de claim: `data/features/dev_claim_features_manifest.json`.
- Temperature scaling: `configs/calibration.yaml`, `scripts/calibrate_temperature.py`, `src/tfm_claim_detection/experiments/temperature_scaling.py`.
- Run de calibración completado: `results/calib/run_manifest.json`; resultados y figuras en `reports/calibration/CALIBRATION_REPORT.md` y `analysis/outputs/full/tables/08_calibration_*`.
- Resultados del run principal: `analysis/outputs/full/tables/07_report.md`.
- Resultados de robustez: `analysis/outputs/robustness/tables/07_report.md`.
- Cierre estadístico B1.4–B1.8: `reports/analysis/B1_4_B1_8_resumen.md`.
- Piloto: `reports/pilot_10pc/PILOT_REPORT.md`.
