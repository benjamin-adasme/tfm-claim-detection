# Pipeline de experimentos

Documento de referencia con el orden de ejecución y los contratos de datos
entre etapas. Todos los comandos se pueden ejecutar desde cualquier directorio
una vez hecho `uv sync`.

## 1. Datos

**Entrada:** `data/raw/{train,dev}.json` (descargados con `bash scripts/load_data.sh`).

**Preparación:**

```bash
uv run python -m tfm_claim_detection.data.prepare
```

**Salida** en `data/processed/`:

| Archivo | Contenido |
|---|---|
| `train.json` | Split de entrenamiento (limpio, sin solapamiento con dev) |
| `calib.json` | Fracción de calibración (15 % por defecto) |
| `dev.json` | Split de evaluación |
| `manifest.json` | Seed, hashes de origen, conteos, distribución de etiquetas y estadísticas de limpieza |

El `manifest.json` es la fuente de verdad de la procedencia de los datos: no se
regenera sin dejar rastro de hashes y semilla.

## 2. Features de claim y evidencia gold

**Entrada:** `data/processed/<split>.json` (base de la extracción) y
`data/raw/{train,dev}.json` (join de metadatos que `prepare.py` no conserva).

**Ejecución:**

```bash
uv run tfm-claim-detection build-claim-features --split dev
# también: --split train, --split calib
```

El join se hace por `orig_index` y verifica que el claim normalizado y la
etiqueta coinciden con `data/raw`. Para `calib` se usa automáticamente
`data/raw/train.json`. Opciones útiles: `--processed`, `--raw`, `--out-dir`
(por defecto `data/features`), `--spacy-model` (por defecto `en_core_web_sm`),
`--batch-size` y `--n-process`.

`spacy` y `en_core_web_sm` están declarados como dependencias del proyecto, por
lo que `uv sync` instala ambos. Si se necesita reinstalar el modelo:

```bash
uv run python -m spacy download en_core_web_sm
```

**Salidas** en `data/features/`:

| Archivo | Contenido |
|---|---|
| `<split>_claim_only.parquet` | Una fila por claim: texto, regex, features spaCy (POS, NER, dependencias), metadatos del claim y `label` objetivo |
| `<split>_evidence_gold.parquet` | Una fila por claim: features derivadas de las preguntas y respuestas gold (`qa_*_gold`) |
| `<split>_claim_features_manifest.json` | `schema_version`, hashes y filas de entradas/salidas, esquema, info de spaCy, git, entorno y validación del join |

Las dos tablas se enlazan por `(split, claim_id)`. La separación es
metodológicamente importante: las features `qa_*_gold` provienen de la
evidencia gold y **no deben usarse como predictores en E0 ni E2** (condiciones
sin respuestas o sin evidencia), porque filtrarían información no disponible
para el modelo. En `claim_only`, `label` es el objetivo y
`claim_types`/`fact_checking_strategies`/`required_reannotation` son anotaciones
gold que deben revisarse antes de usarlas como predictoras.

El esquema es fijo y versionado (`SCHEMA_VERSION = "v1"`): las columnas
`qa_source_medium_*_count_gold` cubren un vocabulario cerrado de medios más
`unknown`, de modo que train/calib/dev comparten columnas.

## 3. Experimentos

```bash
uv run tfm-claim-detection build-few-shot       # ejemplos few-shot
uv run tfm-claim-detection build-experiments    # instancias + evidencia + near-duplicates
uv run tfm-claim-detection build-prompts        # prompts finales
```

**Salidas** en `data/experiments/`:

| Archivo | Contenido |
|---|---|
| `experiment_instances.parquet` | Una fila por claim × condición × modelo × adaptación |
| `constructed_evidence.json` | Evidencia construida por (claim, condición) |
| `few_shot_examples.txt` | Prompt few-shot renderizado |
| `prompts.parquet` | Prompt final (`messages`) listo para inferencia |
| `near_duplicates_<split>.json` | Índice de near-duplicates por split |

**Contrato de `prompts.parquet`:** columnas `experiment_id`, `claim_id`,
`condition_id`, `model_id`, `family`, `size`, `adaptation`,
`evidence_condition`, `label`, `messages`.

Condiciones de evidencia (`configs/experiments.yaml`):

| Condición | Descripción |
|---|---|
| E0 | Sin evidencia |
| E1 | Evidencia gold |
| E2 | Evidencia gold sin respuestas |
| E3 | Evidencia irrelevante |
| E4 | Evidencia gold + irrelevante |

## 4. Inferencia

```bash
uv run tfm-claim-detection run --out_dir results/full
# o en segundo plano y reanudable:
./scripts/run_full.sh --out-dir results/full
```

**Salidas** en `results/<run>/`:

| Archivo | Contenido |
|---|---|
| `experiments_results.jsonl` | Una línea por predicción con `y_true`, logits, probabilidades, tokens y latencia |
| `experiments_errors.json` | Errores de carga de modelo |
| `run_manifest.json` | Commit, configs, hashes y versiones del run |
| `run.log` | Log del wrapper tmux |

El runner es idempotente respecto a `experiment_id`: las predicciones ya
presentes se saltan. Usa `--overwrite` para empezar de cero.

## 5. Evaluación

```bash
uv run tfm-claim-detection evaluate \
    --results results/full/experiments_results.jsonl \
    --group-by model_id,evidence_condition,adaptation \
    --export reports/full/summary_model_condition_adaptation.csv
```

Opciones útiles: `--confusion`, `--distribution`, `--calibration`.

**Salidas** curadas en `reports/<run>/`: tablas CSV y el informe `.md`.

## 6. Exportación analítica (R)

```bash
uv run tfm-claim-detection export \
    --results results/full/experiments_results.jsonl \
    --out-dir results/full/analysis
```

Proyecta el JSONL crudo a tablas planas y versionadas para el análisis
estadístico en R (bootstrap pareado y modelos mixtos).

**Salidas** en `results/<run>/analysis/`:

| Archivo | Contenido |
|---|---|
| `predictions.csv` | Una fila por predicción, plana y tipada |
| `claims.csv` | Metadatos de claim con `cluster_id` y `cluster_size` |
| `clusters.csv` | Clusters de near-duplicates |
| `analysis_manifest.json` | `schema_version`, hashes, commit y validaciones |

Contrato (`SCHEMA_VERSION = "v1"`):

- `condition_key = model_id | evidence_condition | adaptation | perturbation`
  identifica la celda experimental. `perturbation` es `none` en el
  experimento principal, `order:*` en robustez de orden y `quantity:*` en
  robustez de cantidad.
- `sample_key = claim_id | model_id | adaptation` es la unidad de
  emparejamiento para bootstrap y modelo mixto.
- `--format parquet` es opcional; por defecto se escribe CSV.
- `--no-cardinality-check` permite exports parciales (smoke tests).

Al combinar en R el export principal y el de robustez, forzar el tipo de las
columnas que en el run principal están completamente vacías:
`condition_id` como `character` y `n_qa` como `numeric`. Si no, `readr` las
infiere como `logical` y `bind_rows` falla al mezclarlas con robustez.

## 7. Configuración

- `configs/models.yaml`: lista de modelos con `model_id`, `family`, `size`,
  `parameters` y `hf_id`.
- `configs/experiments.yaml`: condiciones E0–E4 y adaptaciones zero/few-shot.
- `configs/inference.yaml`: parámetros de generación (`max_new_tokens`,
  `temperature`, `do_sample`) y carga del modelo.
- `configs/project.yaml`: semilla global y etiquetas canónicas.
- `configs/robustness.yaml`: experimentos de sensibilidad (orden y cantidad de
  evidencia); reservado para la fase de robustez.

## 8. Convenciones

- Semilla por defecto: `project.random_seed` (42).
- Todo run deja `run_manifest.json`.
- Los datos y resultados crudos no se versionan; los resúmenes curados sí
  (`reports/`).
