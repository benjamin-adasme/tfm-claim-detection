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

## 2. Experimentos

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

## 3. Inferencia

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

## 4. Evaluación

```bash
uv run tfm-claim-detection evaluate \
    --results results/full/experiments_results.jsonl \
    --group-by model_id,evidence_condition,adaptation \
    --export reports/full/summary_model_condition_adaptation.csv
```

Opciones útiles: `--confusion`, `--distribution`, `--calibration`.

**Salidas** curadas en `reports/<run>/`: tablas CSV y el informe `.md`.

## 5. Configuración

- `configs/models.yaml`: lista de modelos con `model_id`, `family`, `size`,
  `parameters` y `hf_id`.
- `configs/experiments.yaml`: condiciones E0–E4 y adaptaciones zero/few-shot.
- `configs/inference.yaml`: parámetros de generación (`max_new_tokens`,
  `temperature`, `do_sample`) y carga del modelo.
- `configs/project.yaml`: semilla global y etiquetas canónicas.
- `configs/robustness.yaml`: experimentos de sensibilidad (orden y cantidad de
  evidencia); reservado para la fase de robustez.

## 6. Convenciones

- Semilla por defecto: `project.random_seed` (42).
- Todo run deja `run_manifest.json`.
- Los datos y resultados crudos no se versionan; los resúmenes curados sí
  (`reports/`).
