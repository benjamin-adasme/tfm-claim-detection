# TFM: detección de afirmaciones con SLMs sobre AVeriTeC

Este repositorio contiene el diseño experimental, la construcción de prompts,
el runner de inferencia y la evaluación de **seis modelos pequeños de lenguaje
(SLMs)** sobre el dataset **AVeriTeC** de verificación de afirmaciones.

El objetivo es medir cómo influye la **cantidad y pertinencia de la evidencia**
en la capacidad de los modelos para clasificar una afirmación en una de las
cuatro categorías de AVeriTeC:

| Código | Etiqueta |
|---|---|
| A | Supported |
| B | Refuted |
| C | Not Enough Evidence |
| D | Conflicting Evidence/Cherrypicking |

El diseño metodológico completo está en
[`docs/diseno-metodologico.md`](docs/diseno-metodologico.md).

## Requisitos

- Python 3.12
- [`uv`](https://docs.astral.sh/uv/)
- R 4.5+ y [`renv`](https://rstudio.github.io/renv/) para el análisis estadístico
- GPU opcional (la inferencia cae a CPU si no hay CUDA)
- Token de Hugging Face para descargar AVeriTeC y los modelos

## Quickstart

```bash
# 1. Instalar el entorno (crea .venv e instala el paquete editable)
uv sync

# 2. Descargar el dataset original
bash scripts/load_data.sh

# 3. Generar las particiones train/calib/dev
uv run python -m tfm_claim_detection.data.prepare

# 3b. Construir features de claim y evidencia gold (spaCy + en_core_web_sm
# se instalan con uv sync; reinstalación manual:
# uv run python -m spacy download en_core_web_sm)
uv run tfm-claim-detection build-claim-features --split dev

# 4. Construir ejemplos few-shot, instancias y prompts
uv run tfm-claim-detection build-few-shot
uv run tfm-claim-detection build-experiments
uv run tfm-claim-detection build-prompts

# 5. Lanzar el run completo (tmux, reanudable)
./scripts/run_full.sh --out-dir results/full

# 6. Evaluar
uv run tfm-claim-detection evaluate \
    --results results/full/experiments_results.jsonl \
    --export results/full/summary.csv

# 7. Exportar tablas analíticas para R
uv run tfm-claim-detection export \
    --results results/full/experiments_results.jsonl \
    --out-dir results/full/analysis

# 7b. Temperature scaling: ajustar T por modelo en calib y evaluar en dev
uv run tfm-claim-detection calibrate \
    --calib-results results/calib/experiments_results.jsonl \
    --dev-results results/full/experiments_results.jsonl \
    --out-dir results/calibration

# 8. Análisis estadístico en R (bootstrap, modelos, figuras e informe)
cd analysis && ./scripts/run_all.sh && cd ..
```

También se puede lanzar el runner directamente:

```bash
uv run tfm-claim-detection run --out_dir results/full
# equivalente a:
uv run python scripts/run_experiments.py --out_dir results/full
```

### Baselines BERT (rama paralela)

Los baselines supervisados `bert-base-uncased` y `ModernBERT-base` se
entrenan en las condiciones E0/E1 sin modificar los splits ni el pipeline
de los SLM. Usan una única semilla (`42`) y seleccionan checkpoint en `calib`:

```bash
uv run tfm-claim-detection train-baselines --out-dir results/baselines
uv run tfm-claim-detection evaluate-baselines \
    --results results/baselines/predictions.jsonl \
    --out-dir reports/baselines
```

El informe curado queda en `reports/baselines/BASELINES_REPORT.md`.

## Estructura del repositorio

```
configs/                       Configuración YAML del proyecto y experimentos
docs/                          Diseño metodológico y documentación del pipeline
notebooks/                     Análisis exploratorio (sin outputs en git)
reports/                       Artefactos curados y versionados de cada run
scripts/                       CLIs finas del pipeline
analysis/                      Proyecto R: bootstrap, modelos mixtos, robustez y figuras
src/tfm_claim_detection/       Paquete instalable
  ├── config.py                Loader único de configuración (rutas absolutas)
  ├── cli.py                   Dispatcher de subcomandos
  ├── data/                    Preparación de datos
  ├── experiments/             Diseño, evidencia, evaluación y manifiesto
  ├── baselines/               Rama paralela BERT/ModernBERT (E0/E1)
  ├── models/                  Carga, generación, parsing y validación
  └── prompts/                 Composición de prompts y ejemplos few-shot
tests/                         Tests unitarios (pytest)
```

## Pipeline

El detalle de entradas, salidas y contratos de datos está en
[`docs/pipeline.md`](docs/pipeline.md). Resumen:

```
data/raw/{train,dev}.json
        │  tfm_claim_detection.data.prepare
        ▼
data/processed/{train,calib,dev}.json + manifest.json
        │  build-claim-features (join por orig_index con data/raw)
        ▼
data/features/{<split>_claim_only,<split>_evidence_gold}.parquet
            + <split>_claim_features_manifest.json
        │  build-few-shot / build-experiments / build-prompts
        ▼
data/experiments/{experiment_instances.parquet,
                  constructed_evidence.json,
                  few_shot_examples.txt,
                  prompts.parquet}
        │  run
        ▼
results/<run>/experiments_results.jsonl + run_manifest.json
        │  evaluate                      │  calibrate (calib → dev)
        ▼                                 ▼
reports/<run>/{PILOT_REPORT.md,   results/calibration/{tables/*.csv,
summary_*.csv}                    dev_predictions_calibrated.parquet,
                                  calibration_manifest.json}
        │  export
        ▼
results/<run>/analysis/{predictions,claims,clusters}.csv
                 + analysis_manifest.json
        │  analysis/scripts/run_all.sh (R)
        ▼
analysis/outputs/<run>/{tables,figures,logs,cache}
```

## Análisis en R

El análisis estadístico vive en [`analysis/`](analysis/README.md), un proyecto R
independiente anclado con `analysis.Rproj` y `renv`. Consume las tablas
exportadas en `results/<run>/analysis/*.csv` y escribe en
`analysis/outputs/<run>/`, que no se versiona.

### Scripts

| Script | Responsabilidad |
|---|---|
| `R/01_load_data.R` | Lectura tipada y validación del export |
| `R/02_descriptives.R` | Descriptivas, métricas por condición y calibración |
| `R/03_bootstrap.R` | Bootstrap pareado por cluster e IC percentiles |
| `R/04_mixed_models.R` | Modelos mixtos logísticos y contrastes H1–H5/H8–H10 |
| `R/05_robustness.R` | Estabilidad, transiciones y deltas frente a perturbaciones |
| `R/06_figures.R` | Figuras de rendimiento, calibración, confusión y robustez |
| `R/07_tables.R` | Tablas consolidadas, resumen H1–H10 e informe `07_report.md` |
| `R/08_calibration.R` | Integración de temperature scaling (`08_calibration_*`) |

### Ejecución

```bash
cd analysis

# Pipeline completo: bootstrap (B=5000) + análisis de full y robustness
./scripts/run_all.sh

# Prueba rápida con menos réplicas
TFM_BOOTSTRAP_B=200 TFM_ROBUSTNESS_B=200 ./scripts/run_all.sh

# Pasos individuales
TFM_RUN_ID=full Rscript scripts/run_bootstrap.R
TFM_RUN_ID=full Rscript scripts/run_analysis.R
TFM_RUN_ID=full Rscript scripts/run_calibration.R
TFM_RUN_ID=robustness Rscript scripts/run_analysis.R
```

| Variable | Defecto | Uso |
|---|---|---|
| `TFM_RUN_ID` | `full` | Run activo (`full` o `robustness`) |
| `TFM_RESULTS_ROOT` | `../results` | Raíz de los resultados exportados |
| `TFM_BOOTSTRAP_B` | `5000` | Réplicas del bootstrap |
| `TFM_BOOTSTRAP_UNIT` | `cluster` | Unidad de remuestreo (`cluster`/`claim`) |
| `TFM_ROBUSTNESS_B` | `TFM_BOOTSTRAP_B` | Réplicas del bootstrap de robustez |

### Salidas

```
analysis/outputs/<run>/
├── tables/    # 02_* descriptivas, 03_* bootstrap, 04_* mixtos,
│              # 05_* robustez, 07_* consolidado, 08_* calibración e informe
├── figures/   # PNG a 300 dpi
├── logs/      # manifiestos JSON de bootstrap y modelos
└── cache/     # réplicas bootstrap y bundle en RDS
```

- `full`: 60 condiciones, 6 modelos, E0–E4 × zero/few-shot.
- `robustness`: 48 condiciones, E1 bajo perturbaciones de orden y cantidad,
  comparado contra la línea base E1 del run `full`.
- El modelo mixto usa `glmer` binomial con `(1 | cluster_id)`; H3 se evalúa con
  TOST/intervalo de equivalencia (margen ±0,05).

Los detalles metodológicos y de reproducibilidad están en
[`analysis/README.md`](analysis/README.md).

## Política de artefactos

- **Se versiona:** código, `configs/`, `tests/`, `docs/`, `scripts/`, el
  proyecto `analysis/` (código, scripts y `renv.lock`) y los resúmenes curados
  de `reports/` (`.md`, `summary_*.csv`, `experiments_errors.json`).
- **No se versiona:** `data/` (incluye `data/features/`), `results/`, `outputs/`, `pruebas/`,
  `analysis/outputs/`, `analysis/renv/library/`, modelos (`*.pt`,
  `*.safetensors`), notebooks con outputs y logs.
- Los `.jsonl` crudos de cada run y los `run.log` se quedan fuera de git; el
  runner escribe un `run_manifest.json` para poder reconstruir la ejecución.

## Reproducibilidad

Cada ejecución de `run_experiments.py` escribe `run_manifest.json` en el
directorio de salida con:

- commit y estado limpio/sucio de git,
- snapshot de `configs/*.yaml`,
- hashes SHA-256 de las entradas (`prompts.parquet`, `manifest.json`),
- versiones de Python, torch, transformers, pandas, etc.,
- argumentos y modelos ejecutados.

El runner es **reanudable**: al relanzarlo se saltan las predicciones ya
presentes en el JSONL y se reintentan las filas con error.

## Configuración

| Archivo | Uso |
|---|---|
| `configs/models.yaml` | Registro de modelos (familia, tamaño, `hf_id`) |
| `configs/experiments.yaml` | Condiciones de evidencia (E0–E4) y adaptaciones |
| `configs/inference.yaml` | Parámetros de generación y carga |
| `configs/calibration.yaml` | Protocolo de temperature scaling (`calib` → `dev`) |
| `configs/project.yaml` | Semilla global y etiquetas canónicas |
| `configs/robustness.yaml` | Condiciones de robustez (orden y cantidad de evidencia) |
| `configs/baselines.yaml` | Baselines BERT/ModernBERT: checkpoints, longitudes y entrenamiento |

## Resultados

- Piloto estratificado (10 claims/clase): [`reports/pilot_10pc/PILOT_REPORT.md`](reports/pilot_10pc/PILOT_REPORT.md)
- Run completo: `results/full/` (local, fuera de git)
- Análisis estadístico: `analysis/outputs/{full,robustness}/` (local, fuera de git)

## Desarrollo

```bash
uv run ruff check .
uv run pytest -q
pre-commit install   # opcional: lint + strip de outputs en notebooks
```
