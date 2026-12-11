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
```

También se puede lanzar el runner directamente:

```bash
uv run tfm-claim-detection run --out_dir results/full
# equivalente a:
uv run python scripts/run_experiments.py --out_dir results/full
```

## Estructura del repositorio

```
configs/                       Configuración YAML del proyecto y experimentos
docs/                          Diseño metodológico y documentación del pipeline
notebooks/                     Análisis exploratorio (sin outputs en git)
reports/                       Artefactos curados y versionados de cada run
scripts/                       CLIs finas del pipeline
src/tfm_claim_detection/       Paquete instalable
  ├── config.py                Loader único de configuración (rutas absolutas)
  ├── cli.py                   Dispatcher de subcomandos
  ├── data/                    Preparación de datos
  ├── experiments/             Diseño, evidencia, evaluación y manifiesto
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
        │  build-few-shot / build-experiments / build-prompts
        ▼
data/experiments/{experiment_instances.parquet,
                  constructed_evidence.json,
                  few_shot_examples.txt,
                  prompts.parquet}
        │  run
        ▼
results/<run>/experiments_results.jsonl + run_manifest.json
        │  evaluate
        ▼
reports/<run>/{PILOT_REPORT.md, summary_*.csv}
```

## Política de artefactos

- **Se versiona:** código, `configs/`, `tests/`, `docs/`, `scripts/` y los
  resúmenes curados de `reports/` (`.md`, `summary_*.csv`,
  `experiments_errors.json`).
- **No se versiona:** `data/`, `results/`, `outputs/`, `pruebas/`, modelos
  (`*.pt`, `*.safetensors`), notebooks con outputs y logs.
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
| `configs/project.yaml` | Semilla global y etiquetas canónicas |
| `configs/robustness.yaml` | Condiciones de robustez (reservado para la fase de sensibilidad) |

## Resultados

- Piloto estratificado (10 claims/clase): [`reports/pilot_10pc/PILOT_REPORT.md`](reports/pilot_10pc/PILOT_REPORT.md)
- Run completo: `results/full/` (local, fuera de git)

## Desarrollo

```bash
uv run ruff check .
uv run pytest -q
pre-commit install   # opcional: lint + strip de outputs en notebooks
```
