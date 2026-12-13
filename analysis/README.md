# Análisis estadístico (R)

Proyecto R independiente para el análisis de los resultados del experimento de
verificación de claims. Se ancla con `analysis.Rproj`, `.here`, `.Rprofile` y
`renv`; no requiere `setwd()` ni conoce rutas absolutas.

## Estructura

```
analysis/
├── R/
│   ├── paths.R           # entradas/salidas y validación de rutas
│   ├── 00_setup.R        # paquetes, tema, paletas, semilla
│   ├── metrics.R         # métricas multiclase y resumen de rendimiento
│   ├── calibration.R     # ECE, MCE, bins de fiabilidad, entropía
│   ├── contrasts.R       # contrastes lineales sobre réplicas bootstrap
│   ├── 01_load_data.R    # lectura tipada y validación del export
│   ├── 02_descriptives.R # tablas descriptivas y calibración
│   ├── 03_bootstrap.R    # bootstrap por cluster (define funciones)
│   ├── 04_mixed_models.R # modelos mixtos logísticos (solo run full)
│   ├── 05_robustness.R   # estabilidad y degradación (solo run robustness)
│   ├── 06_figures.R      # figuras a partir de las tablas
│   └── 07_tables.R       # tablas finales, hipótesis e informe Markdown
└── scripts/
    ├── run_bootstrap.R   # ejecuta el bootstrap del run activo
    ├── run_analysis.R    # ejecuta 01–07 del run activo
    └── run_all.sh        # bootstrap + análisis de full y robustness
```

## Ejecución

```bash
cd analysis

# Pipeline completo reproducible (B = 5000)
./scripts/run_all.sh

# Bootstrap más rápido para pruebas
TFM_BOOTSTRAP_B=200 TFM_ROBUSTNESS_B=200 ./scripts/run_all.sh

# Pasos individuales
TFM_RUN_ID=full       Rscript scripts/run_bootstrap.R
TFM_RUN_ID=full       Rscript scripts/run_analysis.R
TFM_RUN_ID=robustness Rscript scripts/run_analysis.R
```

`run_all.sh` limpia `outputs/full` y `outputs/robustness` antes de regenerarlos.

## Entradas y salidas

- Entradas: `../results/<run>/analysis/*.csv` (export del pipeline Python).
- Salidas: `outputs/<run>/{tables,figures,logs,cache}/` (ignoradas por git).

| Prefijo | Contenido |
|---|---|
| `02_` | descriptivas, métricas por condición, calibración |
| `03_` | IC bootstrap y comparaciones pareadas |
| `04_` | comparación de modelos mixtos, coeficientes, EMM, contrastes |
| `05_` | estabilidad, transiciones, deltas e hipótesis H6/H7 |
| `06_` | figuras PNG a 300 dpi |
| `07_` | tablas consolidadas, hipótesis H1–H10 e informe `07_report.md` |

## Variables de entorno

| Variable | Defecto | Uso |
|---|---|---|
| `TFM_RUN_ID` | `full` | run activo (`full` o `robustness`) |
| `TFM_RESULTS_ROOT` | `../results` | raíz de resultados exportados |
| `TFM_BOOTSTRAP_B` | `5000` | réplicas bootstrap |
| `TFM_BOOTSTRAP_UNIT` | `cluster` | unidad de remuestreo (`cluster`/`claim`) |
| `TFM_ROBUSTNESS_B` | `TFM_BOOTSTRAP_B` | réplicas del bootstrap de robustez |
| `TFM_ROBUSTNESS_SEED` | `42` | semilla del bootstrap de robustez |

## Notas metodológicas

- El bootstrap remuestrea `cluster_id` y mantiene el emparejamiento entre
  condiciones; los IC son percentiles al 95 %.
- El modelo mixto es `glmer` binomial con intercepto aleatorio por cluster,
  comparado por LRT/AIC/BIC; los contrastes se expresan como diferencias de
  probabilidad predicha.
- H3 se evalúa con TOST/intervalo de equivalencia (margen ±0,05 en macro-F1 y
  diferencias de probabilidad).
- El run `robustness` se compara contra la línea base E1 (`perturbation =
  "none"`) del run `full`; el emparejamiento se valida fila a fila.
- `renv.lock` fija las versiones; usar `renv::restore()` para reconstruir el
  entorno y `renv::snapshot()` tras añadir dependencias.
