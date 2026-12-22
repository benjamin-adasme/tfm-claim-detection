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
│   ├── 07_tables.R       # tablas finales, hipótesis e informe Markdown
│   └── 08_calibration.R  # integración de temperature scaling (solo full)
└── scripts/
    ├── run_bootstrap.R   # ejecuta el bootstrap del run activo
    ├── run_analysis.R    # ejecuta 01–08 del run activo
    ├── run_calibration.R # ejecuta solo 08 (temperature scaling, full)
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
TFM_RUN_ID=full       Rscript scripts/run_calibration.R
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
| `04_` | comparación de modelos mixtos, coeficientes, EMM, contrastes, tests globales, TOST, efectos aleatorios y diagnósticos |
| `05_` | estabilidad, transiciones, deltas, hipótesis H6/H7 y sensibilidad por `n_qa` |
| `06_` | figuras PNG a 300 dpi |
| `07_` | tablas consolidadas, hipótesis H1–H10 e informe `07_report.md` |
| `08_` | temperature scaling: temperaturas, métricas antes/después, fiabilidad, sesgo por clase y 4 figuras |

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
  condiciones; los IC son percentiles al 95 %. Con `B = 5000` el p-valor mínimo
  resoluble es `2 / (B + 1) = 0,0004`.
- El modelo mixto es `glmer` binomial con intercepto aleatorio por cluster,
  comparado por LRT/AIC/BIC; los contrastes se expresan como diferencias de
  probabilidad predicha. Se informan tests ómnibus de las familias de
  hipótesis (`emmeans` joint tests) y diagnósticos de convergencia,
  singularidad, sobredispersión de Pearson y colinealidad.
- La estructura de efectos aleatorios primaria es `(1 | cluster_id)`. Las
  variantes `(1 | claim_id)` y `(1 | cluster_id/claim_id)` se informan como
  sensibilidad/diagnóstico (con LRT frente al modelo primario), no sustituyen
  automáticamente al modelo principal.
- Multiplicidad: Holm dentro de cada familia `bloque × métrica × método`. Se
  añade un Holm global sobre los contrastes primarios confirmatorios como
  sensibilidad. H6/H7 son exploratorias y se ajustan con Benjamini-Hochberg
  (Holm se conserva como columna de sensibilidad).
- H3 se evalúa con TOST/intervalo de equivalencia (margen primario ±0,05 en
  macro-F1 y diferencias de probabilidad). La sensibilidad a márgenes
  alternativos (0,03–0,125) se tabula en `07_tost_sensitivity.csv`; la decisión
  se clasifica como equivalencia soportada, no equivalencia o indeterminado.
- La calibración se desglosa por modelo, por clase verdadera y por
  acierto/error; el desglose por condición se guarda en
  `02_calibration_by_condition.csv`.
- Temperature scaling (`08_calibration.R`, solo `full`) consume
  `../results/calibration/tables/*.csv` generado por
  `uv run tfm-claim-detection calibrate` y escribe tablas `08_calibration_*`,
  figuras `08_fig_*` y `logs/08_calibration_manifest.json`. `T = 1000` en
  `granite_2b` y `qwen_2b` corresponde al límite superior del optimizador
  (saturación a uniforme), no a un óptimo finito. Para ejecutarlo aislado:
  `cd analysis && TFM_RUN_ID=full Rscript scripts/run_calibration.R`.
- El run `robustness` se compara contra la línea base E1 (`perturbation =
  "none"`) del run `full`; el emparejamiento se valida fila a fila. `n_qa` se
  reconstruye desde `data/experiments/constructed_evidence.json` cuando el
  export no lo trae, y las sensibilidades H6/H7 se restringen a claims con
  `n_qa` original ≥ 2, ≥ 3 y ≥ 4.
- `renv.lock` fija las versiones; usar `renv::restore()` para reconstruir el
  entorno y `renv::snapshot()` tras añadir dependencias.
