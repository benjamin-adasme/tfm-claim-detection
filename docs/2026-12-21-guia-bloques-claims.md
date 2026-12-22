# Guía de trabajo: bloques confirmatorio, exploratorio y multivariante (opción A)

Fecha: 2026-12-21
Proyecto: TFM detección de afirmaciones (AVeriTeC)
Alcance: implementar tres bloques de análisis complementarios al modelo mixto actual, usando las features ya extraídas en `data/features/`.

---

## 1. Inventario actual

### 1.1 Datos de predicción (run `full`)

- `results/full/analysis/predictions.csv`: 29.460 filas = 491 claims × 60 condiciones (6 modelos × 2 adaptaciones × 5 condiciones de evidencia). Diseño balanceado y cruzado.
- 491 claims, 479 clusters (`cluster_id`); 12 clusters agrupan 2 claims.
- `results/full/analysis/claims.csv`: 491 claims con `label`, `y_true_code`, `cluster_id`, `cluster_size`, `claim_date`, `speaker`, `location_ISO_code`.
- Acierto global: 29,4 %. Etiquetas dev: 305 Refuted, 114 Supported, 38 Conflicting, 34 Not Enough Evidence.

### 1.2 Features extraídas (`data/features/`)

Generadas con `uv run tfm-claim-detection build-claim-features --split dev` (ver `src/tfm_claim_detection/data/claim_features.py`). Solo existe split `dev`, que es exactamente el usado en las predicciones.

| Archivo | Filas | Columnas | Contenido |
|---|---:|---:|---|
| `dev_claim_only.parquet` | 491 | 58 | Texto, regex, spaCy (POS, NER, dependencias), metadatos, `label` |
| `dev_evidence_gold.parquet` | 491 | 26 | Features de preguntas/respuestas gold (`qa_*_gold`) |
| `dev_claim_features_manifest.json` | — | — | Hashes, esquema, versión spaCy, validación del join |

Verificado: `claim_id` de features coincide 491/491 con `predictions.csv`; no hay nulos en features numéricas; sí hay nulos en `speaker` (118), `reporting_source` (84), `location_ISO_code` (50). `claim_date_year` es constante (2020); `claim_date_month` solo tiene 8, 9 y 10.

### 1.3 Reglas de uso y fugas de información

1. **`claim_only` es la fuente principal** de características del claim.
2. **`evidence_gold` no debe usarse como predictor en los tres bloques principales**:
   - proviene de la evidencia gold, no del claim;
   - en E0 y E2 no hay respuestas gold disponibles; en E3 la evidencia mostrada es irrelevante (de otro claim);
   - solo sería válida en E1/E4 y como análisis específico de condiciones. En esta guía queda como variable **suplementaria/descriptiva** en FAMD y como posible sensibilidad restringida a E1, nunca mezclada en un modelo con todas las condiciones.
3. **`label` es el objetivo original**, no una característica operativa del claim. Se excluye de los modelos principales de acierto y de los árboles operativos. Se admite como:
   - covariable de dificultad en un modelo secundario claramente etiquetado (bloque 1);
   - variable suplementaria/color en FAMD (bloque 3);
   - variable de un árbol descriptivo separado (bloque 2), nunca presentado como modelo predictivo.
4. **`required_reannotation`** es una anotación de curación del dataset (120/491); no usarla como predictor principal. Solo sensibilidad/descriptivo.
5. **Unidad independiente**: el claim/cluster (~491), no la predicción (29.460). Todo análisis con features de claim debe usar bootstrap/CV agrupada por `cluster_id` o efectos aleatorios.
6. **Separar confirmatorio de exploratorio**: C1–C4 son hipótesis pre-especificadas con corrección de multiplicidad; árboles y clustering son exploratorios/descriptivos y no deben presentarse como pruebas confirmatorias.

---

## 2. Mapa de features y conjunto curado

### 2.1 Features de `claim_only` y decisiones propuestas

| Grupo | Columnas fuente | Propuesta de uso |
|---|---|---|
| Longitud | `claim_word_count_regex`, `claim_char_count`, `spacy_token_count` | Muy correlacionadas (r > 0,97). Conservar **solo `claim_word_count_regex`** (log1p + z). |
| Léxico | `claim_avg_word_length` | Conservar (z). |
| Oración | `sentence_count_spacy`, `mean_sentence_tokens`, `max_sentence_tokens` | `mean_sentence_tokens` y `max` correlacionadas (r = 0,99). Conservar `mean_sentence_tokens` (log1p + z); `sentence_count_spacy` opcional en FAMD. |
| Sintaxis | `syntactic_mean_tree_depth`, `syntactic_max_tree_depth`, `syntactic_mean_dependency_distance`, `subordinate_clause_token_count` | Conservar `syntactic_mean_tree_depth`, `syntactic_mean_dependency_distance`, y derivar `subordinate_ratio = subordinate_clause_token_count / spacy_token_count`. Revisar correlación entre las tres antes de meterlas juntas. |
| Cifras | `regex_number_count`, `regex_percent_count`, `regex_currency_count`, `regex_date_expression_count` | Muy dispersas (96–98 % ceros en %/moneda/fecha). Derivar binarias `has_number`, `has_percent`, `has_currency`, `has_date_expression`. En el modelo confirmatorio usar `has_number` (el resto solapa con `type_numerical`). |
| Entidades | `entity_count`, `unique_entity_count`, `entity_density_per_100_tokens`, `ner_*_count` | `entity_count` y `unique_entity_count` r = 0,99. Conservar `entity_density_per_100_tokens` y, si acaso, `has_person`, `has_org`, `has_gpe`, `has_date`, `has_cardinal`. Descartar NER con >90 % ceros (time, language, facility, event, product, work_of_art, law, money, percent…). |
| POS | `pos_*_count` (8) | Convertir a proporciones por token (`pos_x_ratio`). En confirmatorio usar como mucho 2–3 (p. ej. `pos_propn_ratio`, `pos_num_ratio`, `pos_pron_ratio`); el resto, solo FAMD tras revisar correlación. |
| Tipo de claim | `claim_types` (array, 5 categorías, multi-etiqueta: 415 con 1 tipo, 74 con 2, 2 con 3) | One-hot: `type_event_property`, `type_numerical`, `type_causal`, `type_quote`, `type_position`. En regresión, referencia = solo Event/Property. En FAMD, factores binarios. |
| Estrategia de verificación | `fact_checking_strategies` (array, 5 categorías, multi-etiqueta) | One-hot: `strategy_written_evidence`, `strategy_consultation`, `strategy_numerical_comparison`, `strategy_fact_checker_reference`, `strategy_satirical`. En confirmatorio: consulta, comparación numérica y (opcional) referencia; `satirical` tiene n=10 → colapsar con referencia o excluir. |
| Metadatos | `speaker` (271 únicos, 118 nulos), `reporting_source` (102 únicos, 84 nulos), `location_ISO_code` (27 únicos, 50 nulos), `claim_date_month` (8/9/10) | Derivar `has_speaker`, `has_reporting_source`, `source_social` (lista explícita de plataformas: Facebook, Twitter, Instagram, YouTube, etc.; revisar los 102 valores y documentar regla), `location_group` (US / IN / NG / Other / Unknown), `claim_month` (factor). En confirmatorio usar como mucho `has_speaker`, `has_location` y `source_social`; el resto, FAMD/sensibilidad. Descartar `claim_date_year` (constante). |
| Metadatos de curación | `required_reannotation`, `label` | Excluir de predictores principales. `label` solo modelo secundario/suplementaria. |

### 2.2 Features `evidence_gold`

- 26 columnas `qa_*_gold`: recuentos de preguntas/respuestas, cobertura, longitudes, URLs únicas, tipos de respuesta, medios de fuente.
- Uso en esta guía: **suplementarias** en FAMD (colorear/interpretar perfiles de disponibilidad de evidencia) y, opcionalmente, un análisis de sensibilidad restringido a E1/E4. No entran en los modelos principales ni en árboles que mezclan condiciones.
- Si se decide usarlas en un modelo restringido a E1, documentar que son propiedades de la evidencia mostrada y que no se extrapolan a E0/E2/E3.

### 2.3 Tabla de hipótesis y variables (propuesta)

| ID | Pregunta | Variables | Prueba |
|---|---|---|---|
| C1 | ¿Las características del claim explican el acierto más allá del diseño experimental? | Bloque de covariables de claim en M3 vs M2 | LRT del bloque + AIC/BIC + OR por SD |
| C2 | ¿La sensibilidad a la evidencia depende del tipo de claim? | `claim_type × evidence_condition` en M4 vs M3 | LRT del bloque + contrastes E1−E0 y E1−E3 por tipo (Holm) |
| C3 | ¿Hay gradiente de dificultad por complejidad del claim? | Longitud, profundidad sintáctica, densidad de entidades, etc. | OR por SD con IC 95 % (contrastes pre-especificados) |
| C4 | ¿La dificultad difiere por etiqueta verdadera y modera el efecto evidencia? (secundario) | `label` y `label × evidence_condition` | LRT + probabilidades marginales; marcar como descriptivo/circular |
| E1 | ¿Qué subgrupos de claims concentran errores? | Árboles | `glmtree`/`ctree` + perfiles de hojas con IC bootstrap |
| E2 | ¿Qué features aportan capacidad predictiva incremental? | RF design-only vs design+claim | AUC/Brier/log-loss con CV agrupada + importance |
| M1 | ¿Existen arquetipos de claims? | FAMD + clustering | Inercia/loadings + silueta + estabilidad bootstrap (ARI) |
| M2 | ¿El perfil de claim se asocia a distinto acierto? | Clústeres vs accuracy | Descriptivo + bootstrap por cluster; exploratorio |

---

## 3. Arquitectura de implementación

### 3.1 Flujo de datos

```
data/features/dev_claim_only.parquet ──┐
data/features/dev_evidence_gold.parquet ┼─► export-claim-features (Python)
data/features/dev_claim_features_manifest.json ┘        │
                                                         ▼
results/<run>/analysis/claim_features.csv + claim_features_manifest.json
                                                         │
results/<run>/analysis/{predictions,claims,clusters}.csv ┤
                                                         ▼
                                 R: 01b_load_claim_features.R
                                         │
        ┌────────────────────────────────┼─────────────────────────────┐
        ▼                                ▼                             ▼
08_claim_features.R            09_mixed_claim_models.R        10_tree_models.R
(descriptivas/QC)              (bloque confirmatorio)         (bloque exploratorio)
                                         │
                                         ▼
                              11_famd_claims.R (opción A)
                                         │
                                         ▼
                              12_claim_report.R (tablas/figuras/informe)
```

### 3.2 Nuevo comando Python: `export-claim-features`

Crear `scripts/export_claim_features.py` y registrarlo en `src/tfm_claim_detection/cli.py` (`"export-claim-features": "export_claim_features.py"`).

Responsabilidad:
- Leer `data/features/{split}_claim_only.parquet` y `{split}_evidence_gold.parquet`.
- Aplanar/derivar columnas para R:
  - mantener numéricas originales de `claim_only` (o al menos las del conjunto curado) y todas las `qa_*_gold`;
  - derivar one-hot de `claim_types` y `fact_checking_strategies`;
  - derivar `has_number`, `has_percent`, `has_currency`, `has_date_expression`;
  - derivar `pos_*_ratio` (count / `spacy_token_count`);
  - derivar `has_ner_*` para categorías con suficiente frecuencia;
  - derivar `has_speaker`, `has_reporting_source`, `source_social`, `location_group`, `claim_month`;
  - conservar `label` y `required_reannotation` marcadas como metadatos (no se usan por defecto como predictoras).
- Escribir `results/<run>/analysis/claim_features.csv` (o `--out-dir`) y `claim_features_manifest.json` con:
  - `schema_version`, fecha, commit, hashes de las fuentes (reutilizar hashes del manifiesto de features);
  - diccionario de columnas: tipo, fuente, transformación, grupo (`intrinsic`, `type`, `strategy`, `metadata`, `target`, `gold_evidence`);
  - validación: 491 filas, `claim_id` único, join 491/491 con `claims.csv`, comprobación de `label` coincidente, nulos por columna.
- Tests: `tests/test_export_claim_features.py` (one-hot multi-etiqueta, ratios, flags, join, sin duplicados).

Comando previsto:

```bash
uv run tfm-claim-detection export-claim-features \
  --split dev \
  --out-dir results/full/analysis
```

### 3.3 Carga y validación en R

Crear `analysis/R/01b_load_claim_features.R`:
- `readr::cols()` explícito para `claim_features.csv`.
- Validar 491 filas, `claim_id` único, misma población que `claims`/`predictions`, etiqueta coherente, sin columnas inesperadas.
- Exponer `claim_features` y listas de columnas por grupo (`claim_intrinsic_vars`, `claim_type_vars`, `claim_strategy_vars`, `claim_metadata_vars`, `claim_gold_vars`).
- No cargar features en el run `robustness` salvo que exista `claim_features.csv` en su carpeta (los bloques nuevos se ejecutan solo en `full`; guardar con `if (!identical(run_id, "full"))` como en `04_mixed_models.R`).

### 3.4 Paquetes R a añadir a `renv`

Actualmente el lock tiene solo `lme4`, `emmeans`, `broom.mixed`, `performance` entre los necesarios. Instalar y versionar:

```r
renv::install(c(
  "glmmTMB",      # modelos mixtos complejos si lme4 no converge
  "partykit",     # ctree, glmtree/mob
  "ranger",       # random forest
  "rsample",      # CV agrupada (o implementar folds a mano)
  "FactoMineR",   # FAMD, HCPC
  "factoextra",   # gráficos/extracción FAMD
  "cluster",      # silueta, validación
  "pdp",          # dependencia parcial (opcional)
  "pROC",         # AUC (o implementar con Wilcoxon)
  "ggrepel"       # etiquetas de gráficos (opcional)
))
renv::snapshot()
```

Notas:
- `FactoMineR` arrastra bastantes dependencias; comprobar que instala en R 4.5 y que no rompe `renv.lock`.
- Si se evita `rsample`, asignar folds por `cluster_id` con `set.seed(seed)` y una función propia; pero `rsample::group_vfold_cv` es más claro y testeable.
- `pdp`/`ggrepel` son opcionales; no bloquear los tres bloques por ellos.

### 3.5 Integración en el pipeline R

- `analysis/scripts/run_analysis.R`: añadir `source()` de `01b`, `08`, `09`, `10`, `11`, `12` después de `07_tables.R` (con guardas de `run_id` dentro de cada script nuevo).
- `analysis/scripts/run_all.sh`: no hace falta cambiar el flujo bootstrap; el análisis corre para `robustness` y `full`, y los scripts nuevos se auto-omiten en `robustness`.
- Salidas nuevas en `analysis/outputs/<run>/tables/`, `figures/`, `logs/` y `cache/`; guardar RDS de modelos en `models/` o `cache/` según convención existente.
- Semillas fijas (la global `seed` de `configs/project.yaml`); documentar en logs/manifiestos (`08_*_manifest.json`, etc.).

---

## 4. Bloque 1 — Confirmatorio: modelo mixto con covariables de claim

### 4.1 Objetivo

Medir si características intrínsecas del claim explican la probabilidad de acierto y moderan la sensibilidad a la evidencia, manteniendo el diseño experimental y la estructura de clustering. Es la extensión natural del `04_mixed_models.R` actual.

### 4.2 Preparación de datos

- Unir `predictions` (29.460) con `claim_features` por `claim_id`; verificar 1:1 y que las 491 claims tengan features.
- `correct <- as.integer(is_correct)`.
- Factores experimentales con los niveles actuales para comparabilidad:
  - `evidence_condition` (ref `E1`), `adaptation` (ref `zero_shot`), `family` (ref `ibm`), `size` (ref `small`).
- Covariables de claim (conjunto curado; no usar todas las 58):
  - Continuas transformadas y estandarizadas (z): `log_words = log1p(claim_word_count_regex)`, `claim_avg_word_length`, `syntactic_mean_tree_depth`, `syntactic_mean_dependency_distance`, `subordinate_ratio`, `entity_density_per_100_tokens` (revisar correlación entre ellas; si VIF > 5, retirar/reducir).
  - Binarias: `has_number`.
  - Tipo (one-hot): `type_numerical`, `type_causal`, `type_quote`, `type_position` (referencia: claims solo `Event/Property`). Documentar que son multi-etiqueta: cada coeficiente compara “tiene la etiqueta” vs “no la tiene”, ajustando por las demás.
  - Estrategia: `strategy_consultation`, `strategy_numerical_comparison`, `strategy_fact_checker_reference` (colapsar satírica si procede; documentar).
  - Metadatos: `has_speaker`, `has_location` (con Unknown como categoría, no eliminar filas), `source_social` si se decide incluir; el resto (location_group, month, reporting_source) solo sensibilidad o FAMD.
- Cálculo de z-scores y VIF **a nivel de claim** (491 filas), no de predicción.
- Decidir si se incluye `(1 | claim_id)` además de `(1 | cluster_id)`: con 491 claims en 479 clusters puede ser singular; probarlo, reportar si es singular y, si no aporta, mantener solo `cluster_id`. Alternativa robusta: `(1 | condition_key)` como efecto de celda experimental no modelado por los efectos fijos; usarlo solo como sensibilidad.
- No incluir `label` en M3–M4; `label` va en M5.

### 4.3 Secuencia de modelos

Ajustar toda la escalera con el mismo motor (`lme4::glmer` con `bobyqa` para continuidad con el análisis actual; si algún modelo extendido no converge, reajustar la escalera completa con `glmmTMB` y documentar; no mezclar LRT entre motores).

- **M0**: `correct ~ 1 + (1 | cluster_id)`
- **M1**: `correct ~ evidence_condition + adaptation + family + size + (1 | cluster_id)`
- **M2**: actual modelo de interacciones:
  `correct ~ evidence_condition * adaptation + family * size + size * evidence_condition + size * adaptation + (1 | cluster_id)`
- **M3**: M2 + bloque de covariables de claim (efectos principales) + `(1 | cluster_id)` (y `(1 | claim_id)` si se decide).
  - Comparar M3 vs M2 (C1): LRT del bloque, df, p, AIC/BIC, pseudo-R² (performance), OR por SD con IC 95 %.
- **M4**: M3 + `claim_type × evidence_condition` (bloque de interacciones; 4 tipos × 4 dummies de evidencia = 16 parámetros, o pre-especificar solo numérico y causal si se quiere reducir multiplicidad; se recomienda LRT ómnibus de todo el bloque y contrastes dirigidos).
  - C2: contraste de “beneficio de evidencia” por tipo: `(E1 − E0)` y `(E1 − E3)` para `type_numerical` vs `Event/Property`, y exploratorio para causal/quote/position; `emmeans` con `type = "response"`, ajuste Holm dentro de la familia de contrastes.
- **M5 (secundario)**: M3 + `label + label:evidence_condition` (dificultad por clase verdadera y moderación). Reportar como análisis descriptivo/de dificultad, no operativo.

Opcional de heterogeneidad (no bloqueante): random slope `(1 + evidence_condition | claim_id)` o `(1 | claim_id:evidence_condition)` si converge; si no, documentar y apoyarse en las interacciones por tipo de M4. Para varianza de efectos aleatorios, usar pruebas de mezcla (LRT con corrección o bootstrap paramétrico) y no interpretar p-valores ingenuos del test chi-cuadrado estándar.

### 4.4 Diagnósticos y robustez

- Convergencia (`optinfo`, mensajes), fit singular, número de observaciones/clusters/claims, ICC (`performance::icc`), colinealidad (`performance::check_collinearity`), correlación de features de claim, distribución de residuos por cluster (bins), proporción de acierto por nivel.
- Sensibilidad:
  1. M3 con `required_reannotation` excluida (ya lo está) y luego incluida solo como control.
  2. M4 usando tipo primario (regla documentada) vs one-hot multi-etiqueta.
  3. M3/M4 con `(1 | claim_id)` si no es singular; y con `(1 | condition_key)`.
  4. IC por bootstrap de clusters para los contrastes clave de C2 (B configurable, p. ej. 500–1000; reutilizar lógica de bootstrap existente si es viable).
  5. M3 sin `source_social`/metadatos.
- Múltiples comparaciones: C1–C4 pre-especificadas; contrastes dirigidos con Holm; cualquier interacción exploratoria adicional con FDR y etiquetada como exploratoria.

### 4.5 Salidas

Tablas en `analysis/outputs/full/tables/`:
- `08_claim_features_summary.csv` (descriptivas por claim; n, %, medias, nulos).
- `08_claim_features_collinearity.csv` (correlaciones > umbral, VIF).
- `09_mixed_claim_fit.csv` (M0–M5: n, clusters, AIC/BIC, logLik, LRT, singular, convergencia).
- `09_mixed_claim_coefficients.csv` (OR, IC 95 %, p; por variable).
- `09_mixed_claim_contrasts.csv` (contrastes por tipo × evidencia, marginales).
- `09_mixed_claim_hypotheses.csv` (C1–C4 con estimación, IC, p, p_adj, decisión).
- `09_mixed_claim_diagnostics.csv` (ICC, VIF, sensibilidad).
- Figuras: forest plot de OR; curva de probabilidad predicha por feature continua (E1 vs E0/E3); interacción tipo × evidencia; diagnóstico de residuos.
- Informe: `12_claim_report.md` (o sección en el informe consolidado) con narrativa, limitaciones y separación confirmatorio/exploratorio.

### 4.6 Criterios de aceptación

- 491/491 claims con features; 0 NaN en features usadas; matriz de diseño sin columnas constantes.
- Escalera M0–M5 convergida o singularidad documentada con justificación; todos los modelos comparables en un mismo motor.
- Resultados de C1–C4 con tamaño de efecto e IC, no solo p-valores.
- Reproducibilidad: semilla, versión de features (hash) y manifiesto guardados.

---

## 5. Bloque 2 — Exploratorio: árboles (CART y variantes)

### 5.1 Objetivo

Buscar heterogeneidad entre claims y subgrupos con mayor riesgo de error, e identificar qué features de claim aportan información más allá del diseño experimental. No es inferencia causal ni sustituye al mixto.

### 5.2 Preparación

- Unir `predictions` + `claim_features` (491 µ 29.460).
- Variables de diseño para el GLM/árbol: `evidence_condition`, `adaptation`, `family`, `size`. No usar `model_id` además de familia/tamaño (colineal); `condition_key` solo si se explora celda.
- Variables de partición: conjunto curado de `claim_only` (las mismas de 2.1, sin `label` ni `required_reannotation` en el árbol operativo; sin `qa_*_gold`).
- No incluir `p_a..p_d`, `predicted_confidence`, `is_correct` ni columnas derivadas de la predicción como predictoras en este bloque (eso es otro análisis de confianza/abstención).
- Tratamiento de nulos: `has_speaker`/`has_location`/`source_social` con categoría `Unknown`; no eliminar claims.

### 5.3 A. Árbol de partición basado en modelo (principal)

- `partykit::glmtree` (o `mob` con `family = binomial`):
  ```r
  tree_model <- glmtree(
    correct ~ evidence_condition + adaptation + family + size |
      log_words + claim_avg_word_length + syntactic_mean_tree_depth +
      subordinate_ratio + entity_density_per_100_tokens + has_number +
      type_numerical + type_causal + type_quote + type_position +
      strategy_consultation + strategy_numerical_comparison +
      has_speaker + source_social,
    data = model_df,
    family = binomial(link = "logit"),
    cluster = cluster_id,          # si la versión de partykit lo admite; si no, bootstrap por cluster
    control = mob_control(alpha = 0.01, minsplit = ..., minbucket = ..., maxdepth = 3)
  )
  ```
- Ajustar `minsplit`/`minbucket` con la regla de que cada hoja tenga al menos ~30–50 clusters (con 60 filas por claim, `minbucket` del orden de 2.000–3.000 filas). No hacer splits con hojas pequeñas que luego se sobreinterpretan.
- Si el árbol no hace ningún split con `alpha = 0.01`, es un resultado válido: “no hay evidencia de heterogeneidad por features de claim con la potencia disponible”. No bajar el umbral ad hoc sin declararlo exploratorio.
- Interpretación:
  - describir cada hoja terminal: nº de predicciones, claims, clusters, acierto global, acierto por evidencia/modelo, features que definen el camino, etiqueta verdadera (solo descriptiva);
  - diferencias entre hojas con IC bootstrap por cluster;
  - coeficientes GLM por hoja para ver si el efecto evidencia cambia entre hojas.
- Gráfico: `plot(tree_model)` a PNG (base) o tabla de reglas exportada; evitar depender de paquetes extra si no están.

### 5.4 B. Árbol condicional a nivel de claim (segmentación legible)

- Construir tabla por claim (491 filas): `accuracy = mean(is_correct)`, `n_eval = 60` (o accuracy restringida a E1, 12 predicciones por claim; decidir una y documentar; se puede hacer ambas).
- `partykit::ctree(accuracy ~ features, data = claim_df, weights = n_eval, control = ctree_control(alpha = 0.01, minsplit = 60, minbucket = 30))`.
- `ctree` reduce el sesgo de selección de variables del CART clásico y maneja mixtas sin one-hot manual.
- Reportar hojas con nº de claims ≥ 30; perfil de cada hoja; acierto medio con IC bootstrap por cluster; comparar con el árbol de predicciones.
- Alternativa binomial a nivel de claim: `glmtree(cbind(n_correct, n_total - n_correct) ~ 1 | features, family = binomial)`; produce tasas por hoja directamente. Elegir una implementación y documentarla.

### 5.5 C. Random forest con validación agrupada (importancia e incremental)

- `ranger` a nivel de predicción, con folds agrupados por `cluster_id` (`rsample::group_vfold_cv`, 5 folds; semilla fija). Nunca CV aleatoria por fila.
- Comparar tres especificaciones con los mismos folds y hiperparámetros:
  1. **Diseño solo**: `evidence_condition + adaptation + family + size`.
  2. **Diseño + features de claim**.
  3. **Solo features de claim** (para ver cuánto capturan por sí solas).
- Hiperparámetros: `probability = TRUE`, `num.trees = 500` en CV (1.000 en el ajuste final de importancia), `mtry` y `min.node.size` fijados a priori o con una rejilla pequeña (p. ej. `mtry = sqrt(p)`, `min.node.size = 1000`); documentar que no se hace tuning anidado exhaustivo por ser exploratorio.
- Métricas por fold: AUC, Brier, log-loss, calibración (intercepto/pendiente o ECE), accuracy; reportar media y dispersión entre folds. La métrica principal para comparar debería ser AUC/Brier, no accuracy (prevalencia 29 %).
- Importancia: `importance = "permutation"` en el modelo final; reportar ranking y dispersión entre folds; advertir que features correlacionadas (longitud, POS, NER) reparten importancia.
- Dependencia parcial (opcional, `pdp`): para 4–6 features top, sobre una muestra estratificada de filas de diseño (p. ej. restringir a E1 o promediar sobre el diseño observado); mostrar curvas con caveat de correlación. Si no se instala `pdp`, basta importancia + perfiles de hojas de `glmtree`.
- Comparar métricas de “diseño solo” vs “diseño + claim”: si no hay mejora, concluir que las features de claim tienen valor explicativo limitado más allá del diseño. Cuidado con presentar esto como prueba confirmatoria.

### 5.6 Diagnósticos y salvaguardas

- Tamaño mínimo de hoja/grupo; nº de claims y clusters por hoja; IC bootstrap.
- Semillas, versión de features, `ranger` versión, folds guardados en log.
- No usar `label` en el árbol operativo; si se hace un árbol descriptivo con `label`, etiquetarlo claramente y no reportarlo como modelo predictivo.
- Tiempo de ejecución: `glmtree` con 29.460 filas y ~14 variables de partición puede tardar; limitar `maxdepth = 3`, `alpha = 0.01`, `nproc`, y documentar tiempos. Si excede el presupuesto, reducir primero a árbol por claim (491 filas) y dejar el de predicción como opcional.
- Evitar conclusiones sobre hojas con <30 clusters; describir como hipótesis a confirmar.

### 5.7 Salidas

- `10_tree_glmtree_nodes.csv` (reglas, n predicciones/claims/clusters, acierto, IC).
- `10_tree_glmtree_leaf_models.csv` (coefs GLM por hoja si aplica).
- `10_tree_ctree_claim_nodes.csv` (segmentación por claim).
- `10_tree_cv_metrics.csv` (por fold y especificación).
- `10_tree_importance.csv` (importancia permutación, ranking, fold SD).
- `10_tree_partial_dependence.csv` (si se hace PDP).
- Figuras: árbol (PNG), importancia, PDP, acierto por hoja.
- Sección en `12_claim_report.md` etiquetada “Exploratorio”.

---

## 6. Bloque 3 — Multivariante, opción A: FAMD + clustering de claims

### 6.1 Objetivo

Construir una tipología de claims a partir de features mixtas (numéricas, binarias, categóricas) y describir si distintos perfiles concentran distinto acierto o distinta sensibilidad a la evidencia. Análisis descriptivo/exploratorio.

### 6.2 Datos y selección de variables

- Una fila por claim (491). No usar predicciones como filas.
- **Activas (cuantitativas)**: conjunto curado tras QC y correlación, transformando antes las asimétricas con `log1p` (longitud, longitudes de frase, counts; ratios y densidades ya están normalizadas). Ejemplo inicial:
  `log_words`, `claim_avg_word_length`, `mean_sentence_tokens`, `syntactic_mean_tree_depth`, `syntactic_mean_dependency_distance`, `subordinate_ratio`, `entity_density_per_100_tokens`, `pos_propn_ratio`, `pos_num_ratio`, `pos_verb_ratio`, `pos_pron_ratio` (ajustar si hay colinealidad alta).
- **Activas (cualitativas)**:
  - indicadores de tipo (factores sí/no): numérico, causal, quote, position, event_property (one-hot para no perder multi-etiqueta);
  - estrategia: consulta, comparación numérica, referencia/verificación, escrita; colapsar `satirical` con referencia o “otras”;
  - `has_number`, `has_percent`, `has_currency`, `has_date_expression` (como factores o binarias; FAMD acepta binarias como cuantitativas; si se tratan como cualitativas, cuidado con la métrica);
  - `has_speaker`, `source_social` (sí/no/unknown), `location_group` (US/IN/NG/Other/Unknown), `claim_month` (8/9/10, opcional).
  - Codificar **Missing/Unknown como nivel explícito** para evitar NA en FAMD (no usar imputación implícita sin documentar).
- **Suplementarias (no definen el espacio)**:
  - `label`, `required_reannotation`;
  - `accuracy_all` y `accuracy_E1` a nivel de claim (agregadas de `predictions`; proyectarlas como variables suplementarias para ver dónde se sitúan los claims más difíciles);
  - opcionalmente features `qa_*_gold` seleccionadas (p. ej. `qa_question_count_gold`, `qa_answer_coverage_gold`, `qa_answer_word_count_total_gold`, `qa_unique_source_url_count_gold`) como suplementarias para interpretar perfiles; nunca como activas en un modelo predictivo.
- Excluir de activas: `label`, `required_reannotation`, `claim_date_year`, `claim_id`, `split`, `orig_index`, `duplicate_group_id`, `claim` (texto), `claim_date_raw`, `speaker`/`reporting_source`/`location_ISO_code` crudos (usar derivadas), y features con >90 % ceros no colapsadas.

### 6.3 Análisis factorial

- `FactoMineR::FAMD(data_active, sup.var = indices_sup, ncp = 10, graph = FALSE)`.
- Decisiones:
  - nº de dimensiones: autovalores > 1, codo del screeplot o inercia acumulada (p. ej. ≥ 40–50 %), documentando la regla;
  - interpretar dimensiones con contribuciones/cos² (`factoextra::fviz_famd_var`, `fviz_contrib`) y `FactoMineR::dimdesc` para cuantitativas/cualitativas;
  - revisar outliers en coordenadas (|coord| > 3–4 SD) y decidir transformación/winsorización o mantener con sensibilidad, sin borrar claims sin justificación;
  - gráficos: scree, biplot con etiquetas solo de categorías/variables (no 491 claims), mapa de claims coloreado por clúster y por etiqueta (suplementaria).
- Guardar coordenadas de claims y loadings/contribuciones.

### 6.4 Clustering

- Método principal: `FactoMineR::HCPC(res_famd, nb.clust = -1, graph = FALSE, min = 3, max = 8)` (o k elegido combinando silueta, tamaño mínimo ≥ 40 claims e interpretabilidad; no usar k=2 automático si no es informativo).
- Alternativa/comparación: Ward sobre las primeras k dimensiones de FAMD (`hclust(..., method = "ward.D2")`) y k-means con semilla; comparar con ARI entre métodos.
- Validación:
  - silueta media (`cluster::silhouette`) y tamaño de cada clúster;
  - estabilidad bootstrap: B≈100–200 remuestreos de claims, reajustar FAMD+HCPC (o al menos HCPC sobre las dimensiones fijas) y calcular ARI frente a la partición original; reportar media/percentiles. Documentar si se reajusta todo o solo el clustering;
  - revisar que ningún clúster dependa de 1–2 claims extremos.
- Perfilado de clústeres:
  - tabla con n, % del total, distribución de tipo de claim, estrategia, etiqueta, longitud media, sintaxis, entidades, etc.;
  - qué variables/categorías distinguen cada clúster (v.test/cos², diferencia de medias estandarizadas, proporciones);
  - etiquetar los clústeres con nombres descriptivos (“claims numéricos/financieros”, “citas y declaraciones”, etc.) solo si están respaldados por los datos; no forzar interpretación.
- Relación con rendimiento:
  - por clúster: accuracy media global y por condición/modelo, IC 95 % por bootstrap de clusters; distribución de etiquetas y de errores;
  - test exploratorio: Kruskal-Wallis/permutación sobre accuracy por claim entre clústeres, o modelo mixto `correct ~ profile + evidence_condition + ... + (1|cluster_id)` con contrastes FDR; recordar que los clústeres se derivaron de las mismas features → inferencia descriptiva, no confirmatoria;
  - correlación de dimensiones FAMD con accuracy por claim (Spearman) con IC bootstrap; proyectar accuracy como suplementaria en el biplot.
  - comparar también acierto en E1 (condición de referencia) para no mezclar el efecto de la condición.

### 6.5 Salidas

- `11_famd_eigenvalues.csv`, `11_famd_loadings.csv`, `11_famd_contributions.csv`.
- `11_famd_claim_coordinates.csv`, `11_famd_clusters.csv` (claim_id, clúster, dimensiones, accuracy suplementaria).
- `11_famd_cluster_profiles.csv`, `11_famd_cluster_accuracy.csv`.
- `11_famd_stability.csv` (silueta, ARI bootstrap, comparación Ward/k-means).
- Figuras: `11_famd_scree.png`, `11_famd_biplot.png`, `11_famd_cluster_map.png`, `11_famd_dendrogram.png`, `11_famd_accuracy_by_cluster.png`.
- Sección en `12_claim_report.md` etiquetada “Exploratorio/descriptivo”.

---

## 7. Orden de ejecución (hitos)

### Hito 0 — Preparación (antes de los bloques)
- [ ] Revisar y documentar las features derivadas y reglas de agrupación (`source_social`, `location_group`, colapso de estrategias, NER raras).
- [ ] Implementar `scripts/export_claim_features.py` + CLI + tests; ejecutar para `full`.
- [ ] Implementar `01b_load_claim_features.R` con validaciones y listas de variables.
- [ ] Añadir paquetes a `renv` y verificar instalación.
- [ ] Crear `08_claim_features.R`: QC, descriptivas, nulos, correlaciones/VIF, tabla de features por claim; generar `08_*` y diccionario.

### Hito 1 — Bloque confirmatorio
- [ ] Unir features a predicciones; construir variables finales y z-scores a nivel de claim.
- [ ] Ajustar M0–M5 (mismo motor), diagnósticos, LRT, OR, contrastes C1–C4.
- [ ] Sensibilidades y bootstrap de clusters para contrastes clave.
- [ ] Tablas/figuras/informe del bloque; revisar que no haya fuga de `label`/`evidence_gold`.

### Hito 2 — Bloque exploratorio
- [ ] `glmtree` de predicciones con diseño en GLM y features como particionadores (regla de hojas ≥30–50 clusters).
- [ ] `ctree`/`glmtree` a nivel de claim; exportar hojas y perfiles.
- [ ] `ranger` con CV agrupada (3 especificaciones) + métricas + importancia (y PDP opcional).
- [ ] Documentar resultados nulos/limitados como tales.

### Hito 3 — Bloque multivariante opción A
- [ ] Construir matriz activa/suplementaria; FAMD con regla de dimensiones.
- [ ] HCPC + comparación Ward/k-means + silueta + estabilidad bootstrap.
- [ ] Perfiles de clúster y relación con accuracy (bootstrap por cluster, descriptivo).
- [ ] Gráficos e interpretación.

### Hito 4 — Integración y cierre
- [ ] `12_claim_report.R` con tablas consolidadas e informe `12_claim_report.md`.
- [ ] Añadir scripts a `run_analysis.R`; probar `TFM_RUN_ID=full Rscript scripts/run_analysis.R` con B reducido si hace falta.
- [ ] Actualizar `analysis/README.md` y `docs/pipeline.md` (nuevo comando, scripts, outputs, paquetes).
- [ ] Revisar reproducibilidad: hashes de features, manifiestos, semillas, sesiones de R (`sessionInfo`) y tiempos.
- [ ] Revisar narrativa: qué es confirmatorio (C1–C4), qué es exploratorio (árboles, FAMD), qué es descriptivo/circular (label, reannotation, gold evidence).

---

## 8. Riesgos y decisiones que conviene cerrar antes de codificar

| Riesgo / decisión | Propuesta por defecto | Alternativa |
|---|---|---|
| `evidence_gold` contamina condiciones sin evidencia | Excluir de los tres bloques principales; solo suplementaria en FAMD y sensibilidad E1 | Análisis separado solo E1/E4, claramente etiquetado |
| `label` como predictor | Modelo secundario M5/suplementaria, nunca operativo | Excluir del todo si el tribunal puede leerlo como circular |
| `claim_types` multi-etiqueta | One-hot con Event/Property como referencia; reportar regla | Tipo primario con regla explícita (pierde 74 claims multi-tipo) |
| `required_reannotation` | No usar como predictor principal | Sensibilidad/descriptivo |
| Metadatos con nulos (`speaker`, `location`, `reporting_source`) | Categoría `Unknown` explícita; no borrar claims | Imputación (no recomendada sin justificar) |
| `lme4` no converge con RE extra/slopes | Mantener `(1|cluster_id)`; usar `glmmTMB` para la escalera completa si hace falta | Reportar solo modelos convergentes con nota |
| Árboles con hojas pequeñas | `minbucket` ≈ 2.000–3.000 filas / ≥30–50 clusters; `alpha = 0.01`, `maxdepth = 3` | Árbol a nivel de claim (491 filas) como principal si el de predicción tarda demasiado |
| Clústeres inestables / k forzado | Silueta + tamaño ≥40 + ARI bootstrap; no forzar k=2 | Reportar inestabilidad y usar solo dimensiones FAMD descriptivamente |
| Paquetes nuevos pesados (`FactoMineR`) | Probar instalación en renv antes de depender de ellos | Implementar PCA/ACM con `prcomp`/base y clustering Ward en base R como plan B |
| Tiempo de ejecución | Añadir variables de entorno para B de bootstrap/árboles/ranger si hace falta, como ya se hace con `TFM_BOOTSTRAP_B` | Ejecutar solo en run `full` (guardas) |

---

## 9. Criterios de aceptación finales

1. `claim_features.csv` generado con manifiesto y hash; 491 filas, `claim_id` único, join 491/491 con claims y predicciones.
2. Ningún modelo principal usa `evidence_gold` fuera de E1/E4 ni `label`/`required_reannotation` como predictores operativos.
3. Todo contraste con features de claim usa clustering (efectos aleatorios, CV agrupada o bootstrap por cluster).
4. Bloque 1: M0–M5 comparables, convergencia documentada, C1–C4 con efectos e IC, tablas y figuras.
5. Bloque 2: árboles con reglas de tamaño mínimo, CV agrupada, importancia; resultados nulos reportados sin sobreinterpretar.
6. Bloque 3: FAMD con regla de dimensiones, clústeres validados (silueta/ARI), perfiles y accuracy por clúster con IC.
7. `run_analysis.R` corre de extremo a extremo en `full` sin romper `robustness`; documentación actualizada y `renv.lock` versionado.

---

## 10. Anexo: archivos previstos

```text
scripts/export_claim_features.py
src/tfm_claim_detection/cli.py                       (añadir comando)
tests/test_export_claim_features.py
analysis/R/01b_load_claim_features.R
analysis/R/08_claim_features.R
analysis/R/09_mixed_claim_models.R
analysis/R/10_tree_models.R
analysis/R/11_famd_claims.R
analysis/R/12_claim_report.R
analysis/scripts/run_analysis.R                     (source de nuevos scripts)
analysis/README.md
docs/pipeline.md
results/full/analysis/claim_features.csv
results/full/analysis/claim_features_manifest.json
analysis/outputs/full/tables/08_*.csv ... 12_claim_report.md
analysis/outputs/full/figures/09_*.png ... 11_*.png
analysis/outputs/full/logs/08_*_manifest.json ...
```
