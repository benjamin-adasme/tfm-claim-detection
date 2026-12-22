# Cierre estadístico B1.4–B1.8

Resumen curado de los bloques B1.4–B1.8 del análisis en R. Los artefactos
completos (tablas, figuras, logs y caché) se regeneran en
`analysis/outputs/{full,robustness}/`, que está ignorado por git. Este documento
fija las cifras y decisiones que deben citarse en la memoria.

## 1. Alcance y artefactos

| Bloque | Contenido | Salidas principales |
|---|---|---|
| B1.4 | Multiplicidad, tests globales y sensibilidad TOST | `07_hypotheses*.csv`, `04_mixed_model_global_tests.csv`, `07_tost_sensitivity.csv` |
| B1.5 | Calibración por clase, corrección y condición | `02_calibration_by_class.csv`, `02_calibration_by_correctness.csv`, `02_calibration_by_condition.csv` |
| B1.6 | Sensibilidad H6/H7 por `n_qa` original | `05_robustness_nqa_sensitivity.csv`, `05_robustness_*_nqa{2,3,4}.csv` |
| B1.7 | Efectos aleatorios alternativos y diagnósticos | `04_mixed_model_random_effects.csv`, `04_mixed_model_diagnostics.csv`, `04_mixed_model_collinearity.csv` |
| B1.8 | Regresión completa del pipeline | `analysis/outputs/`, `renv::status()` |

Reproducción:

```bash
cd analysis
./scripts/run_all.sh          # B = 5000, semilla 42
```

## 2. Multiplicidad y decisiones

- **Holm** dentro de cada familia `bloque × métrica × método`.
- **Holm global confirmatorio** como sensibilidad sobre los contrastes primarios
  de H1, H2, H4, H5, H8, H9 y H10 (`p_adjusted_confirmatory`).
- **H6/H7** son exploratorias: Benjamini–Hochberg como ajuste principal; Holm
  queda disponible en `p_adjusted_holm`.
- **H3** se excluye de Holm y se decide por equivalencia (TOST).
- Los p-valores bootstrap tienen un suelo de `2/(B+1) = 0,0004`; la columna
  `at_resolution_limit` marca esas filas.

El ajuste solo cambia una decisión no trivial:

| Contraste | p bruto | p Holm | Decisión sin ajustar | Decisión ajustada |
|---|---:|---:|---|---|
| `H5_small_ibm_minus_qwen_at_E1` (macro-F1, bootstrap) | 0,028 | 0,056 | diferencia negativa | sin evidencia clara |

El resto de decisiones primarias se mantiene. Las decisiones de H3 pasan de
"diferencia positiva" a **no equivalencia**, que es la lectura correcta.

Resumen de decisiones primarias (run `full`):

| Bloque | Contraste primario | Estimación | IC 95 % | p ajustado | Decisión |
|---|---|---:|---|---:|---|
| H1 | E1 − E2 (macro-F1) | 0,185 | [0,162; 0,207] | 0,0004 | diferencia positiva |
| H2 | E1 − E3 (macro-F1) | 0,320 | [0,297; 0,342] | 0,0004 | diferencia positiva |
| H3 | E1 − E4 (TOST ±0,05) | 0,080 | [0,066; 0,095] | — | no equivalencia |
| H4 | few − zero en E1 (macro-F1) | −0,038 | [−0,056; −0,020] | 0,0004 | diferencia negativa |
| H5 | IBM − Qwen, pequeño (prob.) | 0,040 | [0,021; 0,060] | 4,2e-05 | diferencia positiva |
| H8 | grande − pequeña (macro-F1) | 0,208 | [0,183; 0,232] | 0,0004 | diferencia positiva |
| H9 | IBM − Qwen, efecto escala (prob.) | 0,023 | [0,009; 0,037] | 0,002 | diferencia positiva |
| H10 | DiD escala × evidencia (macro-F1) | 0,068 | [0,053; 0,083] | 0,0004 | diferencia positiva |

Las filas de H5, H8 (escala probabilística) y H9 resumen un contraste
representativo: esos bloques contienen varios contrastes por pares
preespecificados (6, 4 y 3 respectivamente), todos incluidos en el Holm
confirmatorio. El detalle completo está en `07_hypotheses.csv`.

Contraste de escalas métricas: en H5 (IBM − Qwen, modelos pequeños) y H9
(IBM − Qwen, efecto de escala) la macro-F1 no detecta diferencia
(p = 0,056 y p = 0,310 tras ajuste), mientras que la diferencia de probabilidad
predicha sí es positiva y significativa. No es una contradicción: macro-F1 es
una métrica de decisión agregada y la probabilidad media es una métrica de
salida del modelo; ambas deben interpretarse por separado.

## 3. Tests globales del modelo mixto

Tests ómnibus `emmeans` sobre el modelo primario
`(1 | cluster_id)`. Para familia se contrastan las comparaciones por pares.

| Bloque | Término | gl1 | Estadístico | p |
|---|---|---:|---:|---:|
| H4 | adaptación en E1 | 1 | 38,19 | 6,4e-10 |
| H5 | familia en E1, tamaño pequeño | 2 | 905,52 | < 1e-300 |
| H5 | familia en E1, tamaño grande | 2 | 105,91 | 1,0e-46 |
| H8 | escala en E1 | 1 | 546,69 | 6,6e-121 |
| H9 | interacción familia × escala | 2 | 749,58 | < 1e-300 |
| H10 | interacción escala × evidencia | 4 | 98,72 | 3,5e-84 |

Los `gl1 = 2` en familia reflejan dependencia lineal entre los tres contrastes
por pares. Todos los efectos globales son compatibles con los contrastes
individuales.

## 4. Equivalencia H3 (TOST)

| Fuente | Margen | p TOST | ¿Equivalencia? |
|---|---:|---:|---|
| Bootstrap pareado | 0,03 | 1,000 | no |
| Bootstrap pareado | 0,05 | 1,000 | no |
| Bootstrap pareado | 0,075 | 0,759 | no |
| Bootstrap pareado | 0,10 | 0,004 | sí |
| Bootstrap pareado | 0,125 | 0,0002 | sí |
| Modelo mixto | 0,05 | ≈1,000 | no |
| Modelo mixto | 0,10 | 0,809 | no |
| Modelo mixto | 0,125 | 0,023 | sí |

Con el margen primario ±0,05 la conclusión es **no equivalencia**: la evidencia
gold adicional (E4 frente a E1) cambia el rendimiento de forma no trivial. Solo
márgenes ≥ 0,10 (bootstrap) o ≥ 0,125 (modelo mixto) permitirían afirmar
equivalencia, y esos márgenes son sustantivamente grandes para macro-F1.

## 5. Calibración por clase y corrección

La confianza apenas distingue aciertos de errores:

| Modelo | Confianza en aciertos | Confianza en errores | Brecha de sobreconfianza en errores |
|---|---:|---:|---:|
| granite_2b | 0,734 | 0,704 | 0,704 |
| granite_8b | 0,804 | 0,659 | 0,659 |
| mistral_3b | 0,548 | 0,510 | 0,510 |
| mistral_8b | 0,664 | 0,597 | 0,597 |
| qwen_2b | 0,652 | 0,654 | 0,654 |
| qwen_9b | 0,812 | 0,831 | 0,831 |

En `qwen_2b` y `qwen_9b` los errores reciben incluso más confianza media que los
aciertos. Es decir, la probabilidad máxima no es una señal fiable de corrección.

Calibración específica por clase (verdadera) — extremos por modelo:

| Modelo | Clase con mayor infraconfianza | Brecha | Clase con mayor sobreconfianza | Brecha |
|---|---|---:|---|---:|
| granite_2b | Refuted | +0,572 | Conflicting/Cherrypicking | −0,506 |
| granite_8b | Refuted | +0,362 | Not Enough Evidence | −0,277 |
| mistral_3b | Refuted | +0,274 | Not Enough Evidence | −0,188 |
| mistral_8b | Refuted | +0,406 | Not Enough Evidence | −0,393 |
| qwen_2b | Refuted | +0,538 | Not Enough Evidence | −0,502 |
| qwen_9b | Refuted | +0,431 | Not Enough Evidence | −0,528 |

Patrón consistente: la clase **Refuted** recibe mucha menos probabilidad de la
que su recall justificaría, mientras que **Not Enough Evidence** y
**Conflicting/Cherrypicking** reciben probabilidad muy superior a su recall. El
desajuste es estructural y afecta a los seis modelos.

## 6. Robustez H6/H7 según `n_qa` original

`n_qa` se reconstruye desde `data/experiments/constructed_evidence.json` porque
el export principal no lo incluye. Los subconjuntos son: todos (491 claims),
`n_qa ≥ 2` (373), `n_qa ≥ 3` (201) y `n_qa ≥ 4` (100).

| Hipótesis | Subconjunto | Estimación | IC 95 % | p |
|---|---|---:|---|---:|
| H6 orden inverso: Δ macro-F1 | todos | −0,001 | [−0,012; 0,012] | 0,907 |
| H6 orden aleatorio: Δ macro-F1 | todos | −0,003 | [−0,013; 0,008] | 0,605 |
| H6 inverso − aleatorio: Δ macro-F1 | todos | 0,002 | [−0,006; 0,011] | 0,626 |
| H6 inverso − aleatorio: estabilidad | todos | −0,022 | [−0,031; −0,014] | 0,0004 |
| H6 inverso − aleatorio: estabilidad | `n_qa ≥ 3` | −0,054 | [−0,073; −0,034] | 0,0004 |
| H6 inverso − aleatorio: estabilidad | `n_qa ≥ 4` | −0,026 | [−0,054; 0,002] | 0,070 |
| H7 50 %: Δ macro-F1 | todos | −0,057 | [−0,074; −0,039] | 0,0004 |
| H7 25 %: Δ macro-F1 | todos | −0,070 | [−0,089; −0,051] | 0,0004 |
| H7 25 % − 50 %: Δ macro-F1 | todos | −0,014 | [−0,025; −0,003] | 0,010 |
| H7 25 % − 50 %: Δ macro-F1 | `n_qa ≥ 4` | −0,071 | [−0,108; −0,032] | 0,0008 |
| H7 50 %: Δ macro-F1 | `n_qa ≥ 4` | −0,028 | [−0,065; 0,008] | 0,137 |

Lectura:

- El **orden** no altera la macro-F1 de forma sistemática (H6), pero sí la
  estabilidad de etiqueta: el orden inverso es ligeramente menos estable que el
  aleatorio (−0,022). La diferencia se concentra en subconjuntos con `n_qa`
  intermedio y deja de ser concluyente con `n_qa ≥ 4`.
- La **cantidad** sí degrada el rendimiento (H7): 25 % y 50 % de evidencia bajan
  la macro-F1, y 25 % es peor que 50 %. La brecha 25 % − 50 % crece con la
  evidencia disponible (−0,071 con `n_qa ≥ 4`), lo que respalda que la
  degradación depende realmente de cuántos pares QA se eliminan.
- La entropía no muestra cambios sistemáticos en ningún subconjunto.

## 7. Diagnósticos y efectos aleatorios

Modelo primario `(1 | cluster_id)`: convergencia correcta, no singular,
sobredispersión de Pearson 0,932 (sin sobredispersión), VIF máximo 1,018 en el
modelo de solo efectos principales.

| Variante | logLik | AIC | BIC | ICC ajustada | LRT vs cluster |
|---|---:|---:|---:|---:|---|
| `(1 | cluster_id)` | −13428,76 | 26899,52 | 27073,63 | 0,251 | — |
| `(1 | claim_id)` | −13416,23 | 26874,46 | 27048,57 | 0,257 | — |
| `(1 | cluster_id/claim_id)` | −13411,28 | 26866,56 | 27048,96 | 0,255 | χ² = 34,96; gl = 1; p = 3,4e-9 |

El modelo anidado mejora AIC/BIC y el LRT indica varianza adicional a nivel de
claim. Como el LRT de componentes de varianza es conservador (el parámetro está
en la frontera), el p-valor debe leerse como cota superior. **La estructura
primaria se mantiene `(1 | cluster_id)`** por decisión preespecificada; el
modelo anidado queda como sensibilidad, no como reemplazo automático.

El VIF de 107 en el modelo con interacciones es estructural (los términos de
interacción se expresan frente a los efectos principales) y no indica
colinealidad sustantiva; por eso se reporta el VIF del modelo de efectos
principales como diagnóstico válido.

## 8. Verificación de reproducibilidad (B1.8)

- `./scripts/run_all.sh` completa ambos runs sin errores ni warnings.
- Comparación contra la ejecución previa: **49 tablas idénticas** byte a byte en
  valores numéricos; solo `07_hypotheses.csv` cambia de forma (12 → 27 columnas)
  manteniendo intactas las 11 columnas numéricas originales.
- Cambios de decisión esperados: H3 pasa a "no equivalencia" y
  `H5_small_ibm_minus_qwen` (macro-F1) deja de ser significativa tras Holm.
- 35 tablas nuevas, ninguna tabla previa desaparece.
- `renv::status()`: "No issues found -- the project is in a consistent state."

## 9. Limitaciones

- El suelo de p bootstrap (0,0004) impide reportar magnitudes menores; los IC y
  tamaños de efecto siguen siendo informativos.
- `n_qa` original no está en el export principal y se reconstruye por join; el
  `n_qa` del run de robustez es posterior a la perturbación y no sirve para
  enmascarar.
- Con 25 % de evidencia, muchos claims con pocos pares QA quedan con el mismo
  subconjunto que con 50 %, lo que atenúa la diferencia entre ambas condiciones.
- El LRT de efectos aleatorios anidados es conservador; se usa como diagnóstico.
- La calibración se describe, no se corrige, dentro del alcance B1.4–B1.8:
  no se aplica temperature scaling en estas tablas. La corrección post-hoc
  posterior (temperature scaling `calib` → `dev`) se documenta en
  `reports/calibration/CALIBRATION_REPORT.md` y en las tablas
  `08_calibration_*` del análisis R.
