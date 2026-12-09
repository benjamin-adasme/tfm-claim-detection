# Diseño metodológico TFM AVeriTeC

## Contexto
- Tenemos un escenario fijo que es AVeriTeC. Provee tres splits de datos: train, dev y test. Train y dev contienen la información completa de cada claim. Además hay claims duplicados dentro de train y dev y algunos claims repetidos entre si. 
- Hemos decido enfocarnos solo en la predicción de veracidad de un claim, descartando el problema mayor de recuperación de evidencia (y el de detección de claims)
- Además hemos enfocado nuestro interés en la aplicación de SLM para la predicción 
- Por tanto, como elementos disponibles para "jugar" tenemos:
	- El dataset en sus tres splits (dos completamente anotados)
	- Modelos SLM para verificación de afirmaciones
	- Todos los ajustes posibles de los datos y los SLM: qué datos incluir (claim, evidence, metadata) y sus formatos, prompts, ejemplos (in-context learning), etc. 

## Pregunta de investigación
>¿Cómo se comportan los modelos de lenguaje pequeños en tareas de predicción de veracidad condicionados por la evidencia, familia y escala del modelo, prompting y otros factores de variabilidad?

### Preguntas específicas
- ¿Qué efecto tiene proveer evidencia gold en el rendimiento de un SLM en claim verification?
- ¿Qué tan sensibles son los SLM a la factores como la relevancia, suficiencia y composición de la evidencia?
- ¿Cómo varía la performance de los SLM entre escalas (tamaño de parámetros) y familias?
- ¿Qué estabilidad alcanzan las predicciones frente la disponibilidad de evidencia?
- ¿Cómo se relacionan la calibración y la incertidumbre predictiva con los errores de verificación?

## Hipótesis iniciales

- H1 - Efecto de la evidencia: proveer de evidencia gold debería mejorar la performance del modelo frente a la predicción sin evidencia
- H2 - Sensibilidad a la evidencia: Las predicciones cambiarán diferente frente a evidencia pertinente, irrelevante o incompleta
- H3 - Efecto de escala: los modelos de mayor escala (más parámetros) presentarán un mejor rendimiento frente a aquellos de menor escala, aunque condicionado a la familia del modelo. 
- H4: efecto del prompting: proveer ejemplos en prompts few-shot modificará el rendimiento y la sensibilidad a la evidencia respecto a los prompts zero-shot 
- H5 - robustez: existirá variabilidad asociada a la formulación del prompt, la selección de ejemplos y la organización de la evidencia. 
- H6 - incertidumbre: Los errores de verificación estarán relacionados con diferencias en la confianza predictiva y en la calibración, aunque la relación entre confianza y corrección podrá variar según la clase

## Objetivos

### Objetivo general:
Analizar la capacidad de los modelos de lenguaje pequeños (SLM) para utilizar evidencia en el proceso de verificación de afirmaciones dentro del pipeline de automated fact-checking, estudiando los efectos de disponiblidad, escala, estrategias de prompting, y robustez de las predicciones

### Objetivos específicos
1. Construir un entorno reproducible de experimentación sobre el dataset AVeriTeC
2. Cuantificar el efecto de proporcionar evidencia gold en la predicción de veracidad
3. Evaluar la sensibilidad de los modelos ante cambios en la disposición de la evidencia
4. Comparar el rendimiento de modelos de lenguaje de diferente tamaño y familia
5. Analizar el efecto del aprendizaje en contexto y estilos de prompting (zero-shot vs few-shot)
6. Evaluar la robustez ante modificaciones en el prompt y la presentación de evidencia
7. Analizar la calibración y la incertidumbre predictiva.
8. Caracterizar los errores por clase y por tipo de evidencia.
9. Estimar estadísticamente los efectos observados y su incertidumbre.

## Diseño de investigación: tareas y decisiones

### 1. Definición de la unidad de análisis y preparación de los datos

El dataset está ordenando a partir de claims, y la literatura también reconoce esta unidad como la base del fact-checking. Sin embargo, el análisis reciente del dataset identifica que hay claims exactos duplicados y otros near-duplicates. La opción más simple es asegurarse que no haya claims idénticos fuera de cada conjunto, para evitar fugas de información
Como el dataset original solo tiene anotadas completamente las versiones train y dev, creo que es bueno trabajar con train+dev y crear nuevas particiones:

- Train: crear una partición nueva con train_nuevo = 85% y calib = 15%. Aquí hay que cuidar que no queden claims idénticos en train/calib que estén también en dev
- Dev: set con 500 claims que será test_nuevo.
- test: descartado para el experimento, pues no contiene data anotada

### 2. Experimentos principales
Con la información disponible, me interesa probar las siguientes configuraciones experimentales.

| Código | Condición                                               | Entrada                              | Propósito                               |
| ------ | ------------------------------------------------------- | ------------------------------------ | --------------------------------------- |
| E0     | Sin evidencia                                           | Claim solamente                      | Rendimiento sin evidencia proporcionada |
| E1     | Evidencia gold original                                 | Claim + QA completo                  | Condición de referencia                 |
| E2     | Evidencia gold sin respuestas                           | Claim + preguntas, sin respuestas    | Efecto de la estructura QA              |
| E3     | Evidencia irrelevante de otro claim                     | Claim + QA irrelevante               | Dependencia de la evidencia pertinente  |
| E4     | Evidencia gold original junto a evidencia de otro claim | Claim + QA completo + QA irrelevante | Control de interferencia                |

Para introducir evidencia irrelevante hay que evaluar opciones como introducir una QA aleatoria, una similar de un claim del mismo tema, emparejarlas por entidad. Esto está por definirse. 

La cantidad de evidencia a implementar deberá ser toda la disponible con un tope (probablemente 10). En el análisis descriptivo vimos que el máximo de preguntas es de 16, aunque un 95% tiene 6 preguntas o menos. 

### 3. Modelos elegidos

Dada la lista conversada, agrupé los modelos por escala de parámetros, para crear comparaciones entre modelos similares. 

| Familia | Nivel | Modelo                          | Parámetros | Contexto |
| ------- | ----- | ------------------------------- | ---------- | -------- |
| Qwen    | I     | Qwen3.5-2B                        | 2B         | 262k     |
| Qwen    | II    | Qwen3.5-9B                        | 9B         | 262k     |
| Mistral | I     | Ministral-3-3B-Instruct-2512    | 3B         | 256k     |
| Mistral | II    | Ministral-3-8B-Instruct-2512    | 8B         | 256k     |
| IBM     | I     | ibm-granite/granite-3.3-2b-instruct | 2B         | 8k       |
| IBM     | II    | ibm-granite/granite-3.3-8b-instruct | 8B         | 8k       |
Quité de la evaluación los modelos Gemma porque cuentan una arquitectura diferente que complica la comparación en escala. Por ejemplo, los modelos Gemma 4 tienen un conteo de parámetros efectivos y otro con embeddings, por tanto no hay una equivalencia similar en cantidad de parámetros con los otros modelos. Sería más conveniente incluir algún modelo de Gemma 2 pero perdemos la actualidad. 
También es importante no perder de vista que la cantidad de parámetros no es la única diferencia entre los modelos. Hay muchos otros factores, y la escala es solo una forma de agruparlos, que es relevante, pero no la única explicativa de posibles diferencias entre los modelos. 

Las últimas modificaciones fueron:
- Reemplazamos los modelos de Nvidia nemotron por los de IBM, debido a que la arquitectura era totalmente diferente para aplicar a generación de texto.
- Así todos los modelos se usaran con bf16 y desactivando la opción thinking cuando esté disponible. 
- Única excepción que es necesario documentar: Ministral 3 8B corre en float32 por problemas por error en bf16.


Baselines:
- Etiqueta más frecuente
- BERT model fine-tuned

Importante: la inclusión de BERT fine-tuned tiene sentido solo como comparación de rendimiento, y no responde a las preguntas o hipótesis de investigación, que están enfocadas en desarrollas las características específicas de los SLM frente a la evidencia. Por tanto solo sería un baseline externo, solo para las pruebas de claim solo y claim + QA. 

### 4. Estrategias de supervisión y diseño de promt


El diseño del prompt también puede ser un factor de varianza en las respuestas, aunque aquí creo que podemos simplificar y usar una plantilla común tipo "You are a fact-checking assistant. Decide the veracity of the claim using the provided evidence.", y luego probar diferentes instrucciones experimentales. 

Tenemos dos variantes: zero-shot y few-shot. 
- Zero-shot: el sistema recibe instrucción, clases definidas, el claim y la evidencia
- Few-shot: junto a lo anterior se entregan ejemplos etiquetados. La estrategia más plausible es entregarle al modelo una cantidad balanceada de ejemplos por clase. Mi sugerencia es trabajar solo con 4 ejemplos fijos (1 por clase), considerando que los ejemplos consumen tokens de contexto
 
El formato de salida deberá estar formateado también, idealmente como JSON restringido para facilitar la extracción. 

Para resultados lo más deterministas posibles la temperatura del modelo será fijada en 0. 
### 5. Mediciones de robustez y sensibilidad

Importante es medir cómo los modelos performan pero también si son sensibles a la configuración definida previamente. En ese sentido, propongo los siguientes análisis de sensibilidad.

- Sensibilidad al orden de la evidencia: comparando orden original, orden inverso,  orden aleatorio.
- Sensibilidad a la cantidad de evidencia: se selecciona *k* evidencia y estudiamos como cambian las métricas (Macro-F1, Recall por clase, frecuencia de Not enough information)
- Sensibilidad a evidencia irrelevante


### 6. Métricas

#### 6.1 Rendimiento predictivo

| Métrica             | Función                                           | Prioridad                  |
| ------------------- | ------------------------------------------------- | -------------------------- |
| Macro-F1            | Rendimiento equilibrado entre clases              | Principal                  |
| F1 por clase        | Identificar fortalezas y debilidades específicas  | Principal                  |
| Balanced accuracy   | Rendimiento medio por clase en términos de recall | Secundaria                 |
| Accuracy            | Proporción total de predicciones correctas        | Secundaria                 |
| Matriz de confusión | Caracterizar errores entre clases                 | Principal para diagnóstico |
#### 6.2 Métricas de sensibilidad a la evidencia
 - Cambio en la predicción: proporción de claims que cambia de etiqueta
 - Mejora del rendimiento: evalúa si cambio de predicciones produce una mejora global

#### 6.3 Métricas de robustez
- Estabilidad de la etiqueta
- DIstancia entre distribuciones predictivas
- Degradación de rendimiento

#### 6.4 Métricas de calibración
- Brier score multiclase
- Log-loss
- Expected calibration error
- Reliability diagrams

## Balance general de experimentos

#### Experimento principal

$$3\ \text{familias} \times 2\ \text{niveles}\times 2\ \text{regímenes}\times 5\ \text{entradas} =60\ \text{condiciones}$$

| Familia | Nivel | Régimen   | E0  | E1  | E2  | E3  | E4  |
| ------- | ----- | --------- | --- | --- | --- | --- | --- |
| A       | I     | Zero-shot | ✓   | ✓   | ✓   | ✓   | ✓   |
| A       | I     | Few-shot  | ✓   | ✓   | ✓   | ✓   | ✓   |
| A       | II    | Zero-shot | ✓   | ✓   | ✓   | ✓   | ✓   |
| A       | II    | Few-shot  | ✓   | ✓   | ✓   | ✓   | ✓   |
| B       | I     | Zero-shot | ✓   | ✓   | ✓   | ✓   | ✓   |
| B       | I     | Few-shot  | ✓   | ✓   | ✓   | ✓   | ✓   |
| B       | II    | Zero-shot | ✓   | ✓   | ✓   | ✓   | ✓   |
| B       | II    | Few-shot  | ✓   | ✓   | ✓   | ✓   | ✓   |
| C       | I     | Zero-shot | ✓   | ✓   | ✓   | ✓   | ✓   |
| C       | I     | Few-shot  | ✓   | ✓   | ✓   | ✓   | ✓   |
| C       | II    | Zero-shot | ✓   | ✓   | ✓   | ✓   | ✓   |
| C       | II    | Few-shot  | ✓   | ✓   | ✓   | ✓   | ✓   |


$$60\ \text{condiciones} \times 500 \ \text{dev set} = 30000\ \text{predicciones} $$
#### Experimentos de robustez

**Orden de la evidencia**

| Condición | Manipulación    |
| --------- | --------------- |
| O0        | Orden original  |
| O1        | Orden inverso   |
| O2        | Orden aleatorio |

**Cantidad de evidencia**

| Condición | Evidencia disponible                                  |
| --------- | ----------------------------------------------------- |
| Q0        | 100% de los pares QA tras la política de truncamiento |
| Q1        | 50% de los pares QA                                   |
| Q2        | 25% de los pares QA                                   |
La selección en Q1 y Q2 será aleatoria con semilla fija para que se aplique de la misma manera a todas las condiciones. 

**Evidencia irrelevante**

Comparaciones a partir de los experimentos E3 y E4. 
- E1 frente a E3: efecto de sustituir evidencia relevante por irrelevante
- E1 frente a E4: efecto de añadir evidencia irrelevante a evidencia relevante

**Tamaño del experimento de robustez**

| Perturbación               | Condiciones adicionales |
| -------------------------- | ----------------------- |
| Orden: inverso y aleatorio | 2 × 2 × 6 = 24          |
| Cantidad: 50% y 25%        | 2 × 2 × 6 = 24          |
| **Total adicional**        | **48**                  |

$$48\ \text{condiciones robustez} \times 500 \ \text{dev set} = 24000\ \text{predicciones}  $$
## Hipótesis  operacionales

- H1 - Contribución de las respuestas: incorporar pares de evidencia QA mejora el rendimiento de los modelos  $$ F1_{\text{macro}}(E1)>F1_{\text{macro}}(E2) $$
- H2 - Contribución de la evidencia relevante: la evidencia relevante produce un rendimiento superior al obtenido con evidencia irrelevante. $$ F1_{\text{macro}}(E1)>F1_{\text{macro}}(E3) $$
- H3 - Resistencia a la evidencia irrelevante: incorporar evidencia irrelevante junto a la relevante produce una variación en el rendimiento y las predicciones, aunque limitada $$ F1_{\text{macro}}(E1)\approx F1_{\text{macro}}(E4) $$
- H4 - Efecto del few-shot: el formato few-shot mejora el rendimiento respecto al zero-shot $$ F1_{\text{macro}}(FewShot,E1)>F1_{\text{macro}}(ZeroShot,E1) $$
- H5 - diferencias entre familias: existen diferencias entre las familias de modelos, manteniendo constante el tamaño, aunque no se puede afirmar a priori si alguna es superior.
- H6 - estabilidad frente al orden: la reorganización de los pares de QA no genera cambios sistemáticos de las predicciones
- H7 - Sensibilidad frente a la cantidad de evidencia: la reducción de la cantidad de evidencia afecta el rendimiento y aumenta la incertidumbre predictiva.
- H8 Escala de los modelos: Los modelos de escala grande presentan un macro-F1 superior al de los modelos de escala pequeña.
- H9 - Diferencia entre familias y escalas: La diferencia de rendimiento entre escalas varía según la familia de modelos.
- H10 Relación escala y evidencia: La escala modera el efecto de la condición de evidencia sobre el rendimiento de clasificación.


## Análisis estadístico

### Estructura de los datos experimentales
| Variable             | Descripción                              |
| -------------------- | ---------------------------------------- |
| `claim_id`           | Identificador del claim                  |
| `cluster_id`         | Grupo de claims relacionados, si procede |
| `model_id`           | Identificador del modelo                 |
| `family`             | Familia del modelo                       |
| `size`               | Tamaño aproximado                        |
| `input_condition`    | Tipo de entrada                          |
| `evidence_condition` | Condición de evidencia                   |
| `adaptation`         | Zero-shot o few-shot                     |
| `seed`               | Semilla experimental                     |
| `y_true`             | Etiqueta real                            |
| `y_pred`             | Etiqueta predicha                        |
| `probabilities`      | Probabilidades por clase                 |
| `valid_output`       | Indicador de salida válida               |
| `latency`            | Latencia                                 |
| `input_tokens`       | Tokens de entrada                        |
| `output_tokens`      | Tokens de salida                         |
### Resumen de métricas
- Principal: Macro-F1: sensible a clases desbalanceadas
- Secundarias: 
	- Accuracy
	- Balanced accuracy
	- Precision, recall y F1-score por clase
	- Matriz de confusión
	- Distribución de etiquetas predichas
- Métricas de incertidumbre y calibración;
	- Brier-score multiclase
	- Expected Calibration Error
	- Entropía predictiva
- Métricas de robustez
	- Prediction stability: proporción de claim que conservan la etiqueta
	- Label change rate: proporcion de claims cuya etiqueta cambia
	- Diferencia entre macro-F1 entre condicion original y perturbada
	- Matriz de transición de etiquetas

### Comparación por bootstrap pareado

Para estimar incertidumbre una opción viable es hacer un bootstrap pareado por claim, con 5000 réplicas. Así es posible comparar las diferencias entre condiciones, estimando su incertidumbre. 
El remuestreo se realizará por claim, manteniendo emparejadas las predicciones de todas las condiciones experimentales para cada observación. Cuando existan grupos de claims duplicados o semánticamente equivalentes, el remuestreo se realizará por cluster, preservando la dependencia entre observaciones relacionadas.
Asimismo, en cada réplica se recalculará el F1-Macro para ambas condiciones 

### Contrastes de hipótesis
Dadas las hipótesis operacionales, se proponen los siguientes contrastes

| Hipótesis | Contraste                                                                     | Procedimiento                                                 |
| --------- | ----------------------------------------------------------------------------- | ------------------------------------------------------------- |
| H1        | E1 − E2                                                                       | Bootstrap pareado                                             |
| H2        | E1 − E3                                                                       | Bootstrap pareado                                             |
| H3        | E1 − E4                                                                       | TOST / IC de equivalencia                                     |
| H4        | Few-shot − zero-shot                                                          | Bootstrap pareado                                             |
| H5        | Diferencias entre familias                                                    | Contraste global y comparaciones por pares                    |
| H6        | O0 − O1/O2                                                                    | Estabilidad y bootstrap                                       |
| H7        | Q0 − Q1/Q2                                                                    | Bootstrap y análisis de transiciones                          |
| H8        | Diferencia entre escalas en E1, promediada sobre las familias y los regímenes | Bootstrap pareado                                             |
| H9        | Contraste de la interacción entre familia y escala                            | Boostrap de diferencias entre familias                        |
| H10       | Contraste de la interacción entre escala y condición de evidencia             | Diferencia de diferencias  en macro-F!, con bootstrap pareado |
Además podemos aplicar correción de Holm en comparaciones múltiples dentro de cada grupo de hipótesis. 

### Modelo de efectos mixtos
Esto es novedoso y creo que puede darle mayor valor estadístico. Permitiría estudiar simultáneamente los diferentes efectos de los experimentos, asumiendo la heterogeneidad de cada claim. Con una variable independiente binaria 

$$ Y_{ij}= \begin{cases} 1 & \text{si el modelo clasifica correctamente el claim}\\ 0 & \text{en caso contrario} \end{cases}$$
Podríamos aplicar una regresión logística de efectos mixtos
$$ \begin{aligned} \operatorname{logit}(P(Y_{ij}=1))={}& \beta_0+ \beta_1 Evidence_{ij}+ \beta_2 Regime_{ij}\\ 
&+\beta_3 Family_{ij} +\beta_4 Scale_{ij} \\ 
&+\beta_5(Evidence \times Regime)_{ij} + \beta_6(Family \times Scale) \\ 
&+\beta_7(Scale \times Evidence) + \beta_8(Scale \times Regime) + u_i \end{aligned}$$

- $i$: claim
- $j$: configuración experimental
- Evidence: representación de entrada.
- Regime: zero-shot o few-shot.
- Family: familia del modelo.
- Scale: Tamaño del modelo
- u_i: intercepto aleatorio asociado al claim.

### Calibración e incertidumbre predictiva
Evaluación secundaria de calibración, útil pero sería un extra, siguiendo los pasos:

1. Definir una correspondencia fija entre A/B/C/D y las cuatro clases.
2. Verificar que las cuatro alternativas se tokenizan de forma compatible en cada modelo.
3. Obtener sus puntuaciones logarítmicas condicionadas al mismo contexto.
4. Normalizar las puntuaciones entre las cuatro alternativas.
5. Ajustar temperature scaling utilizando calib.
6. Evaluar la calibración final en dev.
