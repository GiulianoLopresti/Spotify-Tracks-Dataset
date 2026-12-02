# Informe técnico — EP3: Predicción de popularidad en Spotify Tracks (Caso C)

## 1. Descripción del problema y objetivos

[COMPLETAR: descripción en palabras del estudiante — motivación del problema de negocio y contexto del Caso C]

**Objetivos técnicos**
- Segmentar el catálogo con aprendizaje no supervisado (referencia: K-Means sobre variables de audio).
- Predecir la popularidad con regresión, en dos escenarios (`con_ceros` y `sin_ceros`).
- Identificar el Top 20 % de canciones más populares con clasificación.
- Comparar los enfoques con el mismo KPI por ranking y auditar el sesgo por género.

## 2. KPIs

El KPI común a todos los enfoques es **Recall@20 %, Precision@20 % y Lift sobre Test, calculados por ranking** (se seleccionan las 20 % de canciones con mayor puntuación, no se usa un umbral de 0,5). Es lo único directamente comparable entre regresión y clasificación.

Además se reportan RMSE, MAE y R² (regresión) y AP_CV (selección del modelo de clasificación).

## 3. Fuentes de datos

- Dataset de Spotify Tracks (`dataset.csv`). [COMPLETAR: descripción en palabras del estudiante — origen, licencia y fecha de descarga]
- Particiones: `con_ceros` Train 65.074 y Test 16.269; `sin_ceros` Train 61.230 y Test 15.308.
- Tras el preprocesamiento hay 31 variables para el escenario principal.
- Umbral de éxito para clasificación: popularidad ≥ 53, calculado solo en Train. Distribución en Train: 79,25 % clase 0 y 20,75 % clase 1; en Test: 79,42 % y 20,58 %.

## 4. Análisis exploratorio (EDA)

[COMPLETAR: descripción en palabras del estudiante — hallazgos principales del EDA]

Dato confirmado: en el Test `con_ceros`, 961 de 16.269 canciones (5,91 %) tienen `popularity=0`.

## 5. Metodología CRISP-DM

[COMPLETAR: descripción en palabras del estudiante — cómo se mapearon las fases (comprensión del negocio, de los datos, preparación, modelado, evaluación y despliegue) a los pasos 0 a 7 del proyecto]

## 6. Desarrollo de modelos

**No supervisado.** K-Means sobre variables de audio (K=7) es el resultado final de referencia ("Enfoque A"). Se probó K-Prototypes (variables mixtas: audio + `track_genre` + `key` + `mode` + `time_signature` + `duration_min` + `n_artistas` + `explicit`) como alternativa, con 4 valores de `gamma` (0.5, 2.0, 4.5, 9.0), evaluados con AMI (información mutua ajustada, que corrige por azar) en vez de pureza modal cruda.

| Métrica | K-Means audio (Enfoque A, referencia) | K-Prototypes, mejor gamma (2.0) |
|---|---:|---:|
| AMI contra `macro_genero` | **0,134** | 0,128 |
| AMI contra `track_genre` | **0,179** | 0,181 |
| Silueta (audio) | **0,200** | 0,145 |

*Fuente: celda 50 del notebook `02_Preparacion_y_No_Supervisado.ipynb`, sección "Enfoque A — referencia".*

Incluso en su mejor punto, K-Prototypes no supera a K-Means-audio en alineación con el género (AMI prácticamente empatado) y sí pierde cohesión acústica (silueta 0,145 vs 0,200). Subir `gamma` por encima de 2.0 degrada ambas métricas simultáneamente (silueta llega a ser negativa en gamma=9.0). La causa más probable es que la distancia categórica de K-Prototypes (tipo Hamming) no distingue similitud semántica entre los 114 valores de `track_genre`, por lo que ponderarla más no mejora la segmentación. Se mantiene K-Means-audio como resultado final.

**Regresión.** Se compararon Ridge, Random Forest y Gradient Boosting en dos escenarios, con CV=5. Random Forest gana por RMSE_CV en ambos:

| Escenario | RMSE_CV | MAE | R² Test |
|---|---:|---:|---:|
| con_ceros | 14,540 | 10,047 | 0,438 |
| sin_ceros | 12,119 | 8,670 | 0,539 |

`con_ceros` es el escenario de despliegue operativo (catálogo completo); `sin_ceros` es el benchmark de capacidad predictiva. Excluir el 5,91 % de canciones con `popularity=0` mejora sustancialmente el ajuste (ver sección 8), más de lo que su tamaño relativo haría esperar — ese tramo tiene MAE=26,335 frente a 6-15 en el resto de la escala, y al entrar al cálculo de RMSE (que penaliza errores al cuadrado) arrastra el error global de forma desproporcionada.

**Clasificación Top 20 %.** Se compararon Logistic Regression, Random Forest, HistGradientBoosting y un ensamble Voting (soft), sobre el escenario `con_ceros` (catálogo completo). Random Forest gana por AP_CV.

## 7. Optimización de hiperparámetros y ensamble

Búsqueda aleatoria con `RandomizedSearchCV`, CV=5, comparando hiperparámetros por defecto contra los optimizados:

| Modelo (regresión) | RMSE_CV default | RMSE_CV tuned | Hiperparámetros ganadores |
|---|---:|---:|---|
| Ridge | 15,0721 | 15,0720 | `alpha=5.0` |
| Random Forest | 14,6125 | 14,5398 | `n_estimators=300, min_samples_split=10, min_samples_leaf=1, max_features=1.0, max_depth=20` |
| Gradient Boosting | 14,7608 | 14,7376 | `max_iter=300, max_depth=10, learning_rate=0.05, l2_regularization=0.1` |

En los tres casos la optimización mejora (o iguala, en Ridge) el RMSE_CV respecto a los valores por defecto, con la mayor ganancia en Random Forest (14,6125 → 14,5398).

**Ensamble (clasificación):**

| Modelo (clasificación) | AP_CV | Lift@20 % |
|---|---:|---:|
| Random Forest | 0,6558 | 2,879× |
| HistGradientBoosting | 0,6518 | 2,929× |
| Voting (soft) | 0,6519 | 2,903× |
| Logistic Regression | 0,6097 | 2,727× |

El ensamble Voting (soft), que promedia las probabilidades de los tres modelos base, se probó y descartó: su AP_CV (0,6519) no supera al de Random Forest (0,6558) y cuesta 1,3 veces más en tiempo de inferencia. HistGradientBoosting y Voting muestran un Lift algo mayor en Test (2,929× y 2,903× respectivamente), pero la diferencia es de unas décimas y la selección oficial del modelo se hace por AP_CV con datos de validación cruzada en Train, no por esta cifra — es una variabilidad esperada entre ejecuciones por el entrenamiento paralelo de los modelos basados en árboles, documentada y sin efecto sobre cuál modelo se elige.

## 8. Evaluación de resultados

Cifras de `comparacion_final_enfoques.csv` (archivo congelado de la ejecución final):

| Enfoque | N (Test) | Recall@20 % | Precision@20 % | Lift | Cobertura |
|---|---:|---:|---:|---:|---|
| Regresión con_ceros (RF) | 16.269 | 53,32 % | 54,86 % | 2,666× | Completo |
| Regresión sin_ceros (RF) | 15.308 | 60,01 % | 61,79 % | 3,000× | Solo positivos |
| Clasificación Top 20 % (RF) | 16.269 | 57,59 % | 59,25 % | 2,879× | Completo |

La clasificación selecciona 3.254 canciones (20,0 % del Test) en todos los modelos evaluados.

**Auditoría ética.** `jazz-soul-funk` es el género peor servido en ambos enfoques: MAE 16,960 en regresión (n=506, el MAE más alto de los 9 macro-géneros), y en clasificación, TPR 0,681 con 18,0 % de selección en el ranking frente a 28,5 % de tasa real de éxito (cobertura relativa de apenas 63,2 % de su propio mérito). `world-regional` es el género menos seleccionado en términos absolutos (11,0 % del ranking), pero está cerca de su tasa real de éxito, por lo que no constituye evidencia fuerte de sesgo adicional — a diferencia de `jazz-soul-funk`, donde dos métricas independientes (TPR bajo y sub-representación relativa) convergen en el mismo diagnóstico.

## 9. Conclusiones, limitaciones y recomendaciones

**Conclusión.** Se recomienda la **Clasificación Top 20 % (Random Forest)** como solución de producción: cubre el catálogo completo y supera a la regresión `con_ceros` en Recall (+4,27 pp), Precision (+4,39 pp) y Lift (+0,213) — ambas evalúan la misma población de 16.269 canciones, por lo que esta comparación sí es directa. La regresión `sin_ceros` tiene el Lift más alto en términos absolutos (3,000×), pero evalúa una población distinta (solo canciones con popularidad positiva, 15.308 de 16.269), por lo que se documenta como benchmark de techo predictivo y no como comparación 1 a 1. La regresión `con_ceros` queda como referencia del enfoque original del proyecto. Ningún enfoque se declaró ganador por una sola métrica: se consideró conjuntamente el Lift, la cobertura de catálogo y los hallazgos de la auditoría ética.

**Limitaciones**
- Ambigüedad de género: 16,5 % de los grupos consolidados (`track_name`+`artists`) contienen más de un `track_genre` entre sus filas originales; en el 96,7 % de los casos de `track_id` repetido con múltiples géneros, la popularidad está empatada entre las filas duplicadas, por lo que el género que prevalece queda determinado por el orden de aparición en el archivo original, no por un criterio musical.
- Popularidad cero: 5,91 % del Test tiene `popularity=0`; su error de predicción (MAE=26,335) es desproporcionadamente alto frente al resto de la escala (6-15) y penaliza el RMSE global más de lo que su tamaño relativo sugeriría.
- K-Prototypes (variables mixtas) no superó a K-Means sobre audio en alineación con género, pese a usar `track_genre` explícitamente como insumo — ver sección 6.
- El ensamble Voting (soft) no superó a Random Forest individual en el criterio oficial de selección (AP_CV), y además cuesta 1,3× más en inferencia.
- Variabilidad de unas décimas de punto porcentual entre ejecuciones del mismo código, atribuible al entrenamiento paralelo (`n_jobs>1`) de los modelos basados en árboles — no cambia el ordenamiento cualitativo entre enfoques ni el modelo seleccionado en ningún caso observado.
- Sesgo hacia `jazz-soul-funk` en ambos enfoques supervisados (regresión y clasificación), consistente entre dos métricas independientes.

**Recomendaciones**
- [COMPLETAR: descripción en palabras del estudiante — acciones sugeridas al negocio]
