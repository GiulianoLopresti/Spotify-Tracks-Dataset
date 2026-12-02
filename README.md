# Predicción de popularidad de canciones en Spotify

## Caso C — Inteligencia musical y predicción de popularidad

**Asignatura:** MLY1101 — Machine Learning, Evaluación Parcial N.º 2  
**Metodología:** CRISP-DM

## Resumen

Este proyecto estudia cómo priorizar canciones de un catálogo de Spotify para orientar la inversión en promoción editorial y marketing. Compara regresión de popularidad, clasificación de las canciones pertenecientes al 20 % de mayor éxito y segmentación no supervisada a partir de atributos de audio. La solución se plantea como apoyo para ordenar y revisar un catálogo, no como mecanismo automático de asignación de presupuesto ni como predicción exacta del éxito comercial.

El resultado operativo recomendado por el informe es **clasificación Top 20 % con Random Forest**, seleccionado por su mayor Average Precision en validación cruzada (AP_CV = 0,6558). En la evaluación congelada sobre Test, el ranking de clasificación obtiene Recall@20 % de 57,59 %, Precision@20 % de 59,25 % y Lift de 2,879×. Para comparar sobre la misma población, la regresión Random Forest `con_ceros` obtiene 53,32 %, 54,86 % y 2,666×, respectivamente. El umbral de clasificación es popularidad ≥ 53 y se calcula usando Train.

La evaluación también advierte una brecha de error y de cobertura desfavorable para `jazz-soul-funk`. Por ello, las puntuaciones deben interpretarse junto con la auditoría por género y con revisión editorial humana.

## Problema de negocio y objetivos

Una discográfica o distribuidora digital necesita priorizar de forma escalable qué canciones revisar para promoción, playlists o A&R, sin evaluar manualmente cada pista. Los atributos de audio y los metadatos permiten construir un ranking inicial; sin embargo, popularidad también depende de factores que no están en este dataset, como la notoriedad del artista, el marketing, la fecha de lanzamiento y la viralidad.

Objetivos:

- Preparar los datos y evaluar modelos evitando fuga de información entre Train y Test.
- Comparar regresión de `popularity` en dos escenarios: `con_ceros` y `sin_ceros`.
- Clasificar y ordenar las canciones para identificar el Top 20 % de éxitos.
- Explorar segmentos sonoros mediante aprendizaje no supervisado.
- Comparar enfoques con métricas de ranking y auditar diferencias de error y selección por `macro_genero`.

## Datos

Se utiliza el Spotify Tracks Dataset (`dataset.csv`), obtenido del conjunto publicado en Kaggle: https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset. La descripción del proyecto identifica 114.000 filas y 21 columnas en el dataset original. Incluye metadatos como `track_name`, `artists`, `album_name` y `track_genre`; `popularity` (0–100), que es el objetivo supervisado; y atributos como `danceability`, `energy`, `loudness`, `speechiness`, `acousticness`, `instrumentalness`, `liveness`, `valence`, `tempo`, `key`, `mode`, `time_signature`, `duration_ms` y `explicit`.

La fuente no aporta variables de contexto comercial (por ejemplo, gasto de promoción, fecha de lanzamiento, streams históricos o inclusión en playlists editoriales). Los archivos consultados no registran la licencia del dataset ni la fecha concreta de descarga; no se hacen afirmaciones sobre esos datos.

Después de la consolidación de duplicados semánticos, el análisis trabaja con canciones agrupadas por `track_name` y `artists`. El informe documenta estas particiones:

| Escenario | Train | Test | Uso |
|---|---:|---:|---|
| `con_ceros` | 65.074 | 16.269 | Catálogo operativo completo |
| `sin_ceros` | 61.230 | 15.308 | Benchmark de predicción entre canciones con popularidad positiva |

En el Test `con_ceros`, 961 de 16.269 canciones (5,91 %) tienen popularidad igual a cero. El umbral de la clase positiva se fijó en 53 —calculado únicamente con Train—. En Train, la clase 0 representa 79,25 % y la clase 1, 20,75 %; en Test representan 79,42 % y 20,58 %, respectivamente.

## Estructura del proyecto

La organización lógica de los artefactos documentados es:

```text
proyecto-spotify/
├── data/
│   ├── raw/dataset.csv
│   └── processed/                 # datos limpios y particiones Train/Test
├── notebooks/
│   ├── 01_EDA.ipynb
│   ├── 02_Preparacion_y_No_Supervisado.ipynb
│   └── 03_Modelado_Supervisado_y_Eval.ipynb
├── src/
│   ├── config.py
│   ├── preprocessing.py
│   ├── pipeline.py
│   ├── unsupervised.py
│   ├── model_training.py
│   └── model_evaluation.py
├── models/                        # modelos y transformadores serializados, si se generan
├── images/                        # figuras, si se generan
├── results/metrics/               # métricas y comparaciones, si se generan
├── README.md
└── requirements.txt
```

Los nombres de carpetas de resultados indican los artefactos previstos por el proyecto; su presencia depende de la ejecución. El dataset no se redistribuye con este README: coloque el archivo fuente en `data/raw/dataset.csv` antes de ejecutar el flujo.

### Módulos de `src/`

- `config.py`: configuración compartida, incluido `RANDOM_STATE = 42` y `TEST_SIZE = 0.20`.
- `preprocessing.py`: limpieza, consolidación de duplicados y preparación de variables y particiones.
- `pipeline.py`: composición de transformaciones y estimadores; emplea codificación según la familia del modelo.
- `unsupervised.py`: transformaciones de audio, reducción de dimensionalidad y clustering.
- `model_training.py`: ajuste y búsqueda de hiperparámetros de modelos supervisados.
- `model_evaluation.py`: métricas, comparación de enfoques y evaluaciones de ranking y auditoría.

## Instalación y ejecución

Se requiere Python y las dependencias declaradas en `requirements.txt`.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Ejecute los notebooks desde la raíz del proyecto, en este orden, para que las etapas de exploración, preparación y modelado sigan el flujo de datos:

1. `notebooks/01_EDA.ipynb` — inspección de datos, calidad, distribuciones y duplicados.
2. `notebooks/02_Preparacion_y_No_Supervisado.ipynb` — limpieza y preparación, particiones y experimentos no supervisados.
3. `notebooks/03_Modelado_Supervisado_y_Eval.ipynb` — regresión, clasificación, evaluación y auditoría.

Para abrir Jupyter, si no está instalado en el entorno:

```bash
pip install jupyter
jupyter notebook
```

Los nombres y resultados concretos de archivos intermedios deben seguir las rutas que utilice la versión del notebook ejecutada. No se debe ejecutar un módulo como script suponiendo que exporta datos si esa versión no define tal operación.

## Metodología y decisiones

### Flujo CRISP-DM

El trabajo cubre la comprensión del negocio y de los datos, la preparación, el modelado y la evaluación; la entrega documenta el despliegue conceptual mediante notebooks, código y artefactos reproducibles. Los pasos 0–7 del proyecto se agrupan en esas fases: definición de objetivos y criterios; auditoría y EDA; limpieza, ingeniería de variables y particionado; experimentación no supervisada y supervisada; comparación y análisis ético; documentación de la solución. No se atribuye una puesta en producción efectiva.

### Preparación y control de fuga

- Se eliminan registros con nulos estructurales y canciones con `duration_ms = 0`; valores anómalos de `tempo` y `time_signature` se tratan como faltantes para su imputación.
- Se construyen, entre otras, `duration_min`, `n_artistas`, `es_colaboracion` y `macro_genero`. `macro_genero` se reserva para auditoría y no se usa como predictor supervisado.
- Se quitan duplicados exactos por `track_id` y se consolidan duplicados semánticos identificados por `track_name` y `artists`. Las variables de audio se agregan con promedio simple, la popularidad con el máximo del grupo, el número de versiones como conteo y las categorías mediante moda determinista. No se ponderan atributos con popularidad.
- El split se realiza después de consolidar duplicados y antes de ajustar imputación, escalado o codificación. La estratificación por tramos de popularidad busca preservar su distribución.
- Los transformadores se ajustan con Train y se aplican a Test sin volver a estimarlos con esa partición.

### Modelos supervisados

En regresión se compara un baseline con Ridge, Random Forest y Gradient Boosting (HistGradientBoostingRegressor), con validación cruzada de cinco particiones. Se incluyen los escenarios `con_ceros` y `sin_ceros`. La selección del Top 20 % por clasificación compara Logistic Regression, Random Forest, HistGradientBoosting y Voting soft; la selección oficial del clasificador se basa en AP_CV en Train, no en el Lift observado en Test.

Para las categóricas, Ridge usa One-Hot Encoding; los modelos de árboles emplean Target Encoding para `track_genre` y One-Hot Encoding para variables de baja cardinalidad. Los pipelines de transformación forman parte del proceso de entrenamiento, para evitar que información de validación o Test determine sus ajustes.

### Aprendizaje no supervisado

El resultado de referencia es K-Means con K=7, utilizando variables de audio. Se contrasta como alternativa K-Prototypes sobre variables mixtas y distintos valores de gamma. La comparación usa AMI frente a `macro_genero` y `track_genre`, además de silueta en el espacio de audio:

| Métrica | K-Means audio, K=7 | K-Prototypes, gamma=2,0 |
|---|---:|---:|
| AMI frente a `macro_genero` | 0,134 | 0,128 |
| AMI frente a `track_genre` | 0,179 | 0,181 |
| Silueta de audio | 0,200 | 0,145 |

K-Prototypes no mejora la alineación de manera sustantiva y presenta menor silueta acústica, por lo que se conserva K-Means sobre audio como referencia. El clustering describe agrupaciones de atributos sonoros; no debe interpretarse como predicción de popularidad.

## Resultados

### Regresión

Las cifras de la siguiente tabla corresponden a Random Forest en los escenarios evaluados. El informe reporta RMSE_CV; también presenta MAE y R² de Test.

| Escenario | RMSE_CV | MAE Test | R² Test | N Test |
|---|---:|---:|---:|---:|
| `con_ceros` | 14,540 | 10,047 | 0,438 | 16.269 |
| `sin_ceros` | 12,119 | 8,670 | 0,539 | 15.308 |

El escenario `con_ceros` es el adecuado para representar el catálogo completo. `sin_ceros` es un benchmark de otra población, no una comparación directa con el primero. El informe señala que las observaciones de popularidad cero tienen MAE de 26,335, muy superior al rango de 6–15 indicado para el resto de la escala; su inclusión penaliza el RMSE global.

La búsqueda aleatoria de hiperparámetros con CV=5 documenta estos resultados:

| Modelo de regresión | RMSE_CV por defecto | RMSE_CV optimizado | Parámetros optimizados |
|---|---:|---:|---|
| Ridge | 15,0721 | 15,0720 | `alpha=5.0` |
| Random Forest | 14,6125 | 14,5398 | `n_estimators=300`, `min_samples_split=10`, `min_samples_leaf=1`, `max_features=1.0`, `max_depth=20` |
| Gradient Boosting | 14,7608 | 14,7376 | `max_iter=300`, `max_depth=10`, `learning_rate=0.05`, `l2_regularization=0.1` |

### Ranking y clasificación Top 20 %

El KPI común es Recall@20 %, Precision@20 % y Lift en Test, seleccionando por ranking el 20 % de mayor puntuación. No se aplica un umbral fijo de probabilidad de 0,5. La tabla presenta los valores del archivo congelado de comparación final documentado en el informe:

| Enfoque | N Test | Recall@20 % | Precision@20 % | Lift | Cobertura |
|---|---:|---:|---:|---:|---|
| Regresión Random Forest `con_ceros` | 16.269 | 53,32 % | 54,86 % | 2,666× | Completa |
| Regresión Random Forest `sin_ceros` | 15.308 | 60,01 % | 61,79 % | 3,000× | Solo positivos |
| Clasificación Random Forest Top 20 % | 16.269 | 57,59 % | 59,25 % | 2,879× | Completa |

La selección de clasificación comprende 3.254 canciones (20,0 % del Test). Frente a la regresión `con_ceros`, clasificar mejora Recall en 4,27 puntos porcentuales, Precision en 4,39 puntos y Lift en 0,213× sobre la misma población. La regresión `sin_ceros` presenta el Lift más alto, pero se calcula en una población distinta y se interpreta solo como benchmark.

La comparación de clasificadores por AP_CV fue:

| Clasificador | AP_CV | Lift@20 % en Test |
|---|---:|---:|
| Random Forest | 0,6558 | 2,879× |
| HistGradientBoosting | 0,6518 | 2,929× |
| Voting soft | 0,6519 | 2,903× |
| Logistic Regression | 0,6097 | 2,727× |

Voting soft se probó y se descartó: su AP_CV no supera a Random Forest y su inferencia cuesta 1,3 veces más. Aunque HistGradientBoosting y Voting muestran un Lift de Test ligeramente superior en esta tabla, el criterio oficial de selección es AP_CV en Train; no se elige un modelo usando el resultado de Test.

### Auditoría por género

`macro_genero` se utiliza para desagregar métricas, no como predictor. `jazz-soul-funk` es el grupo peor servido de los nueve macro-géneros en ambos enfoques supervisados. En regresión presenta MAE de 16,960 con n=506. En clasificación, su TPR es 0,681 y se selecciona el 18,0 % del grupo, frente a una tasa real de éxito de 28,5 %; su cobertura relativa es 63,2 % de su proporción de éxitos. Esta convergencia de error alto y representación insuficiente en el ranking es una señal para revisión, no una demostración causal de sesgo editorial.

`world-regional` representa el 11,0 % del ranking, pero su selección está más próxima a su tasa real de éxito, por lo que el informe no la considera evidencia fuerte de sesgo adicional. Las diferencias entre grupos deben interpretarse considerando sus distintos tamaños muestrales.

## Limitaciones y decisiones pendientes

- El modelo no observa contexto comercial y no explica toda la variación de popularidad; sus puntuaciones no identifican causalmente qué hace exitosa una canción.
- Las canciones con popularidad cero presentan errores mucho mayores; excluirlas mejora las métricas, pero cambia el universo de evaluación.
- El 16,5 % de los grupos consolidados por `track_name` y `artists` contiene más de un `track_genre` en las filas originales. En el 96,7 % de los casos de `track_id` repetido con múltiples géneros, la popularidad está empatada; el género conservado puede depender del orden original del archivo.
- K-Prototypes no supera a K-Means sobre audio en cohesión acústica, pese a incluir variables categóricas.
- Voting soft no justifica su coste adicional según el criterio oficial AP_CV.
- El informe documenta variaciones de unas décimas entre ejecuciones, atribuibles al paralelismo (`n_jobs>1`) de modelos de árboles. Conviene conservar las semillas, versiones y métricas de cada ejecución.
- La evaluación no es una validación temporal; no se debe asumir que el rendimiento medido garantiza el mismo resultado para lanzamientos futuros.

## Reproducibilidad

La configuración del proyecto declara `RANDOM_STATE = 42` y `TEST_SIZE = 0.20`. El particionado se hace después de la deduplicación y se estratifica por tramos de popularidad. El porcentaje de Test es 20 %; los conteos de Train y Test reportados reflejan la consolidación y el escenario correspondiente. Las búsquedas de modelos supervisados descritas utilizan CV=5. La ejecución paralela de árboles puede producir pequeñas diferencias entre corridas, según se documenta arriba.

Para reproducir los resultados, use los mismos datos de entrada, versiones fijadas en `requirements.txt`, configuración y secuencia de notebooks. Los resultados reportados son los del archivo congelado de comparación final señalado en el informe; no se garantiza una réplica bit a bit si cambia el entorno o el paralelismo.

## Uso responsable y recomendaciones

- Usar el ranking como filtro de apoyo para que el equipo editorial revise el catálogo, no para automatizar la asignación final de presupuesto.
- Revisar las métricas y la representación por `macro_genero`, con seguimiento específico a `jazz-soul-funk` y a grupos de menor tamaño.
- Antes de tomar decisiones entre géneros, complementar el ranking global con revisión humana y comparar posiciones relativas dentro de cada macro-género. Esta es una salvaguarda propuesta, no una corrección de equidad ya validada por el proyecto.
- No interpretar las probabilidades ni la popularidad predicha como mérito artístico, calidad musical o efecto causal de una acción promocional.
- Si se incorporan datos de lanzamientos o campañas, revisar consentimiento, licencias, calidad y sesgos de cobertura, y volver a validar temporalmente el sistema.

## Conclusión

La clasificación Random Forest Top 20 % es la recomendación operativa documentada porque ofrece cobertura completa del catálogo, supera a la regresión `con_ceros` en las tres métricas de ranking comparables y obtiene el mejor AP_CV entre los clasificadores probados. La regresión `con_ceros` se mantiene como referencia y `sin_ceros` como benchmark de capacidad en canciones positivas. K-Means sobre audio (K=7) es el resultado no supervisado de referencia. La utilidad de estas herramientas depende de mantener evaluación sin fuga, documentar la variabilidad, atender las diferencias por género y preservar la decisión editorial humana.
