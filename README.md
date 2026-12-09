# Predicción de popularidad de canciones en Spotify

## Caso C — Inteligencia musical y predicción de popularidad

**Asignatura:** MLY1101 — Machine Learning, Evaluación Parcial N.º 3  
**Metodología:** CRISP-DM

## Resumen

Este proyecto estudia cómo priorizar canciones de un catálogo de Spotify para orientar la inversión en promoción editorial y marketing. La solución final es un **clasificador Random Forest que identifica el 20 % de canciones de mayor popularidad (Top 20 %)** a partir de los seis componentes principales (PCA) de los atributos de audio y de metadatos del catálogo, entrenado sobre el escenario `sin_ceros` (canciones con popularidad positiva). Se plantea como apoyo para ordenar y revisar un catálogo, no como mecanismo automático de asignación de presupuesto ni como predicción exacta del éxito comercial.

El modelo final es el **RF PCA podado**: Random Forest sobre PC1–PC5 y las variables que superaron un estudio de ablación sistemático. En Train, mediante validación cruzada, obtiene `AP_CV = 0,6865`. En Test obtiene `AP = 0,6796`, `ROC-AUC = 0,8821`, y, al seleccionar el 20 % mejor puntuado, `Recall@20 % = 60,58 %`, `Precision@20 % = 62,38 %` y `Lift = 3,029×`.

**Alcance del modelo:** al entrenarse solo con canciones de popularidad positiva, no evalúa canciones sin historial de popularidad (por ejemplo, lanzamientos nuevos). Esta es una limitación de alcance, no un escenario alternativo de despliegue.

La auditoría por género muestra que las puntuaciones deben interpretarse junto con revisión editorial humana (ver «Auditoría por macro-género»).

## Problema de negocio y objetivos

Una discográfica o distribuidora digital necesita priorizar de forma escalable qué canciones revisar para promoción, playlists o A&R, sin evaluar manualmente cada pista. Los atributos de audio y los metadatos permiten construir un ranking inicial; sin embargo, la popularidad también depende de factores que no están en este dataset, como la notoriedad del artista, el marketing, la fecha de lanzamiento y la viralidad.

Objetivos del modelo final:

- Entrenar un clasificador del Top 20 % que use los seis componentes principales de audio (PCA) en lugar de las nueve columnas crudas, manteniendo `track_genre` con Target Encoding.
- Seleccionar hiperparámetros y variables únicamente con validación cruzada sobre Train, sin usar Test.
- Eliminar las variables que no aportan, mediante un estudio de ablación sistemático sobre todas las variables.
- Evaluar con métricas de ranking (Recall, Precision y Lift @20 %) y auditar diferencias por `macro_genero`.

Además, el proyecto conserva el análisis no supervisado (K-Means sobre audio) que dio origen a los componentes y a la comprensión de segmentos sonoros.

## Datos

Se utiliza el Spotify Tracks Dataset (`dataset.csv`), publicado en Kaggle: [Spotify Tracks Dataset](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset). El dataset original tiene 114.000 filas y 21 columnas. Incluye metadatos como `track_name`, `artists`, `album_name` y `track_genre`; `popularity` (0–100), de la cual se deriva el objetivo; y atributos como `danceability`, `energy`, `loudness`, `speechiness`, `acousticness`, `instrumentalness`, `liveness`, `valence`, `tempo`, `key`, `mode`, `time_signature`, `duration_ms` y `explicit`.

La fuente no aporta variables de contexto comercial (gasto de promoción, fecha de lanzamiento, streams históricos o inclusión en playlists editoriales). No se registran la licencia del dataset ni la fecha de descarga; no se hacen afirmaciones sobre ellas.

El análisis trabaja con canciones agrupadas por `track_name` y `artists` tras consolidar duplicados semánticos. El modelo final usa el escenario `sin_ceros`, que se obtiene filtrando `popularity > 0` sobre las particiones Train/Test construidas antes de filtrar. La clase positiva (Top 20 %) se define con un umbral calculado solo con Train. `track_id` se excluye como variable predictora.

## Estructura del proyecto

```text
Spotify-Tracks-Dataset/
├── notebooks/
│   ├── 01_EDA(1).ipynb
│   ├── 02_Preparacion_y_No_Supervisado.ipynb
│   ├── 03_Modelado_Supervisado_y_Eval_v3.ipynb
│   ├── 03_sin0.ipynb                       # modelado sobre sin_ceros (base del modelo final)
│   └── 04_Modelo_Final_Clasificacion.ipynb # modelo final: RF + PCA, ablación y evaluación
├── src/
│   ├── config.py
│   ├── preprocessing.py
│   ├── pipeline.py
│   ├── unsupervised.py
│   ├── model_training.py
│   ├── model_evaluation.py
│   └── estudio_variables.py
├── results/
│   ├── final/                  # resultados del modelo final (ver abajo)
│   ├── metrics/                # métricas de etapas previas
│   ├── resultados_sin_ceros/   # figuras y métricas de 03_sin0
│   ├── comparacion_ep3/        # comparación histórica de enfoques
│   └── audit/                  # auditoría de calidad de datos
├── images/
├── generar_comparacion_ep3.py
├── README.md
└── requirements.txt
```

El dataset no se redistribuye: coloque `dataset.csv` en la ruta que defina `src/config.py` antes de ejecutar el flujo.

### Módulos de `src/`

- `config.py`: configuración compartida (`RANDOM_STATE = 42`, `TEST_SIZE = 0.20`, columnas, número de componentes PCA, umbral de ablación y rutas).
- `preprocessing.py`: limpieza, consolidación de duplicados y particiones.
- `pipeline.py`: preprocesadores y pipelines. Incluye el preprocesador para árboles con PCA ajustado dentro del pipeline, de modo que se reajusta solo con el Train de cada fold.
- `unsupervised.py`: transformaciones de audio, reducción de dimensionalidad y clustering.
- `model_training.py`: ajuste y búsqueda de hiperparámetros.
- `model_evaluation.py`: métricas, KPI de ranking y auditoría.
- `estudio_variables.py`: estudio de ablación sistemático sobre el modelo final.

### Resultados del modelo final (`results/final/`)

| Archivo | Contenido |
| :--- | :--- |
| `metricas_modelo_final.csv` | `AP_CV`, `AP_Test`, Precision, Recall, F1 y ROC-AUC de ambos modelos |
| `kpi_ranking_top20.csv` | Recall, Precision y Lift @20 % |
| `ablacion_variables.csv` | `AP_CV` al eliminar cada variable |
| `ablacion_greedy_confirmacion.csv` | Confirmación acumulada de las variables eliminadas |
| `auditoria_etica_macro_genero.csv` | Métricas por macro-género |

## Instalación y ejecución

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install jupyter
jupyter notebook
```

Ejecute los notebooks desde la raíz del proyecto, en este orden:

1. `notebooks/01_EDA(1).ipynb` — calidad, distribuciones y duplicados.
2. `notebooks/02_Preparacion_y_No_Supervisado.ipynb` — limpieza, particiones, PCA y experimentos no supervisados.
3. `notebooks/03_Modelado_Supervisado_y_Eval_v3.ipynb` y `notebooks/03_sin0.ipynb` — modelado previo (regresión y clasificación) que sirve de base y de referencia.
4. `notebooks/04_Modelo_Final_Clasificacion.ipynb` — modelo final: tuning del RF con PCA mediante CV en Train, ablación, modelo podado y evaluación en Test.

El notebook 04 depende de `src/config.py`, `src/pipeline.py` y `src/estudio_variables.py`; verifique que las rutas de datos y de salida de `config.py` coincidan con su entorno.

## Metodología y decisiones

### Flujo CRISP-DM

El trabajo cubre comprensión del negocio y de los datos, preparación, modelado y evaluación. El despliegue se documenta de forma conceptual mediante notebooks, código y artefactos; no se atribuye una puesta en producción efectiva.

### Preparación y control de fuga

- Se eliminan registros con nulos estructurales y canciones con `duration_ms = 0`; valores anómalos de `tempo` y `time_signature` se tratan como faltantes para su imputación.
- Se construyen, entre otras, `duration_min`, `n_artistas`, `es_colaboracion` y `macro_genero`. `macro_genero` se reserva para auditoría y no se usa como predictor.
- Se eliminan duplicados exactos por `track_id` y se consolidan duplicados semánticos por `track_name` y `artists`: audio con promedio, popularidad con máximo del grupo, número de versiones como conteo y categorías por moda determinista.
- El split se hace después de consolidar y antes de ajustar imputación, escalado, codificación o PCA. Todos los transformadores se ajustan solo con Train.

### Entrada del modelo: componentes principales

Las nueve variables de audio se imputan por mediana y se estandarizan. Luego se reducen con PCA a seis componentes (PC1–PC6), que explican 89,8 % de la varianza (varianza objetivo 0,85 en el análisis exploratorio). El PCA se ajusta dentro del pipeline y solo con Train en cada fold, de modo que no hay fuga hacia validación ni Test. `track_genre` se mantiene con Target Encoding y las variables de baja cardinalidad con One-Hot Encoding.

### Selección y tuning

- El modelo se elige por Average Precision en validación cruzada sobre Train (`AP_CV`); Test no participa en ninguna selección.
- Random Forest resultó ganador frente a Logistic Regression y HistGradientBoosting en la etapa previa de clasificación.
- El tuning del RF con PCA se hace con búsqueda de hiperparámetros y CV en Train.

### Estudio de ablación

Se evalúa, con los mismos folds, el `AP_CV` al eliminar cada variable por separado: `key`, `time_signature`, `es_colaboracion`, `mode`, `n_artistas`, `explicit`, `duration_min`, `es_version_multiple`, `track_genre` y cada componente PC1–PC6. Una variable es candidata a eliminarse si la diferencia de `AP_CV` respecto al modelo completo es mayor o igual a `-0,002` (`UMBRAL_ABLACION`). Como varias variables pueden ser prescindibles solo por separado, se confirma de forma acumulada que quitarlas juntas no degrada el modelo.

| Variable eliminada | `AP_CV` sin ella | Diferencia vs. completo |
| :--- | :---: | :---: |
| `key` | 0,6862 | +0,0009 |
| `time_signature` | 0,6853 | +0,0000 |
| `es_colaboracion` | 0,6852 | −0,0001 |
| `PC6` | 0,6848 | −0,0005 |
| `mode` | 0,6842 | −0,0011 |
| `PC5` | 0,6840 | −0,0012 |
| `PC4` | 0,6836 | −0,0017 |
| `n_artistas` | 0,6836 | −0,0017 |
| `PC3` | 0,6835 | −0,0017 |
| `PC2` | 0,6821 | −0,0032 |
| `explicit` | 0,6815 | −0,0038 |
| `duration_min` | 0,6798 | −0,0055 |
| `PC1` | 0,6774 | −0,0079 |
| `es_version_multiple` | 0,6707 | −0,0146 |
| `track_genre` | 0,4011 | −0,2842 |

La confirmación acumulada eliminó juntas `key`, `time_signature`, `es_colaboracion`, `PC6` y `mode`: `AP_CV` pasó de 0,6853 a 0,6864 (diferencia `+0,0011`, dentro del umbral de `0,002`). `track_genre` es, por amplio margen, la variable más importante.

## Resultados

### Modelo final: Random Forest PCA

| Modelo | `AP_CV` | `AP Test` | Precision | Recall | F1 | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| RF PCA completo | 0,6835 | 0,6745 | 0,4939 | 0,8151 | 0,6151 | 0,8811 |
| RF PCA podado | 0,6865 | 0,6796 | 0,4917 | 0,8195 | 0,6147 | 0,8821 |

Precision, Recall y F1 usan el umbral de clasificación por defecto; para la priorización se usa el ranking (siguiente tabla).

### KPI de ranking Top 20 %

Se selecciona el 20 % de canciones de mayor puntuación (3.062 canciones en Test), sin aplicar un umbral fijo de probabilidad.

| Modelo | Recall@20 % | Precision@20 % | Lift@20 % |
| :--- | :---: | :---: | :---: |
| RF PCA completo | 60,01 % | 61,79 % | 3,000× |
| RF PCA podado | 60,58 % | 62,38 % | 3,029× |

El modelo podado mejora ligeramente al completo con menos variables, por lo que se adopta como modelo final.

### Auditoría por macro-género

`macro_genero` se usa para desagregar métricas, no como predictor. Resultados del modelo final (`auditoria_etica_macro_genero.csv`):

| Macro-género | `n` | Tasa real Top 20 % | Tasa predicha | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `clasica-instrumental` | 1.438 | 17,0 % | 33,1 % | 0,422 | 0,824 |
| `electronica` | 2.878 | 20,2 % | 29,7 % | 0,529 | 0,778 |
| `folk-singer` | 914 | 20,4 % | 40,8 % | 0,458 | 0,919 |
| `jazz-soul-funk` | 428 | 32,9 % | 50,9 % | 0,491 | 0,759 |
| `otros` | 1.529 | 16,8 % | 22,0 % | 0,614 | 0,805 |
| `pop-mainstream` | 1.433 | 35,2 % | 59,8 % | 0,544 | 0,923 |
| `rock-metal` | 2.869 | 23,0 % | 37,7 % | 0,502 | 0,823 |
| `urbano` | 579 | 28,0 % | 43,7 % | 0,561 | 0,877 |
| `world-regional` | 3.240 | 12,9 % | 24,8 % | 0,367 | 0,707 |

**Hallazgos:** `world-regional` tiene la menor precisión (0,367) y el menor recall (0,707), y la tasa real de éxito más baja (12,9 %); `clasica-instrumental` también presenta baja precisión (0,422). `pop-mainstream` tiene la mayor tasa predicha (59,8 %) frente a una tasa real de 35,2 %, y el mayor recall (0,923). Estas diferencias son una señal para revisión, no una demostración causal de sesgo, y deben leerse considerando los distintos tamaños muestrales (por ejemplo, `jazz-soul-funk` con `n = 428`).

## Aprendizaje no supervisado

K-Means con `K=7` sobre variables de audio es el resultado de referencia, frente a K-Prototypes (`gamma = 2,0`), que no mejora la alineación y tiene menor silueta. El clustering describe agrupaciones sonoras; no predice popularidad. No se reentrenó en el modelo final.

| Métrica | K-Means audio (`K=7`) | K-Prototypes (`gamma=2,0`) |
| :--- | :---: | :---: |
| AMI frente a `macro_genero` | 0,134 | 0,128 |
| AMI frente a `track_genre` | 0,179 | 0,181 |
| Silueta de audio | 0,200 | 0,145 |

## Limitaciones

- **Alcance:** el modelo se entrena solo con canciones de popularidad positiva (`sin_ceros`); no evalúa canciones sin historial de popularidad, como lanzamientos nuevos. Esta restricción limita su uso directo sobre el catálogo completo.
- El modelo no observa contexto comercial y no explica toda la variación de popularidad; sus puntuaciones no identifican causalmente qué hace exitosa una canción.
- Precision ($\approx 0,49$) y Recall ($\approx 0,82$) con el umbral por defecto son una vista secundaria; el uso previsto es el ranking Top 20 %.
- La importancia dominante de `track_genre` (ablación: `-0,284` de `AP_CV`) implica que el ranking depende fuertemente del género; conviene revisarlo por macro-género.
- El 16,5 % de los grupos consolidados contiene más de un `track_genre`; el género conservado puede depender del orden del archivo.
- No es una validación temporal: no se garantiza el mismo rendimiento para lanzamientos futuros.
- Las ejecuciones con paralelismo (`n_jobs>1`) pueden variar unas décimas entre corridas; conserve semillas, versiones y métricas.

## Reproducibilidad

`RANDOM_STATE = 42` y `TEST_SIZE = 0.20`. La partición se hace tras la deduplicación y se estratifica por tramos de popularidad. El PCA y el resto de transformadores se ajustan solo con Train; las búsquedas usan validación cruzada sobre Train. Para reproducir, use los mismos datos, las versiones de `requirements.txt` y la secuencia de notebooks. Los resultados reportados son los de `results/final/`; no se garantiza una réplica bit a bit si cambia el entorno o el paralelismo.

## Uso responsable y recomendaciones

- Usar el ranking como filtro de apoyo para la revisión editorial, no para automatizar la asignación de presupuesto.
- Recordar que el modelo no evalúa canciones sin historial de popularidad.
- Revisar métricas y representación por `macro_genero`, con seguimiento a `world-regional`, `clasica-instrumental` y `jazz-soul-funk`.
- Complementar el ranking global con revisión humana y comparar posiciones dentro de cada macro-género. Es una salvaguarda propuesta, no una corrección de equidad validada.
- No interpretar las probabilidades como mérito artístico ni como efecto causal de una acción promocional.
- Si se incorporan datos de lanzamientos o campañas, revisar consentimiento, licencias, calidad y sesgos de cobertura, y volver a validar temporalmente.

## Conclusión

El modelo final es un Random Forest Top 20 % sobre los seis componentes PCA de audio y metadatos, en el escenario `sin_ceros`, podado mediante un estudio de ablación sistemático (se eliminaron `key`, `time_signature`, `es_colaboracion`, `PC6` y `mode` sin pérdida de `AP_CV`). Obtiene `AP_CV = 0,6865`, `AP Test = 0,6796` y, en ranking Top 20 %, `Recall = 60,58 %`, `Precision = 62,38 %` y `Lift = 3,029×`. Su alcance se limita a canciones con historial de popularidad positivo. Su utilidad depende de mantener una evaluación sin fuga, atender las diferencias por género y preservar la decisión editorial humana.