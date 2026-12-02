"""
unsupervised.py
Funciones para el aprendizaje no supervisado (Fase 4a de CRISP-DM):
PCA sobre variables de audio escaladas y Clustering con K-Means,
incluyendo el cálculo de Codo (inercia) y Coeficiente de Silueta
para justificar el K óptimo.

IMPORTANTE: PCA y K-Means se ajustan (.fit) únicamente sobre Train,
igual que el resto del pipeline, para mantener Test como datos no vistos.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_mutual_info_score, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from src.config import AUDIO_COLS, RANDOM_STATE


# ------------------------------------------------------------------
# PCA
# ------------------------------------------------------------------

def escalar_audio(df: pd.DataFrame, scaler: StandardScaler = None):
    """
    Escala exclusivamente las columnas de audio (AUDIO_COLS) para PCA
    y K-Means. Imputa valores faltantes con la mediana y escala; si no
    se pasa un transformador ya ajustado, se ajusta aquí sobre el df
    recibido (debe ser Train).
    """
    X_audio = df[AUDIO_COLS].copy()

    if scaler is None:
        scaler = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
        X_scaled = scaler.fit_transform(X_audio)
    else:
        X_scaled = scaler.transform(X_audio)

    return X_scaled, scaler


def aplicar_pca(X_scaled: np.ndarray, varianza_objetivo: float = 0.85):
    """
    Ajusta PCA sobre X_scaled (Train) reteniendo suficientes componentes
    para alcanzar varianza_objetivo (por defecto 85%, dentro del rango
    80%-90% exigido). Devuelve el objeto PCA ajustado y la proyección.
    """
    pca_full = PCA(random_state=RANDOM_STATE).fit(X_scaled)
    varianza_acumulada = np.cumsum(pca_full.explained_variance_ratio_)
    n_componentes = int(np.argmax(varianza_acumulada >= varianza_objetivo) + 1)

    pca = PCA(n_components=n_componentes, random_state=RANDOM_STATE)
    X_pca = pca.fit_transform(X_scaled)

    return pca, X_pca, varianza_acumulada


def graficar_varianza_explicada(varianza_acumulada: np.ndarray,
                                 guardar_en=None):
    """Grafica varianza explicada individual y acumulada por componente."""
    varianza_individual = np.diff(np.insert(varianza_acumulada, 0, 0))

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(range(1, len(varianza_individual) + 1), varianza_individual,
           alpha=0.6, label="Varianza individual")
    ax.plot(range(1, len(varianza_acumulada) + 1), varianza_acumulada,
            marker="o", color="orange", label="Varianza acumulada")
    ax.axhline(0.80, color="gray", linestyle="--", linewidth=1, label="80%")
    ax.axhline(0.90, color="gray", linestyle=":", linewidth=1, label="90%")
    ax.set_xlabel("Componente principal")
    ax.set_ylabel("Varianza explicada")
    ax.set_title("PCA - Varianza explicada individual y acumulada")
    ax.legend()
    fig.tight_layout()

    if guardar_en:
        fig.savefig(guardar_en, dpi=150)

    return fig


# ------------------------------------------------------------------
# K-MEANS: BÚSQUEDA DE K ÓPTIMO (Codo + Silueta)
# ------------------------------------------------------------------

def evaluar_rango_k(X: np.ndarray, k_min: int = 2, k_max: int = 10, sample_size: int = 2000):
    """Estima inercia y silueta sobre una muestra fija de X."""
    resultados = {"k": [], "inercia": [], "silueta": []}
    n_muestra = min(sample_size, len(X))
    indices = np.random.default_rng(RANDOM_STATE).choice(
        len(X), size=n_muestra, replace=False
    )
    X_muestra = X[indices]

    for k in range(k_min, k_max + 1):
        kmeans = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        labels = kmeans.fit_predict(X_muestra)

        resultados["k"].append(k)
        resultados["inercia"].append(kmeans.inertia_)
        resultados["silueta"].append(
            silhouette_score(X_muestra, labels)
        )

    return pd.DataFrame(resultados)


def graficar_codo_y_silueta(resultados: pd.DataFrame, guardar_en=None):
    """Grafica lado a lado la curva del codo (inercia) y el coef. de silueta."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(resultados["k"], resultados["inercia"], marker="o")
    axes[0].set_xlabel("K (n° de clusters)")
    axes[0].set_ylabel("Inercia")
    axes[0].set_title("Método del Codo")

    axes[1].plot(resultados["k"], resultados["silueta"], marker="o", color="green")
    axes[1].set_xlabel("K (n° de clusters)")
    axes[1].set_ylabel("Coeficiente de Silueta")
    axes[1].set_title("Coeficiente de Silueta por K")

    fig.tight_layout()

    if guardar_en:
        fig.savefig(guardar_en, dpi=150)

    return fig


# ------------------------------------------------------------------
# K-MEANS FINAL (con K óptimo ya elegido)
# ------------------------------------------------------------------

def entrenar_kmeans_final(X: np.ndarray, k_optimo: int):
    """Ajusta el K-Means definitivo con el K óptimo seleccionado."""
    kmeans = KMeans(n_clusters=k_optimo, random_state=RANDOM_STATE, n_init=10)
    labels = kmeans.fit_predict(X)
    return kmeans, labels


def graficar_clusters_pca_2d(X_pca: np.ndarray, labels: np.ndarray,
                              guardar_en=None):
    """Proyecta los clusters sobre los dos primeros componentes de PCA."""
    fig, ax = plt.subplots(figsize=(8, 6))
    scatter = ax.scatter(X_pca[:, 0], X_pca[:, 1], c=labels,
                          cmap="tab10", alpha=0.6, s=10)
    ax.set_xlabel("Componente Principal 1")
    ax.set_ylabel("Componente Principal 2")
    ax.set_title("Clusters K-Means proyectados en PCA (2D)")
    legend = ax.legend(*scatter.legend_elements(), title="Cluster")
    ax.add_artist(legend)
    fig.tight_layout()

    if guardar_en:
        fig.savefig(guardar_en, dpi=150)

    return fig


def perfilar_clusters(df: pd.DataFrame, labels: np.ndarray,
                       columnas_perfil=None) -> pd.DataFrame:
    """
    Calcula el promedio de las variables clave (incluida popularity) por
    cluster, para darles un "nombre de negocio" en el notebook.
    """
    if columnas_perfil is None:
        columnas_perfil = ["danceability", "energy", "acousticness",
                            "valence", "tempo", "popularity"]

    df_perfil = df.copy()
    df_perfil["cluster"] = labels

    return df_perfil.groupby("cluster")[columnas_perfil].mean().round(3)


# ------------------------------------------------------------------
# ALTERNATIVA A PCA: Factor Analysis y comparación de silueta
# ------------------------------------------------------------------
def aplicar_alternativa_pca(X_scaled: np.ndarray, n_componentes=None,
                            random_state: int = RANDOM_STATE):
    """Ajusta FactorAnalysis y compara KMeans contra PCA en la misma dimensión.

    Si n_componentes=None, la dimensión se elige por PCA reteniendo al menos
    85% de varianza; esa misma dimensión se usa en FactorAnalysis y en la
    proyección PCA de comparación. Siluetas se calculan sobre una muestra
    aleatoria fija (hasta 2.000 filas), con K=2..10. Devuelve (FA ajustado,
    X_fa, DataFrame con columnas k, silueta_pca, silueta_factor_analysis).
    Ambos modelos se ajustan únicamente con los datos recibidos (Train).
    """
    from sklearn.decomposition import FactorAnalysis
    X_scaled = np.asarray(X_scaled)
    if X_scaled.ndim != 2 or len(X_scaled) < 3:
        raise ValueError("X_scaled debe ser una matriz 2D con al menos 3 filas.")
    if n_componentes is None:
        pca_full = PCA(random_state=random_state).fit(X_scaled)
        acumulada = np.cumsum(pca_full.explained_variance_ratio_)
        n_componentes = int(np.searchsorted(acumulada, 0.85) + 1)
    n_componentes = int(n_componentes)
    if not 1 <= n_componentes <= min(X_scaled.shape):
        raise ValueError("n_componentes fuera del rango permitido.")
    pca_compare = PCA(n_components=n_componentes, random_state=random_state)
    X_pca = pca_compare.fit_transform(X_scaled)
    fa = FactorAnalysis(n_components=n_componentes, random_state=random_state)
    X_fa = fa.fit_transform(X_scaled)
    n_sample = min(2000, len(X_scaled))
    idx = np.random.default_rng(random_state).choice(len(X_scaled), n_sample, replace=False)
    rows = []
    for k in range(2, min(10, n_sample - 1) + 1):
        row = {"k": k}
        for nombre, matriz in (("pca", X_pca), ("factor_analysis", X_fa)):
            km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
            labs = km.fit_predict(matriz[idx])
            row[f"silueta_{nombre}"] = silhouette_score(matriz[idx], labs)
        rows.append(row)
    return fa, X_fa, pd.DataFrame(rows)


# ------------------------------------------------------------------
# PREPARACIÓN MIXTA Y K-PROTOTYPES
# ------------------------------------------------------------------
def preparar_datos_mixtos(df, cols_numericas, cols_categoricas, preprocesador=None):
    """Imputa/escala numéricas e imputa/castea categorías; números primero.

    Con preprocesador=None se ajustan los transformadores sobre df recibido
    (debe ser exclusivamente Train). El objeto devuelto se reutiliza para
    transformar otras particiones sin refit.
    """
    cols_numericas = list(cols_numericas)
    cols_categoricas = list(cols_categoricas)
    if preprocesador is None:
        num_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")),
                             ("scaler", StandardScaler())])
        cat_imputer = SimpleImputer(strategy="most_frequent")
        X_num = num_pipe.fit_transform(df[cols_numericas]) if cols_numericas else np.empty((len(df), 0))
        X_cat_raw = cat_imputer.fit_transform(df[cols_categoricas]) if cols_categoricas else np.empty((len(df), 0))
        preprocesador = {"numeric": num_pipe, "categorical_imputer": cat_imputer,
                         "cols_numericas": cols_numericas, "cols_categoricas": cols_categoricas}
    else:
        if preprocesador["cols_numericas"] != cols_numericas or preprocesador["cols_categoricas"] != cols_categoricas:
            raise ValueError("Las columnas no coinciden con el preprocesador ajustado.")
        X_num = preprocesador["numeric"].transform(df[cols_numericas]) if cols_numericas else np.empty((len(df), 0))
        X_cat_raw = preprocesador["categorical_imputer"].transform(df[cols_categoricas]) if cols_categoricas else np.empty((len(df), 0))
    X_cat = np.asarray(X_cat_raw, dtype=object).astype(str) if cols_categoricas else np.empty((len(df), 0), dtype=object)
    X_mixto = np.concatenate([np.asarray(X_num, dtype=object), X_cat], axis=1)
    categorical_idx = list(range(len(cols_numericas), len(cols_numericas) + len(cols_categoricas)))
    return X_mixto, categorical_idx, preprocesador


def _obtener_kprototypes():
    """Importación diferida: el resto del módulo funciona sin kmodes."""
    try:
        from kmodes.kprototypes import KPrototypes
        return KPrototypes
    except ImportError as exc:
        raise ImportError("K-Prototypes requiere el paquete 'kmodes'. Instálelo con `pip install kmodes`.") from exc


def entrenar_kprototypes(X_mixto, categorical_idx, k, gamma=None, init="Cao",
                         n_init=3, random_state: int = RANDOM_STATE):
    """Entrena K-Prototypes. Devuelve el modelo y las etiquetas."""
    from inspect import signature
    KPrototypes = _obtener_kprototypes()
    kwargs = {"n_clusters": int(k), "init": init, "n_init": int(n_init),
              "gamma": gamma, "random_state": random_state, "verbose": 0}
    if "n_jobs" in signature(KPrototypes).parameters:
        kwargs["n_jobs"] = -1
    model = KPrototypes(**kwargs)
    labels = model.fit_predict(np.asarray(X_mixto, dtype=object), categorical=list(categorical_idx))
    return model, labels


def evaluar_rango_k_prototypes(X_mixto, categorical_idx, k_min=2, k_max=10,
                               sample_size=5000, gamma=None):
    """Evalúa el coste K-Prototypes sobre una muestra aleatoria fija.

    Devuelve DataFrame (k, cost). La silueta euclidiana no aplica a las
    distancias mixtas de K-Prototypes, por lo que aquí se informa cost_ y
    se interpreta el codo junto con utilidad e interpretabilidad.
    """
    X_mixto = np.asarray(X_mixto, dtype=object)
    n_sample = min(int(sample_size), len(X_mixto))
    if n_sample < k_max:
        raise ValueError("La muestra debe tener al menos k_max filas.")
    idx = np.random.default_rng(RANDOM_STATE).choice(len(X_mixto), n_sample, replace=False)
    X_sample = X_mixto[idx]
    rows = []
    for k in range(int(k_min), int(k_max) + 1):
        model, _ = entrenar_kprototypes(X_sample, categorical_idx, k=k, gamma=gamma)
        rows.append({"k": k, "cost": float(model.cost_)})
    return pd.DataFrame(rows)


def evaluar_sensibilidad_gamma_kprototypes(
        df_original, X_mixto, categorical_idx, X_audio_scaled, k=7,
        gamma_values=(0.5, 2.0, 4.5, 9.0), sample_size=2000, n_init=3,
        init="Cao", random_state: int = RANDOM_STATE):
    """Compara K-Prototypes con distintos gamma y evalúa clusters en Train.

    La silueta se calcula sobre una muestra de audio estandarizado de hasta
    2.000 filas, seleccionada con la misma semilla usada en las evaluaciones
    de silueta del módulo. Los datos mixtos y el audio deben estar alineados
    fila a fila; el ajuste de cada modelo usa todas las filas recibidas.
    """
    X_mixto = np.asarray(X_mixto, dtype=object)
    X_audio_scaled = np.asarray(X_audio_scaled)
    if X_mixto.ndim != 2 or X_audio_scaled.ndim != 2:
        raise ValueError("X_mixto y X_audio_scaled deben ser matrices 2D.")
    if len(df_original) != len(X_mixto) or len(X_mixto) != len(X_audio_scaled):
        raise ValueError("df_original, X_mixto y X_audio_scaled deben tener filas alineadas.")
    if X_audio_scaled.shape[1] != len(AUDIO_COLS):
        raise ValueError(f"X_audio_scaled debe contener las {len(AUDIO_COLS)} columnas de audio.")
    if not {"macro_genero", "track_genre"}.issubset(df_original.columns):
        raise ValueError("df_original debe incluir macro_genero y track_genre.")
    if df_original[["macro_genero", "track_genre"]].isna().any().any():
        raise ValueError("macro_genero y track_genre no pueden tener valores ausentes.")
    if int(k) < 2:
        raise ValueError("k debe ser al menos 2.")
    if int(n_init) < 1:
        raise ValueError("n_init debe ser al menos 1.")

    gamma_values = tuple(float(gamma) for gamma in gamma_values)
    if not gamma_values or any(not np.isfinite(gamma) or gamma < 0 for gamma in gamma_values):
        raise ValueError("gamma_values debe contener valores numéricos finitos no negativos.")

    n_sample = min(int(sample_size), len(X_mixto))
    if n_sample < 2:
        raise ValueError("Se necesitan al menos dos filas para calcular la silueta.")
    sample_idx = np.random.default_rng(random_state).choice(
        len(X_mixto), size=n_sample, replace=False
    )
    macro = df_original["macro_genero"].to_numpy()
    track_genre = df_original["track_genre"].to_numpy()
    rows = []

    for gamma in gamma_values:
        model, labels = entrenar_kprototypes(
            X_mixto, categorical_idx, k=k, gamma=gamma, init=init,
            n_init=n_init, random_state=random_state
        )
        labels = np.asarray(labels)
        if len(labels) != len(X_mixto):
            raise RuntimeError("K-Prototypes devolvió una cantidad inesperada de etiquetas.")

        purezas_macro = (
            pd.DataFrame({"cluster": labels, "macro_genero": macro})
            .groupby("cluster", sort=True)["macro_genero"]
            .apply(lambda s: s.value_counts(normalize=True).max())
        )
        cluster_sizes = pd.Series(labels).value_counts()
        rows.append({
            "gamma": gamma,
            "ami_macro_genero": adjusted_mutual_info_score(macro, labels),
            "ami_track_genre": adjusted_mutual_info_score(track_genre, labels),
            "macro_pureza_media": purezas_macro.mean(),
            "macro_pureza_max": purezas_macro.max(),
            "silueta_audio": silhouette_score(
                X_audio_scaled[sample_idx], labels[sample_idx]
            ),
            "min_cluster_size": int(cluster_sizes.min()),
            "max_cluster_size": int(cluster_sizes.max()),
            "costo_kprototypes": float(model.cost_),
        })

    return pd.DataFrame(rows)


def perfilar_clusters_mixto(df_original, labels, columnas_perfil=None):
    """Resumen numérico por cluster y distribución de géneros/auditoría.

    Incluye top-5 track_genre como texto (% dentro del cluster), porcentajes
    por macro_genero como columnas y media de genero_ambiguo cuando existan.
    """
    if len(df_original) != len(labels):
        raise ValueError("labels debe tener la misma longitud que df_original.")
    d = df_original.copy()
    d["cluster"] = np.asarray(labels)
    if columnas_perfil is None:
        columnas_perfil = [c for c in ["danceability", "energy", "acousticness", "valence", "tempo", "popularity"] if c in d]
    perfiles = d.groupby("cluster")[columnas_perfil].mean(numeric_only=True)
    if "genero_ambiguo" in d:
        perfiles["genero_ambiguo_mean"] = d.groupby("cluster")["genero_ambiguo"].mean()
    if "track_genre" in d:
        def top5(s):
            p = s.astype(str).value_counts(normalize=True).head(5) * 100
            return " | ".join(f"{g}: {v:.1f}%" for g, v in p.items())
        perfiles["track_genre_top5"] = d.groupby("cluster")["track_genre"].apply(top5)
    if "macro_genero" in d:
        dist = pd.crosstab(d["cluster"], d["macro_genero"], normalize="index") * 100
        dist.columns = [f"macro_genero_pct__{c}" for c in dist.columns]
        perfiles = perfiles.join(dist)
    return perfiles.round(3)
