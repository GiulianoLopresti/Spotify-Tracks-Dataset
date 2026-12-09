"""Ablación sistemática de features para clasificación Top 20% con PCA.

Solo usa Train (train_reg.csv); Test nunca se carga ni participa en selección.
"""
from pathlib import Path
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from src import config
from src.pipeline import construir_preprocesador_arboles_clf_pca
from src.model_training import entrenar_random_forest_clf


def cargar_train_clasificacion():
    """Replica 03_sin0: lee train_reg.csv, umbral p80 solo en Train y quita target/label."""
    df = pd.read_csv(config.TRAIN_REG_PATH)
    umbral = df[config.TARGET].quantile(config.PERCENTIL_TOP20 / 100)
    y = (df[config.TARGET] >= umbral).astype(int)
    X = df.drop(columns=[config.TARGET]).copy()
    X[config.TARGET_CLF] = y
    y = X.pop(config.TARGET_CLF)
    X = X.drop(columns=[config.TARGET], errors="ignore")
    return X, y, umbral


def _pipeline_con_parametros(modelo, excluir=()):
    clf = clone(modelo)
    return Pipeline([
        ("preprocesador", construir_preprocesador_arboles_clf_pca(excluir=excluir)),
        ("modelo", clf),
    ])


def ejecutar_estudio_variables(X=None, y=None, cv=None, modelo=None, output_dir=None):
    """Devuelve independencia y poda greedy; escribe las tablas CSV correspondientes."""
    if X is None or y is None:
        X, y, _ = cargar_train_clasificacion()
    if cv is None:
        cv = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    if modelo is None:
        pre = construir_preprocesador_arboles_clf_pca()
        _, busqueda = entrenar_random_forest_clf(X, y, pre, cv=cv, n_iter=8)
        modelo = busqueda.best_estimator_.named_steps["modelo"]
    elif isinstance(modelo, Pipeline):
        modelo = modelo.named_steps["modelo"]
    output_dir = Path(output_dir or config.RESULTS_FINAL_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    base_pipe = _pipeline_con_parametros(modelo)
    ap_completo = cross_val_score(base_pipe, X, y, cv=cv, scoring="average_precision", n_jobs=1).mean()
    variables = [v for v in config.VARIABLES_ABLACION if v.startswith("PC") or v in X.columns]
    filas = []
    for variable in variables:
        score = cross_val_score(
            _pipeline_con_parametros(modelo, excluir=(variable,)), X, y,
            cv=cv, scoring="average_precision", n_jobs=1,
        ).mean()
        filas.append({"variable_eliminada": variable, "AP_CV_sin_ella": score,
                      "diferencia_vs_completo": score - ap_completo})
    tabla = pd.DataFrame(filas).sort_values("diferencia_vs_completo", ascending=False).reset_index(drop=True)
    tabla.to_csv(output_dir / "ablacion_variables.csv", index=False)

    # Candidatas se evalúan greedy por una sola serie de folds y umbral común.
    eliminables = [r.variable_eliminada for r in tabla.itertuples()
                   if r.diferencia_vs_completo >= -config.UMBRAL_ABLACION]
    podadas = []
    ap_actual = ap_completo
    for variable in eliminables:
        propuesta = podadas + [variable]
        ap_nuevo = cross_val_score(
            _pipeline_con_parametros(modelo, excluir=propuesta), X, y,
            cv=cv, scoring="average_precision", n_jobs=1,
        ).mean()
        diferencia = ap_nuevo - ap_completo
        if diferencia >= -config.UMBRAL_ABLACION:
            podadas.append(variable)
            ap_actual = ap_nuevo
    confirmacion = pd.DataFrame([{
        "variables_eliminadas": ", ".join(podadas),
        "AP_CV_completo": ap_completo,
        "AP_CV_final": ap_actual,
        "diferencia_vs_completo": ap_actual - ap_completo,
        "umbral_tolerado": config.UMBRAL_ABLACION,
    }])
    confirmacion.to_csv(output_dir / "ablacion_greedy_confirmacion.csv", index=False)
    modelo_limpio = clone(modelo) 
    return tabla, confirmacion, modelo_limpio


if __name__ == "__main__":
    tabla_ablacion, confirmacion, _ = ejecutar_estudio_variables()
    print(tabla_ablacion.to_string(index=False))
    print(confirmacion.to_string(index=False))
