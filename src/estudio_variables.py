import glob
import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline

# 1. Cargar modelo entrenado de con_ceros
pipe_original = joblib.load("models/best_model_con_ceros.joblib")

# Extraer el estimador final para mostrar los hiperparámetros reales encontrados
estimador = pipe_original[-1] if isinstance(pipe_original, Pipeline) else pipe_original
print("=== HIPERPARÁMETROS GUARDADOS (con_ceros) ===")
for k, v in estimador.get_params().items():
    if k in {"n_estimators", "max_depth", "min_samples_split", "min_samples_leaf", "max_features"}:
        print(f"  {k}: {v}")

# 2. Localizar y cargar train_reg.csv automáticamente
rutas_train = glob.glob("**/train_reg.csv", recursive=True)
if not rutas_train:
    raise FileNotFoundError("No se encontró train_reg.csv en el proyecto.")
df_train = pd.read_csv(rutas_train[0])
print(f"\nDataset cargado: {rutas_train[0]} ({len(df_train)} filas)")

X_train = df_train.drop(columns=["popularity"], errors="ignore")
y_train = df_train["popularity"]

# 3. Construir versión podada del Pipeline sin key, time_signature ni n_artistas
cols_excluir = {"key", "time_signature", "n_artistas"}
pipe_podado = clone(pipe_original)

if isinstance(pipe_podado, Pipeline):
    for nombre_paso, paso in pipe_podado.steps:
        if isinstance(paso, ColumnTransformer):
            nuevos_transformers = []
            for t_name, t_obj, t_cols in paso.transformers:
                if isinstance(t_cols, (list, tuple)):
                    cols_filtradas = [c for c in t_cols if c not in cols_excluir]
                    if cols_filtradas:  # Solo conservar si quedan columnas
                        nuevos_transformers.append((t_name, t_obj, cols_filtradas))
                else:
                    nuevos_transformers.append((t_name, t_obj, t_cols))
            paso.transformers = nuevos_transformers

# 4. Evaluar en CV=5 (solo entrena 5 folds de 1 modelo, tarda ~20-30s)
print("\nEvaluando en CV=5 (esto tardará ~20-30 segundos)...")
rmse_orig = -cross_val_score(
    clone(pipe_original), X_train, y_train, cv=5,
    scoring="neg_root_mean_squared_error", n_jobs=-1
).mean()

rmse_podado = -cross_val_score(
    pipe_podado, X_train, y_train, cv=5,
    scoring="neg_root_mean_squared_error", n_jobs=-1
).mean()

print("\n=== RESULTADO ESTUDIO DE ABLACIÓN (con_ceros) ===")
print(f"RMSE_CV Original (todas las variables): {rmse_orig:.4f}")
print(f"RMSE_CV Podado   (sin key/time_sig/n_art): {rmse_podado:.4f}")
print(f"Diferencia (Podado - Original): {rmse_podado - rmse_orig:+.4f}")