"""Preprocesamiento supervisado y pipeline PCA para Paso 8."""
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.decomposition import PCA
from sklearn.base import BaseEstimator, TransformerMixin
from src.config import (NUMERIC_COLS, CAT_ONEHOT, CAT_TARGET_ENC, BINARY_COLS,
                        AUDIO_COLS, NUMERIC_ENGINEERED_COLS, RANDOM_STATE,
                        N_COMPONENTES_PCA, DROP_COLS)


def _to_int(X):
    return X.astype(int)


def construir_preprocesador_lineal() -> ColumnTransformer:
    rama_numerica = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    rama_onehot = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    rama_binaria = Pipeline([("to_int", FunctionTransformer(_to_int, feature_names_out="one-to-one"))])
    return ColumnTransformer([("num", rama_numerica, NUMERIC_COLS), ("ohe", rama_onehot, CAT_TARGET_ENC + CAT_ONEHOT), ("bin", rama_binaria, BINARY_COLS)], remainder="drop")


def construir_preprocesador_arboles() -> ColumnTransformer:
    rama_numerica = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    rama_onehot = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    # TargetEncoder es supervisado; ColumnTransformer/Pipeline lo ajusta dentro de cada fold.
    from sklearn.preprocessing import TargetEncoder
    rama_target = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("target_enc", TargetEncoder(target_type="continuous", smooth="auto"))])
    rama_binaria = Pipeline([("to_int", FunctionTransformer(_to_int, feature_names_out="one-to-one"))])
    return ColumnTransformer([("num", rama_numerica, NUMERIC_COLS), ("ohe", rama_onehot, CAT_ONEHOT), ("te", rama_target, CAT_TARGET_ENC), ("bin", rama_binaria, BINARY_COLS)], remainder="drop")


def construir_preprocesador_arboles_clf() -> ColumnTransformer:
    rama_numerica = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    rama_onehot = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    from sklearn.preprocessing import TargetEncoder
    rama_target = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("target_enc", TargetEncoder(target_type="binary", smooth="auto"))])
    rama_binaria = Pipeline([("to_int", FunctionTransformer(_to_int, feature_names_out="one-to-one"))])
    return ColumnTransformer([("num", rama_numerica, NUMERIC_COLS), ("ohe", rama_onehot, CAT_ONEHOT), ("te", rama_target, CAT_TARGET_ENC), ("bin", rama_binaria, BINARY_COLS)], remainder="drop")


class SelectorComponentes(BaseEstimator, TransformerMixin):
    """Elimina PC1..PC6 por nombre (o índices), preservando las otras salidas."""
    def __init__(self, excluir=(), n_componentes=N_COMPONENTES_PCA):
        self.excluir = excluir
        self.n_componentes = n_componentes

    def fit(self, X, y=None):
        self.n_features_in_ = X.shape[1]
        excluir_idx = set()
        for item in self.excluir:
            if isinstance(item, str) and item.upper().startswith("PC"):
                try: idx = int(item[2:]) - 1
                except ValueError: continue
                if 0 <= idx < min(self.n_componentes, self.n_features_in_): excluir_idx.add(idx)
            elif isinstance(item, (int,)) and 0 <= item < self.n_features_in_:
                excluir_idx.add(item)
        self.keep_indices_ = [i for i in range(self.n_features_in_) if i not in excluir_idx]
        if not self.keep_indices_:
            raise ValueError("La selección excluiría todas las features.")
        return self

    def transform(self, X):
        return X[:, self.keep_indices_]

    def get_support(self):
        return self.keep_indices_


def construir_preprocesador_arboles_clf_pca(excluir=(), n_componentes=N_COMPONENTES_PCA):
    """Pipeline de clasificación PCA: imputación/escalado/PCA de audio, demás ramas y selector.

    exclusiones originales se aplican a las columnas antes de cada transformador;
    PC1..PC6 se filtran después del ColumnTransformer. Todas las etapas se ajustan
    dentro de cada fold CV por estar encapsuladas en un Pipeline.
    """
    excluir = set(excluir or ())
    cols_audio = [c for c in AUDIO_COLS if c not in excluir]
    if len(cols_audio) < n_componentes:
        raise ValueError(
            f"PCA pide {n_componentes} componentes pero solo quedan {len(cols_audio)} "
            "columnas de audio tras excluir — no pierdas columnas de audio individuales, "
            "poda componentes PCA (PC1..PC6) en su lugar."
        )
    cols_num = [c for c in NUMERIC_ENGINEERED_COLS if c not in excluir]
    cols_ohe = [c for c in CAT_ONEHOT if c not in excluir]
    cols_cat = [c for c in CAT_TARGET_ENC if c not in excluir]
    cols_bin = [c for c in BINARY_COLS if c not in excluir]
    ramas = [("audio_pca", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler()), ("pca", PCA(n_components=n_componentes, random_state=RANDOM_STATE))]), cols_audio)]
    if cols_num:
        ramas.append(("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), cols_num))
    if cols_ohe:
        ramas.append(("ohe", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cols_ohe))
    if cols_cat:
        from sklearn.preprocessing import TargetEncoder
        ramas.append(("te", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("target_enc", TargetEncoder(target_type="binary", smooth="auto"))]), cols_cat))
    if cols_bin:
        ramas.append(("bin", Pipeline([("to_int", FunctionTransformer(_to_int, feature_names_out="one-to-one"))]), cols_bin))
    pre = ColumnTransformer(ramas, remainder="drop")
    # Selector runs after transforms; PCA scores always occupy first n_componentes positions.
    pc_exclusiones = [x for x in excluir if isinstance(x, str) and x.upper().startswith("PC")]
    return Pipeline([("preprocesador", pre), ("selector", SelectorComponentes(pc_exclusiones, n_componentes))])


def obtener_nombres_features(preprocesador) -> list:
    return list(preprocesador.get_feature_names_out())
