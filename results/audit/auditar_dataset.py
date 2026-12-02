#!/usr/bin/env python3
"""Auditoría exploratoria reproducible del CSV crudo del proyecto Spotify EP3.

No modifica el archivo fuente ni ejecuta entrenamiento, clustering o limpieza.
Las transformaciones oficiales se invocan sobre copias solo para comparar la
salida de deduplicación semántica.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

AUDIO_FALLBACK = [
    "danceability", "energy", "loudness", "speechiness", "acousticness",
    "instrumentalness", "liveness", "valence", "tempo",
]


def jsonable(value: Any) -> Any:
    """Convierte tipos NumPy/Pandas y valores faltantes a JSON nativo."""
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return [jsonable(v) for v in value.tolist()]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    return value


def unique_values(series: pd.Series) -> list[str]:
    vals = series.dropna().astype(str).unique().tolist()
    return sorted(vals)


def value_counts_dict(series: pd.Series) -> dict[str, int]:
    counts = series.value_counts(dropna=False)
    return {("<NA>" if pd.isna(k) else str(k)): int(v) for k, v in counts.items()}


def describe_series(series: pd.Series) -> dict[str, Any]:
    numeric = pd.to_numeric(series, errors="coerce").dropna()
    if numeric.empty:
        return {"n_no_nulos_numericos": 0, "min": None, "max": None, "media": None,
                "mediana": None, "percentiles": {"p0": None, "p25": None, "p50": None,
                "p75": None, "p90": None, "p95": None, "p99": None, "p100": None}}
    qs = numeric.quantile([0, .25, .5, .75, .9, .95, .99, 1])
    keys = ["p0", "p25", "p50", "p75", "p90", "p95", "p99", "p100"]
    return {"n_no_nulos_numericos": int(numeric.size), "min": float(numeric.min()),
            "max": float(numeric.max()), "media": float(numeric.mean()),
            "mediana": float(numeric.median()),
            "percentiles": {k: float(v) for k, v in zip(keys, qs.tolist())}}


def semantic_stats(df: pd.DataFrame, keys: list[str], genre_col: str | None,
                   audio_cols: list[str], tolerance: float,
                   popularity_col: str | None) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Agrega resúmenes auditables por clave, incluyendo grupos con clave nula."""
    tmp = df.copy()
    tmp["__group_key_missing"] = tmp[keys].isna().any(axis=1)
    grouped = tmp.groupby(keys, dropna=False, sort=False, observed=True)
    records = []
    for key, grp in grouped:
        key_tuple = key if isinstance(key, tuple) else (key,)
        row = {f"clave_{col}": (None if pd.isna(val) else str(val)) for col, val in zip(keys, key_tuple)}
        row["filas"] = int(len(grp))
        row["track_id_unicos"] = int(grp["track_id"].nunique(dropna=True)) if "track_id" in grp else None
        row["generos_unicos"] = int(grp[genre_col].nunique(dropna=True)) if genre_col else None
        row["generos"] = " | ".join(unique_values(grp[genre_col])) if genre_col else ""
        if popularity_col:
            pop = pd.to_numeric(grp[popularity_col], errors="coerce").dropna()
            row["pop_min"] = float(pop.min()) if len(pop) else None
            row["pop_max"] = float(pop.max()) if len(pop) else None
            row["pop_rango"] = float(pop.max() - pop.min()) if len(pop) else None
        else:
            row["pop_min"] = row["pop_max"] = row["pop_rango"] = None
        ranges = {}
        for col in audio_cols:
            vals = pd.to_numeric(grp[col], errors="coerce").dropna()
            ranges[col] = float(vals.max() - vals.min()) if len(vals) else None
        row["rango_audio_max"] = max((v for v in ranges.values() if v is not None), default=None)
        row["audio_columnas_sobre_tolerancia"] = " | ".join(
            c for c, v in ranges.items() if v is not None and v > tolerance
        )
        row["audio_rangos"] = ranges
        row["clave_tiene_nulos"] = bool(grp["__group_key_missing"].iloc[0])
        records.append(row)
    group_df = pd.DataFrame(records)
    if group_df.empty:
        return group_df, {"grupos": 0}
    multi_genre = group_df["generos_unicos"].fillna(0).gt(1) if genre_col else pd.Series(False, index=group_df.index)
    multi_id = group_df["track_id_unicos"].fillna(0).gt(1) if "track_id" in df else pd.Series(False, index=group_df.index)
    differing_audio = group_df["audio_columnas_sobre_tolerancia"].astype(str).ne("")
    differing_pop = group_df["pop_rango"].fillna(0).gt(0)
    stats = {
        "grupos": int(len(group_df)),
        "distribucion_tamano": value_counts_dict(group_df["filas"]),
        "grupos_con_multiples_generos": int(multi_genre.sum()),
        "grupos_con_multiples_track_id": int(multi_id.sum()),
        "grupos_con_rango_audio_sobre_tolerancia": int(differing_audio.sum()),
        "grupos_con_variacion_popularity": int(differing_pop.sum()),
        "registros_potencialmente_diferentes": int((multi_genre | multi_id | differing_audio | differing_pop).sum()),
        "grupos_con_claves_nulas": int(group_df["clave_tiene_nulos"].sum()),
    }
    return group_df, stats


def associations(df: pd.DataFrame, key_cols: list[str], genre_col: str) -> dict[str, set[str]]:
    """Mapea claves serializadas a sus géneros observados (grupos nulos omitidos)."""
    out: dict[str, set[str]] = {}
    for key, grp in df.groupby(key_cols, dropna=True, sort=False, observed=True):
        k = json.dumps([None if pd.isna(v) else str(v) for v in (key if isinstance(key, tuple) else (key,))], ensure_ascii=False)
        out[k] = set(grp[genre_col].dropna().astype(str))
    return out


def lost_associations(before: dict[str, set[str]], after: dict[str, set[str]]) -> dict[str, Any]:
    lost = sum(len(genres - after.get(key, set())) for key, genres in before.items())
    all_before = sum(len(x) for x in before.values())
    return {"asociaciones_clave_genero_antes": int(all_before),
            "asociaciones_clave_genero_despues": int(sum(len(x) for x in after.values())),
            "asociaciones_genero_perdidas": int(lost),
            "claves_con_al_menos_una_asociacion_perdida": int(sum(bool(g - after.get(k, set())) for k, g in before.items()))}


def main() -> int:
    parser = argparse.ArgumentParser(description="Audita calidad e identidad/deduplicación de un CSV Spotify sin modificarlo.")
    parser.add_argument("--csv", required=True, type=Path, help="Ruta al CSV original del dataset.")
    parser.add_argument("--salida", type=Path, default=Path("resultados_fase0"), help="Carpeta de resultados (predeterminada: resultados_fase0).")
    parser.add_argument("--semilla", type=int, default=42, help="Semilla para la muestra reproducible (predeterminada: 42).")
    parser.add_argument("--n-muestra", type=int, default=100, help="Máximo de grupos complejos a exportar (predeterminado: 100).")
    parser.add_argument("--tolerancia", type=float, default=1e-6, help="Rango absoluto mínimo para marcar variación en audio numérico (predeterminado: 1e-6; tolera diferencias de redondeo minúsculas).")
    parser.add_argument("--repo-root", type=Path, default=None, help="Raíz del repositorio (si src/ no está en el directorio actual).")
    args = parser.parse_args()
    if args.n_muestra < 0:
        parser.error("--n-muestra debe ser >= 0")
    if not math.isfinite(args.tolerancia) or args.tolerancia < 0:
        parser.error("--tolerancia debe ser un número finito >= 0")
    csv_path = args.csv.expanduser().resolve()
    if not csv_path.is_file():
        parser.error(f"No existe el archivo CSV: {csv_path}")

    # Facilita import src.preprocessing cuando el script vive fuera de la raíz.
    candidates = [args.repo_root, Path(__file__).resolve().parent, Path.cwd()]
    for root in candidates:
        if root:
            root = root.expanduser().resolve()
            if (root / "src").is_dir() and str(root) not in sys.path:
                sys.path.insert(0, str(root))
    prep = None
    import_error = None
    config = None
    try:
        from src import preprocessing as prep  # type: ignore
        from src import config  # type: ignore
    except Exception as exc:  # módulo ausente o dependencia/configuración incompatible
        import_error = f"{type(exc).__name__}: {exc}"
        prep = None
        config = None

    try:
        df = prep.cargar_datos(csv_path) if prep is not None else pd.read_csv(csv_path)
    except Exception as exc:
        print(f"ERROR: no se pudo leer {csv_path}: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    rows, cols = df.shape
    colset = set(df.columns)
    audio_cols = list(getattr(config, "AUDIO_COLS", AUDIO_FALLBACK)) if config is not None else [c for c in AUDIO_FALLBACK if c in colset]
    audio_cols = [c for c in audio_cols if c in colset]
    genre_col = "track_genre" if "track_genre" in colset else None
    macro_map = getattr(config, "MAPA_MACRO_GENERO", {}) if config is not None else {}
    macro_default = getattr(config, "MACRO_GENERO_DEFAULT", "otros") if config is not None else "otros"
    derived_macro = False
    work = df  # vista/referencia; se copia solo antes de derivar columnas
    if "macro_genero" not in colset and genre_col and macro_map:
        work = df.copy()
        work["macro_genero"] = work[genre_col].map(macro_map).fillna(macro_default)
        derived_macro = True
    macro_col = "macro_genero" if "macro_genero" in work.columns else None
    popularity_col = "popularity" if "popularity" in colset else None

    missing_by_col = df.isna().sum().astype(int).to_dict()
    full_dups = int(df.duplicated(keep="first").sum())
    unnamed = [str(c) for c in df.columns if str(c).lower().startswith("unnamed:") or str(c).lower() in {"index", "level_0"}]
    quality: dict[str, Any] = {
        "forma": {"filas": int(rows), "columnas": int(cols)},
        "tipos_dato": {str(k): str(v) for k, v in df.dtypes.items()},
        "nulos_por_columna": {str(k): int(v) for k, v in missing_by_col.items()},
        "filas_con_duplicado_completo_extra": full_dups,
        "columnas_tipo_indice_detectadas": unnamed,
        "columnas_audio_usadas": audio_cols,
        "macro_genero_derivado_desde_config": derived_macro,
    }
    skipped = []
    if popularity_col:
        pop = pd.to_numeric(df[popularity_col], errors="coerce")
        quality["popularity"] = describe_series(pop)
        zeros = pop.eq(0)
        quality["popularity"]["ceros"] = int(zeros.sum())
        quality["popularity"]["porcentaje_ceros_sobre_filas"] = float(100 * zeros.sum() / rows) if rows else 0.0
        quality["popularity"]["porcentaje_ceros_sobre_no_nulos"] = float(100 * zeros.sum() / pop.notna().sum()) if pop.notna().any() else None
        for label, column in (("por_track_genre", genre_col), ("por_macro_genero", macro_col)):
            if column:
                temp = pd.DataFrame({"grupo": work[column].astype("string").fillna("<NA>"), "cero": zeros})
                g = temp.groupby("grupo", dropna=False, sort=True)["cero"].agg(["sum", "count"])
                quality["popularity"][label] = {str(k): {"ceros": int(r["sum"]), "filas": int(r["count"]), "porcentaje_ceros": float(100*r["sum"]/r["count"]) if r["count"] else 0.0} for k, r in g.iterrows()}
            else:
                skipped.append(f"Ceros de popularity {label}: falta columna derivable.")
    else:
        skipped.append("Distribución y ceros de popularity: falta columna popularity.")
    quality["conteo_generos"] = {"columna": genre_col, "generos_unicos": int(df[genre_col].nunique(dropna=True)) if genre_col else None,
                                  "filas_por_genero": value_counts_dict(df[genre_col]) if genre_col else None}
    if not genre_col:
        skipped.append("Conteo/asociaciones de género: falta columna track_genre.")

    name_artist_ok = all(c in colset for c in ["track_name", "artists"])
    id_ok = "track_id" in colset
    keys = ["track_name", "artists"]
    identifiers: dict[str, Any] = {}
    if id_ok:
        identifiers["track_id"] = {"unicos_no_nulos": int(df.track_id.nunique(dropna=True)),
                                   "filas_con_id_nulo": int(df.track_id.isna().sum()),
                                   "ids_repetidos": int((df.track_id.value_counts(dropna=True) > 1).sum()),
                                   "filas_en_ids_repetidos": int(df.track_id.notna().sum() - df.track_id.dropna().nunique())}
    else:
        identifiers["track_id"] = None
        skipped.append("Auditoría por track_id: falta columna track_id.")
    if name_artist_ok:
        null_mask = df[keys].isna().any(axis=1)
        grp_size = df.groupby(keys, dropna=True, sort=False, observed=True).size()
        identifiers["track_name_artists"] = {
            "grupos_no_nulos": int(len(grp_size)), "filas_con_clave_nula": int(null_mask.sum()),
            "grupos_con_clave_nula_incluidos_en_analisis_C": int(df.groupby(keys, dropna=False, sort=False, observed=True).ngroups - len(grp_size)),
            "filas_que_se_conservarian_keep_first_en_claves_validas": int(len(grp_size)),
            "filas_eliminadas_keep_first_en_claves_validas": int((grp_size - 1).clip(lower=0).sum()),
            "distribucion_tamano": value_counts_dict(grp_size),
            "max_tamano_grupo": int(grp_size.max()) if len(grp_size) else 0,
            "claves_con_nulos": {c: int(df[c].isna().sum()) for c in keys},
        }
    else:
        identifiers["track_name_artists"] = None
        skipped.append("Auditoría por track_name + artists: falta una o ambas columnas.")

    group_df = pd.DataFrame()
    complex_stats = None
    if name_artist_ok:
        group_df, complex_stats = semantic_stats(work, keys, genre_col, audio_cols, args.tolerancia, popularity_col)
    else:
        skipped.append("Resúmenes por grupo (sección C/E): falta una de las claves track_name/artists.")

    # Contraste metodológico: primera fila en el CSV vs. deduplicar oficial.
    compare: dict[str, Any] = {}
    if name_artist_ok:
        valid = df[keys].notna().all(axis=1)
        first_df = df.loc[valid].drop_duplicates(subset=keys, keep="first")
        first_assoc = associations(df.loc[valid], keys, genre_col) if genre_col else {}
        first_after = associations(first_df, keys, genre_col) if genre_col else {}
        compare["name_artists_keep_first"] = {
            "filas_originales_con_claves_validas": int(valid.sum()), "filas_conservadas": int(len(first_df)),
            "filas_eliminadas": int(valid.sum() - len(first_df)), "grupos": int(first_df.shape[0]),
            "filas_excluidas_por_claves_nulas": int((~valid).sum()),
            "asociaciones_genero_perdidas": lost_associations(first_assoc, first_after) if genre_col else None,
        }
        compare["track_id_keep_first"] = None
        if id_ok:
            id_valid = df.track_id.notna()
            id_first = df.loc[id_valid].drop_duplicates(subset=["track_id"], keep="first")
            compare["track_id_keep_first"] = {"filas_originales_con_id_valido": int(id_valid.sum()), "filas_conservadas": int(len(id_first)),
                                               "filas_eliminadas": int(id_valid.sum()-len(id_first)), "ids_grupo": int(id_first.track_id.nunique()),
                                               "filas_excluidas_por_id_nulo": int((~id_valid).sum())}
            if genre_col:
                tg = df.loc[id_valid].groupby("track_id", sort=False, observed=True)[genre_col].nunique(dropna=True)
                compare["track_id_grupos_con_multiples_generos"] = int((tg > 1).sum())
        else:
            compare["track_id_grupos_con_multiples_generos"] = None
    else:
        compare["name_artists_keep_first"] = None

    repo_compare: dict[str, Any] = {"intentado": False, "disponible": prep is not None, "resultado": None}
    # deduplicar exige las features/columnas del pipeline: preparar una copia y no usar limpieza estructural
    # (el fin es cotejar reglas de agregación sobre el universo crudo completo).
    required_repo = {"track_id", "track_name", "artists", "track_genre", "popularity", "explicit", "mode", "key", "time_signature", "duration_ms", "tempo", *AUDIO_FALLBACK}
    if prep is not None and name_artist_ok and required_repo.issubset(colset):
        repo_compare["intentado"] = True
        try:
            engineered = prep.feature_engineering_por_fila(df.copy())
            dedup = prep.deduplicar(engineered)
            before_ids = int(engineered["track_id"].nunique(dropna=True))
            dedup_assoc = associations(dedup, keys, "track_genre") if "track_genre" in dedup else {}
            pre_assoc = associations(engineered, keys, "track_genre") if "track_genre" in engineered else {}
            repo_compare["resultado"] = {
                "filas_entrada_deduplicar": int(len(engineered)), "ids_no_nulos_antes_de_drop_duplicates": before_ids,
                "filas_salida_deduplicar": int(len(dedup)), "filas_reducidas": int(len(engineered)-len(dedup)),
                "grupos_semanticos_salida": int(len(dedup)),
                "filas_que_deduplicar_saca_en_paso_track_id": int(len(engineered)-engineered.drop_duplicates(subset=["track_id"], keep="first").shape[0]),
                "asociaciones_genero_perdidas_por_moda": lost_associations(pre_assoc, dedup_assoc),
                "nota": "Llamada real a prep.deduplicar tras prep.feature_engineering_por_fila; no se ejecutó limpieza_estructural.",
            }
        except Exception as exc:
            repo_compare["error"] = f"{type(exc).__name__}: {exc}"
    else:
        lacks = sorted(required_repo - colset)
        if prep is None:
            repo_compare["motivo_no_ejecutado"] = "No se pudo importar src.preprocessing/config; se reporta el error y no se imita como si fuera ejecución oficial."
        elif lacks:
            repo_compare["motivo_no_ejecutado"] = "Esquema insuficiente para feature_engineering_por_fila + deduplicar; columnas faltantes: " + ", ".join(lacks)
        elif not name_artist_ok:
            repo_compare["motivo_no_ejecutado"] = "Faltan claves semánticas track_name/artists."
    repo_compare["disponible"] = prep is not None
    if genre_col and name_artist_ok:
        if repo_compare.get("resultado"):
            compare["repo_deduplicar_moda"] = repo_compare["resultado"]["asociaciones_genero_perdidas_por_moda"]
        else:
            compare["repo_deduplicar_moda"] = None
    compare["ejecucion_deduplicar_repo"] = repo_compare
    compare["interpretacion_reduccion"] = "Las filas reducidas por track_id incluyen duplicados exactos según la clave track_id; los nulos se excluyen de keep-first. La salida oficial también agrupa track_name+artists con groupby predeterminado (dropna=True)."

    # E: muestra limitada de grupos complejos; solamente resúmenes, selección reproducible.
    sample = pd.DataFrame()
    if not group_df.empty:
        complex_mask = (group_df["generos_unicos"].fillna(0).gt(1) |
                        group_df["track_id_unicos"].fillna(0).gt(1) |
                        group_df["audio_columnas_sobre_tolerancia"].astype(str).ne("") |
                        group_df["pop_rango"].fillna(0).gt(0))
        candidates_df = group_df.loc[complex_mask].copy()
        n_take = min(int(args.n_muestra), len(candidates_df))
        if n_take:
            sample = candidates_df.sample(n=n_take, random_state=args.semilla).sort_index()
        sample = sample.drop(columns=["audio_rangos"], errors="ignore")
        sample["semilla_muestra"] = int(args.semilla)
        sample["tolerancia_audio"] = float(args.tolerancia)
    sample_path = args.salida.expanduser().resolve()
    sample_path.mkdir(parents=True, exist_ok=True)
    csv_out = sample_path / "muestra_grupos_complejos.csv"
    md_out = sample_path / "informe_fase0.md"
    json_out = sample_path / "resumen_fase0.json"
    sample.to_csv(csv_out, index=False, encoding="utf-8-sig")

    report = {
        "metadatos": {"archivo": str(csv_path), "semilla": int(args.semilla), "n_muestra_maximo": int(args.n_muestra),
                      "tolerancia_audio_absoluta": float(args.tolerancia), "prep_importado": prep is not None,
                      "error_importacion_prep": import_error},
        "calidad": quality, "identificadores": identifiers,
        "grupos_name_artists": complex_stats,
        "comparacion_deduplicacion": compare,
        "muestra": {"grupos_complejos_disponibles": int((complex_mask.sum()) if name_artist_ok and not group_df.empty else 0),
                    "grupos_exportados": int(len(sample)), "archivo": csv_out.name},
        "columnas_ausentes_y_comprobaciones_omitidas": sorted(set(skipped)),
        "limitaciones": ["Auditoría descriptiva sobre CSV de entrada; no aplica limpieza_estructural ni modifica datos.",
                         "Las claves semánticas se resumen incluyendo grupos con nulos en sección C, pero keep-first y deduplicar excluyen claves nulas por semántica de pandas groupby/drop_duplicates.",
                         "Las asociaciones de género se contabilizan como pares clave-género no nulos; no miden si un género es más correcto que otro.",
                         "La variación de audio se marca si max-min > tolerancia absoluta; no se normalizan escalas ni se considera tolerancia relativa."],
    }
    with json_out.open("w", encoding="utf-8") as f:
        json.dump(jsonable(report), f, ensure_ascii=False, indent=2, allow_nan=False)

    # Markdown compacto, con resultados observados y decisiones separadas.
    prep_line = "Importación de src.preprocessing/config correcta." if prep is not None else f"No se importó src.preprocessing/config ({import_error}); no se pudo ejecutar la deduplicación oficial."
    lines = ["# Informe de auditoría — Fase 0", "", f"CSV auditado: `{csv_path}`", "", "## Resultados observados", "",
             f"- Forma: **{rows:,} filas × {cols} columnas**; filas duplicadas completas adicionales: **{full_dups:,}**.",
             f"- IDs: {identifiers.get('track_id')}.", f"- Claves track_name + artists: {identifiers.get('track_name_artists')}.",
             f"- Resumen de grupos: {complex_stats}.", f"- Comparación de deduplicación: {compare}.",
             f"- Columna(s) tipo índice detectada(s): {unnamed or 'ninguna'}.", f"- {prep_line}", "",
             "## Interpretaciones", "",
             "- `keep first` por track_name + artists representa únicamente el primer registro según el orden actual del CSV; no es una selección de mejor calidad.",
             "- La deduplicación del repositorio primero quita filas con track_id repetido conservando la primera, y luego agrupa por track_name + artists. Popularity se agrega con máximo; audio con media; género y otras categóricas con moda. Los empates de moda dependen de `Series.mode()[0]`.",
             "- Las asociaciones clave-género perdidas cuantifican etiquetas distintas eliminadas por cada estrategia, no pérdida de canciones ni corrección editorial.",
             f"- Diferencias numéricas de audio se cuentan solo cuando el rango supera {args.tolerancia:g} (tolerancia absoluta).", "",
             "## Limitaciones y comprobaciones omitidas", ""]
    if skipped:
        lines.extend([f"- {s}" for s in sorted(set(skipped))])
    else:
        lines.append("- No se omitieron análisis principales por falta de columnas requeridas.")
    if import_error:
        lines.append(f"- Detalle de importación: `{import_error}`")
    if repo_compare.get("motivo_no_ejecutado"):
        lines.append(f"- Deduplicación oficial no ejecutada: {repo_compare['motivo_no_ejecutado']}")
    if repo_compare.get("error"):
        lines.append(f"- Error ejecutando las funciones oficiales: `{repo_compare['error']}`")
    lines += ["- Esta ejecución usa el CSV disponible como fue recibido: no invoca limpieza estructural (que elimina `Unnamed: 0`, filas con nulos triples en artists/track_name/album_name y duration_ms=0).", "",
              "## Decisiones pendientes", "",
              "- Determinar si `track_id` debe ser la identidad primaria o si `track_name + artists` representa una entidad canción adecuada; inspeccionar la muestra de grupos complejos.",
              "- Definir la política para grupos con claves nulas antes de una consolidación productiva.",
              "- Decidir cómo conservar asociaciones múltiples de género y cómo resolver modos empatados antes de sobrescribir datos.",
              "- Validar manualmente grupos marcados como potencialmente diferentes; la tolerancia absoluta no define equivalencia musical.", "",
              "## Archivos generados", "", f"- `{json_out.name}`: resultados estructurados.", f"- `{csv_out.name}`: máximo {args.n_muestra} resúmenes de grupos complejos; semilla {args.semilla}.", ""]
    md_out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Auditoría terminada. Informe: {md_out} | JSON: {json_out} | Muestra: {csv_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
