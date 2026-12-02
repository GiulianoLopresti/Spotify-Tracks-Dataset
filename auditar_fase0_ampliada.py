#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Auditoría ampliada, reproducible y de solo lectura para el CSV de Spotify.

Ejecutar desde cualquier directorio: python auditar_fase0_ampliada.py --csv ...
El CSV no se modifica. Las transformaciones oficiales se importan desde
src.preprocessing y se invocan sin editar ese módulo.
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

COLUMNAS_ESPERADAS = [
    "Unnamed: 0", "track_id", "artists", "album_name", "track_name",
    "popularity", "duration_ms", "explicit", "danceability", "energy",
    "key", "loudness", "mode", "speechiness", "acousticness",
    "instrumentalness", "liveness", "valence", "tempo", "time_signature",
    "track_genre",
]
CLAVES = ["track_name", "artists"]
AUDIO = ["danceability", "energy", "loudness", "speechiness", "acousticness",
         "instrumentalness", "liveness", "valence", "tempo"]
ORDEN_CATEGORIAS = ["solo_primero", "solo_mayor_popularidad", "ambos",
                    "empate_popularidad", "ninguno", "no_rastreable"]


def a_json(x: Any) -> Any:
    """Convierte valores pandas/numpy y faltantes a JSON estándar."""
    if x is None or x is pd.NA or x is pd.NaT:
        return None
    if isinstance(x, dict):
        return {str(k): a_json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [a_json(v) for v in x]
    if isinstance(x, np.ndarray):
        return [a_json(v) for v in x.tolist()]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return float(x) if math.isfinite(float(x)) else None
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    return x


def valor_texto(x: Any) -> str:
    return "<NA>" if pd.isna(x) else str(x)


def clave_genres(df: pd.DataFrame) -> pd.DataFrame:
    """Estadística de géneros por clave, reproduciendo el dropna de groupby."""
    valid = df.dropna(subset=CLAVES)
    if valid.empty:
        return pd.DataFrame(columns=CLAVES + ["n_generos", "generos", "genero_ambiguo"])
    pares = valid[CLAVES + ["track_genre"]].dropna(subset=["track_genre"]).drop_duplicates()
    if pares.empty:
        counts = valid[CLAVES].drop_duplicates().copy()
        counts["n_generos"] = 0
        counts["generos"] = ""
    else:
        # Conteos con operaciones vectorizadas. El join de texto, necesario
        # para el CSV auditable, se restringe solo a los grupos multigénero;
        # así no se ejecuta una función Python por cada uno de ~80k grupos.
        counts = (pares.groupby(CLAVES, sort=False, as_index=False)["track_genre"]
                  .nunique().rename(columns={"track_genre": "n_generos"}))
        counts["generos"] = ""
        counts = counts.merge(valid[CLAVES].drop_duplicates(), on=CLAVES, how="outer")
        ambiguous_keys = counts.loc[counts["n_generos"].gt(1), CLAVES]
        if not ambiguous_keys.empty:
            ambiguous_pairs = pares.merge(ambiguous_keys, on=CLAVES, how="inner")
            joined = (ambiguous_pairs.sort_values("track_genre", kind="stable")
                      .groupby(CLAVES, sort=False, as_index=False)["track_genre"]
                      .agg(lambda s: "|".join(s.astype(str)))
                      .rename(columns={"track_genre": "__generos_ambiguos"}))
            counts = counts.merge(joined, on=CLAVES, how="left")
            counts["generos"] = counts["__generos_ambiguos"].fillna("")
            counts = counts.drop(columns=["__generos_ambiguos"])
        # Grupos de un género reciben el texto con merge uno-a-uno.
        single = pares.merge(counts.loc[counts["n_generos"].eq(1), CLAVES], on=CLAVES, how="inner")
        single = single.drop_duplicates(CLAVES).rename(columns={"track_genre": "__genero_unico"})
        counts = counts.merge(single, on=CLAVES, how="left")
        counts["generos"] = counts["generos"].where(counts["n_generos"].gt(1), counts["__genero_unico"].fillna(""))
        counts = counts.drop(columns=["__genero_unico"])
    counts["n_generos"] = counts["n_generos"].fillna(0).astype(int)
    counts["genero_ambiguo"] = counts["n_generos"].gt(1)
    return counts


def resumen_ambiguidad(df: pd.DataFrame) -> dict[str, Any]:
    tab = clave_genres(df)
    return {
        "grupos_con_claves_validas": int(len(tab)),
        "grupos_genero_ambiguo": int(tab["genero_ambiguo"].sum()) if len(tab) else 0,
        "fraccion_grupos_ambiguos": (float(tab["genero_ambiguo"].mean()) if len(tab) else None),
        "filas_con_claves_nulas_no_agrupables": int(df[CLAVES].isna().any(axis=1).sum()),
    }


def calcular_desempate(raw: pd.DataFrame, entrada_dedup: pd.DataFrame,
                        oficial: pd.DataFrame) -> pd.DataFrame:
    """Compara géneros raw por ID con el género de la agrupación oficial."""
    base = raw.loc[raw["track_id"].notna() & raw["track_genre"].notna(),
                   ["track_id", "track_genre", "popularity"]].copy()
    base["popularity"] = pd.to_numeric(base["popularity"], errors="coerce")
    mult = (base.groupby("track_id", sort=False)["track_genre"].nunique()
            .loc[lambda s: s.gt(1)].index)
    if len(mult) == 0:
        return pd.DataFrame(columns=["track_id", "generos_conflictivos", "genero_primero_csv",
                                     "generos_max_popularidad", "empate_popularidad",
                                     "popularidad_maxima", "genero_conservado", "categoria",
                                     "conservado_entre_empate"])
    b = base[base["track_id"].isin(mult)].copy()
    b["__orden"] = np.arange(len(b))
    primer = (b.sort_values("__orden", kind="stable").drop_duplicates("track_id")
              [["track_id", "track_genre"]].rename(columns={"track_genre": "genero_primero_csv"}))
    gen = (b.groupby(["track_id", "track_genre"], sort=False, as_index=False)
           .agg(pop_genero=("popularity", "max")))
    maximos = gen.groupby("track_id", sort=False)["pop_genero"].transform("max")
    ganadores = gen[gen["pop_genero"].eq(maximos)]
    maxima = (ganadores.groupby("track_id", sort=False, as_index=False)
              .agg(generos_max_popularidad=("track_genre", lambda s: "|".join(sorted(set(s.astype(str))))),
                   popularidad_maxima=("pop_genero", "first"), n_generos_max=("track_genre", "nunique")))
    conflictos = (b.groupby("track_id", sort=False)["track_genre"]
                  .agg(lambda s: "|".join(sorted(set(s.astype(str)))))
                  .rename("generos_conflictivos").reset_index())

    # La limpieza se hizo antes del drop_duplicates(track_id). Por ello,
    # la fila elegida es la primera superviviente de limpieza para cada ID.
    primera_limpia = (entrada_dedup.loc[entrada_dedup["track_id"].notna()]
                      .drop_duplicates("track_id", keep="first")
                      [["track_id"] + CLAVES].copy())
    salida_claves = oficial[CLAVES + ["track_genre"]].drop_duplicates(CLAVES)
    mapa = primera_limpia.merge(salida_claves, on=CLAVES, how="left", validate="many_to_one")
    mapa = mapa[["track_id", "track_genre"]].rename(columns={"track_genre": "genero_conservado"})
    out = (conflictos.merge(primer, on="track_id", how="left")
           .merge(maxima, on="track_id", how="left")
           .merge(mapa, on="track_id", how="left"))
    out["empate_popularidad"] = out["n_generos_max"].fillna(0).gt(1)
    # Comparación vectorizada entre el género conservado y la lista de géneros
    # que alcanzaron popularidad máxima; no iteramos por los grupos semánticos.
    winner_pairs = ganadores[["track_id", "track_genre"]].drop_duplicates()
    check = out[["track_id", "genero_conservado"]].merge(
        winner_pairs, left_on=["track_id", "genero_conservado"],
        right_on=["track_id", "track_genre"], how="left", indicator=True,
        validate="one_to_many")
    any_match = check.groupby("track_id", sort=False)["_merge"].agg(lambda s: s.eq("both").any())
    out["conservado_entre_empate"] = out["track_id"].map(any_match).fillna(False).astype(bool)
    first_match = out["genero_conservado"].eq(out["genero_primero_csv"])
    # Los empates no se asignan arbitrariamente; su pertenencia al conjunto
    # empatado se registra en la columna separada.
    tie = out["empate_popularidad"]
    unico_ganador = out["n_generos_max"].eq(1)
    max_match = out["conservado_entre_empate"]
    rastreable = out["genero_conservado"].notna()
    out["categoria"] = np.select(
        [~rastreable, tie, first_match & unico_ganador & max_match,
         first_match & unico_ganador, unico_ganador & max_match],
        ["no_rastreable", "empate_popularidad", "ambos", "solo_primero",
         "solo_mayor_popularidad"], default="ninguno")
    out.loc[~tie, "conservado_entre_empate"] = False
    out = out.drop(columns=["n_generos_max"])
    return out.sort_values("track_id", kind="stable").reset_index(drop=True)


def procesar_anomalias(raw: pd.DataFrame, limpia_con_idx: pd.DataFrame,
                       entrada_dedup: pd.DataFrame, oficial: pd.DataFrame,
                       audio_cols: list[str]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Traza ceros de duración y claves nulas hasta limpieza y groupby."""
    idx_col = "__indice_csv_original"
    zero = raw["duration_ms"].eq(0).fillna(False)
    nullkey = raw[CLAVES].isna().any(axis=1)
    trio_null = raw[["artists", "track_name", "album_name"]].isna()
    trio_all_null = trio_null.all(axis=1)
    trio_partial_null = trio_null.any(axis=1) & ~trio_all_null
    targets = raw.loc[zero | nullkey | trio_partial_null].copy()
    clean_idx = set(limpia_con_idx[idx_col].astype(int).tolist())
    # Entradas del deduplicador: claves que realmente pueden sobrevivir a groupby.
    out_keys = oficial[CLAVES].dropna().drop_duplicates()
    valid_source_keys = entrada_dedup[CLAVES].dropna().drop_duplicates()
    records: list[dict[str, Any]] = []
    numeric_aggs = [c for c in (["duration_ms"] + audio_cols) if c in raw.columns]
    ids_salida = set(oficial["track_id"].dropna().tolist())
    retained_indices = set(limpia_con_idx.drop_duplicates("track_id", keep="first")[idx_col].astype(int).tolist())
    keys_salida = set(map(tuple, out_keys[CLAVES].itertuples(index=False, name=None)))
    keys_entrada = set(map(tuple, valid_source_keys[CLAVES].itertuples(index=False, name=None)))
    # Índices por clave, creados de una vez; el groupby excluye claves nulas.
    indices_por_clave = {key if isinstance(key, tuple) else (key,): idxs
                         for key, idxs in raw.dropna(subset=CLAVES).groupby(CLAVES, sort=False).groups.items()}
    for ix, row in targets.iterrows():
        key_valid = pd.notna(row["track_name"]) and pd.notna(row["artists"])
        key = (row["track_name"], row["artists"])
        grp_indices = indices_por_clave.get(key, []) if key_valid else []
        other_raw = max(0, len(grp_indices) - 1) if key_valid else 0
        survives_clean = int(ix) in clean_idx
        present_id = row["track_id"] in ids_salida if pd.notna(row["track_id"]) else False
        key_in_output = bool(key_valid and key in keys_salida)
        key_in_dedup_input = bool(key_valid and key in keys_entrada)
        # Media raw de la clave frente a excluir filas con duración cero o
        # clave nula; sirve como diagnóstico descriptivo, no como salida oficial.
        means = {}
        if len(grp_indices) > 0:
            grp = raw.loc[grp_indices, numeric_aggs].apply(pd.to_numeric, errors="coerce")
            excluded_idx = [j for j in grp_indices if bool(zero.loc[j] or nullkey.loc[j])]
            kept_idx = [j for j in grp_indices if j not in set(excluded_idx)]
            grp_without = raw.loc[kept_idx, numeric_aggs].apply(pd.to_numeric, errors="coerce")
            for col in numeric_aggs:
                m1 = grp[col].mean()
                m0 = grp_without[col].mean()
                means[col] = {"media_raw_con_anomalias": a_json(m1),
                              "media_raw_sin_filas_cero_o_clave_nula": a_json(m0),
                              "diferencia_raw": a_json(m1 - m0) if pd.notna(m1) and pd.notna(m0) else None}
        if zero.loc[ix]:
            razon = "duracion_cero (limpieza_estructural la elimina)"
        elif raw.loc[ix, ["artists", "track_name", "album_name"]].isna().all():
            razon = "nulos_totales_en_artists_track_name_album_name (limpieza_estructural la elimina)"
        elif not key_valid:
            razon = "nulo_en_clave_track_name_o_artists (sobrevive limpieza, pero groupby la excluye)"
        elif bool(trio_partial_null.loc[ix]):
            razon = "nulo_parcial_en_artists_track_name_album_name (sobrevive; clave de groupby válida)"
        else:
            razon = "clave_parcialmente_nula_en_otro_campo (sobrevive y es agrupable)"
        records.append({
            "indice_csv": int(ix), "track_id": a_json(row["track_id"]),
            "track_name": a_json(row["track_name"]), "artists": a_json(row["artists"]),
            "album_name": a_json(row["album_name"]), "track_genre": a_json(row["track_genre"]),
            "duration_ms": a_json(row["duration_ms"]), "duracion_cero": bool(zero.loc[ix]),
            "clave_track_name_artists_nula": bool(nullkey.loc[ix]), "motivo_trazabilidad": razon,
            "sobrevive_limpieza": bool(survives_clean), "track_id_aparece_salida": bool(present_id),
            "clave_aparece_entrada_dedup": key_in_dedup_input,
            "clave_aparece_salida_deduplicada": key_in_output,
            "fila_participa_en_entrada_agregacion_oficial": int(ix) in retained_indices,
            "otras_filas_raw_misma_clave": other_raw,
            "medias_raw_grupo_contra_sin_anomalias": means,
        })
    # Contrastar filas que son simultáneamente duración cero y clave nula.
    both = int((zero & nullkey).sum())
    zero_ids = set(raw.loc[zero & raw["track_id"].notna(), "track_id"].tolist())
    null_ids = set(raw.loc[nullkey & raw["track_id"].notna(), "track_id"].tolist())
    summary = {
        "filas_duration_ms_cero": int(zero.sum()), "filas_con_nulo_track_name_o_artists": int(nullkey.sum()),
        "filas_con_nulos_parciales_en_artists_track_name_album_name": int(trio_partial_null.sum()),
        "interseccion_indices_cero_y_clave_nula": both,
        "ids_en_comun_cero_y_clave_nula": int(len(zero_ids & null_ids)),
        "filas_con_tripleta_artists_track_name_album_name_totalmente_nula": int(
            raw[["artists", "track_name", "album_name"]].isna().all(axis=1).sum()),
        "filas_anomalas_sobreviven_limpieza": int(sum(r["sobrevive_limpieza"] for r in records)),
        "filas_con_clave_nula_sobreviven_pero_no_son_agrupables": int(sum(
            r["sobrevive_limpieza"] and r["clave_track_name_artists_nula"] for r in records)),
        "n_filas_detalladas": len(records),
        "nota_groupby": "pandas groupby(['track_name','artists']) usa dropna=True por defecto: claves con cualquiera de esos valores nulo no generan grupo de salida.",
    }
    return records, summary


def formato_porcentaje(n: int, d: int) -> float | None:
    return round(100.0 * n / d, 4) if d else None


def main() -> int:
    ap = argparse.ArgumentParser(description="Audita desempate por track_id, géneros ambiguos y filas anómalas; no modifica el CSV.")
    ap.add_argument("--csv", type=Path, default=Path("data/raw/dataset.csv"), help="CSV crudo (por defecto data/raw/dataset.csv).")
    ap.add_argument("--salida", type=Path, default=Path("resultados_fase0_ampliada"), help="Carpeta de resultados.")
    ap.add_argument("--repo-root", type=Path, default=None, help="Raíz de proyecto si src/ no está en la carpeta del script o en el directorio actual.")
    args = ap.parse_args()
    csv_path = args.csv.expanduser().resolve()
    out_dir = args.salida.expanduser().resolve()
    if not csv_path.is_file():
        ap.error(f"No existe el CSV: {csv_path}")
    for root in [args.repo_root, Path(__file__).resolve().parent, Path.cwd()]:
        if root:
            root = root.expanduser().resolve()
            if (root / "src").is_dir() and str(root) not in sys.path:
                sys.path.insert(0, str(root))
    print(f"[1/7] Cargando CSV: {csv_path}", flush=True)
    # Contrato oficial de cargar_datos, no pd.read_csv alternativo.
    try:
        from src import preprocessing as prep
        from src import config as cfg
    except Exception as exc:
        raise SystemExit(f"ERROR: no se pudo importar src.preprocessing y src.config: {type(exc).__name__}: {exc}")
    raw = prep.cargar_datos(csv_path)
    missing = [c for c in COLUMNAS_ESPERADAS if c not in raw.columns]
    if missing:
        raise SystemExit("ERROR: faltan columnas requeridas: " + ", ".join(missing))
    print(f"      Leídas {len(raw):,} filas y {len(raw.columns)} columnas.", flush=True)

    print("[2/7] Ejecutando limpieza_estructural y feature_engineering_por_fila oficiales...", flush=True)
    with_idx = raw.copy()
    with_idx["__indice_csv_original"] = np.arange(len(with_idx), dtype=np.int64)
    clean_idx = prep.limpieza_estructural(with_idx)
    limpia_con_idx = prep.feature_engineering_por_fila(clean_idx)
    limpia = prep.limpieza_estructural(raw)
    entrada = prep.feature_engineering_por_fila(limpia)

    print("[3/7] Ejecutando deduplicar oficial y mapeando track_id a su grupo final...", flush=True)
    oficial = prep.deduplicar(entrada.copy())
    oficial_audit = prep.deduplicar(limpia_con_idx.drop(columns=["__indice_csv_original"]).copy())
    audio_cols = list(getattr(cfg, "AUDIO_COLS", AUDIO))
    desempate = calcular_desempate(raw, entrada, oficial)
    # La segunda llamada es verificación de que la columna auxiliar no cambia la salida.
    if len(oficial) != len(oficial_audit) or not oficial.reset_index(drop=True).equals(oficial_audit.reset_index(drop=True)):
        print("      AVISO: verificación entre flujo oficial y flujo con índice auxiliar difiere; se conserva la salida oficial.", flush=True)

    print("[4/7] Calculando ambigüedad antes de deduplicar y asociaciones perdidas...", flush=True)
    amb_raw = resumen_ambiguidad(raw)
    amb_clean = clave_genres(entrada)
    amb_summary = resumen_ambiguidad(entrada)
    # CSV de banderas sobre grupos que pueden existir en el groupby oficial.
    bandera = amb_clean[["track_name", "artists", "n_generos", "generos", "genero_ambiguo"]].copy()
    bandera = bandera.sort_values(["genero_ambiguo", "track_name", "artists"], ascending=[False, True, True], kind="stable")
    before = (entrada.dropna(subset=CLAVES + ["track_genre"])[CLAVES + ["track_genre"]].drop_duplicates())
    after = (oficial.dropna(subset=CLAVES + ["track_genre"])[CLAVES + ["track_genre"]].drop_duplicates())
    lost = before.merge(after, on=CLAVES + ["track_genre"], how="left", indicator=True)
    lost_n = int(lost["_merge"].eq("left_only").sum())

    print("[5/7] Inspeccionando duration_ms=0 y claves nulas, con trazabilidad por índice...", flush=True)
    anomalias, anom_summary = procesar_anomalias(raw, limpia_con_idx, entrada, oficial, audio_cols)

    print("[6/7] Preparando categorías exclusivas, porcentajes y ejemplos...", flush=True)
    total = len(desempate)
    categories = {cat: int(desempate["categoria"].eq(cat).sum()) for cat in ORDEN_CATEGORIAS}
    counts = {cat: {"n": n, "porcentaje_de_ids_multigenero": formato_porcentaje(n, total)} for cat, n in categories.items()}
    order = {c: i for i, c in enumerate(ORDEN_CATEGORIAS)}
    ejemplos = (desempate.assign(__orden=desempate["categoria"].map(order))
                .sort_values(["__orden", "track_id"], kind="stable")
                .groupby("categoria", sort=False, group_keys=False).head(1)
                .sort_values("__orden", kind="stable").head(5).copy())
    ejemplos["motivo"] = ejemplos["categoria"].map({
        "solo_primero": "Se conservó el primer género del CSV; no el de mayor popularidad.",
        "solo_mayor_popularidad": "Se conservó el género de mayor popularidad, distinto del primero.",
        "ambos": "El primer género y el de mayor popularidad coinciden, y ese género quedó en la salida.",
        "empate_popularidad": "Varios géneros comparten la popularidad máxima; no se asigna ganador único.",
        "ninguno": "El género final de su grupo no coincide con primero ni con ganador único por popularidad.",
        "no_rastreable": "No hay grupo correspondiente en la salida oficial (el ID/grupo se perdió antes de agrupar).",
    })
    ej_cols = ["track_id", "generos_conflictivos", "genero_conservado", "genero_primero_csv",
               "generos_max_popularidad", "popularidad_maxima", "categoria", "conservado_entre_empate", "motivo"]
    ejemplos_out = ejemplos.reindex(columns=ej_cols)

    print("[7/7] Escribiendo informe y cuatro archivos de datos...", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    desempate.to_csv(out_dir / "desempate_track_id.csv", index=False, encoding="utf-8-sig")
    ejemplos_out.to_csv(out_dir / "ejemplos_desempate.csv", index=False, encoding="utf-8-sig")
    bandera.to_csv(out_dir / "bandera_genero_ambiguo.csv", index=False, encoding="utf-8-sig")
    # El JSON preserva registros crudos de anomalías para inspección exacta.
    referencia_ambiguidad = {
        "grupos_ambiguos": 13431, "grupos_totales": 81343, "asociaciones_perdidas": 18866,
        "coincide_grupos_ambiguos": amb_summary["grupos_genero_ambiguo"] == 13431,
        "coincide_grupos_totales": amb_summary["grupos_con_claves_validas"] == 81343,
        "coincide_asociaciones_perdidas": lost_n == 18866,
    }
    summary = {
        "csv": str(csv_path), "filas_raw": int(len(raw)), "columnas_raw": int(len(raw.columns)),
        "filas_tras_limpieza_estructural": int(len(limpia)), "filas_salida_deduplicar": int(len(oficial)),
        "desempate_track_id": {"ids_multigenero": int(total), "categorias": counts,
                              "empates_conservado_entre_generos_maximos": int(
                                  (desempate["categoria"].eq("empate_popularidad") & desempate["conservado_entre_empate"]).sum()),
                              "empates_conservado_fuera_de_generos_maximos": int(
                                  (desempate["categoria"].eq("empate_popularidad") & ~desempate["conservado_entre_empate"]).sum())},
        "genero_ambiguo": {"raw": amb_raw, "post_limpieza_y_feature_engineering_pre_dedup": amb_summary,
                            "asociaciones_clave_genero_antes_dedup": int(len(before)),
                            "asociaciones_clave_genero_despues_dedup": int(len(after)),
                            "asociaciones_perdidas": lost_n, "referencias_conocidas": referencia_ambiguidad},
        "anomalias": anom_summary, "detalle_filas_anomalas": anomalias,
        "deduplicar_mecanismo": {
            "verificado_por_invocacion_real": True,
            "drop_duplicates_track_id_keep_first_antes_de_agregacion": True,
            "track_genre": "En el grupo track_name+artists, el deduplicador usa mode(); en empate de moda, x.mode()[0] toma el primer valor ordenado de la moda, no necesariamente el primer registro del CSV.",
            "track_id_salida": "track_id='first' se aplica tras barajar con random_state=42 y ordenar popularity descendente; su valor es un identificador trazable, no define el género agregado.",
            "nota": "Por tanto, la primera fila por track_id controla qué filas sobreviven; el género final puede ser la moda entre IDs supervivientes de todo el grupo semántico.",
            "coinciden_resultados_con_indice_auxiliar": bool(
                len(oficial) == len(oficial_audit) and oficial.reset_index(drop=True).equals(oficial_audit.reset_index(drop=True)))},
        "ejemplos_exportados": int(len(ejemplos_out)),
        "limitaciones": ["No se cargó ni inventó el CSV real durante la preparación del script; las métricas reales aparecen solo al ejecutarlo localmente.",
                         "Las medias de anomalías son comparaciones descriptivas en filas raw para claves agrupables; no sustituyen la agregación oficial tras limpieza y deduplicación por track_id."],
    }
    (out_dir / "resumen_fase0_ampliado.json").write_text(json.dumps(a_json(summary), ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# Informe de auditoría ampliada — Fase 0", "",
        f"CSV auditado: `{csv_path}`. La fuente se leyó sin escribirla ni modificarla.",
        f"Filas/columnas raw: **{len(raw):,} / {len(raw.columns)}**; tras limpieza estructural: **{len(limpia):,}**; filas deduplicadas: **{len(oficial):,}**.", "",
        "## A. Desempate por `track_id`", "",
        f"Se encontraron **{total:,}** `track_id` con más de un `track_genre` raw. Los porcentajes siguientes usan ese total como denominador.", "",
        "| Categoría exclusiva | n | % |", "|---|---:|---:|",
    ]
    for c in ORDEN_CATEGORIAS:
        lines.append(f"| `{c}` | {categories[c]:,} | {counts[c]['porcentaje_de_ids_multigenero'] if counts[c]['porcentaje_de_ids_multigenero'] is not None else 'N/D'}% |")
    lines += ["", f"Empates máximos cuyo género conservado está entre los empatados: **{summary['desempate_track_id']['empates_conservado_entre_generos_maximos']}**; fuera de los empatados: **{summary['desempate_track_id']['empates_conservado_fuera_de_generos_maximos']}**.",
              "", "### Mecanismo observado en el código oficial", "",
              "Se invocaron `cargar_datos`, `limpieza_estructural`, `feature_engineering_por_fila` y `deduplicar` desde `src.preprocessing` sin modificarlo. `deduplicar` ejecuta `drop_duplicates(subset=['track_id'], keep='first')` ANTES del barajado/orden por popularidad. Después agrega por `track_name+artists`: `track_genre` es la moda del grupo completo (y `track_id='first'` es solo el ID de referencia, no decide el género). Así, aunque la primera aparición por ID determina qué filas de ese ID persisten, el género final del grupo puede provenir de los otros IDs; la clasificación se midió contra la salida real.",
              "", "Ejemplos exportados (3–5 cuando existen IDs multigénero), en `ejemplos_desempate.csv`:", ""]
    for _, r in ejemplos_out.iterrows():
        lines.append(f"- ID `{r['track_id']}` — géneros `{r['generos_conflictivos']}`; primero `{r['genero_primero_csv']}`, máximo `{r['generos_max_popularidad']}` (popularidad {r['popularidad_maxima']}), conservado `{r['genero_conservado']}`; **{r['categoria']}**.")
    lines += ["", "## B. `genero_ambiguo` antes de deduplicar", "",
              f"En raw: **{amb_raw['grupos_genero_ambiguo']:,}/{amb_raw['grupos_con_claves_validas']:,}** grupos válidos ambiguos. Tras limpieza estructural + feature engineering, antes de deduplicar: **{amb_summary['grupos_genero_ambiguo']:,}/{amb_summary['grupos_con_claves_validas']:,}**.",
              f"Asociaciones clave–género: {len(before):,} antes y {len(after):,} después; **{lost_n:,} perdidas**.",
              f"Referencias conocidas 13,431/81,343 y 18,866 asociaciones perdidas: coincidencia de conteo ambiguo **{referencia_ambiguidad['coincide_grupos_ambiguos']}**; grupos **{referencia_ambiguidad['coincide_grupos_totales']}**; asociaciones **{referencia_ambiguidad['coincide_asociaciones_perdidas']}**.",
              "Las tablas usan el `groupby(['track_name','artists'])` con su comportamiento predeterminado (excluye claves nulas); por ello esos grupos no se presentan como grupos agregables.",
              "", "Propuesta futura (solo sugerencia; este script no altera `preprocessing.py`): calcular la bandera antes de `deduplicar` y conservarla en la agregación. Por ejemplo:", "",
              "```python", "# Antes de drop_duplicates(track_id), sobre una copia/columna derivada", "df['genero_ambiguo'] = (", "    df.groupby(['track_name', 'artists'])['track_genre']", "      .transform('nunique').gt(1).astype('int8')", ")", "# En agg_dict, conservar evidencia a nivel de grupo", "agg_dict['genero_ambiguo'] = 'max'", "```", "",
              "Archivo de grupos: `bandera_genero_ambiguo.csv`.", "", "## C. Duración cero y claves nulas", "",
              f"Filas con `duration_ms == 0`: **{anom_summary['filas_duration_ms_cero']}**; con `track_name` o `artists` nulo: **{anom_summary['filas_con_nulo_track_name_o_artists']}**; intersección de índices: **{anom_summary['interseccion_indices_cero_y_clave_nula']}**; IDs no nulos en común: **{anom_summary['ids_en_comun_cero_y_clave_nula']}**.",
              f"Filas cuyas tres columnas `artists`, `track_name`, `album_name` son nulas: **{anom_summary['filas_con_tripleta_artists_track_name_album_name_totalmente_nula']}**. La limpieza elimina tripletas totalmente nulas y toda duración cero; conserva nulos parciales.",
              "`groupby` omite por defecto filas con `track_name` o `artists` nulo; estas filas pueden superar limpieza y aun así quedar fuera de la salida. Para cada fila afectada, `resumen_fase0_ampliado.json` registra el índice original, campos reales, supervivencia, presencia del ID/clave en la salida, filas de la misma clave y comparación de medias raw con/sin anomalías.", "",
              "| índice CSV | track_id | track_name | artists | track_genre | duration_ms | motivo | sobrevive limpieza | participa en agregación | ID en salida | clave en salida |",
              "|---:|---|---|---|---|---:|---|:---:|:---:|:---:|:---:|"]
    if not anomalias:
        lines.append("| — | — | — | — | — | — | No hay filas de este tipo | — | — | — | — |")
    for r in anomalias:
        def md(v: Any) -> str:
            return str(v).replace("|", "\\|").replace("\n", " ") if v is not None else "∅"
        lines.append(f"| {r['indice_csv']} | {md(r['track_id'])} | {md(r['track_name'])} | {md(r['artists'])} | {md(r['track_genre'])} | {md(r['duration_ms'])} | {md(r['motivo_trazabilidad'])} | {r['sobrevive_limpieza']} | {r['fila_participa_en_entrada_agregacion_oficial']} | {r['track_id_aparece_salida']} | {r['clave_aparece_salida_deduplicada']} |")
    lines += ["", "Las medias raw comparan, dentro de cada clave válida, las filas raw incluyendo las filas anómalas aplicables frente a excluir filas cero o con clave nula. El JSON ofrece valores por variable. La columna ‘participa en agregación’ indica si esa fila sobrevivió limpieza y el drop_duplicates(track_id), por lo que pudo contribuir directamente a la agregación oficial. Una fila de duración cero se excluye en limpieza; si hay otra fila del mismo grupo, esa fila puede mantener la clave y aportar sus valores, pero el registro cero no afecta la media oficial.", "", "## D. Archivos generados", "",
              "- `desempate_track_id.csv`: detalle por ID multigénero y categoría exclusiva.", "- `ejemplos_desempate.csv`: ejemplos representativos con motivo.", "- `bandera_genero_ambiguo.csv`: grupos válidos pre-deduplicación y sus géneros.", "- `resumen_fase0_ampliado.json`: métricas, mecanismos y trazabilidad completa de anomalías.", "- `informe_fase0_ampliado.md`: este informe.", "",
              "La ejecución real y sus resultados dependen del CSV local. Este informe se genera al ejecutar el script; no se incluyen métricas inventadas."]
    (out_dir / "informe_fase0_ampliado.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Terminado. Resultados escritos en: {out_dir}", flush=True)
    print(f"IDs multigénero: {total:,}; categorías: {categories}", flush=True)
    print(f"Ambigüedad pre-dedup: {amb_summary['grupos_genero_ambiguo']:,}/{amb_summary['grupos_con_claves_validas']:,}; asociaciones perdidas: {lost_n:,}", flush=True)
    print(f"Filas duration_ms=0: {anom_summary['filas_duration_ms_cero']:,}; filas con clave nula: {anom_summary['filas_con_nulo_track_name_o_artists']:,}", flush=True)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
