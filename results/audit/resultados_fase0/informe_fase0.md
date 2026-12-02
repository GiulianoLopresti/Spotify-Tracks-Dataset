# Informe de auditoría — Fase 0

CSV auditado: `/home/lopresti/Documentos/Spotify-Tracks-Dataset/data/raw/dataset.csv`

## Resultados observados

- Forma: **114,000 filas × 21 columnas**; filas duplicadas completas adicionales: **0**.
- IDs: {'unicos_no_nulos': 89741, 'filas_con_id_nulo': 0, 'ids_repetidos': 16641, 'filas_en_ids_repetidos': 24259}.
- Claves track_name + artists: {'grupos_no_nulos': 81343, 'filas_con_clave_nula': 1, 'grupos_con_clave_nula_incluidos_en_analisis_C': 1, 'filas_que_se_conservarian_keep_first_en_claves_validas': 81343, 'filas_eliminadas_keep_first_en_claves_validas': 32656, 'distribucion_tamano': {'1': 64842, '2': 11171, '3': 2620, '4': 1264, '5': 391, '6': 367, '8': 131, '7': 104, '9': 73, '10': 54, '12': 52, '15': 32, '16': 27, '11': 26, '13': 24, '14': 18, '18': 15, '20': 15, '24': 13, '19': 9, '17': 9, '21': 6, '28': 6, '22': 5, '26': 5, '30': 5, '27': 5, '36': 4, '33': 4, '35': 4, '23': 3, '25': 3, '44': 3, '31': 2, '60': 2, '34': 2, '51': 2, '37': 2, '43': 2, '45': 2, '32': 2, '54': 2, '69': 1, '151': 1, '39': 1, '46': 1, '75': 1, '52': 1, '47': 1, '58': 1, '38': 1, '29': 1, '40': 1, '64': 1, '42': 1, '76': 1, '66': 1}, 'max_tamano_grupo': 151, 'claves_con_nulos': {'track_name': 1, 'artists': 1}}.
- Resumen de grupos: {'grupos': 81344, 'distribucion_tamano': {'1': 64843, '2': 11171, '3': 2620, '4': 1264, '5': 391, '6': 367, '8': 131, '7': 104, '9': 73, '10': 54, '12': 52, '15': 32, '16': 27, '11': 26, '13': 24, '14': 18, '18': 15, '20': 15, '24': 13, '19': 9, '17': 9, '21': 6, '28': 6, '22': 5, '26': 5, '30': 5, '27': 5, '36': 4, '33': 4, '35': 4, '23': 3, '25': 3, '44': 3, '31': 2, '60': 2, '34': 2, '51': 2, '37': 2, '43': 2, '45': 2, '32': 2, '54': 2, '69': 1, '151': 1, '39': 1, '46': 1, '75': 1, '52': 1, '47': 1, '58': 1, '38': 1, '29': 1, '40': 1, '64': 1, '42': 1, '76': 1, '66': 1}, 'grupos_con_multiples_generos': 13431, 'grupos_con_multiples_track_id': 4657, 'grupos_con_rango_audio_sobre_tolerancia': 2316, 'grupos_con_variacion_popularity': 4258, 'registros_potencialmente_diferentes': 16220, 'grupos_con_claves_nulas': 1}.
- Comparación de deduplicación: {'name_artists_keep_first': {'filas_originales_con_claves_validas': 113999, 'filas_conservadas': 81343, 'filas_eliminadas': 32656, 'grupos': 81343, 'filas_excluidas_por_claves_nulas': 1, 'asociaciones_genero_perdidas': {'asociaciones_clave_genero_antes': 100209, 'asociaciones_clave_genero_despues': 81343, 'asociaciones_genero_perdidas': 18866, 'claves_con_al_menos_una_asociacion_perdida': 13431}}, 'track_id_keep_first': {'filas_originales_con_id_valido': 114000, 'filas_conservadas': 89741, 'filas_eliminadas': 24259, 'ids_grupo': 89741, 'filas_excluidas_por_id_nulo': 0}, 'track_id_grupos_con_multiples_generos': 16299, 'repo_deduplicar_moda': {'asociaciones_clave_genero_antes': 100209, 'asociaciones_clave_genero_despues': 81343, 'asociaciones_genero_perdidas': 18866, 'claves_con_al_menos_una_asociacion_perdida': 13431}, 'ejecucion_deduplicar_repo': {'intentado': True, 'disponible': True, 'resultado': {'filas_entrada_deduplicar': 114000, 'ids_no_nulos_antes_de_drop_duplicates': 89741, 'filas_salida_deduplicar': 81343, 'filas_reducidas': 32657, 'grupos_semanticos_salida': 81343, 'filas_que_deduplicar_saca_en_paso_track_id': 24259, 'asociaciones_genero_perdidas_por_moda': {'asociaciones_clave_genero_antes': 100209, 'asociaciones_clave_genero_despues': 81343, 'asociaciones_genero_perdidas': 18866, 'claves_con_al_menos_una_asociacion_perdida': 13431}, 'nota': 'Llamada real a prep.deduplicar tras prep.feature_engineering_por_fila; no se ejecutó limpieza_estructural.'}}, 'interpretacion_reduccion': 'Las filas reducidas por track_id incluyen duplicados exactos según la clave track_id; los nulos se excluyen de keep-first. La salida oficial también agrupa track_name+artists con groupby predeterminado (dropna=True).'}.
- Columna(s) tipo índice detectada(s): ['Unnamed: 0'].
- Importación de src.preprocessing/config correcta.

## Interpretaciones

- `keep first` por track_name + artists representa únicamente el primer registro según el orden actual del CSV; no es una selección de mejor calidad.
- La deduplicación del repositorio primero quita filas con track_id repetido conservando la primera, y luego agrupa por track_name + artists. Popularity se agrega con máximo; audio con media; género y otras categóricas con moda. Los empates de moda dependen de `Series.mode()[0]`.
- Las asociaciones clave-género perdidas cuantifican etiquetas distintas eliminadas por cada estrategia, no pérdida de canciones ni corrección editorial.
- Diferencias numéricas de audio se cuentan solo cuando el rango supera 1e-06 (tolerancia absoluta).

## Limitaciones y comprobaciones omitidas

- No se omitieron análisis principales por falta de columnas requeridas.
- Esta ejecución usa el CSV disponible como fue recibido: no invoca limpieza estructural (que elimina `Unnamed: 0`, filas con nulos triples en artists/track_name/album_name y duration_ms=0).

## Decisiones pendientes

- Determinar si `track_id` debe ser la identidad primaria o si `track_name + artists` representa una entidad canción adecuada; inspeccionar la muestra de grupos complejos.
- Definir la política para grupos con claves nulas antes de una consolidación productiva.
- Decidir cómo conservar asociaciones múltiples de género y cómo resolver modos empatados antes de sobrescribir datos.
- Validar manualmente grupos marcados como potencialmente diferentes; la tolerancia absoluta no define equivalencia musical.

## Archivos generados

- `resumen_fase0.json`: resultados estructurados.
- `muestra_grupos_complejos.csv`: máximo 100 resúmenes de grupos complejos; semilla 42.
