# Informe de auditoría ampliada — Fase 0

CSV auditado: `/home/lopresti/Documentos/Spotify-Tracks-Dataset/data/raw/dataset.csv`. La fuente se leyó sin escribirla ni modificarla.
Filas/columnas raw: **114,000 / 21**; tras limpieza estructural: **113,999**; filas deduplicadas: **81,343**.

## A. Desempate por `track_id`

Se encontraron **16,299** `track_id` con más de un `track_genre` raw. Los porcentajes siguientes usan ese total como denominador.

| Categoría exclusiva | n | % |
|---|---:|---:|
| `solo_primero` | 205 | 1.2577% |
| `solo_mayor_popularidad` | 0 | 0.0% |
| `ambos` | 317 | 1.9449% |
| `empate_popularidad` | 15,767 | 96.736% |
| `ninguno` | 10 | 0.0614% |
| `no_rastreable` | 0 | 0.0% |

Empates máximos cuyo género conservado está entre los empatados: **15553**; fuera de los empatados: **214**.

### Mecanismo observado en el código oficial

Se invocaron `cargar_datos`, `limpieza_estructural`, `feature_engineering_por_fila` y `deduplicar` desde `src.preprocessing` sin modificarlo. `deduplicar` ejecuta `drop_duplicates(subset=['track_id'], keep='first')` ANTES del barajado/orden por popularidad. Después agrega por `track_name+artists`: `track_genre` es la moda del grupo completo (y `track_id='first'` es solo el ID de referencia, no decide el género). Así, aunque la primera aparición por ID determina qué filas de ese ID persisten, el género final del grupo puede provenir de los otros IDs; la clasificación se midió contra la salida real.

Ejemplos exportados (3–5 cuando existen IDs multigénero), en `ejemplos_desempate.csv`:

- ID `014SIjoLDG1Ku19c5FlDYh` — géneros `country|rock`; primero `country`, máximo `rock` (popularidad 3), conservado `country`; **solo_primero**.
- ID `04VFfRka9MBc5qlRcDuV8T` — géneros `disney|show-tunes`; primero `disney`, máximo `disney` (popularidad 22), conservado `disney`; **ambos**.
- ID `001APMDOl3qtx1526T11n1` — géneros `chill|soul`; primero `chill`, máximo `chill|soul` (popularidad 0), conservado `chill`; **empate_popularidad**.
- ID `02jLfqc9gMo8PkHEGHY3OT` — géneros `latino|reggae|reggaeton`; primero `latino`, máximo `latino` (popularidad 83), conservado `latin`; **ninguno**.

## B. `genero_ambiguo` antes de deduplicar

En raw: **13,431/81,343** grupos válidos ambiguos. Tras limpieza estructural + feature engineering, antes de deduplicar: **13,431/81,343**.
Asociaciones clave–género: 100,209 antes y 81,343 después; **18,866 perdidas**.
Referencias conocidas 13,431/81,343 y 18,866 asociaciones perdidas: coincidencia de conteo ambiguo **True**; grupos **True**; asociaciones **True**.
Las tablas usan el `groupby(['track_name','artists'])` con su comportamiento predeterminado (excluye claves nulas); por ello esos grupos no se presentan como grupos agregables.

Propuesta futura (solo sugerencia; este script no altera `preprocessing.py`): calcular la bandera antes de `deduplicar` y conservarla en la agregación. Por ejemplo:

```python
# Antes de drop_duplicates(track_id), sobre una copia/columna derivada
df['genero_ambiguo'] = (
    df.groupby(['track_name', 'artists'])['track_genre']
      .transform('nunique').gt(1).astype('int8')
)
# En agg_dict, conservar evidencia a nivel de grupo
agg_dict['genero_ambiguo'] = 'max'
```

Archivo de grupos: `bandera_genero_ambiguo.csv`.

## C. Duración cero y claves nulas

Filas con `duration_ms == 0`: **1**; con `track_name` o `artists` nulo: **1**; intersección de índices: **1**; IDs no nulos en común: **1**.
Filas cuyas tres columnas `artists`, `track_name`, `album_name` son nulas: **1**. La limpieza elimina tripletas totalmente nulas y toda duración cero; conserva nulos parciales.
`groupby` omite por defecto filas con `track_name` o `artists` nulo; estas filas pueden superar limpieza y aun así quedar fuera de la salida. Para cada fila afectada, `resumen_fase0_ampliado.json` registra el índice original, campos reales, supervivencia, presencia del ID/clave en la salida, filas de la misma clave y comparación de medias raw con/sin anomalías.

| índice CSV | track_id | track_name | artists | track_genre | duration_ms | motivo | sobrevive limpieza | participa en agregación | ID en salida | clave en salida |
|---:|---|---|---|---|---:|---|:---:|:---:|:---:|:---:|
| 65900 | 1kR4gIb7nGxHPI3D2ifs59 | ∅ | ∅ | k-pop | 0 | duracion_cero (limpieza_estructural la elimina) | False | False | False | False |

Las medias raw comparan, dentro de cada clave válida, las filas raw incluyendo las filas anómalas aplicables frente a excluir filas cero o con clave nula. El JSON ofrece valores por variable. La columna ‘participa en agregación’ indica si esa fila sobrevivió limpieza y el drop_duplicates(track_id), por lo que pudo contribuir directamente a la agregación oficial. Una fila de duración cero se excluye en limpieza; si hay otra fila del mismo grupo, esa fila puede mantener la clave y aportar sus valores, pero el registro cero no afecta la media oficial.

## D. Archivos generados

- `desempate_track_id.csv`: detalle por ID multigénero y categoría exclusiva.
- `ejemplos_desempate.csv`: ejemplos representativos con motivo.
- `bandera_genero_ambiguo.csv`: grupos válidos pre-deduplicación y sus géneros.
- `resumen_fase0_ampliado.json`: métricas, mecanismos y trazabilidad completa de anomalías.
- `informe_fase0_ampliado.md`: este informe.

La ejecución real y sus resultados dependen del CSV local. Este informe se genera al ejecutar el script; no se incluyen métricas inventadas.
