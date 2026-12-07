# Datos del escaneo bibliométrico

Scripts y resultados resumidos que generan las tablas de `../escaneo_bibliometrico.md`.
Consultas hechas a la API de OpenAlex y a la API de arXiv entre el 2026-12-06 22:53 UTC y el 2026-12-07 00:12 UTC.

- `scripts/`: las cadenas de consulta exactas están en `terms.py`, `terms2.py` y `terms3.py`; `md_tables.py` construye las tablas y aplica la clasificación N/A/M/B/C/L.
- `data/`: resúmenes en JSON y listas ordenadas. `query_log.tsv.gz` relaciona cada URL consultada con su hora (unas 4150 llamadas).
- No se incluye la caché de respuestas crudas (39 MB); se regenera volviendo a lanzar las consultas.

Los recuentos de 2026 son parciales y la cobertura de OpenAlex cambia con el tiempo, así que una nueva ejecución dará cifras algo distintas.
