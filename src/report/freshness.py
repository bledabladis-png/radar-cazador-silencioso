# -*- coding: utf-8 -*-
"""Seccion Data Freshness del reporte diario.

Extraido de src/report_generator.py (refactor C1, fase C1-6a1).
"""


from src.utils import resolve_reference_date
import pandas as pd

from src.market_calendar import _last_market_session
from config.settings import (
    FRESHNESS_CBOE, FRESHNESS_YAHOO,
    FRESHNESS_FINRA, FRESHNESS_FRED, FRESHNESS_DEFAULT,
    FRESHNESS_SEC, FRESHNESS_CFTC,
)

from src.report.helpers import (
    _classify_freshness,
    _classify_finra_freshness,
    _classify_fred_freshness,
    _generate_coverage_table,
)


def render_data_freshness(pcr_data, darkpool_data, sector_results, reference_date=None, liquidity_state=None, walk_back_applied=False):
    """Renderiza la seccion 'Data Freshness' + tabla de cobertura.

    Devuelve lista de lineas markdown. Sin side effects.
    """
    out = []
    out.append("### Data Freshness\n")
    if walk_back_applied:
        out.append("*Frescura declarada = fecha del ultimo dato crudo por fuente. La fecha efectiva del bloque de equity puede ser anterior si la cobertura por ticker no alcanza el umbral (ver Provenance, WALK_BACK).*\n\n")
    out.append("| Fuente | Ultimo dato | Antigüedad | Estado | Conf. Frescura |\n")
    out.append("|--------|-------------|------------|--------|----------|\n")
    _ref = resolve_reference_date(reference_date)
    
    if pcr_data and pcr_data.get('last_date', 'N/A') != 'N/A':
        try:
            d = pd.Timestamp(pcr_data['last_date'])
            age = (_ref - d).days
            cboe_status = _classify_freshness(age, *FRESHNESS_CBOE)
            cboe_conf = 'Alta' if cboe_status in ('CURRENT', 'RECENT') else 'Baja'
            out.append(f"| CBOE (Opciones) | {d.strftime('%Y-%m-%d')} | {age} dias | {cboe_status} | {cboe_conf} |\n")
        except (KeyError, ValueError, TypeError):
            out.append(f"| CBOE (Opciones) | {pcr_data.get('last_date', 'N/A')} | N/D | N/D | N/D |\n")
    else:
        out.append("| CBOE (Opciones) | N/D | N/D | N/D | N/D |\n")
    
    if darkpool_data:
        week = darkpool_data.get('week', 'N/A')
        if week != 'N/A':
            try:
                d = pd.Timestamp(week)
                age = (_ref - d).days
                finra_status = _classify_finra_freshness(age)
                finra_conf = 'Alta' if finra_status in ('CURRENT', 'RECENT') else 'Baja'
                out.append(f"| FINRA (Dark Pools) | {d.strftime('%Y-%m-%d')} | {age} dias | {finra_status} | {finra_conf} |\n")
            except (ValueError, TypeError):
                out.append(f"| FINRA (Dark Pools) | {week} | N/D | N/D | N/D |\n")
        else:
            out.append("| FINRA (Dark Pools) | N/D | N/D | N/D | N/D |\n")
    
    # H4-bis B6 (2026-10-31): simetria con header.py H4. El state
    # llega por kwarg desde run.py, no se lee fichero aqui.
    last_fred = 'N/A'
    if liquidity_state:
        last_fred = liquidity_state.get('date', 'N/A')
    if last_fred != 'N/A':
        try:
            d = _last_market_session(last_fred)  # FU-007
            age = (_ref - d).days
            fred_status = _classify_fred_freshness(age)
            fred_conf = 'Alta' if fred_status in ('CURRENT', 'RECENT') else 'Baja'
            out.append(f"| FRED (Macro) | {d.strftime('%Y-%m-%d')} | {age} dias | {fred_status} | {fred_conf} |\n")
        except (ValueError, TypeError):
            out.append("| FRED (Macro) | {last_fred} | N/D | N/D | N/D |\n")
    else:
        out.append("| FRED (Macro) | N/D | N/D | N/D | N/D |\n")
    # Yahoo Finance: leer fecha real desde Parquet (coherencia total)
    _yahoo_last = None
    _yahoo_age = None
    _yahoo_status = "N/D"
    _yahoo_conf = "N/D"
    try:
        from pathlib import Path as _P
        for _cand in ("data/market_data.parquet", "data/stock_prices.parquet"):
            _p = _P(_cand)
            if not _p.exists():
                continue
            _df_pq = pd.read_parquet(_p)
            if _df_pq.empty:
                continue
            _yahoo_last = _last_market_session(_df_pq.index[-1])  # FU-007
            _yahoo_age = (_ref - _yahoo_last).days
            _yahoo_status = _classify_freshness(_yahoo_age, *FRESHNESS_YAHOO)
            _yahoo_conf = "Alta" if _yahoo_status in ("CURRENT", "RECENT") else "Baja"
            break
    except (KeyError, IndexError, ValueError, TypeError, OSError):
        pass
    if _yahoo_last is not None:
        out.append(f"| Yahoo Finance (Precios) | {_yahoo_last.strftime('%Y-%m-%d')} | {_yahoo_age} dias | {_yahoo_status} | {_yahoo_conf} |\n")
    else:
        out.append("| Yahoo Finance (Precios) | N/D | N/D | N/D | N/D |\n")
    out.append("\n")
    # P1.6 (2026-10-13, auditor) + H10/H19 (2026-10-17): la columna
    # Conf. Frescura solo existe en esta vista compacta (runtime).
    # La tabla completa no la tiene (solo declara frescura por
    # fuente). No hay contradiccion: son dos dimensiones distintas.
    # Renombrada en H10/H19 (antes se llamaba 'Data Conf').
    # H6 (2026-10-16, auditoria): el texto previo decia "26 fuentes".
    # El conteo real puede variar (hoy 28). Se elimina el literal fijo;
    # la tabla de Calidad se refiere a las fuentes efectivamente
    # renderizadas en esa seccion.
    out.append("*Referencia de edad (vista compacta): fecha de ejecucion "
               "del pipeline (reference_date).*\n\n")
    out.append("*Vista compacta (runtime): 4 fuentes criticas con columna "
               "Conf. Frescura (derivada de la frescura observada, NO de "
               "la cobertura). La tabla 'Calidad, frescura y cobertura' "
               "lista las fuentes efectivamente presentes en "
               "data_quality.csv y NO incluye Conf. Frescura (dimension "
               "distinta: declara solo la frescura observada por fuente, "
               "no la cobertura). Pueden discrepar las fechas si el CSV "
               "esta desactualizado respecto al runtime.*\n\n")
    # H5 (2026-10-15, auditoria externa): publicar los umbrales exactos.
    out.append("*Umbrales de frescura por fuente (dias): "
               f"CBOE {FRESHNESS_CBOE}, "
               f"FINRA {FRESHNESS_FINRA}, "
               f"FRED {FRESHNESS_FRED}, "
               f"Yahoo {FRESHNESS_YAHOO}, "
               f"CFTC {FRESHNESS_CFTC}, "
               f"SEC N-PORT {FRESHNESS_SEC}, "
               f"resto {FRESHNESS_DEFAULT}. "
               "Cada tupla es (CURRENT, RECENT, STALE); por encima del "
               "tercer umbral: ARCHIVAL. Conf. Frescura: Alta si CURRENT "
               "o RECENT; Baja si STALE o ARCHIVAL. Es independiente de "
               "la cobertura.*\n\n")
    coverage_lines = _generate_coverage_table(pcr_data, darkpool_data, sector_results, reference_date=reference_date)
    for cl in coverage_lines:
        out.append(cl)

    # M3 (dictamen auditor externo 2026-10-16): separar "frescura por
    # antiguedad" de "alineacion con sesion esperada". La autoridad
    # temporal es el manifest (misma que usa guard_coverage). No se
    # sintetiza con reglas de presentacion. Estados: ALIGNED si
    # last_date == expected_session; LAGGED si last_date < expected;
    # ANOMALY si last_date > expected; N/D si no evaluable.
    out.extend(_render_session_alignment())

    return out


def _render_session_alignment():
    """Sub-seccion: alineacion con la sesion esperada (desde manifests).

    Fuente: manifest de stock_prices y market_data. Misma autoridad
    que usa guard_coverage.py (evita divergencias).
    """
    import json as _json
    from pathlib import Path as _P
    out = []
    out.append("### Alineacion con sesion esperada\n")
    out.append("| Parquet | Sesion esperada | Ultimo dato | Alineacion |\n")
    out.append("|---------|-----------------|-------------|------------|\n")
    for name in ("stock_prices", "market_data"):
        mpath = _P("data") / (name + ".parquet.manifest.json")
        if not mpath.exists():
            out.append(f"| {name} | N/D | N/D | N/D (manifest ausente) |\n")
            continue
        try:
            m = _json.loads(mpath.read_text(encoding="utf-8"))
            q = m.get("quality") or {}
            expected = q.get("expected_session")
            last = q.get("last_date")
            if not expected or not last:
                out.append(f"| {name} | {expected or 'N/D'} | {last or 'N/D'} | N/D |\n")
                continue
            if last == expected:
                state = "ALIGNED"
            elif last < expected:
                state = f"LAGGED (esperada={expected}, observada={last})"
            else:
                state = "ANOMALY (last_date > expected_session)"
            out.append(f"| {name} | {expected} | {last} | {state} |\n")
        except (OSError, ValueError, TypeError):
            out.append(f"| {name} | N/D | N/D | N/D (manifest invalido) |\n")
    out.append("\n")
    out.append("*La frescura por antiguedad (tabla anterior) y la alineacion "
               "con la sesion esperada (esta tabla) son dimensiones distintas. "
               "CURRENT con antiguedad < umbral no implica que la sesion "
               "esperada este disponible; puede aparecer LAGGED sin "
               "contradiccion.*\n\n")
    out.append("*Definicion de metricas temporales: lag representa los dias de "
               "retraso respecto a la publicacion esperada segun el calendario "
               "regulatorio de la fuente (p. ej. FINRA publica con 14d de demora "
               "estructural; un lag de 7d indica 7 dias de retraso sobre la "
               "ventana esperada). Antiguedad representa los dias naturales "
               "transcurridos desde la fecha del dato hasta la sesion de "
               "ejecucion (reference_date).*\n\n")
    return out


def render_calidad_datos(data_quality_data):
    """Renderiza la tabla Calidad, frescura y cobertura de datos.

    Devuelve lista de lineas markdown. Sin side effects.
    """
    out = []
    if data_quality_data is not None and not data_quality_data.empty:
        out.append("## Calidad, frescura y cobertura de datos\n")
        out.append("| Fuente | Último dato | Edad (días) | Frecuencia | Frescura | Cobertura | Schema | Notas |\n")
        out.append("|--------|-------------|--------------|------------|----------|-----------|--------|-------|\n")
        # Mostrar solo la fila más reciente por fuente para evitar duplicados históricos
        dq = data_quality_data.copy()
        if 'date' in dq.columns and 'source' in dq.columns:
            dq['date'] = pd.to_datetime(dq['date'], errors='coerce')
            latest_idx = dq.groupby('source')['date'].idxmax()
            dq = dq.loc[latest_idx].sort_values('source')
        for _, row in dq.iterrows():
            last = row['last_date'] if pd.notna(row['last_date']) else 'N/D'
            age = f"{row['age_calendar_days']:.0f}" if pd.notna(row['age_calendar_days']) else 'N/D'
            freq = row['frequency'] if pd.notna(row['frequency']) else 'N/D'
            fresh = row['freshness'] if pd.notna(row['freshness']) else 'N/D'
            cov = f"{row['coverage']:.2%}" if pd.notna(row['coverage']) else 'N/D'
            notes = row['notes'] if pd.notna(row['notes']) else ''
            # Fase 2: schema_v desde .schema lateral (None -> v1 implicito)
            _sv = None
            if 'schema_v' in row.index:
                try:
                    _raw = row['schema_v']
                    if pd.notna(_raw):
                        _sv = int(_raw)
                except (TypeError, ValueError):
                    _sv = None
            schema_str = ("v{0}".format(_sv) if _sv is not None else "v1")
            out.append(f"| {row['source']} | {last} | {age} | {freq} | {fresh} | {cov} | {schema_str} | {notes} |\n")
        out.append("\n")
        out.append("*No todas las variables tienen la misma actualidad. Los datos se muestran sin interpolación.*\n\n")
        # H6 (2026-10-16, auditoria): sustituido literal "26 fuentes" por
        # conteo dinamico sobre la columna 'source' del CSV. Evita deriva
        # si se anaden o eliminan fuentes del pipeline.
        _n_fuentes = (
            data_quality_data['source'].nunique()
            if 'source' in data_quality_data.columns
            else len(data_quality_data)
        )
        out.append("*Referencia de edad (vista completa): fecha de sesion "
                   "del CSV de data_quality. Puede diferir de la vista "
                   "compacta (reference_date del runtime).*\n\n")
        out.append("*Vista completa: {0} fuentes del sistema desde "
                   "data_quality.csv. La tabla compacta 'Data Freshness' "
                   "lista las 4 fuentes criticas con columna Conf. "
                   "Frescura. Pueden discrepar si el CSV esta "
                   "desactualizado respecto a los datos runtime.*\n\n".format(_n_fuentes))
        # N6.1 (2026-10-13, auditor): formula exacta de cobertura por
        # coverage_logic. Cada fuente declara su numerador/denominador:
        # - 'sectorial': sectores unicos con fila en la fecha /
        #   EXPECTED_SECTOR_COUNT (11).
        # - 'sectorial_evidence': sectores con alignment_reading !=
        #   'EVIDENCIA INSUFICIENTE' / 11.
        # - 'sectorial_family': sectores con mean_corr no nulo / 11.
        # - 'flow_tickers': tickers unicos / 12.
        # - 'rows': filas con total_pcr no nulo / total filas.
        # - None: sin cobertura declarada (N/D en la columna).
        # Un 9.09% en Evidence Matrix significa 1 de 11 sectores con
        # lectura != EVIDENCIA INSUFICIENTE, no fallo del render.
        # Fuente: indicators/data_quality.py lineas 375-403.
        out.append("*Schema vN: version del output segun <path>.schema. "
                   "v1 implicito si no existe .schema. Cambios de schema "
                   "se migran con backup .v{old}.csv (ver docs/auditoria/"
                   "wyckoff/64_schema_versions_outputs.md).*\n\n")
        out.append("*Cobertura por fuente: cada fuente declara su "
                   "numerador/denominador (ver indicators/data_quality.py). "
                   "'sectorial': sectores unicos / 11. 'sectorial_evidence': "
                   "sectores con lectura != EVIDENCIA INSUFICIENTE / 11. "
                   "'flow_tickers': tickers unicos / 12. 'rows': filas con "
                   "dato / total filas.*\n\n")
    return out
