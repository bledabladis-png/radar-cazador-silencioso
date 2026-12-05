# -*- coding: utf-8 -*-
"""Sintesis de Senales y Matriz de Evidencia.

Extraidos de src/report_generator.py (refactor C1, fase C1-6d6).

C4.4 (2026-10-24): retirada la seccion Indices (USA + Europa). El
sistema legacy de indices (classify_phase sobre ^GSPC/^DJI/^NDX +
top-5 lideres por indice) se sustituyo por el sistema holdings-based
que clasifica los tickers de cada indice en los 6 CSVs descargables.
"""

import pandas as pd

from config.tickers import SECTOR_NAMES
from config.settings import EXPECTED_SECTOR_COUNT


def render_sintesis_senales(macro_regime, financial_regime,
                            sector_dispersion_data, breadth_values,
                            price_flow_divergences):
    """Renderiza la seccion Estado Actual - Sintesis de Senales.

    Devuelve lista de lineas markdown. Sin side effects.
    """
    out = []
    out.append("## Estado Actual — Síntesis de Señales\n\n")

    resumen = []

    # 1. Régimen macro (prioridad máxima)
    if macro_regime in ('RECESSION', 'LIQUIDITY CRISIS', 'STAGFLATION'):
        resumen.append(f"- **Régimen macro: {macro_regime}** — entorno de estrés elevado.")
    elif macro_regime in ('EXPANSION', 'RECOVERY', 'GOLDILOCKS'):
        resumen.append(f"- **Régimen macro: {macro_regime}** — favorable para la asunción de riesgo.")
    elif macro_regime == 'MIXED':
        # Leer dispersion real del ultimo dia (fix C20: texto dinamico)
        disp_txt = 'variable'
        try:
            if sector_dispersion_data is not None and not sector_dispersion_data.empty:
                last = sector_dispersion_data.iloc[-1]
                lectura = last.get('dispersion_reading') or last.get('Lectura')
                if lectura and isinstance(lectura, str):
                    disp_txt = lectura.lower()
        except (KeyError, IndexError, ValueError, TypeError, AttributeError) as e:
            print(f"  [WARN] report_generator: sector_dispersion_data: {e}")
        resumen.append(f"- **Régimen macro: MIXED** — ROTATIONAL / MIXED — rotación sectorial activa con dispersión {disp_txt}.")
    else:
        resumen.append(f"- **Régimen macro: {macro_regime}**.")

    # 3. Condiciones financieras o liquidez (si es relevante)
    if financial_regime in ('HIGH_STRESS', 'EXTREME_STRESS'):
        resumen.append(f"- **Condiciones financieras: {financial_regime}** - condiciones financieras elevadas (score agregado; no implica consenso entre componentes; verificar Signal Consistency en Resumen de Regimenes). El credito se reporta por separado en Alertas de Divergencia (HYG/LQD). La liquidez real (FRED) se reporta en el Resumen de Regimenes.")
    elif financial_regime == 'ESTRECHA':
        resumen.append("- **Condiciones financieras: ESTRECHA** — señales financieras en territorio restrictivo.")

    # Máximo 3 elementos
    for item in resumen[:3]:
        out.append(item + "\n")
    out.append("\n")

    # Divergencias relevantes (solo si no están ya en el resumen)
    divergencias = []
    if breadth_values:
        # H12 B6 (2026-10-31): paridad con alerts.py H9 (A2).
        ema200 = breadth_values.get('% sobre EMA200')
        ema20 = breadth_values.get('% sobre EMA20')
        if pd.notna(ema200) and pd.notna(ema20) and ema200 > 0.70 and ema20 < 0.60:
            divergencias.append(f"- **Breadth Divergence:** Breadth EMA200: {ema200:.0%}; Breadth EMA20: {ema20:.0%}. La amplitud de corto plazo es inferior a la de largo plazo.")
    if price_flow_divergences:
        for ticker, div in price_flow_divergences.items():
            # H12 B6 (2026-10-31): paridad con alerts.py H9 (A3).
            if div is None or not isinstance(div, dict):
                continue
            if div.get('status') == 'PRICE_STRONG_FLOW_UNCONFIRMED':
                name = SECTOR_NAMES.get(ticker, ticker)
                divergencias.append(f"- **{name}**: precio fuerte sin confirmación del Flow Proxy.")
    if divergencias and len(resumen) < 3:
        out.append("### Divergencias Relevantes (Síntesis)\n")
        for d in divergencias[:2]:
            out.append(d + "\n")
        out.append("\n")
    # Nota de cierre
    out.append("*Esta sección describe únicamente estados observables del sistema. No interpreta causas ni sugiere acciones.*\n\n")
    
    out.append("\n*Esta interpretacion es descriptiva y no constituye una recomendacion de inversion.*\n\n")
    return out


def render_matriz_evidencia(evidence_matrix_data):
    """Renderiza la tabla Matriz de Evidencia.

    Devuelve lista de lineas markdown. Sin side effects.
    """
    out = []
    if evidence_matrix_data is not None and not evidence_matrix_data.empty:
        def _fmt_evidence(v):
            if pd.isna(v):
                return 'NA'
            # FU-003a (2026-09-15): cero sin signo.
            iv = int(v)
            return f"{iv:+d}" if iv != 0 else "0"

        # F6-29a (2026-09-28): WONT FIX razonado. El valor de la A/D Line
        # acumulada es un contador descriptivo del historico del radar
        # (suma neta de avanzantes - descensos). No tiene "referencia
        # historica" porque el propio valor ES la referencia acumulada.
        # F6-30 (2026-09-28): WONT FIX razonado. Que ningun sector
        # aparezca con "Lectura MIXTA" es consecuencia de los umbrales
        # de alignment_reading: exige n_positivos >= 3 y n_positivos >
        # n_negativos (o simetrico). Sectores con 2-2-1 caen en MIXTA.
        # En regimenes homogeneos, la mayoria cae en FAVORABLE o
        # DESFAVORABLE, no en MIXTA.
        out.append("\n## Matriz de Evidencia\n\n")
        # H3 (auditoria 2026-11-07): declarar fecha + estado del input
        # critico. Sin hardcode: cualquier fecha y cualquier
        # input_status presente en el df se declara.
        _h3_date_str = None
        _h3_status = 'VALID'
        try:
            if 'date' in evidence_matrix_data.columns and not evidence_matrix_data['date'].isna().all():
                _h3_date_str = pd.Timestamp(evidence_matrix_data['date'].iloc[0]).strftime('%Y-%m-%d')
            if 'input_status' in evidence_matrix_data.columns and not evidence_matrix_data['input_status'].isna().all():
                _h3_status = str(evidence_matrix_data['input_status'].iloc[0])
        except (KeyError, TypeError, ValueError, IndexError):
            pass
        if _h3_date_str:
            out.append(f"*Datos al {_h3_date_str}.*\n")
        if _h3_status == 'DEGRADED':
            out.append("*[input DEGRADED] Uno o mas inputs criticos con lag o cobertura insuficiente (sector_breadth). La tabla es indicativa, no confirmada.*\n\n")
        # H13 (2026-10-16, auditoria): el nombre "Flujo 1º" no declaraba
        # el horizonte. Se cambia a "Flujo 1º 20d" y se anade nota
        # metodologica. La columna se calcula sobre primary_flow_evidence
        # (flow_20d_sum).
        out.append("| Sector | Precio | Amplitud | Flujo 1º 20d | Flujo Proxy | Wyckoff | Crédito* | Volat* | Calidad | Votos P/N/0 | Lectura |\n")
        out.append("|--------|--------|----------|----------|-------------|---------|----------|--------|---------|-------------|----------|\n")
        for _, row in evidence_matrix_data.iterrows():
            _pos = row.get('n_sector_evidence_positive', 0)
            _neg = row.get('n_sector_evidence_negative', 0)
            _neu = row.get('n_sector_evidence_neutral', 0)
            _pos = int(_pos) if pd.notna(_pos) else 0
            _neg = int(_neg) if pd.notna(_neg) else 0
            _neu = int(_neu) if pd.notna(_neu) else 0
            out.append(
                f"| {row['sector']} | {_fmt_evidence(row['price_evidence'])} | {_fmt_evidence(row['breadth_evidence'])} | {_fmt_evidence(row['primary_flow_evidence'])} | {_fmt_evidence(row['proxy_flow_evidence'])} | {_fmt_evidence(row['wyckoff_evidence'])} | {_fmt_evidence(row['credit_evidence'])} | {_fmt_evidence(row['volatility_evidence'])} | {row['evidence_quality']} | {_pos}/{_neg}/{_neu} | {row['alignment_reading']} |\n"
            )
        out.append("\n*H13 auditoria 2026-10-16: la columna Flujo 1º 20d "
                   "refleja el signo del flujo primario acumulado a 20 "
                   "sesiones (flow_20d_sum de sector_flow_characteristics). "
                   "Umbral de signo: +1 si > 0, -1 si < 0, 0 si neutro. "
                   "No es el flujo de la ultima sesion.*\n")
        out.append("\n*Crédito y volatilidad representan contexto común de mercado y no participan en el balance de evidencia sectorial.*\n")
        # F6-34 aspecto 1 (2026-09-28): WONT FIX razonado. Que Wyckoff,
        # Credito y Volat aparezcan constantes entre sectores es esperado:
        # - Credito y Volat son contexto global (mismo valor para los 11
        #   sectores por diseno).
        # - Wyckoff depende de pct_accumulation+markup vs distribution+
        #   markdown; en regimenes alcistas los 11 suelen coincidir en +1.
        out.append("*Credito y Volat son contexto global "
                   "(mismo valor para los 11 sectores por diseno).*\n\n")
        # REP-AUDIT-20261020-REPORT-FLOW-RECONCILIATION (P1 auditor externo
        # 2026-10-20): aclarar que la columna Flujo Proxy de esta matriz
        # NO es la misma metrica que la tabla 'Flujo de Mercado - Sectores
        # (Proxy)'. La matriz usa sector_concentration.flow_median
        # (mediana del composite de los componentes del sector).
        out.append("*Nota: la columna 'Flujo Proxy' de esta matriz usa la "
                   "mediana del composite de los componentes del sector "
                   "(sector_concentration.flow_median). La tabla 'Flujo de "
                   "Mercado - Sectores (Proxy)' usa el composite momentum "
                   "del ETF sectorial. Son metricas distintas y pueden "
                   "discrepar en signo.*\n\n")
        # B3 (2026-10-13): explicitar que 3 columnas pueden ser constantes.
        # H4 (2026-10-16, auditoria): el texto afirmaba "los 11 sectores
        # coinciden" en Wyckoff. Empiricamente puede haber excepciones
        # puntuales (ej. XLU=0 en un snapshot). Se reformula sin
        # afirmar uniformidad total.
        out.append("*Columnas con frecuencia constante entre sectores: "
                   "Credit* y Volat* (contexto global, mismo valor para "
                   "los 11). Wyckoff tiende a +1 en regimenes alcistas; "
                   "pueden aparecer excepciones puntuales por sector. La "
                   "variabilidad sectorial real proviene de Precio, "
                   "Amplitud, Flujo 1 y Flujo Proxy.*\n\n")
        # REP-AUDIT-20261020-REPORT-REVIEW-EXTERNAL (auditor externo
        # 2026-10-20): explicitar la regla exacta del voto Wyckoff.
        out.append("*Regla del voto Wyckoff: +1 si "
                   "(pct_accumulation + pct_markup) > "
                   "(pct_distribution + pct_markdown); -1 si <; 0 si =. "
                   "Es un signo agregado del sector, no la fase "
                   "individual de cada ETF. En regimenes alcistas los "
                   f"{EXPECTED_SECTOR_COUNT} sectores pueden coincidir en +1 "
                   "sin que sea un error de calculo.*\n\n")
        # N4 (2026-10-13, auditor) + H9 (2026-10-15, auditor):
        # la agregacion es heuristica de signos (1 voto por variable).
        # H9 pide CUANTIFICAR la doble contabilizacion. Medicion empirica
        # sobre outputs/history/evidence_matrix.csv (24 filas con 5
        # evidencias validas, Pearson):
        #   price <-> breadth:        r = 0.641   <- unico par material
        #   price <-> primary_flow:   r = 0.120
        #   price <-> proxy_flow:     r = 0.015
        #   primary_flow <-> proxy:   r = 0.130
        #   wyckoff <-> resto:        |r| < 0.29
        # Conclusion: de los 10 pares posibles, solo 1 (price-breadth)
        # presenta correlacion material. La sobre-representacion del
        # precio en el balance es acotada. No hay justificacion
        # estadistica para modificar el algoritmo.
        # H18 (2026-10-16, auditoria): la nota previa no documentaba
        # muestra, ventana ni periodo. Se completa. La correlacion
        # NO prueba independencia estadistica general; describe la
        # evidencia disponible en un snapshot concreto.
        out.append("*H9 auditoria 2026-10-15 + H18 auditoria 2026-10-16: "
                   "el balance es una heuristica de signos (1 voto por "
                   "variable). Medicion empirica documentada: fuente "
                   "outputs/history/evidence_matrix.csv, 24 filas con 5 "
                   "evidencias validas (sectores con las 5 columnas "
                   "pobladas), correlacion Pearson contemporanea "
                   "(misma sesion) sobre toda la ventana historica "
                   "disponible en el momento del analisis. "
                   "Resultado: solo el par Precio-Amplitud tiene "
                   "correlacion material (r=0.64); el resto de los 10 "
                   "pares |r|<0.3. El Flow Proxy NO correlaciona con "
                   "Precio (r=0.015) en esa muestra. La etiqueta "
                   "describe confluencia de signos, no confirmacion "
                   "estadistica independiente general. Puede existir "
                   "dependencia por construccion que una correlacion "
                   "puntual no detecta. Ver clasificacion de evidencia "
                   "(OBSERVABLE / DERIVADA-DIRECTA / DERIVADA-COMPUESTA) "
                   "mas abajo.*\n\n")
        out.append("*N4 auditoria 2026-10-13: el balance de evidencia es una "
                   "heuristica de signos (1 voto por variable). Precio, "
                   "Amplitud y Flow Proxy comparten informacion del precio: "
                   "un mismo movimiento puede reflejarse en varias a la vez. "
                   "La etiqueta describe confluencia de signos, no "
                   "confirmacion estadistica independiente. Ver clasificacion "
                   "de evidencia (OBSERVABLE / DERIVADA-DIRECTA / "
                   "DERIVADA-COMPUESTA) en la seccion Anti-Double-Counting.*\n\n")
        out.append("\n*La ausencia de Flow Proxy (NaN) representa ausencia de evidencia disponible y no se interpreta como neutralidad.*\n")
        out.append("\n")
    return out
