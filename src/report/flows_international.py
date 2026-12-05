# -*- coding: utf-8 -*-
"""Flujos internacionales: BlackRock (DAXEX, ISF.L, IWM), Amundi (LYXI),
QQQ SEC, CFTC.

Extraidos de src/report_generator.py (refactor C1, fase C1-6d4a).
"""

import pandas as pd
from config.settings import FLOW_ZSCORE_WINDOW, ETF_PRIMARY_FLOW_ZSCORE_WINDOW

from src.report.helpers import _fmt_num, _fmt_signed

# C.2 (2026-11-01): etiquetas canonicas de las capas de flujo.
# Fuente unica de los nombres que el render muestra. Un dict
# explicito (no .title() automatico) para que 'etf_primary_flow_sign'
# se publique como 'ETF Primary Flow' (mayusculas correctas) y
# 'european_flow_sign' como 'Europa Primary Flow' (nombre legible).
# Si manana se anade una capa nueva al productor, anadir aqui su
# label; el test tests/test_flows_confirmation_contract.py verifica
# que este dict cubre todas las claves _sign del schema.
FLOW_SYNTHESIS_LABELS = {
    'flow_proxy_sign': 'Flow Proxy',
    'etf_primary_flow_sign': 'ETF Primary Flow',
    'cftc_flow_sign': 'CFTC Position Flow',
    'european_flow_sign': 'Europa Primary Flow',
}


def render_flujos_internacionales_agregados(
        blackrock_dax_flow, blackrock_isf_flow,
        amundi_lyxi_flow, blackrock_iwm_flow):
    """Tabla agregada de los 4 flujos primarios diarios internacionales.

    Fusion de las 4 secciones individuales (DAXEX, ISF.L, LYXI, IWM)
    en 1 tabla. QQQ SEC, CFTC y QQQ NPORT quedan aparte (otra
    frecuencia y semantica).
    """
    out = []
    rows = []

    def _fmt_date(v):
        return v.strftime('%Y-%m-%d') if hasattr(v, 'strftime') else str(v)

    if blackrock_dax_flow is not None and not blackrock_dax_flow.empty:
        r = blackrock_dax_flow.iloc[-1]
        rows.append({
            "fondo": "DAXEX",
            "fecha": _fmt_date(r['date']),
            "nav": f"{r['nav']:.4f}",
            "shares_change": _fmt_signed(r['shares_change'], '{:+,.0f}', '{:,.0f}'),
            "flujo": _fmt_signed(r['estimated_flow_eur'], '{:+,.2f}', '{:,.2f}') + " EUR",
            "pct_aum": _fmt_signed(r['flow_pct_assets'] * 100, '{:+.2f}%', '{:.2f}%'),
            "z": _fmt_signed(r['flow_zscore'], '{:+.2f}', '{:.2f}'),
        })

    if blackrock_isf_flow is not None and not blackrock_isf_flow.empty:
        r = blackrock_isf_flow.iloc[-1]
        rows.append({
            "fondo": "ISF.L",
            "fecha": _fmt_date(r['date']),
            "nav": f"{r['nav']:.4f}",
            "shares_change": _fmt_signed(r['shares_change'], '{:+,.0f}', '{:,.0f}'),
            "flujo": _fmt_signed(r['estimated_flow_eur'], '{:+,.2f}', '{:,.2f}') + " GBP",
            "pct_aum": _fmt_signed(r['flow_pct_assets'] * 100, '{:+.2f}%', '{:.2f}%'),
            "z": _fmt_signed(r['flow_zscore'], '{:+.2f}', '{:.2f}'),
        })

    if amundi_lyxi_flow is not None and not amundi_lyxi_flow.empty:
        r = amundi_lyxi_flow.iloc[-1]
        if pd.notna(r.get('shares_change')):
            flujo_str = _fmt_signed(r['estimated_flow_eur'], '{:+,.2f}', '{:,.2f}') + " EUR"
            sc_str = _fmt_signed(r['shares_change'], '{:+,.0f}', '{:,.0f}')
            pct_str = _fmt_signed(r['flow_pct_assets'] * 100, '{:+.2f}%', '{:.2f}%')
            # H4 (2026-10-17): distinguir el motivo del N/D en la
            # columna Z-score. La fuente Amundi publica cambios con
            # muy poca frecuencia (78% de dias con shares_change=0),
            # lo que deja el MAD de la ventana en 0. El contrato de
            # _fund_flow_utils clasifica ese caso como MAD0_NAN (z no
            # definido) o MAD0_SAME (z=0 por coincidir con la mediana).
            # Ninguno es un hueco de captura: es limite estadistico
            # de la fuente.
            _z = r.get('flow_zscore')
            _zreg = r.get('flow_zscore_regime')
            if pd.notna(_z):
                z_str = _fmt_signed(_z, '{:+.2f}', '{:.2f}')
            elif _zreg == 'MAD0_NAN':
                z_str = "N/D (MAD0)"
            elif _zreg == 'INSUFFICIENT':
                z_str = "N/D (hist. insuf.)"
            elif _zreg == 'MAD0_SAME':
                z_str = "0.00 (MAD0)"
            else:
                z_str = "N/D"
        else:
            flujo_str = "N/D"
            sc_str = "N/D"
            pct_str = "N/D"
            z_str = "N/D"
        rows.append({
            "fondo": "LYXI",
            "fecha": _fmt_date(r['date']),
            "nav": f"{r['nav']:.4f}",
            "shares_change": sc_str,
            "flujo": flujo_str,
            "pct_aum": pct_str,
            "z": z_str,
        })

    if blackrock_iwm_flow is not None and not blackrock_iwm_flow.empty:
        r = blackrock_iwm_flow.iloc[-1]
        rows.append({
            "fondo": "IWM",
            "fecha": _fmt_date(r['date']),
            "nav": f"{r['nav']:.4f}",
            "shares_change": _fmt_signed(r['shares_change'], '{:+,.0f}', '{:,.0f}'),
            "flujo": _fmt_signed(r['primary_flow_usd'], '{:+,.2f}', '{:,.2f}') + " USD",
            "pct_aum": _fmt_signed(r['primary_flow_pct'], '{:+.2f}%', '{:.2f}%'),
            "z": _fmt_signed(r['primary_flow_z'], '{:+.2f}', '{:.2f}'),
        })


    out.append("## Flujos primarios diarios (Europa + IWM USA)\n")
    out.append("| Fondo | Ultima fecha | NAV | \u0394 Shares | Flujo est. | Flujo % AUM | Z-score |\n")
    out.append("|-------|--------------|-----|----------|------------|-------------|---------|\n")
    for r in rows:
        out.append(f"| {r['fondo']} | {r['fecha']} | {r['nav']} | {r['shares_change']} | {r['flujo']} | {r['pct_aum']} | {r['z']} |\n")
    out.append("\n")
    out.append("*Fuente: BlackRock (DAXEX, ISF.L, IWM) y Amundi (LYXI). "
               "ETF Primary Flow = \u0394SharesOutstanding \u00d7 NAV.*\n\n")
    # 13.9 (auditoria analista 2026-11-21): aclarar que IWM es un ETF USA,
    # no internacional. Los otros tres fondos son europeos.
    out.append("*IWM (iShares Russell 2000) es un ETF de small caps de EE.UU., "
               "incluido aqui por su relevancia como proxy de riesgo de mercado. "
               "Los otros tres fondos (DAXEX, ISF.L, LYXI) son europeos.*\n\n")
    # B4 (2026-10-13): z-score se clipea a [-5, +5] en el canonico
    # robust_zscore. Un valor exactamente +-5.00 indica saturacion
    # del clip; el z real puede ser mas extremo.
    out.append("*Z-score clipeado a [-5, +5]: un valor exactamente "
               "+/-5.00 indica saturacion del clip, no el z real.*\n\n")
    # B6 (2026-10-13): Amundi publica con lag T+1/T+2. Las fechas
    # pueden diferir entre fondos dentro de la misma tabla.
    out.append("*Las 4 fuentes pueden tener fechas distintas por lag "
               "del proveedor: BlackRock T+1, Amundi T+1/T+2. La tabla "
               "es agregada; cada fila declara su propia fecha.*\n\n")
    # H4 (2026-10-17): explicar por que Z-score puede aparecer como N/D.
    out.append("*Nota (Z-score): N/D (MAD0) indica que la ventana "
               "robusta de 120 sesiones no tiene escala (MAD=0), tipico "
               "de fuentes con cambios de participaciones poco "
               "frecuentes. No es un hueco de captura: el flujo y el "
               "resto de la fila estan calculados. N/D (hist. insuf.) "
               "indica ventana con menos de 20 observaciones validas.*\n\n")
    return out


def render_flujo_daxex(blackrock_dax_flow):
    """Renderiza la seccion DAXEX."""
    out = []
    if blackrock_dax_flow is not None and not blackrock_dax_flow.empty:
        row = blackrock_dax_flow.iloc[-1]
        out.append("## Flujo Primario DAXEX (BlackRock)\n")
        out.append(f"- **Última fecha:** {row['date'].strftime('%Y-%m-%d') if hasattr(row['date'], 'strftime') else row['date']}\n")
        out.append(f"- **NAV:** {row['nav']:.4f}\n")
        out.append(f"- **Shares Outstanding:** {row['shares_outstanding']:,.0f}\n")
        out.append(f"- **Δ Shares:** {_fmt_signed(row['shares_change'], '{:+,.0f}', '{:,.0f}')}\n")
        out.append(f"- **Flujo Estimado (EUR):** {_fmt_signed(row['estimated_flow_eur'], '{:+,.2f}', '{:,.2f}')}\n")
        out.append(f"- **Flujo % AUM:** {_fmt_signed(row['flow_pct_assets']*100, '{:+.2f}%', '{:.2f}%')}\n")
        out.append(f"- **Flow Z-Score:** {_fmt_signed(row['flow_zscore'], '{:+.2f}', '{:.2f}')}\n")
        out.append("\n*Fuente: BlackRock. ETF Primary Flow = ΔSharesOutstanding × NAV.*\n\n")
    return out

def render_flujo_isf(blackrock_isf_flow):
    """Renderiza la seccion ISF."""
    out = []
    if blackrock_isf_flow is not None and not blackrock_isf_flow.empty:
        row = blackrock_isf_flow.iloc[-1]
        out.append("## Flujo Primario ISF.L (BlackRock)\n")
        out.append(f"- **Última fecha:** {row['date'].strftime('%Y-%m-%d') if hasattr(row['date'], 'strftime') else row['date']}\n")
        out.append(f"- **NAV:** {row['nav']:.4f}\n")
        out.append(f"- **Shares Outstanding:** {row['shares_outstanding']:,.0f}\n")
        out.append(f"- **Δ Shares:** {_fmt_signed(row['shares_change'], '{:+,.0f}', '{:,.0f}')}\n")
        out.append(f"- **Flujo Estimado (GBP):** {_fmt_signed(row['estimated_flow_eur'], '{:+,.2f}', '{:,.2f}')}\n")
        out.append(f"- **Flujo % AUM:** {_fmt_signed(row['flow_pct_assets']*100, '{:+.2f}%', '{:.2f}%')}\n")
        out.append(f"- **Flow Z-Score:** {_fmt_signed(row['flow_zscore'], '{:+.2f}', '{:.2f}')}\n")
        out.append("\n*Fuente: BlackRock.*\n\n")
    return out

def render_flujo_lyxi(amundi_lyxi_flow):
    """Renderiza la seccion LYXI."""
    out = []
    if amundi_lyxi_flow is not None and not amundi_lyxi_flow.empty:
        row = amundi_lyxi_flow.iloc[-1]
        out.append("## Flujo Primario LYXI (Amundi)\n")
        out.append(f"- **Última fecha:** {row['date'].strftime('%Y-%m-%d') if hasattr(row['date'], 'strftime') else row['date']}\n")
        out.append(f"- **Shares Outstanding:** {row['shares_outstanding']:,.0f}\n")
        out.append(f"- **NAV:** {row['nav']:.4f}\n")
        out.append(f"- **AUM:** {row['class_aum']:,.2f}\n")
        if pd.notna(row.get('shares_change')):
            out.append(f"- **Δ Shares:** {_fmt_signed(row['shares_change'], '{:+,.0f}', '{:,.0f}')}\n")
            out.append(f"- **Flujo Estimado (EUR):** {_fmt_signed(row['estimated_flow_eur'], '{:+,.2f}', '{:,.2f}')}\n")
            out.append(f"- **Flujo % AUM:** {_fmt_signed(row['flow_pct_assets']*100, '{:+.2f}%', '{:.2f}%')}\n")
            out.append(f"- **Flow Z-Score:** {_fmt_signed(row['flow_zscore'], '{:+.2f}', '{:.2f}')}\n")
        else:
            out.append("- **Δ Shares:** N/D (histórico insuficiente)\n")
            out.append("- **Flujo Estimado:** N/D\n")
        out.append("\n*Fuente: Amundi. ETF Primary Flow = ΔSharesOutstanding × NAV.*\n\n")
    return out

def render_flujo_iwm(blackrock_iwm_flow):
    """Renderiza la seccion IWM."""
    out = []
    if blackrock_iwm_flow is not None and not blackrock_iwm_flow.empty:
        row = blackrock_iwm_flow.iloc[-1]
        out.append("## Flujo Primario IWM (BlackRock)\n")
        out.append(f"- **Última fecha:** {row['date'].strftime('%Y-%m-%d') if hasattr(row['date'], 'strftime') else row['date']}\n")
        out.append(f"- **NAV:** {row['nav']:.4f}\n")
        out.append(f"- **Shares Outstanding:** {row['shares_outstanding']:,.0f}\n")
        out.append(f"- **Δ Shares:** {_fmt_signed(row['shares_change'], '{:+,.0f}', '{:,.0f}')}\n")
        out.append(f"- **Flujo Estimado (USD):** {_fmt_signed(row['primary_flow_usd'], '{:+,.2f}', '{:,.2f}')}\n")
        out.append(f"- **Flujo % AUM:** {_fmt_signed(row['primary_flow_pct'], '{:+.2f}%', '{:.2f}%')}\n")
        out.append(f"- **Flow Z-Score:** {_fmt_signed(row['primary_flow_z'], '{:+.2f}', '{:.2f}')}\n")
        out.append("\n*Fuente: BlackRock.*\n\n")
    return out

def render_flujo_qqq_sec(qqq_sec_flow):
    """Renderiza la seccion QQQSEC."""
    out = []
    if qqq_sec_flow is not None and not qqq_sec_flow.empty:
        row = qqq_sec_flow.iloc[-1]
        out.append("## Flujo Primario QQQ (SEC, Trimestral/Semestral)\n")
        period = str(row.get('period_type', 'N/A')).upper()
        period_date = str(row.get('period_end_date', 'N/A'))
        out.append(f"- **Período:** {period} {period_date}\n")
        out.append(f"- **Fecha de presentación:** {row.get('filing_date', 'N/A')}\n")
        out.append(f"- **Shares sold:** {row.get('shares_sold', 0):,.0f}\n")
        out.append(f"- **Shares repurchased:** {row.get('shares_repurchased', 0):,.0f}\n")
        out.append(f"- **Net shares flow:** {row.get('net_shares_flow', 0):,.0f}\n")
        out.append(f"- **Proceeds from shares sold:** {row.get('proceeds_shares_sold', 0):,.2f}\n")
        out.append(f"- **Value of shares repurchased:** {row.get('value_shares_repurchased', 0):,.2f}\n")
        out.append(f"- **Primary flow USD (oficial):** {row.get('primary_flow_usd', 0):,.2f}\n")
        out.append("\n*Fuente: SEC EDGAR, formularios N-30B-2 / N-CSRS. Frecuencia anual/semestral. No es flujo diario.*\n\n")
    return out

def render_posicionamiento_cftc(cftc_position_flow_data):
    """Renderiza la seccion CFTC."""
    out = []
    if cftc_position_flow_data is not None and not cftc_position_flow_data.empty:
        out.append("## Posicionamiento CFTC (TFF, Semanal)\n")
        out.append("| Fecha | Contrato | Participante | Net Position | Pos Change | Flow Z |\n")
        out.append("|-------|----------|--------------|--------------|------------|--------|\n")
        for _, row in cftc_position_flow_data.iterrows():
            fecha = row['date'].strftime('%Y-%m-%d') if hasattr(row['date'], 'strftime') else str(row['date'])
            out.append(f"| {fecha} | {row['contract']} | {row['participant']} | {row['net_position']:,.0f} | {_fmt_signed(row['position_change'], '{:+,.0f}', '{:,.0f}')} | {_fmt_signed(row['flow_z'], '{:+.2f}', '{:.2f}')} |\n")
        out.append("\n*Fuente: CFTC Traders in Financial Futures (Futures Only). Frecuencia semanal.*\n\n")
    return out

def render_flujo_posicional_nport(nport_position_change_data):
    """Renderiza la tabla Flujo Posicional N-PORT (Trimestral).

    Devuelve lista de lineas markdown. Sin side effects.
    """
    out = []
    if nport_position_change_data is not None and not nport_position_change_data.empty:
        out.append("## Flujo Posicional N-PORT (Trimestral)\n")
        # H11/H12 (2026-10-17, REP-AUDIT-20261017): separar fecha de
        # observacion (REPORT_DATE, cierre del trimestre) de fecha de
        # presentacion (FILING_DATE, dia en que SEC recibio el filing).
        # Antes solo se mostraba la primera. Frecuencias declaradas:
        # origen mensual (SEC N-PORT), ingesta trimestral (pipeline).
        out.append("*Datos del ultimo trimestre disponible. Fuente: SEC "
                   "N-PORT. Frecuencia de origen: mensual. Frecuencia de "
                   "ingesta: trimestral (ZIPs N-PORT). Fecha de observacion "
                   "= cierre del trimestre; fecha de presentacion = dia en "
                   "que SEC recibio el filing.*\n")
        # P8 (2026-10-22, auditor externo): posiciones residuales.
        out.append("*Las filas pueden incluir posiciones residuales o "
                   "instrumentos legados de filings historicos. El "
                   "reporte no valida cotizacion, negociabilidad ni "
                   "valor de mercado actual de cada posicion.*\n")
        try:
            fechas_obs = nport_position_change_data['REPORT_DATE'].dropna().unique()
            if len(fechas_obs) > 0:
                obs_strs = [f.strftime('%Y-%m-%d') if hasattr(f, 'strftime') else str(f)[:10] for f in fechas_obs]
                out.append(f"*Corte de observacion de posiciones: {', '.join(sorted(obs_strs))} (tenencias de cartera; periodo no sincronizado con flujos N-PORT-P).*\n")
        except Exception:
            pass
        out.append("| Fecha observacion | Fecha presentacion | Fondo | Activo | ISIN | Balance Previo | Balance Actual | Cambio | % Cambio |\n")
        out.append("|-------------------|---------------------|-------|--------|-------|----------------|----------------|--------|-----------|\n")
        for _, row in nport_position_change_data.iterrows():
            fecha = row['REPORT_DATE'].strftime('%Y-%m-%d') if hasattr(row['REPORT_DATE'], 'strftime') else str(row['REPORT_DATE'])
            # FILING_DATE puede faltar en CSV previos a la re-ingesta.
            # Fallback N/D (no rompe).
            try:
                filing_raw = row['FILING_DATE'] if 'FILING_DATE' in row.index else None
            except (AttributeError, KeyError):
                filing_raw = None
            if filing_raw is None or pd.isna(filing_raw):
                filing_str = 'N/D'
            elif hasattr(filing_raw, 'strftime'):
                filing_str = filing_raw.strftime('%Y-%m-%d')
            else:
                filing_str = str(filing_raw)
                if filing_str in ('nan', 'NaT', 'None', ''):
                    filing_str = 'N/D'
            out.append(f"| {fecha} | {filing_str} | {row['REGISTRANT_NAME']} | {row['ISSUER_NAME']} | {row['IDENTIFIER_ISIN']} | {row['PREV_BALANCE']:,.0f} | {row['BALANCE']:,.0f} | {_fmt_signed(row['POSITION_CHANGE'], '{:+,.0f}', '{:,.0f}')} | {_fmt_signed(row['POSITION_CHANGE_PCT'], '{:+.2f}%', '{:.2f}%')} |\n")
        out.append("\n")
    else:
        out.append("## Flujo Posicional N-PORT (Trimestral)\n")
        out.append("*Sin datos N-PORT disponibles en esta ejecución.*\n\n")
    return out


def render_rendimiento_qqq(qqq_performance_data):
    """Renderiza la tabla Rendimiento QQQ (Yahoo Finance).

    Devuelve lista de lineas markdown. Sin side effects.
    """
    out = []
    if qqq_performance_data is not None and not qqq_performance_data.empty:
        out.append("## Rendimiento QQQ (Yahoo Finance)\n")
        out.append("| Medida | YTD | 1Y | 3Y | 5Y | 10Y | Desde inicio |\n")
        out.append("|--------|-----|----|----|----|-----|--------------|\n")
        for _, row in qqq_performance_data.iterrows():
            label = row.get('displayLabel', 'QQQ (Yahoo Finance)')
            out.append(f"| {label} | {_fmt_num(row['ytd'], '{:.2f}%')} | {_fmt_num(row['y1'], '{:.2f}%')} | {_fmt_num(row['y3'], '{:.2f}%')} | {_fmt_num(row['y5'], '{:.2f}%')} | {_fmt_num(row['y10'], '{:.2f}%')} | {_fmt_num(row['inception'], '{:.2f}%')} |\n")
        # I3 (2026-09-18): declarar la fecha efectiva del dataset
        # (effectiveDate), no el timestamp del run (as_of_date).
        # Fallback a as_of_date truncado si effectiveDate falta.
        try:
            _row = qqq_performance_data.iloc[0]
            _eff = _row.get("effectiveDate", "")
            _aso = _row.get("as_of_date", "")
            if _eff:
                out.append(f"*Fecha del dato (effectiveDate): {_eff}*\n")
            elif _aso:
                _aso_short = str(_aso).split(" ")[0]
                out.append(f"*Fecha del dato (as_of_date): {_aso_short}*\n")
        except (AttributeError, TypeError, ValueError, KeyError):
            pass
        out.append("\n*Fuente: Yahoo Finance. Rendimientos calculados desde precios ajustados.*\n\n")
        # H18 (2026-10-15, auditoria externa): "Desde inicio" compara
        # periodos distintos porque QQQ y SPY tienen fechas de lanzamiento
        # diferentes. QQQ: 1999-03-10. SPY: 1993-01-22 (~6 anos mas antiguo).
        # La tabla muestra rendimiento ACUMULADO desde el inicio de cada
        # serie, no anualizado. Los valores no son directamente comparables
        # entre si en esa columna.
        out.append("*H18 (2026-10-15, auditor): la columna 'Desde inicio' "
                   "es rendimiento ACUMULADO desde el inicio de la serie "
                   "de cada fondo. QQQ cotiza desde 1999-03-10; SPY desde "
                   "1993-01-22 (~6 anos mas). Los periodos NO son "
                   "homogeneos: la comparacion directa entre QQQ y SPY en "
                   "esa columna no es valida. Para comparar horizontes "
                   "largos usar 10Y (o anualizar).*\n\n")
    # FLUJO DE PARTICIPACIONES QQQ (NPORT-P)
    return out


def render_qqq_nport_flow(qqq_nport_flow_data):
    """Renderiza la tabla Flujo de Participaciones QQQ (NPORT-P).

    Devuelve lista de lineas markdown. Sin side effects.
    """
    out = []
    if qqq_nport_flow_data is not None and not qqq_nport_flow_data.empty:
        out.append("## Flujo de Participaciones QQQ (NPORT-P)\n")
        out.append("*Fuente: SEC NPORT-P Item B.6. Frecuencia trimestral.*\n")

        # Agrupar por report_date para desglosar trimestres/filings por separado
        group_cols = []
        if 'report_date' in qqq_nport_flow_data.columns:
            group_cols.append('report_date')
        if 'ticker' in qqq_nport_flow_data.columns and qqq_nport_flow_data['ticker'].nunique() > 1:
            group_cols.append('ticker')

        if group_cols:
            groups = [grp for _, grp in qqq_nport_flow_data.groupby(group_cols, sort=False)]
        else:
            groups = [qqq_nport_flow_data]

        for grp in groups:
            first_row = grp.iloc[0]
            report_date_raw = first_row.get('report_date', None)
            quarter_str = ""
            obs_str = "N/D"
            if report_date_raw is not None and not pd.isna(report_date_raw):
                try:
                    ts = pd.Timestamp(report_date_raw)
                    q = (ts.month - 1) // 3 + 1
                    quarter_str = f"Q{q} {ts.year}"
                    obs_str = ts.strftime('%Y-%m-%d')
                except (ValueError, TypeError):
                    obs_str = str(report_date_raw)[:10]

            filing_raw = first_row.get('filing_date', first_row.get('FILING_DATE', None))
            if filing_raw is not None and not pd.isna(filing_raw):
                try:
                    filing_str = pd.Timestamp(filing_raw).strftime('%Y-%m-%d')
                except (ValueError, TypeError):
                    filing_str = str(filing_raw)[:10]
            else:
                filing_str = "N/D"

            ticker_str = str(first_row.get('ticker', 'QQQ'))
            series_str = str(first_row.get('series_id', 'Invesco QQQ Trust, Series 1'))

            if quarter_str:
                out.append(f"*Trimestre: {quarter_str}*\n")
            out.append(f"- **Fondo / Serie:** {ticker_str} ({series_str})\n")
            out.append(f"- **Fecha observacion:** {obs_str}\n")
            out.append(f"- **Fecha presentacion (filing):** {filing_str}\n\n")

            out.append("| Mes | Ventas (M$) | Redenciones (M$) | Flujo Neto (M$) |\n")
            out.append("|-----|-------------|------------------|-----------------|\n")
            for _, row in grp.iterrows():
                m_val = int(row['month']) if pd.notna(row.get('month')) else 0
                s_val = row['sales'] / 1e6 if pd.notna(row.get('sales')) else 0.0
                r_val = row['redemptions'] / 1e6 if pd.notna(row.get('redemptions')) else 0.0
                n_val = row['net_flow'] / 1e6 if pd.notna(row.get('net_flow')) else 0.0
                out.append(f"| {m_val} | {s_val:,.2f} | {r_val:,.2f} | {n_val:,.2f} |\n")
            out.append("\n")

        # P3.1 (2026-10-13, auditor): ventas/redenciones y flujo neto
        # se redondean por separado. La resta de las columnas visibles
        # puede diferir 0.01 M$ del flujo neto publicado. Se calcula
        # sobre valores sin redondear.
        out.append("*Nota: ventas, redenciones y flujo neto se calculan "
                   "sobre valores sin redondear. El redondeo a 2 decimales "
                   "por columna puede producir diferencias de 0.01 M$.*\n\n")
    else:
        out.append("## Flujo de Participaciones QQQ (NPORT-P)\n")
        out.append("*Sin datos NPORT-P de QQQ en esta ejecucion.*\n\n")
    return out
def render_flujo_sintesis(flow_synthesis):
    """Renderiza la tabla Flujo - Sintesis Descriptiva.

    Devuelve lista de lineas markdown. Sin side effects.
    """
    out = []
    if flow_synthesis:
        out.append("## Flujo - Sintesis Descriptiva\n")
        out.append("| Capa | Lectura |\n")
        out.append("|------|---------|\n")
        out.append(f"| Flow Proxy | {_fmt_signed(flow_synthesis.get('flow_proxy_sign'), '{:+.2f}', '{:.2f}')} |\n")
        out.append(f"| ETF Primary Flow | {_fmt_signed(flow_synthesis.get('etf_primary_flow_sign'), '{:+.2f}', '{:.2f}')} |\n")
        out.append(f"| CFTC Position Flow | {_fmt_signed(flow_synthesis.get('cftc_flow_sign'), '{:+.2f}', '{:.2f}')} |\n")
        out.append(f"| Europa Primary Flow | {_fmt_signed(flow_synthesis.get('european_flow_sign', 0), '{:+.2f}', '{:.2f}')} |\n")
        # 13.4 (auditoria analista 2026-11-21): tabla de metadatos metodologicos.
        # Responde a: horizonte, universo, unidades, ponderacion de cada capa.
        # Las ventanas se derivan de config.settings (durable).
        out.append("\n| Capa | Horizonte | Universo | Unidades | Ponderacion |\n")
        out.append("|------|-----------|----------|----------|-------------|\n")
        out.append(f"| Flow Proxy | {FLOW_ZSCORE_WINDOW}d | lideres sectoriales | z-score | media simple |\n")
        out.append(f"| ETF Primary Flow | {ETF_PRIMARY_FLOW_ZSCORE_WINDOW}d | ETFs SPDR | z-score | media simple |\n")
        out.append(f"| CFTC Position Flow | {FLOW_ZSCORE_WINDOW}d | contratos TFF (ultima fecha) | z-score | media simple |\n")
        out.append(f"| Europa Primary Flow | {ETF_PRIMARY_FLOW_ZSCORE_WINDOW}d | DAXEX, ISF.L, LYXI | z-score | media simple |\n")
        out.append("\n*Nota: las 4 capas son medias simples de z-scores. No hay ponderacion por AUM ni agregacion monetaria. Los valores no son sumables ni comparables entre capas (universos y ventanas distintos).*\n")

        out.append(f"\n**FLOW_CONFIDENCE:** {flow_synthesis.get('confidence', 'N/A')}\n")
        # C.2 (2026-11-01): capas derivadas del dict, no literal.
        _cap_keys = [k for k in flow_synthesis.keys() if k.endswith("_sign")]
        _n_cap = len(_cap_keys)
        _cap_labels = [FLOW_SYNTHESIS_LABELS.get(k, k.replace("_sign", "").replace("_", " ").title())
                       for k in _cap_keys]
        out.append(f"*Regla: ALTA si 3 o mas capas comparten signo (> +/-0.1); "
                   f"MEDIA si 2; BAJA en otro caso. Capas evaluadas ({_n_cap}): "
                   f"{chr(44).join(_cap_labels)}.*\n")
        # M2 (dictamen auditor externo 2026-10-16): explicitar el caso
        # de empate real 2-2. La regla actual da MEDIA si pos>=2 o neg>=2;
        # en empate 2-2 ambos se cumplen y el resultado es MEDIA sin
        # direccion dominante. La nota lo declara.
        out.append("*Banda neutral: valores con |s| <= 0.1 cuentan como neutrales, no como capa positiva o negativa. Empate real 2-2 (dos capas positivas y dos negativas): MEDIA - MIXED / SIN DIRECCION DOMINANTE.*\n")
        out.append("*Nota Europa: la cifra es la media simple de los z-scores de los fondos Europeos del pipeline, no ponderada por AUM. Los flujos tipicos estan por debajo del umbral de materialidad; la media puede estar dominada por un solo fondo. Leer como direccion de z-scores, no como flujo agregado.*\n\n")
        # C.2 (2026-11-01): no-sumabilidad derivada de len(keys).
        # Cada capa mide un fenomeno distinto. No se suman ni se leen
        # como confirmaciones independientes entre si.
        out.append("\n*Interpretacion descriptiva: concordancia de "
                   "signos entre las "
                   f"{_n_cap} capas listadas arriba. Cada capa mide un "
                   "fenomeno distinto (creacion/reembolso de "
                   "participaciones ETF, posiciones en futuros CFTC, "
                   "flujos declarados, proxy de flujo). No son sumables "
                   "ni constituyen confirmacion independiente entre si. "
                   "No es senal predictiva.*\n\n")
    return out
