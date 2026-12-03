# -*- coding: utf-8 -*-

"""

Sector Flow Characteristics v1.0 (integrado con divergencia)

Describe magnitud, direccion, persistencia y divergencia precio-flujo del Primary Flow SSGA.

No alimenta motores, scores, pesos ni State Machine.

No mezcla con Flow Proxy ni otras capas de flujo.

"""

import pandas as pd

import numpy as np

# from src.utils import get_col



from config.tickers import MARKET_TICKERS
from config.settings import FLOW_DIVERGENCE_MATERIALITY_THRESHOLD, ABSORPTION_FLOW_PCT_AUM_THRESHOLD, ABSORPTION_PERSISTENCE_THRESHOLD

SECTORS = MARKET_TICKERS['sectors']



def _persistence(pos, neg):

    denom = pos + neg

    return pos / denom if denom > 0 else np.nan



def _regime(price_ret, flow_sum, flow_pct_aum=None, persistence=None, flow_short=None):
    """Clasifica el regimen precio-flujo.

    REP-AUDIT-20261017-capa2b (H17):
    - Umbral de materialidad: si |price_ret| <
      FLOW_DIVERGENCE_MATERIALITY_THRESHOLD, se anade el sufijo
      ' (debil)' a la etiqueta. Retornos marginales (-0.04%,
      -0.11%) no deben publicarse como 'Confirmacion de debilidad'
      o 'Absorcion potencial' sin cualificar.
    - Mojibake corregido: las etiquetas estaban codificadas como
      'Confirmaci\u00be n' (U+00BE en lugar de U+00F3). Ahora usan
      UTF-8 correcto con tildes.

    13.5 (auditoria analista 2026-11-21): cualificacion de "Absorcion potencial".
    Los nuevos parametros son opcionales (defaults None) para preservar
    compatibilidad con tests existentes. Cuando se proporcionan, la rama
    price<0 & flow>0 se matiza segun:
    - flow_pct_aum: si |flow_pct_aum| < ABSORPTION_FLOW_PCT_AUM_THRESHOLD,
      el flujo es insignificante -> '(no material)'.
    - persistence: si persistence < ABSORPTION_PERSISTENCE_THRESHOLD,
      el flujo no es persistente -> '(poco persistente)'.
    - flow_short: si flow_short < 0 cuando flow_sum > 0, el flujo esta
      revirtiendo en la ventana corta -> '(flujo revirtiendo 5d)'.
    Precedencia: (no material) > (poco persistente) > (flujo revirtiendo 5d).
    Si ninguna cualificacion aplica, se publica 'Absorcion potencial' a secas.
    """
    if pd.isna(price_ret) or pd.isna(flow_sum):
        return 'N/D'
    if price_ret == 0 or flow_sum == 0:
        return 'Neutral / sin confirmación'
    weak = abs(price_ret) < FLOW_DIVERGENCE_MATERIALITY_THRESHOLD
    suffix = ' (débil)' if weak else ''
    if price_ret > 0 and flow_sum > 0:
        return 'Confirmación' + suffix
    if price_ret > 0 and flow_sum < 0:
        return 'Divergencia bajista' + suffix
    if price_ret < 0 and flow_sum > 0:
        # 13.5: cualificacion de absorcion potencial
        absorption_qualifier = ''
        # Precedencia 1: flujo no material
        if flow_pct_aum is not None and not pd.isna(flow_pct_aum):
            if abs(flow_pct_aum) < ABSORPTION_FLOW_PCT_AUM_THRESHOLD:
                absorption_qualifier = ' (no material)'
        
        # Precedencia 2: flujo poco persistente (solo si no se califico como no material)
        if not absorption_qualifier and persistence is not None and not pd.isna(persistence):
            if persistence < ABSORPTION_PERSISTENCE_THRESHOLD:
                absorption_qualifier = ' (poco persistente)'
                
        # Precedencia 3: flujo revirtiendo en ventana corta (solo si no se califico antes)
        if not absorption_qualifier and flow_short is not None and not pd.isna(flow_short):
            if flow_short < 0:
                absorption_qualifier = ' (flujo revirtiendo 5d)'
        return 'Absorción potencial' + absorption_qualifier + suffix
    if price_ret < 0 and flow_sum < 0:
        return 'Confirmación de debilidad' + suffix
    return 'Neutral / sin confirmación'


def compute_sector_flow_characteristics(flow_csv_path, price_df):

    """

    flow_csv_path: ruta al CSV historico de etf_primary_flow.csv

    price_df: DataFrame de mercado con MultiIndex (Close, ticker)

    """

    flow_df = pd.read_csv(flow_csv_path, parse_dates=['Date'])

    flow_df = flow_df.sort_values('Date')

    rows = []



    for sector in SECTORS:

        sec = flow_df[flow_df['ticker'] == sector].copy()

        valid = sec[sec['primary_flow_usd'].notna()]

        if valid.empty:

            continue



        last5 = valid['primary_flow_usd'].tail(5)

        last20 = valid['primary_flow_usd'].tail(20)



        flow_dollar = valid['primary_flow_usd'].iloc[-1]

        flow_pct_aum = valid['primary_flow_pct'].iloc[-1] if 'primary_flow_pct' in valid.columns else np.nan

        flow_zscore = valid['primary_flow_z'].iloc[-1] if 'primary_flow_z' in valid.columns else np.nan



        flow_5d_sum = last5.sum() if len(last5) >= 3 else np.nan

        flow_20d_sum = last20.sum() if len(last20) >= 3 else np.nan



        pos5 = (last5 > 0).sum()

        neg5 = (last5 < 0).sum()

        pos20 = (last20 > 0).sum()

        neg20 = (last20 < 0).sum()

        persistence_5d = _persistence(pos5, neg5) if len(last5) >= 3 else np.nan

        persistence_20d = _persistence(pos20, neg20) if len(last20) >= 3 else np.nan



        try:
            from indicators.momentum import compute_price_momentum
            price_ret_5d = float(compute_price_momentum(price_df, sector, window=5).iloc[-1])
            price_ret_20d = float(compute_price_momentum(price_df, sector, window=20).iloc[-1])
        except (KeyError, IndexError, ValueError, TypeError):
            price_ret_5d = np.nan
            price_ret_20d = np.nan



        regime_5d = _regime(price_ret_5d, flow_5d_sum, flow_pct_aum=flow_pct_aum, persistence=persistence_5d, flow_short=None)

        regime_20d = _regime(price_ret_20d, flow_20d_sum, flow_pct_aum=flow_pct_aum, persistence=persistence_20d, flow_short=flow_5d_sum)



        rows.append({

            'date': valid['Date'].iloc[-1],

            'sector': sector,

            'flow_dollar': flow_dollar,

            'flow_pct_aum': flow_pct_aum,

            'flow_zscore': flow_zscore,

            'flow_5d_sum': flow_5d_sum,

            'flow_20d_sum': flow_20d_sum,

            'positive_days_5d': pos5,

            'negative_days_5d': neg5,

            'positive_days_20d': pos20,

            'negative_days_20d': neg20,

            'persistence_5d': persistence_5d,

            'persistence_20d': persistence_20d,

            'n_obs_5d': len(last5),

            'n_obs_20d': len(last20),

            'price_ret_5d': price_ret_5d,

            'price_ret_20d': price_ret_20d,

            'price_flow_regime_5d': regime_5d,

            'price_flow_regime_20d': regime_20d,

            # price_flow_regime es un alias del régimen 20d, no una tercera medición

            'price_flow_regime': regime_20d,

        })



    return pd.DataFrame(rows)

