"""Sinais de deriva. Funções puras: recebem contagens por dia e devolvem uma série por dia.

- PSI (Population Stability Index): soma de (atual - ref) × ln(atual / ref) nas faixas de uma
  feature. Regra de bolso do mercado: até 0,1 estável; acima de 0,2, mudança relevante.
- Volume de alertas fora de 3 desvios do próprio histórico recente.
- Recall abaixo do esperado, com os rótulos chegando com atraso.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def bin_edges(reference: np.ndarray, n_bins: int) -> np.ndarray:
    """Cortes nos quantis da referência. Valores repetidos (features 0/1) viram um corte só."""
    values = reference[~np.isnan(reference)]
    return np.unique(np.quantile(values, np.linspace(0, 1, n_bins + 1)[1:-1]))


def daily_counts(values: np.ndarray, day: np.ndarray, n_days: int, edges: np.ndarray) -> np.ndarray:
    """Matriz dias × faixas. A última faixa guarda os valores ausentes."""
    n_bins = len(edges) + 2
    bins = np.searchsorted(edges, values, side="left")
    bins[np.isnan(values)] = n_bins - 1
    return np.bincount(day * n_bins + bins, minlength=n_days * n_bins).reshape(n_days, n_bins)


def rolling_sum(counts: np.ndarray, window: int) -> np.ndarray:
    """Soma dos últimos `window` dias, incluindo o próprio dia."""
    total = np.cumsum(counts, axis=0)
    total[window:] = total[window:] - total[:-window].copy()
    return total


def psi(reference: np.ndarray, current: np.ndarray) -> np.ndarray:
    """PSI de cada linha de `current` contra `reference` (contagens por faixa).

    Meio evento somado a cada faixa evita o logaritmo de zero.
    """
    ref = (reference + 0.5) / (reference + 0.5).sum()
    cur = (current + 0.5) / (current + 0.5).sum(axis=-1, keepdims=True)
    return ((cur - ref) * np.log(cur / ref)).sum(axis=-1)


def volume_signal(alerts: pd.Series, history_days: int, n_std: float) -> pd.DataFrame:
    """Alertas do dia em desvios-padrão da média dos dias anteriores."""
    past = alerts.shift(1).rolling(history_days, min_periods=history_days)
    z = (alerts - past.mean()) / past.std()
    return pd.DataFrame({"valor": z, "limite": n_std, "disparou": z.abs() > n_std})


def recall_signal(
    frauds: pd.Series,
    caught: pd.Series,
    baseline: float,
    delay_days: int,
    window_days: int,
    n_std: float,
) -> pd.DataFrame:
    """Recall da janela mais recente já rotulada, contra o piso esperado para esse volume.

    O piso é o recall de referência menos `n_std` erros-padrão: com poucas fraudes na janela,
    a oscilação normal é maior e o piso desce.
    """
    n = frauds.rolling(window_days, min_periods=window_days).sum().shift(delay_days)
    k = caught.rolling(window_days, min_periods=window_days).sum().shift(delay_days)
    recall = k / n
    floor = baseline - n_std * np.sqrt(baseline * (1 - baseline) / n)
    return pd.DataFrame({"valor": recall, "limite": floor, "disparou": recall < floor})


def first_alarm(fired: pd.Series, since: pd.Timestamp) -> int | None:
    """Dias entre `since` e o primeiro disparo (0 = no próprio dia). None: nunca disparou."""
    after = fired[(fired.index >= since) & fired]
    return None if after.empty else (after.index[0] - since).days
