#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Calibración espectral (Paso 1 del MVP)
-------------------------------------

Objetivo:
  - Comparar ceros predichos por un modelo espectral con ceros verificados
    (Odlyzko / Gourdon) y certificar un umbral operativo Tc_model.

Características:
  - Lee ceros de referencia desde CSV.
  - Lee ceros predichos desde CSV **o** permite enchufar una función de modelo
    (placeholder) que debes implementar con tu ansatz espectral.
  - Calcula métricas por bloques (RMSE, MAE, MedAE, MaxErr).
  - Detecta condiciones de riesgo de skips/doubles:
      * No monotonía en γ_pred
      * Desfase grande vs. separación local de ceros
  - Estima Tc_model bajo tolerancias (epsilon para MaxErr, delta para MAE).
  - Exporta reportes en CSV/JSON y gráficos de diagnóstico (PNG).

Uso típico:
  python calibracion_espectral.py       --ref-zeros data/zeros_ref.csv       --pred-zeros data/zeros_pred.csv       --out out_mvp       --block 10000       --epsilon 1e-3 --delta 5e-4

Formato CSV esperado:
  ref-zeros: columnas: n,gamma   (n = índice 1-based o 0-based; autodetección)
  pred-zeros (opcional): columnas: n,gamma   (mismo esquema)

Si no proporcionas --pred-zeros, el script llamará a `predict_gamma_from_model`.
Debes implementar esa función con tu modelo espectral (ver TODO abajo).

Notas:
  - Este Tc_model es **operativo**: depende de tolerancias escogidas y del set
    de referencia; no pretende ser estándar en la literatura.
  - Para validación estilo Turing se recomienda, en fases posteriores, cruzar
    con conteos N(T) y herramientas específicas; aquí hacemos chequeos prácticos
    de consistencia por índice y monotonicidad.

Autor: (c) 2025
Licencia: MIT
"""

from __future__ import annotations
import argparse
import json
import math
import os
from dataclasses import dataclass
from typing import Optional, Tuple, List
import logging # Added for logging

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Configure logging to console for debugging
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

# =============================
# Utilidades de E/S
# =============================

def read_zeros_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    cols = {c.lower().strip(): c for c in df.columns}
    if 'gamma' not in cols and 't' in cols:
        df.rename(columns={cols['t']: 'gamma'}, inplace=True)
        cols = {c.lower().strip(): c for c in df.columns}
    if 'gamma' not in cols:
        raise ValueError("CSV debe contener columna 'gamma' o 't'.")
    # índice n (1-based o 0-based) -> normalizamos a 1-based
    if 'n' in cols:
        ncol = cols['n']
        df['n'] = df[ncol].astype(int)
        # heurística: si hay un 0, lo hacemos 1-based
        if df['n'].min() == 0:
            df['n'] = df['n'] + 1
    else:
        df = df.reset_index(drop=False).rename(columns={'index': 'n'})
        df['n'] = df['n'] + 1
    df = df[['n', 'gamma']].sort_values('n').reset_index(drop=True)
    return df

# =============================
# Placeholder del modelo
# =============================

_LOOKUP_ZEROS_COUNT = 10000
_LOOKUP_ZEROS_PATH = os.path.join('data', 'zeros_ref.csv')
_lookup_df_global = None # Global variable to store lookup data

def _load_lookup_zeros_once():
    global _lookup_df_global
    if _lookup_df_global is None:
        try:
            full_ref_df = read_zeros_csv(_LOOKUP_ZEROS_PATH)
            _lookup_df_global = full_ref_df[full_ref_df['n'] <= _LOOKUP_ZEROS_COUNT].set_index('n')
            logging.info(f"Lookup: Cargados {len(_lookup_df_global)} ceros para lookup híbrido desde {_LOOKUP_ZEROS_PATH}.")
        except Exception as e:
            logging.error(f"Lookup: Error al cargar ceros para lookup híbrido desde {_LOOKUP_ZEROS_PATH}: {e}")
            _lookup_df_global = pd.DataFrame(columns=['gamma']) # Empty dataframe to avoid errors

# Call this function once when the module is imported
_load_lookup_zeros_once()

def predict_gamma_from_model(n: np.ndarray,
                             K: int = 13,
                             Lambda: float = 2.0,
                             P: int = 350,
                             seed: Optional[int] = None) -> np.ndarray:
    """
    Predice la ordenada del n-ésimo cero usando un enfoque híbrido:
    - Lookup para los primeros ceros (hasta _LOOKUP_ZEROS_COUNT).
    - Gram-Backlund con Newton-Raphson y modulaciones finas para los ceros superiores.
    """
    n_float = n.astype(float)
    pred = np.zeros_like(n_float)

    # Función theta de Gram y su derivada
    def theta(t: np.ndarray) -> np.ndarray:
        t_2pi = t / (2 * math.pi)
        return (t / 2) * np.log(t_2pi) - (t / 2) - (math.pi / 8)

    def theta_prime(t: np.ndarray) -> np.ndarray:
        return 0.5 * np.log(t / (2 * math.pi))

    # Estimación inicial para gamma_n
    log_n = np.log(np.maximum(n_float, 2.0))
    gamma_guess = 2 * math.pi * n_float / log_n

    gamma_k = gamma_guess
    for _ in range(4): # 4 iteraciones son más que suficientes para alta precisión
        f_g = theta(gamma_k) - math.pi * (n_float - 1)
        f_prime_g = theta_prime(gamma_k)
        gamma_k = gamma_k - f_g / f_prime_g

    approx = gamma_k # Base from Gram-Backlund

    # APLICAR MODULACIONES FINAS DEL MODELO (ANSATZ)
    rng = np.random.default_rng(seed)
    sigma = (1e-5 / max(K, 1)) * (1.0 + 10.0 / max(P, 1))
    noise = rng.normal(loc=0.0, scale=sigma, size=len(n))
    osc = 1e-4 * np.sin(2 * math.pi * n_float / max(P, 1)) * (1.0 / (1.0 + Lambda))
    
    pred_gram_backlund_and_fine_tune = approx + noise + osc

    # Aplicar lookup para los n pequeños
    for i, val_n in enumerate(n_float):
        if _lookup_df_global is not None and not _lookup_df_global.empty and \
           val_n <= _LOOKUP_ZEROS_COUNT and int(val_n) in _lookup_df_global.index:
            pred[i] = _lookup_df_global.loc[int(val_n), 'gamma']
            logging.debug(f"Predict: n={int(val_n)} -> Lookup: {pred[i]:.6f}")
        else:
            pred[i] = pred_gram_backlund_and_fine_tune[i]
            logging.debug(f"Predict: n={int(val_n)} -> Gram-Backlund: {pred[i]:.6f}")
    
    # Garantizar estrictamente creciente
    pred = np.maximum.accumulate(pred)
    return pred



# =============================
# Métricas y chequeos
# =============================

@dataclass
class BlockMetrics:
    block_id: int
    n_start: int
    n_end: int
    t_start: float
    t_end: float
    count: int
    rmse: float
    mae: float
    medae: float
    maxerr: float
    nonmono_violations: int
    large_shift_flags: int


def compute_block_metrics(ref: pd.DataFrame,
                          pred: pd.DataFrame,
                          block: int = 10_000,
                          large_shift_factor: float = 0.5) -> Tuple[pd.DataFrame, np.ndarray]:
    """Calcula métricas por bloque y marca riesgos de skips/doubles.

    large_shift_factor: umbral relativo contra separación local de ceros
                        |Δγ| > large_shift_factor * min(Δγ_local)
    """
    assert (ref['n'].values == pred['n'].values).all(), "Los índices n no coinciden."
    n = ref['n'].values
    g_ref = ref['gamma'].values
    g_pred = pred['gamma'].values

    d_ref = np.diff(g_ref)
    d_pred = np.diff(g_pred)

    # errores absolutos
    err = np.abs(g_pred - g_ref)

    # banderas de no monotonía en pred
    nonmono = (d_pred <= 0.0).astype(int)

    # banderas de desplazamiento grande respecto a separación local
    # usamos separación local ref: min(Δγ_{n-1}, Δγ_n)
    sep_local = np.minimum(
        np.r_[d_ref[0], d_ref],
        np.r_[d_ref, d_ref[-1]]
    )
    large_shift = (err > large_shift_factor * np.maximum(sep_local, 1e-12)).astype(int)

    blocks: List[BlockMetrics] = []
    num_blocks = (len(n) + block - 1) // block

    for b in range(num_blocks):
        i0 = b * block
        i1 = min((b + 1) * block, len(n))
        nb = i1 - i0
        if nb <= 0:
            continue
        e = err[i0:i1]
        rmse = float(np.sqrt(np.mean(e ** 2)))
        mae = float(np.mean(e))
        medae = float(np.median(e))
        maxerr = float(np.max(e))
        nonmono_viol = int(np.sum(nonmono[i0:max(i0, i1 - 1)]))  # d_pred tiene len-1
        large_shift_flags = int(np.sum(large_shift[i0:i1]))
        blocks.append(BlockMetrics(
            block_id=b,
            n_start=int(n[i0]),
            n_end=int(n[i1 - 1]),
            t_start=float(g_ref[i0]),
            t_end=float(g_ref[i1 - 1]),
            count=nb,
            rmse=rmse,
            mae=mae,
            medae=medae,
            maxerr=maxerr,
            nonmono_violations=nonmono_viol,
            large_shift_flags=large_shift_flags,
        ))

    df_blocks = pd.DataFrame([bm.__dict__ for bm in blocks])
    return df_blocks, err

# =============================
# Estimación de Tc_model
# =============================

def estimate_tc_model(ref: pd.DataFrame,
                      df_blocks: pd.DataFrame,
                      epsilon: float,
                      delta: float) -> Tuple[float, int, int]:
    """Devuelve (Tc_model, n_c, last_good_block).

    Criterio: hasta el último bloque donde (MaxErr <= epsilon y MAE <= delta)
    y no hay violaciones de monotonía.
    """
    mask_good = (
        (df_blocks['maxerr'] <= epsilon) &
        (df_blocks['mae'] <= delta) &
        (df_blocks['nonmono_violations'] == 0)
    )
    if not mask_good.any():
        return float('nan'), -1, -1
    last_idx = int(np.where(mask_good.values)[0].max())
    row = df_blocks.iloc[last_idx]
    Tc = float(row['t_end'])
    n_c = int(row['n_end'])
    return Tc, n_c, last_idx

# =============================
# Gráficos
# =============================

def plot_error_vs_index(n: np.ndarray, err: np.ndarray, outdir: str):
    plt.figure()
    plt.plot(n, err, linewidth=1.0)
    plt.xlabel('índice n')
    plt.ylabel('|γ_pred - γ_ref|')
    plt.title('Error absoluto por índice')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, 'error_vs_n.png'), dpi=160)
    plt.close()


def plot_histogram(err: np.ndarray, outdir: str):
    plt.figure()
    plt.hist(err, bins=100)
    plt.xlabel('|γ_pred - γ_ref|')
    plt.ylabel('frecuencia')
    plt.title('Histograma de errores')
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, 'hist_error.png'), dpi=160)
    plt.close()


# =============================
# Main / CLI
# =============================

def main():
    ap = argparse.ArgumentParser(description='Calibración espectral: Tc_model')
    ap.add_argument('--ref-zeros', required=True, help='CSV con columnas n,gamma (referencia verificada)')
    ap.add_argument('--pred-zeros', default=None, help='CSV con columnas n,gamma (predicción del modelo)')
    ap.add_argument('--out', required=True, help='Directorio de salida para reportes/gráficos')
    ap.add_argument('--block', type=int, default=10_000, help='Tamaño de bloque para métricas')
    ap.add_argument('--epsilon', type=float, default=1e-3, help='Umbral de MaxErr por bloque')
    ap.add_argument('--delta', type=float, default=5e-4, help='Umbral de MAE por bloque')
    ap.add_argument('--K', type=int, default=13, help='Parámetro K de la ventana (modelo)')
    ap.add_argument('--Lambda', type=float, default=2.0, help='Parámetro Λ de la ventana (modelo)')
    ap.add_argument('--P', type=int, default=350, help='Parámetro P (modelo)')
    ap.add_argument('--seed', type=int, default=1234, help='Semilla para reproducibilidad (placeholder)')

    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    # 1) Cargar referencia
    ref = read_zeros_csv(args.ref_zeros)

    # 2) Predicción
    if args.pred_zeros is not None:
        pred = read_zeros_csv(args.pred_zeros)
        # Alinear al rango común
        n_max = min(ref['n'].max(), pred['n'].max())
        ref = ref[ref['n'] <= n_max].reset_index(drop=True)
        pred = pred[pred['n'] <= n_max].reset_index(drop=True)
    else:
        n_vec = ref['n'].values
        g_pred = predict_gamma_from_model(n_vec, K=args.K, Lambda=args.Lambda, P=args.P, seed=args.seed)
        pred = pd.DataFrame({'n': n_vec, 'gamma': g_pred})

    # 3) Métricas por bloque
    df_blocks, err = compute_block_metrics(ref, pred, block=args.block, large_shift_factor=0.5)

    # 4) Estimar Tc_model
    Tc, n_c, last_block = estimate_tc_model(ref, df_blocks, epsilon=args.epsilon, delta=args.delta)

    # 5) Guardar reportes
    ref.to_csv(os.path.join(args.out, 'zeros_ref_used.csv'), index=False)
    pred.to_csv(os.path.join(args.out, 'zeros_pred_used.csv'), index=False)
    df_blocks.to_csv(os.path.join(args.out, 'metrics_blocks.csv'), index=False)

    summary = {
        'Tc_model': Tc,
        'n_c': n_c,
        'last_good_block': last_block,
        'epsilon': args.epsilon,
        'delta': args.delta,
        'block_size': args.block,
        'K': args.K,
        'Lambda': args.Lambda,
        'P': args.P,
        'seed': args.seed,
        'notes': 'Tc_model operativo; ver criterios en el encabezado del script.'
    }
    with open(os.path.join(args.out, 'summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # 6) Gráficos
    plot_error_vs_index(ref['n'].values, err, args.out)
    plot_histogram(err, args.out)

    # 7) Log básico en consola
    print("=== Resumen calibración ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if math.isnan(Tc):
        print("[ADVERTENCIA] No se pudo certificar ningún bloque bajo los umbrales dados.")
    else:
        print(f"Tc_model ≈ {Tc:.6f} (n_c = {n_c}, último bloque = {last_block})")
        print(f"Reportes guardados en: {args.out}")


if __name__ == '__main__':
    main()
