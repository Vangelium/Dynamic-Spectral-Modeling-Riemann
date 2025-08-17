#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Test Inverse Spectral Estimation with Existing Artifacts
========================================================

Este script conecta el módulo inverse_spectral_riemann_zeros.py con los artefactos
existentes del proyecto de calibración espectral, usando los datos ψ(x) ya calibrados
para estimar los ceros γ de Riemann.

Objetivo:
- Cargar datos ψ(x) de referencia corregidos
- Aplicar estimación espectral inversa (FFT + ESPRIT)
- Comparar con zeros_ref.csv conocidos
- Generar métricas de precisión y artefactos de trazabilidad

Autor: Asistente de investigación (2025-01-17)
"""

import json
import os
import hashlib
from datetime import datetime
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Importar el módulo de estimación inversa
from inverse_spectral_riemann_zeros import (
    build_signal_from_psi, fft_peaks, esprit_frequencies,
    nearest_match_metrics, EstimateResult
)


def load_existing_artifacts() -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    """
    Cargar artefactos existentes:
    - psi_ref_corrected_*.csv (datos ψ(x) calibrados)
    - data/zeros_ref.csv (ceros γ de referencia)
    - config_operativa.json (configuración)
    """
    # Buscar el archivo psi_ref más reciente
    psi_files = [f for f in os.listdir('.') if f.startswith('psi_ref_corrected_') and f.endswith('.csv')]
    if not psi_files:
        raise FileNotFoundError("No se encontraron archivos psi_ref_corrected_*.csv")
    
    psi_file = sorted(psi_files)[-1]  # más reciente
    print(f"Cargando datos ψ(x): {psi_file}")
    
    psi_data = pd.read_csv(psi_file)
    zeros_data = pd.read_csv('data/zeros_ref.csv')
    
    with open('config_operativa.json', 'r', encoding='utf-8') as f:
        config = json.load(f)
    
    return psi_data, zeros_data, config


def prepare_psi_for_inverse(psi_data: pd.DataFrame, x_min: float = 100, x_max: float = 50000) -> Tuple[np.ndarray, np.ndarray]:
    """
    Preparar datos ψ(x) para estimación inversa:
    - Filtrar rango [x_min, x_max]
    - Usar columna psi_ref_sin_k (referencia teórica corregida)
    - Interpolar a grid uniforme si es necesario
    """
    # Filtrar rango
    mask = (psi_data['x'] >= x_min) & (psi_data['x'] <= x_max)
    x_vals = psi_data.loc[mask, 'x'].values
    psi_vals = psi_data.loc[mask, 'psi_ref_sin_k'].values
    
    print(f"Rango ψ(x): x ∈ [{x_vals.min():.1f}, {x_vals.max():.1f}], {len(x_vals)} puntos")
    
    return x_vals, psi_vals


def build_psi_array_from_data(x_vals: np.ndarray, psi_vals: np.ndarray, X_max: int) -> np.ndarray:
    """
    Construir array ψ[0..X_max] a partir de datos tabulados.
    Usa interpolación lineal y extrapolación constante.
    """
    psi_array = np.zeros(X_max + 1)
    
    for i in range(1, X_max + 1):
        if i <= x_vals.max():
            # Interpolación lineal
            psi_array[i] = np.interp(i, x_vals, psi_vals)
        else:
            # Extrapolación: usar último valor conocido
            psi_array[i] = psi_vals[-1]
    
    return psi_array


def run_inverse_estimation(x_vals: np.ndarray, psi_vals: np.ndarray, 
                          M: int = 15000, topk: int = 15, esprit_r: int = 15,
                          window: str = "fejer") -> Tuple[List[EstimateResult], np.ndarray, np.ndarray]:
    """
    Ejecutar estimación espectral inversa usando datos ψ(x) reales.
    """
    # Preparar grid uniforme en t = log(x)
    x_min, x_max = x_vals.min(), x_vals.max()
    t_min, t_max = np.log(x_min), np.log(x_max)
    
    t_grid = np.linspace(t_min, t_max, M)
    x_grid = np.exp(t_grid)
    
    # Interpolar ψ(x) al grid uniforme
    psi_interp = np.interp(x_grid, x_vals, psi_vals)
    
    # Construir señal residual y(t)
    r = x_grid - psi_interp - np.log(2*np.pi) - 0.5*np.log1p(-x_grid**-2)
    y = r / np.sqrt(x_grid)
    
    # Aplicar ventana
    if window == "fejer":
        from inverse_spectral_riemann_zeros import triangular_window
        w = triangular_window(len(y))
    elif window == "hann":
        from inverse_spectral_riemann_zeros import hann_window
        w = hann_window(len(y))
    else:
        w = np.ones_like(y)
    
    y_windowed = y * w
    
    # Estimadores
    results = []
    
    # 1. FFT peaks
    try:
        g_fft, amps, omega_all = fft_peaks(t_grid, y_windowed, topk=topk)
        results.append(EstimateResult(gammas_est=g_fft, amps_or_rank=amps, method="fft_peaks"))
    except Exception as e:
        print(f"Error en FFT peaks: {e}")
    
    # 2. ESPRIT
    try:
        g_esprit = esprit_frequencies(t_grid, y_windowed, r=esprit_r)
        if len(g_esprit) > topk:
            g_esprit = g_esprit[:topk]
        results.append(EstimateResult(gammas_est=g_esprit, amps_or_rank=np.array([esprit_r]), method="esprit"))
    except Exception as e:
        print(f"Error en ESPRIT: {e}")
    
    return results, t_grid, y_windowed


def evaluate_estimates(results: List[EstimateResult], zeros_data: pd.DataFrame, 
                      compare_first: int = 12) -> Dict:
    """
    Evaluar precisión de estimaciones comparando con ceros conocidos.
    """
    gamma_true = zeros_data['gamma'].values[:compare_first]
    
    evaluation = {
        'gamma_true': gamma_true.tolist(),
        'methods': {},
        'summary': {}
    }
    
    for res in results:
        method = res.method
        gamma_est = res.gammas_est
        
        # Encontrar matches más cercanos
        matches = nearest_match_metrics(gamma_est, gamma_true, compare_first)
        
        # Calcular métricas de error
        errors = []
        matched_pairs = []
        
        for i, gt, ge in matches:
            error_abs = abs(ge - gt)
            error_rel = error_abs / gt * 100
            errors.append(error_abs)
            matched_pairs.append({'index': i, 'gamma_true': gt, 'gamma_est': ge, 
                                'error_abs': error_abs, 'error_rel': error_rel})
        
        if errors:
            metrics = {
                'mean_abs_error': float(np.mean(errors)),
                'median_abs_error': float(np.median(errors)),
                'max_abs_error': float(np.max(errors)),
                'std_abs_error': float(np.std(errors)),
                'mean_rel_error_pct': float(np.mean([p['error_rel'] for p in matched_pairs])),
                'median_rel_error_pct': float(np.median([p['error_rel'] for p in matched_pairs]))
            }
        else:
            metrics = {'error': 'No matches found'}
        
        evaluation['methods'][method] = {
            'gamma_estimates': gamma_est.tolist(),
            'matched_pairs': matched_pairs,
            'metrics': metrics
        }
    
    # Resumen comparativo
    if len(results) > 1:
        best_method = min(evaluation['methods'].keys(), 
                         key=lambda m: evaluation['methods'][m]['metrics'].get('median_abs_error', float('inf')))
        evaluation['summary']['best_method'] = best_method
    
    return evaluation


def generate_plots(t_grid: np.ndarray, y_signal: np.ndarray, results: List[EstimateResult],
                  zeros_data: pd.DataFrame, output_prefix: str):
    """
    Generar gráficos de diagnóstico.
    """
    # 1. Señal y(t) en dominio temporal
    plt.figure(figsize=(12, 8))
    
    plt.subplot(2, 2, 1)
    plt.plot(t_grid, y_signal, 'b-', alpha=0.7, linewidth=0.8)
    plt.xlabel('t = log(x)')
    plt.ylabel('y(t)')
    plt.title('Señal residual y(t) = r(x)/√x')
    plt.grid(True, alpha=0.3)
    
    # 2. Espectro FFT
    plt.subplot(2, 2, 2)
    dt = (t_grid[-1] - t_grid[0]) / (len(t_grid) - 1)
    Y_fft = np.fft.rfft(y_signal)
    freqs = np.fft.rfftfreq(len(y_signal), d=dt)
    omega = 2 * np.pi * freqs
    
    plt.semilogy(omega, np.abs(Y_fft), 'g-', alpha=0.8, linewidth=0.8)
    plt.xlabel('Frecuencia γ')
    plt.ylabel('|FFT(y)|')
    plt.title('Espectro de potencia')
    plt.grid(True, alpha=0.3)
    plt.xlim(0, 100)  # Zoom a primeros ceros
    
    # Overlay ceros verdaderos
    gamma_true = zeros_data['gamma'].values[:15]
    for g in gamma_true:
        if g <= 100:
            plt.axvline(g, color='red', linestyle='--', alpha=0.6, linewidth=1)
    
    # 3. Comparación de estimaciones
    plt.subplot(2, 2, 3)
    colors = ['blue', 'orange', 'green']
    
    for i, res in enumerate(results):
        gamma_est = res.gammas_est[res.gammas_est <= 100]  # Zoom
        plt.scatter(gamma_est, [i+1]*len(gamma_est), 
                   color=colors[i % len(colors)], alpha=0.8, s=50,
                   label=f'{res.method} ({len(gamma_est)} peaks)')
    
    plt.scatter(gamma_true[gamma_true <= 100], [0]*sum(gamma_true <= 100), 
               color='red', marker='x', s=80, label='Ceros verdaderos')
    
    plt.xlabel('γ')
    plt.ylabel('Método')
    plt.title('Comparación de estimaciones γ')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 4. Errores de estimación
    plt.subplot(2, 2, 4)
    
    for i, res in enumerate(results):
        matches = nearest_match_metrics(res.gammas_est, gamma_true, 12)
        if matches:
            errors = [abs(ge - gt) for _, gt, ge in matches]
            indices = [idx for idx, _, _ in matches]
            plt.plot(indices, errors, 'o-', color=colors[i % len(colors)], 
                    alpha=0.8, label=f'{res.method}')
    
    plt.xlabel('Índice del cero')
    plt.ylabel('Error absoluto |γ_est - γ_true|')
    plt.title('Precisión por cero')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.yscale('log')
    
    plt.tight_layout()
    plt.savefig(f'{output_prefix}_diagnostics.png', dpi=150, bbox_inches='tight')
    plt.show()


def create_provenance(results: List[EstimateResult], evaluation: Dict, 
                     config: Dict, output_prefix: str) -> str:
    """
    Crear archivo de trazabilidad con metadatos completos.
    """
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    # Calcular checksums de archivos de entrada
    def file_md5(filepath):
        if os.path.exists(filepath):
            with open(filepath, 'rb') as f:
                return hashlib.md5(f.read()).hexdigest()
        return None
    
    provenance = {
        'timestamp': timestamp,
        'module': 'inverse_spectral_riemann_zeros',
        'objective': 'Estimación espectral inversa: ψ(x) → {γ}',
        'input_files': {
            'psi_data': {
                'pattern': 'psi_ref_corrected_*.csv',
                'md5': file_md5([f for f in os.listdir('.') if f.startswith('psi_ref_corrected_')][-1] if 
                              [f for f in os.listdir('.') if f.startswith('psi_ref_corrected_')] else None)
            },
            'zeros_reference': {
                'file': 'data/zeros_ref.csv',
                'md5': file_md5('data/zeros_ref.csv')
            },
            'config': {
                'file': 'config_operativa.json',
                'md5': file_md5('config_operativa.json')
            }
        },
        'parameters': {
            'x_range': [100, 50000],
            'M_samples': 15000,
            'topk_peaks': 15,
            'esprit_rank': 15,
            'window': 'fejer'
        },
        'results_summary': {
            'methods_executed': [res.method for res in results],
            'best_method': evaluation['summary'].get('best_method', 'N/A'),
            'gamma_estimates_count': {res.method: len(res.gammas_est) for res in results}
        },
        'performance_metrics': {
            method: data['metrics'] for method, data in evaluation['methods'].items()
        },
        'output_files': {
            'evaluation_json': f'{output_prefix}_evaluation.json',
            'diagnostics_plot': f'{output_prefix}_diagnostics.png',
            'provenance': f'{output_prefix}_provenance.json'
        }
    }
    
    provenance_file = f'{output_prefix}_provenance.json'
    with open(provenance_file, 'w', encoding='utf-8') as f:
        json.dump(provenance, f, indent=2, ensure_ascii=False)
    
    return provenance_file


def main():
    """
    Función principal: ejecutar pipeline completo de estimación inversa.
    """
    print("=== Test Inverse Spectral Estimation ===")
    print("Cargando artefactos existentes...")
    
    # Cargar datos
    psi_data, zeros_data, config = load_existing_artifacts()
    
    # Preparar datos ψ(x)
    x_vals, psi_vals = prepare_psi_for_inverse(psi_data, x_min=100, x_max=50000)
    
    print("Ejecutando estimación espectral inversa...")
    
    # Ejecutar estimación
    results, t_grid, y_signal = run_inverse_estimation(
        x_vals, psi_vals, M=15000, topk=15, esprit_r=15, window="fejer"
    )
    
    print(f"Métodos ejecutados: {[res.method for res in results]}")
    
    # Evaluar precisión
    evaluation = evaluate_estimates(results, zeros_data, compare_first=12)
    
    # Generar outputs
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_prefix = f'inverse_spectral_{timestamp}'
    
    # Guardar evaluación
    eval_file = f'{output_prefix}_evaluation.json'
    with open(eval_file, 'w', encoding='utf-8') as f:
        json.dump(evaluation, f, indent=2, ensure_ascii=False)
    
    # Generar gráficos
    generate_plots(t_grid, y_signal, results, zeros_data, output_prefix)
    
    # Crear trazabilidad
    prov_file = create_provenance(results, evaluation, config, output_prefix)
    
    # Resumen ejecutivo
    print("\n=== RESUMEN EJECUTIVO ===")
    for method, data in evaluation['methods'].items():
        metrics = data['metrics']
        if 'median_abs_error' in metrics:
            print(f"{method.upper()}:")
            print(f"  - Error mediano absoluto: {metrics['median_abs_error']:.4f}")
            print(f"  - Error mediano relativo: {metrics['median_rel_error_pct']:.2f}%")
            print(f"  - Estimaciones γ: {len(data['gamma_estimates'])}")
    
    if 'best_method' in evaluation['summary']:
        print(f"\nMejor método: {evaluation['summary']['best_method'].upper()}")
    
    print(f"\nArtefactos generados:")
    print(f"  - {eval_file}")
    print(f"  - {output_prefix}_diagnostics.png")
    print(f"  - {prov_file}")


if __name__ == "__main__":
    main()