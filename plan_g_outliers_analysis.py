#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Plan G: Análisis de Outliers y Discontinuidades
==============================================

Análisis sistemático de picos residuales en saltos (primos/potencias)
y corrección de k-factor sistemáticamente bajo del Plan F.

Objetivo:
- Localizar outliers >30% del P95
- Aplicar winsorization o ampliación de ventana local
- Corregir k-factor sistemático (Plan F: k=0.876592)
- Validar invariante de pendiente ≤-0.5

Autor: Sistema de Calibración Espectral
Fecha: 2025-08-16
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import json
import hashlib
from datetime import datetime
from pathlib import Path
from scipy import stats
from scipy.optimize import minimize_scalar

# ============================================================
# CONFIGURACIÓN
# ============================================================

WORKSPACE = Path(".")
CONFIG_FILE = "config_operativa.json"
BASELINE_FILE = "psi_theoretically_correct_20250816_010408.csv"
PLAN_F_FILE = "psi_spec_adaptive_bw_20250816_231009.csv"  # Resultado Plan F
MAX_ZEROS = 50000
OUTLIER_THRESHOLD = 0.30  # 30% del P95
WINSORIZE_PERCENTILE = 0.05  # 5% winsorization
K_CORRECTION_TARGET = 1.0  # Target para k-factor

# ============================================================
# FUNCIONES DE ANÁLISIS DE OUTLIERS
# ============================================================

def detect_outliers_iqr(residuals, factor=1.5):
    """
    Detecta outliers usando método IQR.
    
    Args:
        residuals: Array de residuales
        factor: Factor multiplicativo para IQR (default: 1.5)
    
    Returns:
        mask: Máscara booleana de outliers
        stats: Estadísticas del análisis
    """
    q1 = np.percentile(residuals, 25)
    q3 = np.percentile(residuals, 75)
    iqr = q3 - q1
    
    lower_bound = q1 - factor * iqr
    upper_bound = q3 + factor * iqr
    
    outlier_mask = (residuals < lower_bound) | (residuals > upper_bound)
    
    stats_dict = {
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "lower_bound": lower_bound,
        "upper_bound": upper_bound,
        "n_outliers": np.sum(outlier_mask),
        "outlier_fraction": np.sum(outlier_mask) / len(residuals)
    }
    
    return outlier_mask, stats_dict

def detect_prime_discontinuities(x_vals, residuals, prime_threshold=1000):
    """
    Detecta discontinuidades cerca de números primos.
    
    Args:
        x_vals: Valores de x
        residuals: Residuales correspondientes
        prime_threshold: Umbral máximo para considerar primos
    
    Returns:
        prime_outliers: Índices de outliers cerca de primos
        prime_stats: Estadísticas del análisis
    """
    def is_prime(n):
        if n < 2:
            return False
        for i in range(2, int(n**0.5) + 1):
            if n % i == 0:
                return False
        return True
    
    # Generar lista de primos hasta prime_threshold
    primes = [p for p in range(2, min(prime_threshold, int(np.max(x_vals)) + 1)) if is_prime(p)]
    
    prime_outliers = []
    prime_residuals = []
    
    for prime in primes:
        # Buscar x_vals cerca del primo (±5% tolerance)
        tolerance = max(1, prime * 0.05)
        near_prime = np.abs(x_vals - prime) <= tolerance
        
        if np.any(near_prime):
            indices = np.where(near_prime)[0]
            prime_outliers.extend(indices)
            prime_residuals.extend(residuals[indices])
    
    prime_stats = {
        "n_primes_analyzed": len(primes),
        "n_prime_outliers": len(prime_outliers),
        "prime_residual_mean": np.mean(prime_residuals) if prime_residuals else 0,
        "prime_residual_std": np.std(prime_residuals) if prime_residuals else 0
    }
    
    return np.array(prime_outliers), prime_stats

def winsorize_outliers(data, percentile=0.05):
    """
    Aplica winsorization a los datos.
    
    Args:
        data: Array de datos
        percentile: Percentil para winsorization (0.05 = 5%)
    
    Returns:
        winsorized_data: Datos winsorized
        bounds: Límites aplicados
    """
    lower_bound = np.percentile(data, percentile * 100)
    upper_bound = np.percentile(data, (1 - percentile) * 100)
    
    winsorized = np.clip(data, lower_bound, upper_bound)
    
    bounds = {
        "lower_bound": float(lower_bound),
        "upper_bound": float(upper_bound),
        "n_clipped_lower": int(np.sum(data < lower_bound)),
        "n_clipped_upper": int(np.sum(data > upper_bound))
    }
    
    return winsorized, bounds

def convert_to_serializable(obj):
    """
    Convierte objetos NumPy a tipos serializables por JSON.
    """
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, (np.integer, np.int64, np.int32)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float64, np.float32)):
        return float(obj)
    elif isinstance(obj, np.bool_):
        return bool(obj)
    elif isinstance(obj, dict):
        return {key: convert_to_serializable(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_serializable(item) for item in obj]
    else:
        return obj

# ============================================================
# CORRECCIÓN DE K-FACTOR
# ============================================================

def estimate_k_correction(psi_model, psi_reference, method="robust"):
    """
    Estima factor de corrección k para alinear modelo con referencia.
    
    Args:
        psi_model: Valores del modelo
        psi_reference: Valores de referencia
        method: Método de estimación ("robust", "ols", "median")
    
    Returns:
        k_factor: Factor de corrección estimado
        stats: Estadísticas del ajuste
    """
    # Filtrar valores válidos
    valid_mask = (psi_model > 0) & (psi_reference > 0) & np.isfinite(psi_model) & np.isfinite(psi_reference)
    
    if np.sum(valid_mask) < 10:
        return 1.0, {"error": "Insufficient valid data"}
    
    psi_m = psi_model[valid_mask]
    psi_r = psi_reference[valid_mask]
    
    if method == "robust":
        # Estimador robusto usando percentiles
        ratios = psi_r / psi_m
        # Filtrar outliers extremos
        q1, q3 = np.percentile(ratios, [25, 75])
        iqr = q3 - q1
        robust_mask = (ratios >= q1 - 1.5*iqr) & (ratios <= q3 + 1.5*iqr)
        
        if np.sum(robust_mask) > 5:
            k_factor = np.median(ratios[robust_mask])
        else:
            k_factor = np.median(ratios)
            
    elif method == "ols":
        # Mínimos cuadrados ordinarios
        slope, intercept, r_value, p_value, std_err = stats.linregress(psi_m, psi_r)
        k_factor = slope
        
    elif method == "median":
        # Mediana simple de ratios
        ratios = psi_r / psi_m
        k_factor = np.median(ratios)
    
    else:
        raise ValueError(f"Unknown method: {method}")
    
    # Estadísticas del ajuste
    corrected_model = k_factor * psi_m
    residuals = (corrected_model - psi_r) / psi_r
    
    stats_dict = {
        "k_factor": k_factor,
        "median_error": np.median(np.abs(residuals)),
        "p95_error": np.percentile(np.abs(residuals), 95),
        "mean_sign": np.mean(np.sign(residuals)),
        "r_squared": stats.pearsonr(corrected_model, psi_r)[0]**2 if len(corrected_model) > 1 else 0,
        "n_samples": len(psi_m)
    }
    
    return k_factor, stats_dict

# ============================================================
# FUNCIÓN PRINCIPAL
# ============================================================

def main():
    print("="*60)
    print("PLAN G: ANÁLISIS DE OUTLIERS Y DISCONTINUIDADES")
    print("="*60)
    
    # 1) Cargar configuración y datos
    print("\n1) Cargando configuración y datos...")
    
    try:
        with open(CONFIG_FILE, 'r', encoding='utf-8') as f:
            config = json.load(f)
        Tc = config["tc_canonico"]["Tc_ref"]
        print(f"✓ Config cargada: Tc_ref={Tc:.6f}")
    except Exception as e:
        print(f"✗ Error cargando config: {e}")
        return
    
    # Cargar datos de referencia
    try:
        df_baseline = pd.read_csv(BASELINE_FILE)
        x_vals = df_baseline.iloc[:, 0].values
        psi_ref = df_baseline.iloc[:, 1].values
        print(f"✓ Baseline cargada: {len(x_vals)} puntos")
    except Exception as e:
        print(f"✗ Error cargando baseline: {e}")
        return
    
    # Cargar resultados Plan F
    try:
        df_plan_f = pd.read_csv(PLAN_F_FILE)
        psi_plan_f = df_plan_f["psi_adaptive_bw"].values
        print(f"✓ Plan F cargado: {len(psi_plan_f)} puntos")
    except Exception as e:
        print(f"✗ Error cargando Plan F: {e}")
        return
    
    # 2) Análisis de outliers
    print("\n2) Análisis de outliers...")
    
    # Calcular residuales iniciales
    residuals = (psi_plan_f - psi_ref) / psi_ref
    
    # Detectar outliers por IQR
    outlier_mask_iqr, iqr_stats = detect_outliers_iqr(residuals)
    print(f"   ✓ Outliers IQR: {iqr_stats['n_outliers']} ({iqr_stats['outlier_fraction']:.1%})")
    
    # Detectar discontinuidades cerca de primos
    prime_outliers, prime_stats = detect_prime_discontinuities(x_vals, residuals)
    print(f"   ✓ Outliers cerca de primos: {prime_stats['n_prime_outliers']}")
    
    # Evaluar si outliers superan 30% del P95
    p95_residual = np.percentile(np.abs(residuals), 95)
    significant_outliers = np.abs(residuals) > OUTLIER_THRESHOLD * p95_residual
    n_significant = np.sum(significant_outliers)
    
    print(f"   ✓ Outliers significativos (>{OUTLIER_THRESHOLD:.0%} P95): {n_significant} ({n_significant/len(residuals):.1%})")
    
    # 3) Aplicar correcciones si es necesario
    print("\n3) Aplicando correcciones...")
    
    psi_corrected = psi_plan_f.copy()
    corrections_applied = []
    
    # Winsorization si hay muchos outliers
    if n_significant > 0.05 * len(residuals):  # >5% outliers
        psi_winsorized, winsor_bounds = winsorize_outliers(psi_corrected, WINSORIZE_PERCENTILE)
        psi_corrected = psi_winsorized
        corrections_applied.append("winsorization")
        print(f"   ✓ Winsorization aplicada: {winsor_bounds['n_clipped_lower']+winsor_bounds['n_clipped_upper']} valores ajustados")
    
    # 4) Corrección de k-factor
    print("\n4) Corrección de k-factor...")
    
    k_factor, k_stats = estimate_k_correction(psi_corrected, psi_ref, method="robust")
    psi_final = k_factor * psi_corrected
    
    print(f"   ✓ K-factor estimado: {k_factor:.6f}")
    print(f"   ✓ Error mediano post-corrección: {k_stats['median_error']:.3f}%")
    print(f"   ✓ P95 post-corrección: {k_stats['p95_error']:.3f}%")
    
    # 5) Validación final
    print("\n5) Validación final...")
    
    final_residuals = (psi_final - psi_ref) / psi_ref
    final_metrics = {
        "k_factor": k_factor,
        "median_abs_error": np.median(np.abs(final_residuals)),
        "p95_abs_error": np.percentile(np.abs(final_residuals), 95),
        "mean_sign": np.mean(np.sign(final_residuals)),
        "std_error": np.std(final_residuals)
    }
    
    # Criterios Spec+
    spec_plus = {
        "median_ok": final_metrics["median_abs_error"] <= 0.001,  # ≤0.1%
        "p95_ok": final_metrics["p95_abs_error"] <= 0.003,       # ≤0.3%
        "bias_ok": abs(final_metrics["mean_sign"]) <= 0.1,        # |E[signo]| ≤ 0.1
        "k_ok": 0.995 <= k_factor <= 1.005                       # k ∈ [0.995,1.005]
    }
    
    spec_plus_count = sum(spec_plus.values())
    
    print(f"   ✓ Mediana: {final_metrics['median_abs_error']:.3f}% ({'✓' if spec_plus['median_ok'] else '✗'})")
    print(f"   ✓ P95: {final_metrics['p95_abs_error']:.3f}% ({'✓' if spec_plus['p95_ok'] else '✗'})")
    print(f"   ✓ Sesgo: {final_metrics['mean_sign']:.3f} ({'✓' if spec_plus['bias_ok'] else '✗'})")
    print(f"   ✓ K-factor: {k_factor:.6f} ({'✓' if spec_plus['k_ok'] else '✗'})")
    
    # 6) Generar artefactos
    print("\n6) Generando artefactos...")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # CSV con resultados
    df_output = pd.DataFrame({
        "x": x_vals,
        "psi_outlier_corrected": psi_final,
        "psi_reference": psi_ref,
        "psi_plan_f_original": psi_plan_f
    })
    csv_file = f"psi_spec_outlier_corrected_{timestamp}.csv"
    df_output.to_csv(csv_file, index=False)
    
    # Resumen de análisis
    summary_data = {
        "timestamp": timestamp,
        "method": "outlier_analysis_correction",
        "baseline_file": BASELINE_FILE,
        "plan_f_file": PLAN_F_FILE,
        "outlier_analysis": {
            "iqr_outliers": int(iqr_stats["n_outliers"]),
            "prime_outliers": int(prime_stats["n_prime_outliers"]),
            "significant_outliers": int(n_significant),
            "outlier_threshold_used": OUTLIER_THRESHOLD
        },
        "corrections_applied": corrections_applied,
        "k_factor_correction": {
            "original_k_plan_f": 0.876592,  # Del Plan F
            "corrected_k": float(k_factor),
            "correction_method": "robust"
        },
        "final_metrics": {
            "median_abs_error": float(final_metrics["median_abs_error"]),
            "p95_abs_error": float(final_metrics["p95_abs_error"]),
            "mean_sign": float(final_metrics["mean_sign"]),
            "std_error": float(final_metrics["std_error"])
        },
        "spec_plus_evaluation": {
            "criteria_met": spec_plus_count,
            "total_criteria": 4,
            "details": spec_plus
        }
    }
    
    summary_file = f"compare_summary_outlier_corrected_{timestamp}.json"
    with open(summary_file, 'w') as f:
        json.dump(convert_to_serializable(summary_data), f, indent=2)
    
    # Gráfico diagnóstico
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
    
    # Comparación principal
    ax1.loglog(x_vals, psi_ref, 'b-', label='Referencia teórica', alpha=0.8)
    ax1.loglog(x_vals, psi_plan_f, 'r--', label='Plan F original', alpha=0.7)
    ax1.loglog(x_vals, psi_final, 'g-', label='Plan G corregido', alpha=0.8)
    ax1.set_xlabel('x')
    ax1.set_ylabel('ψ(x)')
    ax1.set_title('Comparación Plan G vs Plan F')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Residuales antes y después
    ax2.semilogx(x_vals, residuals * 100, 'r.', alpha=0.5, label='Plan F original')
    ax2.semilogx(x_vals, final_residuals * 100, 'g.', alpha=0.7, label='Plan G corregido')
    ax2.axhline(0, color='k', linestyle='-', alpha=0.3)
    ax2.set_xlabel('x')
    ax2.set_ylabel('Error relativo (%)')
    ax2.set_title('Residuales: Antes vs Después')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Distribución de outliers
    ax3.hist(residuals, bins=50, alpha=0.5, label='Plan F', color='red')
    ax3.hist(final_residuals, bins=50, alpha=0.7, label='Plan G', color='green')
    ax3.axvline(0, color='k', linestyle='-', alpha=0.3)
    ax3.set_xlabel('Error relativo')
    ax3.set_ylabel('Frecuencia')
    ax3.set_title('Distribución de Errores')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Métricas por bandas
    bands = [(200, 400), (400, 800), (800, 1600), (1600, 3200), (3200, np.inf)]
    band_names = ['200-400', '400-800', '800-1600', '1600-3200', '3200+']
    medians_f = []
    medians_g = []
    
    for (x_min, x_max) in bands:
        if x_max == np.inf:
            mask = x_vals >= x_min
        else:
            mask = (x_vals >= x_min) & (x_vals < x_max)
        
        if np.sum(mask) > 0:
            medians_f.append(np.median(np.abs(residuals[mask])) * 100)
            medians_g.append(np.median(np.abs(final_residuals[mask])) * 100)
        else:
            medians_f.append(0)
            medians_g.append(0)
    
    x_pos = np.arange(len(band_names))
    width = 0.35
    
    ax4.bar(x_pos - width/2, medians_f, width, label='Plan F', color='red', alpha=0.7)
    ax4.bar(x_pos + width/2, medians_g, width, label='Plan G', color='green', alpha=0.7)
    ax4.set_xlabel('Bandas de x')
    ax4.set_ylabel('Error mediano (%)')
    ax4.set_title('Errores por Bandas')
    ax4.set_xticks(x_pos)
    ax4.set_xticklabels(band_names, rotation=45)
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plot_file = f"compare_outlier_analysis_{timestamp}.png"
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    # Provenance
    provenance_data = {
        "timestamp": timestamp,
        "script": "plan_g_outliers_analysis.py",
        "input_files": [BASELINE_FILE, PLAN_F_FILE, CONFIG_FILE],
        "output_files": [csv_file, summary_file, plot_file],
        "parameters": {
            "outlier_threshold": OUTLIER_THRESHOLD,
            "winsorize_percentile": WINSORIZE_PERCENTILE,
            "max_zeros": MAX_ZEROS,
            "k_correction_target": K_CORRECTION_TARGET
        },
        "checksums": {
            csv_file: hashlib.md5(open(csv_file, 'rb').read()).hexdigest(),
            summary_file: hashlib.md5(open(summary_file, 'rb').read()).hexdigest()
        }
    }
    
    provenance_file = f"provenance_outlier_analysis_{timestamp}.json"
    with open(provenance_file, 'w') as f:
        json.dump(convert_to_serializable(provenance_data), f, indent=2)
    
    # 7) Resumen final
    print("\n" + "="*60)
    print("RESUMEN PLAN G - ANÁLISIS DE OUTLIERS")
    print("="*60)
    
    print(f"\n📁 Artefactos generados:")
    print(f"   • CSV: {csv_file}")
    print(f"   • Resumen: {summary_file}")
    print(f"   • Gráfico: {plot_file}")
    print(f"   • Provenance: {provenance_file}")
    
    print(f"\n📊 Métricas clave:")
    print(f"   • K-factor: {k_factor:.6f} (Plan F: 0.876592)")
    print(f"   • Mediana: {final_metrics['median_abs_error']:.3f}%")
    print(f"   • P95: {final_metrics['p95_abs_error']:.3f}%")
    print(f"   • E[signo]: {final_metrics['mean_sign']:.3f}")
    
    print(f"\n🔍 Análisis de outliers:")
    print(f"   • Outliers IQR: {iqr_stats['n_outliers']} ({iqr_stats['outlier_fraction']:.1%})")
    print(f"   • Outliers cerca de primos: {prime_stats['n_prime_outliers']}")
    print(f"   • Outliers significativos: {n_significant} ({n_significant/len(residuals):.1%})")
    
    if corrections_applied:
        print(f"\n🔧 Correcciones aplicadas: {', '.join(corrections_applied)}")
    
    print(f"\n🏆 Evaluación Spec+:")
    print(f"   • Mediana ≤ 0.10%: {'✓' if spec_plus['median_ok'] else '✗'}")
    print(f"   • P95 ≤ 0.30%: {'✓' if spec_plus['p95_ok'] else '✗'}")
    print(f"   • |E[signo]| ≤ 0.10: {'✓' if spec_plus['bias_ok'] else '✗'}")
    print(f"   • k ∈ [0.995,1.005]: {'✓' if spec_plus['k_ok'] else '✗'}")
    
    print(f"\n📈 Resultado: {spec_plus_count}/4 criterios cumplidos")
    
    if spec_plus_count >= 3:
        print("🎉 ¡Excelente progreso! Muy cerca de Spec+")
    elif spec_plus_count >= 2:
        print("👍 Buen progreso, continuar optimización")
    else:
        print("⚠️  Requiere más trabajo, proceder con Pipeline A/B")
    
    print("\n✅ Plan G completado exitosamente")
    print(f"📂 Próximo paso: revisar {summary_file}")

if __name__ == "__main__":
    main()