#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pipeline A/B Testing - Comparación Sistemática de Enfoques
=========================================================

Comparación rigurosa de tres enfoques principales:
(i) Fejér puro corregido (línea base teórica)
(ii) Híbrido low-x (Plan E optimizado)
(iii) Híbrido + BW adaptativo (Plan F + correcciones)

Objetivo:
- Métricas por bandas y globales
- Análisis estadístico robusto
- Identificación del mejor enfoque
- Recomendaciones para optimización final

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
import seaborn as sns

# ============================================================
# CONFIGURACIÓN
# ============================================================

WORKSPACE = Path(".")
CONFIG_FILE = "config_operativa.json"
BASELINE_FILE = "psi_theoretically_correct_20250816_010408.csv"
MAX_ZEROS = 50000

# Archivos de los diferentes enfoques
APPROACHES = {
    "fejer_pure": {
        "name": "Fejér Puro Corregido",
        "file": "psi_theoretically_correct_20250816_010408.csv",
        "description": "Kernel Fejér con correcciones teóricas fundamentales"
    },
    "hybrid_lowx": {
        "name": "Híbrido Low-X",
        "file": "psi_spec_hybrid_20250816_225734.csv",
        "description": "Transición Fejér→Jackson para x<800"
    },
    "adaptive_bw": {
        "name": "Híbrido + BW Adaptativo",
        "file": "psi_spec_adaptive_bw_20250816_231009.csv",
        "description": "Híbrido + bandwidth adaptativo β=0.45"
    }
}

# Bandas de análisis
BANDS = [
    (200, 400, "200-400"),
    (400, 800, "400-800"),
    (800, 1600, "800-1600"),
    (1600, 3200, "1600-3200"),
    (3200, np.inf, "3200+")
]

# ============================================================
# FUNCIONES DE ANÁLISIS
# ============================================================

def load_approach_data(approach_key, approaches_dict):
    """
    Carga datos de un enfoque específico.
    
    Args:
        approach_key: Clave del enfoque
        approaches_dict: Diccionario de enfoques
    
    Returns:
        data: DataFrame con los datos, o None si falla
    """
    try:
        file_path = approaches_dict[approach_key]["file"]
        df = pd.read_csv(file_path)
        return df
    except Exception as e:
        print(f"⚠️  Error cargando {approach_key}: {e}")
        return None

def calculate_band_metrics(x_vals, residuals, bands):
    """
    Calcula métricas por bandas de x.
    
    Args:
        x_vals: Valores de x
        residuals: Residuales correspondientes
        bands: Lista de tuplas (x_min, x_max, name)
    
    Returns:
        band_metrics: Diccionario con métricas por banda
    """
    band_metrics = {}
    
    for x_min, x_max, band_name in bands:
        if x_max == np.inf:
            mask = x_vals >= x_min
        else:
            mask = (x_vals >= x_min) & (x_vals < x_max)
        
        if np.sum(mask) > 0:
            band_residuals = residuals[mask]
            
            metrics = {
                "n_samples": int(np.sum(mask)),
                "median_abs": float(np.median(np.abs(band_residuals))),
                "p95_abs": float(np.percentile(np.abs(band_residuals), 95)),
                "mean_sign": float(np.mean(np.sign(band_residuals))),
                "std_error": float(np.std(band_residuals)),
                "max_abs": float(np.max(np.abs(band_residuals))),
                "q75_abs": float(np.percentile(np.abs(band_residuals), 75))
            }
        else:
            metrics = {
                "n_samples": 0,
                "median_abs": 0.0,
                "p95_abs": 0.0,
                "mean_sign": 0.0,
                "std_error": 0.0,
                "max_abs": 0.0,
                "q75_abs": 0.0
            }
        
        band_metrics[band_name] = metrics
    
    return band_metrics

def estimate_k_factor_robust(psi_model, psi_reference):
    """
    Estima k-factor usando método robusto.
    
    Args:
        psi_model: Valores del modelo
        psi_reference: Valores de referencia
    
    Returns:
        k_factor: Factor estimado
        stats: Estadísticas del ajuste
    """
    # Filtrar valores válidos
    valid_mask = (psi_model > 0) & (psi_reference > 0) & np.isfinite(psi_model) & np.isfinite(psi_reference)
    
    if np.sum(valid_mask) < 10:
        return 1.0, {"error": "Insufficient valid data"}
    
    psi_m = psi_model[valid_mask]
    psi_r = psi_reference[valid_mask]
    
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
    
    # Estadísticas del ajuste
    corrected_model = k_factor * psi_m
    residuals = (corrected_model - psi_r) / psi_r
    
    stats_dict = {
        "k_factor": float(k_factor),
        "median_error": float(np.median(np.abs(residuals))),
        "p95_error": float(np.percentile(np.abs(residuals), 95)),
        "mean_sign": float(np.mean(np.sign(residuals))),
        "r_squared": float(stats.pearsonr(corrected_model, psi_r)[0]**2) if len(corrected_model) > 1 else 0.0,
        "n_samples": int(len(psi_m)),
        "n_robust_samples": int(np.sum(robust_mask))
    }
    
    return k_factor, stats_dict

def evaluate_spec_plus_criteria(k_factor, median_error, p95_error, mean_sign):
    """
    Evalúa criterios Spec+.
    
    Args:
        k_factor: Factor k
        median_error: Error mediano
        p95_error: Error P95
        mean_sign: Sesgo promedio
    
    Returns:
        criteria: Diccionario con evaluación
        score: Puntuación total
    """
    criteria = {
        "median_ok": median_error <= 0.001,  # ≤0.1%
        "p95_ok": p95_error <= 0.003,       # ≤0.3%
        "bias_ok": abs(mean_sign) <= 0.1,    # |E[signo]| ≤ 0.1
        "k_ok": 0.995 <= k_factor <= 1.005   # k ∈ [0.995,1.005]
    }
    
    score = sum(criteria.values())
    
    return criteria, score

def perform_statistical_tests(residuals_dict):
    """
    Realiza tests estadísticos entre enfoques.
    
    Args:
        residuals_dict: Diccionario con residuales por enfoque
    
    Returns:
        test_results: Resultados de tests estadísticos
    """
    approaches = list(residuals_dict.keys())
    test_results = {}
    
    # Tests pareados
    for i, approach1 in enumerate(approaches):
        for j, approach2 in enumerate(approaches[i+1:], i+1):
            res1 = residuals_dict[approach1]
            res2 = residuals_dict[approach2]
            
            # Test de Wilcoxon (no paramétrico)
            try:
                stat, p_value = stats.wilcoxon(np.abs(res1), np.abs(res2))
                test_results[f"{approach1}_vs_{approach2}"] = {
                    "test": "wilcoxon",
                    "statistic": float(stat),
                    "p_value": float(p_value),
                    "significant": p_value < 0.05
                }
            except Exception as e:
                test_results[f"{approach1}_vs_{approach2}"] = {
                    "test": "wilcoxon",
                    "error": str(e)
                }
    
    return test_results

def convert_to_serializable(obj):
    """
    Convierte objetos NumPy a tipos serializables por JSON.
    """
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, (np.integer, np.int64, np.int32, np.int16, np.int8)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float64, np.float32, np.float16)):
        return float(obj)
    elif isinstance(obj, np.bool_):
        return bool(obj)
    elif isinstance(obj, dict):
        return {key: convert_to_serializable(value) for key, value in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [convert_to_serializable(item) for item in obj]
    elif hasattr(obj, 'item'):  # Para escalares NumPy
        return obj.item()
    else:
        return obj

# ============================================================
# FUNCIÓN PRINCIPAL
# ============================================================

def main():
    print("="*70)
    print("PIPELINE A/B TESTING - COMPARACIÓN SISTEMÁTICA")
    print("="*70)
    
    # 1) Cargar configuración y datos de referencia
    print("\n1) Cargando configuración y datos de referencia...")
    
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
    
    # 2) Cargar datos de todos los enfoques
    print("\n2) Cargando datos de enfoques...")
    
    approach_data = {}
    approach_results = {}
    
    for key, info in APPROACHES.items():
        print(f"   Cargando {info['name']}...")
        df = load_approach_data(key, APPROACHES)
        
        if df is not None:
            # Determinar columna de datos
            if key == "fejer_pure":
                psi_col = "psi_corrected" if "psi_corrected" in df.columns else df.columns[1]
            elif key == "hybrid_lowx":
                psi_col = "psi_hybrid_lowx" if "psi_hybrid_lowx" in df.columns else df.columns[1]
            elif key == "adaptive_bw":
                psi_col = "psi_adaptive_bw" if "psi_adaptive_bw" in df.columns else df.columns[1]
            else:
                psi_col = df.columns[1]
            
            psi_model = df[psi_col].values
            approach_data[key] = psi_model
            print(f"   ✓ {info['name']}: {len(psi_model)} puntos")
        else:
            print(f"   ✗ {info['name']}: No disponible")
    
    if len(approach_data) == 0:
        print("✗ No se pudieron cargar datos de ningún enfoque")
        return
    
    # 3) Análisis por enfoque
    print("\n3) Análisis por enfoque...")
    
    residuals_dict = {}
    
    for key, psi_model in approach_data.items():
        print(f"\n   Analizando {APPROACHES[key]['name']}...")
        
        # Estimar k-factor
        k_factor, k_stats = estimate_k_factor_robust(psi_model, psi_ref)
        
        # Aplicar corrección
        psi_corrected = k_factor * psi_model
        residuals = (psi_corrected - psi_ref) / psi_ref
        residuals_dict[key] = residuals
        
        # Métricas globales
        global_metrics = {
            "median_abs": float(np.median(np.abs(residuals))),
            "p95_abs": float(np.percentile(np.abs(residuals), 95)),
            "mean_sign": float(np.mean(np.sign(residuals))),
            "std_error": float(np.std(residuals))
        }
        
        # Métricas por bandas
        band_metrics = calculate_band_metrics(x_vals, residuals, BANDS)
        
        # Evaluación Spec+
        spec_criteria, spec_score = evaluate_spec_plus_criteria(
            k_factor, global_metrics["median_abs"], 
            global_metrics["p95_abs"], global_metrics["mean_sign"]
        )
        
        # Almacenar resultados
        approach_results[key] = {
            "name": APPROACHES[key]["name"],
            "description": APPROACHES[key]["description"],
            "k_factor": k_factor,
            "k_stats": k_stats,
            "global_metrics": global_metrics,
            "band_metrics": band_metrics,
            "spec_criteria": spec_criteria,
            "spec_score": spec_score
        }
        
        print(f"     K-factor: {k_factor:.6f}")
        print(f"     Mediana: {global_metrics['median_abs']:.3f}%")
        print(f"     P95: {global_metrics['p95_abs']:.3f}%")
        print(f"     Spec+: {spec_score}/4")
    
    # 4) Tests estadísticos
    print("\n4) Tests estadísticos...")
    
    statistical_tests = perform_statistical_tests(residuals_dict)
    
    for test_name, result in statistical_tests.items():
        if "error" not in result:
            significance = "✓" if result["significant"] else "✗"
            print(f"   {test_name}: p={result['p_value']:.4f} {significance}")
    
    # 5) Ranking y recomendaciones
    print("\n5) Ranking y recomendaciones...")
    
    # Ordenar por puntuación Spec+, luego por error mediano
    ranking = sorted(approach_results.items(), 
                    key=lambda x: (x[1]["spec_score"], -x[1]["global_metrics"]["median_abs"]), 
                    reverse=True)
    
    print("\n   🏆 RANKING:")
    for i, (key, result) in enumerate(ranking, 1):
        print(f"   {i}. {result['name']}")
        print(f"      Spec+: {result['spec_score']}/4")
        print(f"      Mediana: {result['global_metrics']['median_abs']:.3f}%")
        print(f"      K-factor: {result['k_factor']:.6f}")
    
    # 6) Generar artefactos
    print("\n6) Generando artefactos...")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Resumen completo
    summary_data = {
        "timestamp": timestamp,
        "method": "ab_testing_pipeline",
        "baseline_file": BASELINE_FILE,
        "approaches_analyzed": len(approach_data),
        "total_samples": len(x_vals),
        "bands_analyzed": len(BANDS),
        "results_by_approach": approach_results,
        "statistical_tests": statistical_tests,
        "ranking": [(key, result["name"], result["spec_score"]) for key, result in ranking],
        "best_approach": {
            "key": ranking[0][0],
            "name": ranking[0][1]["name"],
            "spec_score": ranking[0][1]["spec_score"],
            "k_factor": ranking[0][1]["k_factor"],
            "median_error": ranking[0][1]["global_metrics"]["median_abs"]
        }
    }
    
    summary_file = f"ab_testing_summary_{timestamp}.json"
    with open(summary_file, 'w') as f:
        json.dump(convert_to_serializable(summary_data), f, indent=2)
    
    # CSV comparativo
    comparison_data = []
    for key, psi_model in approach_data.items():
        k_factor = approach_results[key]["k_factor"]
        psi_corrected = k_factor * psi_model
        
        for i, (x, psi_ref_val, psi_corr_val) in enumerate(zip(x_vals, psi_ref, psi_corrected)):
            comparison_data.append({
                "x": x,
                "psi_reference": psi_ref_val,
                "approach": key,
                "approach_name": APPROACHES[key]["name"],
                "psi_corrected": psi_corr_val,
                "residual": (psi_corr_val - psi_ref_val) / psi_ref_val
            })
    
    df_comparison = pd.DataFrame(comparison_data)
    csv_file = f"ab_testing_comparison_{timestamp}.csv"
    df_comparison.to_csv(csv_file, index=False)
    
    # Gráficos comparativos
    fig = plt.figure(figsize=(20, 15))
    
    # Layout: 3x3 grid
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
    
    # 1) Comparación principal (log-log)
    ax1 = fig.add_subplot(gs[0, :])
    ax1.loglog(x_vals, psi_ref, 'k-', linewidth=2, label='Referencia teórica', alpha=0.8)
    
    colors = ['red', 'blue', 'green', 'orange', 'purple']
    for i, (key, psi_model) in enumerate(approach_data.items()):
        k_factor = approach_results[key]["k_factor"]
        psi_corrected = k_factor * psi_model
        ax1.loglog(x_vals, psi_corrected, '--', color=colors[i % len(colors)], 
                  label=f"{APPROACHES[key]['name']} (k={k_factor:.3f})", alpha=0.7)
    
    ax1.set_xlabel('x')
    ax1.set_ylabel('ψ(x)')
    ax1.set_title('Comparación A/B: Todos los Enfoques')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2) Residuales por enfoque
    ax2 = fig.add_subplot(gs[1, 0])
    for i, (key, residuals) in enumerate(residuals_dict.items()):
        ax2.semilogx(x_vals, residuals * 100, '.', color=colors[i % len(colors)], 
                    alpha=0.6, label=APPROACHES[key]['name'])
    ax2.axhline(0, color='k', linestyle='-', alpha=0.3)
    ax2.set_xlabel('x')
    ax2.set_ylabel('Error relativo (%)')
    ax2.set_title('Residuales por Enfoque')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3) Distribución de errores
    ax3 = fig.add_subplot(gs[1, 1])
    for i, (key, residuals) in enumerate(residuals_dict.items()):
        ax3.hist(residuals * 100, bins=30, alpha=0.5, color=colors[i % len(colors)], 
                label=APPROACHES[key]['name'])
    ax3.set_xlabel('Error relativo (%)')
    ax3.set_ylabel('Frecuencia')
    ax3.set_title('Distribución de Errores')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4) Métricas Spec+ por enfoque
    ax4 = fig.add_subplot(gs[1, 2])
    approach_names = [APPROACHES[key]['name'] for key in approach_data.keys()]
    spec_scores = [approach_results[key]['spec_score'] for key in approach_data.keys()]
    
    bars = ax4.bar(range(len(approach_names)), spec_scores, 
                   color=[colors[i % len(colors)] for i in range(len(approach_names))])
    ax4.set_xlabel('Enfoque')
    ax4.set_ylabel('Criterios Spec+ cumplidos')
    ax4.set_title('Puntuación Spec+')
    ax4.set_xticks(range(len(approach_names)))
    ax4.set_xticklabels([name.split()[0] for name in approach_names], rotation=45)
    ax4.set_ylim(0, 4)
    ax4.grid(True, alpha=0.3)
    
    # Añadir valores en las barras
    for bar, score in zip(bars, spec_scores):
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height + 0.05,
                f'{score}/4', ha='center', va='bottom')
    
    # 5-7) Métricas por bandas
    band_metrics_plots = [gs[2, 0], gs[2, 1], gs[2, 2]]
    metrics_to_plot = ['median_abs', 'p95_abs', 'mean_sign']
    metric_titles = ['Error Mediano por Banda', 'Error P95 por Banda', 'Sesgo por Banda']
    
    for plot_idx, (subplot_pos, metric, title) in enumerate(zip(band_metrics_plots, metrics_to_plot, metric_titles)):
        ax = fig.add_subplot(subplot_pos)
        
        band_names = [band[2] for band in BANDS]
        x_pos = np.arange(len(band_names))
        width = 0.8 / len(approach_data)
        
        for i, (key, result) in enumerate(approach_results.items()):
            values = [result['band_metrics'][band_name][metric] for band_name in band_names]
            if metric in ['median_abs', 'p95_abs']:
                values = [v * 100 for v in values]  # Convertir a porcentaje
            
            ax.bar(x_pos + i * width, values, width, 
                  label=APPROACHES[key]['name'], color=colors[i % len(colors)], alpha=0.7)
        
        ax.set_xlabel('Bandas de x')
        ax.set_ylabel('Error (%)' if metric in ['median_abs', 'p95_abs'] else 'Sesgo')
        ax.set_title(title)
        ax.set_xticks(x_pos + width * (len(approach_data) - 1) / 2)
        ax.set_xticklabels(band_names, rotation=45)
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.suptitle('Pipeline A/B Testing - Análisis Comparativo Completo', fontsize=16, y=0.98)
    
    plot_file = f"ab_testing_analysis_{timestamp}.png"
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    # Provenance
    provenance_data = {
        "timestamp": timestamp,
        "script": "pipeline_ab_testing.py",
        "input_files": [BASELINE_FILE] + [info["file"] for info in APPROACHES.values()],
        "output_files": [summary_file, csv_file, plot_file],
        "approaches_tested": list(APPROACHES.keys()),
        "parameters": {
            "max_zeros": MAX_ZEROS,
            "bands_analyzed": len(BANDS),
            "statistical_tests": list(statistical_tests.keys())
        },
        "checksums": {
            summary_file: hashlib.md5(open(summary_file, 'rb').read()).hexdigest(),
            csv_file: hashlib.md5(open(csv_file, 'rb').read()).hexdigest()
        }
    }
    
    provenance_file = f"provenance_ab_testing_{timestamp}.json"
    with open(provenance_file, 'w') as f:
        json.dump(convert_to_serializable(provenance_data), f, indent=2)
    
    # 7) Resumen final
    print("\n" + "="*70)
    print("RESUMEN PIPELINE A/B TESTING")
    print("="*70)
    
    print(f"\n📁 Artefactos generados:")
    print(f"   • Resumen: {summary_file}")
    print(f"   • CSV comparativo: {csv_file}")
    print(f"   • Gráfico: {plot_file}")
    print(f"   • Provenance: {provenance_file}")
    
    print(f"\n🏆 GANADOR: {ranking[0][1]['name']}")
    best = ranking[0][1]
    print(f"   • Spec+: {best['spec_score']}/4 criterios")
    print(f"   • K-factor: {best['k_factor']:.6f}")
    print(f"   • Error mediano: {best['global_metrics']['median_abs']:.3f}%")
    print(f"   • Error P95: {best['global_metrics']['p95_abs']:.3f}%")
    
    print(f"\n📊 Comparación completa:")
    for i, (key, result) in enumerate(ranking, 1):
        status = "🥇" if i == 1 else "🥈" if i == 2 else "🥉" if i == 3 else "📍"
        print(f"   {status} {result['name']}: {result['spec_score']}/4 Spec+, {result['global_metrics']['median_abs']:.3f}% mediana")
    
    print(f"\n🔬 Tests estadísticos:")
    significant_tests = [name for name, result in statistical_tests.items() 
                        if "error" not in result and result["significant"]]
    print(f"   • Diferencias significativas: {len(significant_tests)}/{len(statistical_tests)}")
    
    if best['spec_score'] >= 3:
        print("\n🎉 ¡Excelente! El mejor enfoque está muy cerca de Spec+")
        print("💡 Recomendación: Optimización fina del enfoque ganador")
    elif best['spec_score'] >= 2:
        print("\n👍 Buen progreso con el mejor enfoque")
        print("💡 Recomendación: Análisis detallado de criterios fallidos")
    else:
        print("\n⚠️  Todos los enfoques requieren más trabajo")
        print("💡 Recomendación: Revisión fundamental de la metodología")
    
    print("\n✅ Pipeline A/B completado exitosamente")
    print(f"📂 Revisar: {summary_file}")

if __name__ == "__main__":
    main()