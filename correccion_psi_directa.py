#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Corrección Directa y Robusta del Modelo ψ(x)

Enfoque simplificado y directo:
1. Calcular factor k robusto usando mediana de ψ_ref/ψ_spec para x≥200
2. Aplicar corrección directa sin términos complejos
3. Evaluar mejoras con métricas realistas
4. Generar artefactos de trazabilidad

Autor: Sistema de Calibración Riemann
Fecha: 2025-01-16
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import json
import hashlib
from datetime import datetime
from pathlib import Path
from scipy import stats
from scipy.interpolate import interp1d
import warnings
warnings.filterwarnings('ignore')

def calculate_md5(filepath):
    """Calcula MD5 de un archivo"""
    hash_md5 = hashlib.md5()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hash_md5.update(chunk)
    return hash_md5.hexdigest()

def calculate_robust_scale_factor(psi_spec, psi_ref, x_values, x_min=200):
    """Calcula factor de escala robusto usando diferentes métodos"""
    # Filtrar datos para x >= x_min
    mask = x_values >= x_min
    if not mask.any():
        return 1.0, {}
    
    psi_spec_filtered = psi_spec[mask]
    psi_ref_filtered = psi_ref[mask]
    x_filtered = x_values[mask]
    
    # Evitar divisiones por cero
    valid_mask = (psi_spec_filtered > 0) & (psi_ref_filtered > 0)
    if not valid_mask.any():
        return 1.0, {}
    
    ratios = psi_ref_filtered[valid_mask] / psi_spec_filtered[valid_mask]
    
    # Diferentes estimadores
    k_median = np.median(ratios)
    k_mean = np.mean(ratios)
    k_trimmed_mean = stats.trim_mean(ratios, 0.1)  # Elimina 10% extremos
    
    # Estadísticas de robustez
    q25, q75 = np.percentile(ratios, [25, 75])
    iqr = q75 - q25
    
    # Filtro IQR para outliers
    iqr_mask = (ratios >= q25 - 1.5*iqr) & (ratios <= q75 + 1.5*iqr)
    k_median_robust = np.median(ratios[iqr_mask]) if iqr_mask.any() else k_median
    
    # Regresión lineal (mínimos cuadrados)
    slope, intercept, r_value, p_value, std_err = stats.linregress(psi_spec_filtered[valid_mask], psi_ref_filtered[valid_mask])
    k_ls = slope
    
    stats_dict = {
        'k_median': float(k_median),
        'k_mean': float(k_mean),
        'k_trimmed_mean': float(k_trimmed_mean),
        'k_median_robust': float(k_median_robust),
        'k_least_squares': float(k_ls),
        'n_points': int(np.sum(valid_mask)),
        'ratio_std': float(np.std(ratios)),
        'ratio_iqr': float(iqr),
        'ls_r_squared': float(r_value**2),
        'ls_p_value': float(p_value)
    }
    
    # Seleccionar el mejor estimador (mediana robusta por defecto)
    k_selected = k_median_robust
    
    return k_selected, stats_dict

def calculate_residual_metrics(psi_spec, psi_ref, x_values):
    """Calcula métricas de residuales"""
    # Residuales absolutos y relativos
    r_abs = np.abs(psi_spec - psi_ref)
    r_rel = r_abs / np.maximum(1, np.abs(psi_ref))
    
    # Residuales con signo
    r_signed = psi_spec - psi_ref
    r_rel_signed = r_signed / np.maximum(1, np.abs(psi_ref))
    
    # Métricas estadísticas
    metrics = {
        'median_abs': float(np.median(r_abs)),
        'median_rel': float(np.median(r_rel)),
        'mean_abs': float(np.mean(r_abs)),
        'mean_rel': float(np.mean(r_rel)),
        'p95_abs': float(np.percentile(r_abs, 95)),
        'p95_rel': float(np.percentile(r_rel, 95)),
        'max_abs': float(np.max(r_abs)),
        'max_rel': float(np.max(r_rel)),
        'std_rel': float(np.std(r_rel)),
        'iqr_rel': float(np.percentile(r_rel, 75) - np.percentile(r_rel, 25))
    }
    
    # Sesgo (media del signo)
    signs = np.sign(r_signed)
    bias = float(np.mean(signs))
    
    # Convergencia (pendiente de log10(r_rel) vs log10(x))
    log_x = np.log10(x_values)
    log_r_rel = np.log10(r_rel + 1e-10)  # Evitar log(0)
    
    # Regresión lineal para la pendiente
    slope, intercept, r_value, p_value, std_err = stats.linregress(log_x, log_r_rel)
    
    metrics.update({
        'bias': bias,
        'convergence_slope': float(slope),
        'convergence_r2': float(r_value**2),
        'convergence_p_value': float(p_value)
    })
    
    return metrics

def evaluate_go_criteria(metrics, strict=False):
    """Evalúa criterios GO/NO-GO"""
    if strict:
        # Criterios Spec+ más exigentes
        criteria = {
            'median_rel_threshold': 0.001,   # 0.10%
            'p95_rel_threshold': 0.003,      # 0.30%
            'slope_threshold': -0.5,         # ≤ -0.5
            'bias_threshold': 0.10           # ≤ 0.10
        }
        label = 'SPEC+'
    else:
        # Criterios GO estándar
        criteria = {
            'median_rel_threshold': 0.002,   # 0.20%
            'p95_rel_threshold': 0.006,      # 0.60%
            'slope_threshold': -0.3,         # ≤ -0.3
            'bias_threshold': 0.15           # ≤ 0.15
        }
        label = 'GO'
    
    results = {
        'median_rel_pass': bool(metrics['median_rel'] <= criteria['median_rel_threshold']),
        'p95_rel_pass': bool(metrics['p95_rel'] <= criteria['p95_rel_threshold']),
        'slope_pass': bool(metrics['convergence_slope'] <= criteria['slope_threshold']),
        'bias_pass': bool(abs(metrics['bias']) <= criteria['bias_threshold'])
    }
    
    # Decisión global
    all_pass = all(results.values())
    
    return {
        'criteria': criteria,
        'results': results,
        'decision': label if all_pass else f'NO-{label}',
        'passed_tests': sum(results.values()),
        'total_tests': len(results)
    }

def main():
    print("=== CORRECCIÓN DIRECTA Y ROBUSTA DEL MODELO ψ(x) ===")
    print(f"Inicio: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Timestamp para archivos
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    # Cargar configuración operativa
    config_file = "config_operativa.json"
    if Path(config_file).exists():
        with open(config_file, 'r', encoding='utf-8') as f:
            config = json.load(f)
        Tc_ref = config.get('Tc_ref', 9877.78)
    else:
        Tc_ref = 9877.78
        print(f"   ⚠ No se encontró config_operativa.json, usando Tc_ref = {Tc_ref}")
    
    print(f"   Tc_ref = {Tc_ref:.2f}")
    
    # 1. Cargar datos de comparación
    print("\n1. Cargando datos de comparación")
    
    comparison_file = "compare_psi_table_20250816_000240.csv"
    if not Path(comparison_file).exists():
        print(f"ERROR: No se encuentra {comparison_file}")
        return
    
    df = pd.read_csv(comparison_file)
    df_filtered = df[df['x'] >= 200].copy()
    print(f"   Datos cargados: {len(df_filtered)} puntos (x ≥ 200)")
    
    # 2. Calcular factor de escala robusto
    print("\n2. Calculando factor de escala robusto")
    
    k_optimal, k_stats = calculate_robust_scale_factor(
        df_filtered['spec_value'].values,
        df_filtered['psi_x_ref'].values,
        df_filtered['x'].values,
        x_min=200
    )
    
    print(f"   Factor k seleccionado: {k_optimal:.6f}")
    print(f"   Método: mediana robusta (filtro IQR)")
    print(f"   Estadísticas:")
    print(f"     k_median: {k_stats['k_median']:.6f}")
    print(f"     k_mean: {k_stats['k_mean']:.6f}")
    print(f"     k_least_squares: {k_stats['k_least_squares']:.6f}")
    print(f"     R² (LS): {k_stats['ls_r_squared']:.6f}")
    print(f"     Puntos válidos: {k_stats['n_points']}")
    
    # 3. Aplicar corrección
    print("\n3. Aplicando corrección")
    
    psi_spec_corrected = df_filtered['spec_value'] * k_optimal
    
    # Métricas antes de la corrección
    metrics_before = calculate_residual_metrics(
        df_filtered['spec_value'].values,
        df_filtered['psi_x_ref'].values,
        df_filtered['x'].values
    )
    
    # Métricas después de la corrección
    metrics_after = calculate_residual_metrics(
        psi_spec_corrected.values,
        df_filtered['psi_x_ref'].values,
        df_filtered['x'].values
    )
    
    print(f"   Métricas ANTES de la corrección:")
    print(f"     Mediana: {metrics_before['median_rel']*100:.3f}%")
    print(f"     P95: {metrics_before['p95_rel']*100:.3f}%")
    print(f"     Sesgo: {metrics_before['bias']:.6f}")
    print(f"     Pendiente: {metrics_before['convergence_slope']:.6f}")
    
    print(f"   Métricas DESPUÉS de la corrección:")
    print(f"     Mediana: {metrics_after['median_rel']*100:.3f}%")
    print(f"     P95: {metrics_after['p95_rel']*100:.3f}%")
    print(f"     Sesgo: {metrics_after['bias']:.6f}")
    print(f"     Pendiente: {metrics_after['convergence_slope']:.6f}")
    
    # 4. Evaluación de criterios
    print("\n4. Evaluación de criterios")
    
    # Criterios GO estándar
    go_evaluation = evaluate_go_criteria(metrics_after, strict=False)
    print(f"   Criterios GO estándar: {go_evaluation['decision']}")
    print(f"   Tests pasados: {go_evaluation['passed_tests']}/{go_evaluation['total_tests']}")
    
    # Criterios Spec+ exigentes
    spec_evaluation = evaluate_go_criteria(metrics_after, strict=True)
    print(f"   Criterios Spec+ exigentes: {spec_evaluation['decision']}")
    print(f"   Tests pasados: {spec_evaluation['passed_tests']}/{spec_evaluation['total_tests']}")
    
    # 5. Generar datos operativos corregidos
    print("\n5. Generando datos operativos corregidos")
    
    # Cargar datos operativos
    operational_file = "psi_fejer_operativo.csv"
    if not Path(operational_file).exists():
        print(f"ERROR: No se encuentra {operational_file}")
        return
    
    df_op = pd.read_csv(operational_file)
    
    # Aplicar corrección
    df_op['psi_spec_corrected'] = k_optimal * df_op['psi_fejer']
    df_op['scale_factor_k'] = k_optimal
    df_op['correction_timestamp'] = timestamp
    
    # Guardar datos corregidos
    corrected_file = f"psi_fejer_operativo_corrected_direct_{timestamp}.csv"
    df_op.to_csv(corrected_file, index=False)
    print(f"   Datos operativos corregidos: {corrected_file}")
    
    # 6. Generar tabla de comparación corregida
    print("\n6. Generando tabla de comparación corregida")
    
    # Interpolar datos corregidos
    interp_func = interp1d(df_op['x'], df_op['psi_spec_corrected'], 
                          kind='linear', bounds_error=False, fill_value='extrapolate')
    psi_spec_corrected_interp = interp_func(df_filtered['x'])
    
    # Tabla de comparación
    df_comparison = df_filtered.copy()
    df_comparison['spec_value_corrected'] = psi_spec_corrected_interp
    df_comparison['residual_abs_corrected'] = np.abs(psi_spec_corrected_interp - df_filtered['psi_x_ref'])
    df_comparison['residual_rel_corrected'] = df_comparison['residual_abs_corrected'] / np.maximum(1, np.abs(df_filtered['psi_x_ref']))
    df_comparison['residual_signed_corrected'] = psi_spec_corrected_interp - df_filtered['psi_x_ref']
    df_comparison['residual_rel_signed_corrected'] = df_comparison['residual_signed_corrected'] / np.maximum(1, np.abs(df_filtered['psi_x_ref']))
    
    comparison_corrected_file = f"compare_psi_table_corrected_direct_{timestamp}.csv"
    df_comparison.to_csv(comparison_corrected_file, index=False)
    print(f"   Tabla de comparación corregida: {comparison_corrected_file}")
    
    # Métricas finales con datos interpolados
    metrics_final = calculate_residual_metrics(
        psi_spec_corrected_interp,
        df_filtered['psi_x_ref'].values,
        df_filtered['x'].values
    )
    
    go_final = evaluate_go_criteria(metrics_final, strict=False)
    spec_final = evaluate_go_criteria(metrics_final, strict=True)
    
    # 7. Generar resumen completo
    print("\n7. Generando resumen completo")
    
    summary = {
        'timestamp': timestamp,
        'analysis_type': 'direct_robust_psi_correction',
        'Tc_ref': float(Tc_ref),
        'scale_factor_analysis': {
            'k_selected': float(k_optimal),
            'selection_method': 'median_robust_iqr_filter',
            'statistics': k_stats
        },
        'metrics_comparison': {
            'before_correction': metrics_before,
            'after_correction': metrics_after,
            'final_interpolated': metrics_final
        },
        'evaluation_results': {
            'go_standard': go_final,
            'spec_plus_strict': spec_final
        },
        'improvement_summary': {
            'median_rel_improvement_factor': float(metrics_before['median_rel'] / metrics_final['median_rel']),
            'p95_rel_improvement_factor': float(metrics_before['p95_rel'] / metrics_final['p95_rel']),
            'bias_improvement': float(abs(metrics_before['bias']) - abs(metrics_final['bias'])),
            'slope_improvement': float(metrics_final['convergence_slope'] - metrics_before['convergence_slope'])
        },
        'output_files': {
            'corrected_operational': corrected_file,
            'comparison_table': comparison_corrected_file
        },
        'provenance': {
            'input_comparison_file': comparison_file,
            'input_operational_file': operational_file,
            'input_comparison_md5': calculate_md5(comparison_file),
            'input_operational_md5': calculate_md5(operational_file)
        }
    }
    
    summary_file = f"psi_correction_direct_summary_{timestamp}.json"
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"   Resumen completo: {summary_file}")
    
    # 8. Generar gráficos
    print("\n8. Generando gráficos")
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
    
    # Comparación de funciones
    ax1.loglog(df_filtered['x'], df_filtered['psi_x_ref'], 'b-', label='ψ_ref(x)', linewidth=2, alpha=0.8)
    ax1.loglog(df_filtered['x'], df_filtered['spec_value'], 'gray', label='ψ_spec original', linewidth=1, alpha=0.6)
    ax1.loglog(df_filtered['x'], psi_spec_corrected_interp, 'r--', label=f'ψ_spec corregido (k={k_optimal:.4f})', linewidth=2, alpha=0.8)
    ax1.set_xlabel('x')
    ax1.set_ylabel('ψ(x)')
    ax1.set_title('Comparación ψ(x): Original vs Corregido')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Residuales relativos
    ax2.semilogx(df_filtered['x'], df_comparison['residual_rel_corrected'] * 100, 'purple', alpha=0.7, linewidth=1.5)
    ax2.axhline(y=0.20, color='red', linestyle='--', alpha=0.8, label='Umbral GO (0.20%)')
    ax2.axhline(y=0.60, color='orange', linestyle='--', alpha=0.8, label='Umbral GO P95 (0.60%)')
    ax2.axhline(y=0.10, color='green', linestyle=':', alpha=0.8, label='Umbral Spec+ (0.10%)')
    ax2.set_xlabel('x')
    ax2.set_ylabel('Residual Relativo (%)')
    ax2.set_title('Residuales Relativos Corregidos')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Histograma de residuales
    ax3.hist(df_comparison['residual_rel_corrected'] * 100, bins=50, alpha=0.7, color='lightblue', edgecolor='black')
    ax3.axvline(x=metrics_final['median_rel'] * 100, color='red', linestyle='-', linewidth=2, label=f'Mediana ({metrics_final["median_rel"]*100:.3f}%)')
    ax3.axvline(x=metrics_final['p95_rel'] * 100, color='orange', linestyle='-', linewidth=2, label=f'P95 ({metrics_final["p95_rel"]*100:.3f}%)')
    ax3.axvline(x=0.20, color='red', linestyle='--', alpha=0.8, label='Umbral GO (0.20%)')
    ax3.set_xlabel('Residual Relativo (%)')
    ax3.set_ylabel('Frecuencia')
    ax3.set_title('Distribución de Residuales Corregidos')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Comparación de métricas
    metrics_names = ['Mediana (%)', 'P95 (%)', '|Sesgo|', '|Pendiente|']
    before_values = [metrics_before['median_rel']*100, metrics_before['p95_rel']*100, 
                    abs(metrics_before['bias']), abs(metrics_before['convergence_slope'])]
    after_values = [metrics_final['median_rel']*100, metrics_final['p95_rel']*100, 
                   abs(metrics_final['bias']), abs(metrics_final['convergence_slope'])]
    
    x_pos = np.arange(len(metrics_names))
    width = 0.35
    
    ax4.bar(x_pos - width/2, before_values, width, label='Antes', alpha=0.7, color='lightcoral')
    ax4.bar(x_pos + width/2, after_values, width, label='Después', alpha=0.7, color='lightgreen')
    ax4.set_xlabel('Métricas')
    ax4.set_ylabel('Valor')
    ax4.set_title('Comparación de Métricas: Antes vs Después')
    ax4.set_xticks(x_pos)
    ax4.set_xticklabels(metrics_names)
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    ax4.set_yscale('log')
    
    plt.tight_layout()
    
    plot_file = f"psi_correction_direct_{timestamp}.png"
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   Gráfico de corrección: {plot_file}")
    
    # 9. Actualizar configuración operativa
    print("\n9. Actualizando configuración operativa")
    
    if Path(config_file).exists():
        with open(config_file, 'r', encoding='utf-8') as f:
            config = json.load(f)
    else:
        config = {}
    
    # Actualizar con parámetros corregidos
    config['psi'] = {
        'kernel': 'fejer_corrected_direct',
        'scale_factor_k': float(k_optimal),
        'correction_method': 'median_robust_iqr_filter',
        'correction_timestamp': timestamp,
        'metrics': {
            'median_rel_percent': float(metrics_final['median_rel'] * 100),
            'p95_rel_percent': float(metrics_final['p95_rel'] * 100),
            'bias': float(metrics_final['bias']),
            'convergence_slope': float(metrics_final['convergence_slope'])
        },
        'evaluation': {
            'go_standard': go_final['decision'],
            'spec_plus_strict': spec_final['decision']
        },
        'status': 'corrected_direct'
    }
    
    # Actualizar run_lock
    config['run_lock'] = {
        'psi_corrected_direct_md5': calculate_md5(corrected_file),
        'comparison_corrected_md5': calculate_md5(comparison_corrected_file),
        'summary_md5': calculate_md5(summary_file),
        'timestamp': timestamp
    }
    
    with open(config_file, 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    print(f"   Configuración actualizada: {config_file}")
    
    # Resumen final
    print(f"\n=== RESUMEN FINAL DE CORRECCIÓN DIRECTA ===")
    print(f"\n📊 Mejoras Logradas:")
    print(f"   Factor k aplicado: {k_optimal:.6f}")
    print(f"   Mediana: {metrics_before['median_rel']*100:.3f}% → {metrics_final['median_rel']*100:.3f}% (mejora {metrics_before['median_rel']/metrics_final['median_rel']:.1f}x)")
    print(f"   P95: {metrics_before['p95_rel']*100:.3f}% → {metrics_final['p95_rel']*100:.3f}% (mejora {metrics_before['p95_rel']/metrics_final['p95_rel']:.1f}x)")
    print(f"   Sesgo: {metrics_before['bias']:.6f} → {metrics_final['bias']:.6f}")
    print(f"   Pendiente: {metrics_before['convergence_slope']:.6f} → {metrics_final['convergence_slope']:.6f}")
    
    print(f"\n🎯 Evaluación de Criterios:")
    print(f"   GO estándar: {go_final['decision']} ({go_final['passed_tests']}/{go_final['total_tests']} tests)")
    print(f"   Spec+ exigente: {spec_final['decision']} ({spec_final['passed_tests']}/{spec_final['total_tests']} tests)")
    
    print(f"\n📁 Artefactos generados:")
    print(f"   - {corrected_file}")
    print(f"   - {comparison_corrected_file}")
    print(f"   - {summary_file}")
    print(f"   - {plot_file}")
    
    print(f"\nFin: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

if __name__ == "__main__":
    main()