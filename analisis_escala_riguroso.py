#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Análisis Riguroso de Factor de Escala para ψ(x)

Implementa:
1. Estimador robusto de escala (mediana con filtro IQR)
2. Contraste por mínimos cuadrados sin intercepto
3. Análisis de constancia por subrangos
4. Re-normalización completa
5. Generación de artefactos de trazabilidad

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
import warnings
warnings.filterwarnings('ignore')

def calculate_md5(filepath):
    """Calcula MD5 de un archivo"""
    hash_md5 = hashlib.md5()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hash_md5.update(chunk)
    return hash_md5.hexdigest()

def robust_scale_estimator(ratios, method='median_iqr'):
    """Estimador robusto de escala con filtro IQR"""
    ratios = np.array(ratios)
    
    # Filtro IQR para outliers
    Q1 = np.percentile(ratios, 25)
    Q3 = np.percentile(ratios, 75)
    IQR = Q3 - Q1
    
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    # Filtrar outliers
    filtered_ratios = ratios[(ratios >= lower_bound) & (ratios <= upper_bound)]
    
    # Estadísticas
    k_median = np.median(filtered_ratios)
    k_mean = np.mean(filtered_ratios)
    k_std = np.std(filtered_ratios)
    
    outliers_removed = len(ratios) - len(filtered_ratios)
    outlier_fraction = outliers_removed / len(ratios)
    
    return {
        'k_median': k_median,
        'k_mean': k_mean,
        'k_std': k_std,
        'n_original': len(ratios),
        'n_filtered': len(filtered_ratios),
        'outliers_removed': outliers_removed,
        'outlier_fraction': outlier_fraction,
        'bounds': [lower_bound, upper_bound],
        'filtered_ratios': filtered_ratios
    }

def least_squares_scale(psi_spec, psi_ref):
    """Estimador por mínimos cuadrados sin intercepto"""
    # k_LS = sum(psi_spec * psi_ref) / sum(psi_spec^2)
    numerator = np.sum(psi_spec * psi_ref)
    denominator = np.sum(psi_spec**2)
    
    k_ls = numerator / denominator
    
    # R² para el ajuste
    psi_pred = k_ls * psi_spec
    ss_res = np.sum((psi_ref - psi_pred)**2)
    ss_tot = np.sum((psi_ref - np.mean(psi_ref))**2)
    r_squared = 1 - (ss_res / ss_tot)
    
    return {
        'k_ls': k_ls,
        'r_squared': r_squared,
        'ss_res': ss_res,
        'ss_tot': ss_tot
    }

def analyze_scale_consistency(df, n_bands=5):
    """Análisis de constancia del factor k por subrangos"""
    x_min = df['x'].min()
    x_max = df['x'].max()
    
    # Crear bandas logarítmicas
    log_min = np.log10(x_min)
    log_max = np.log10(x_max)
    log_edges = np.linspace(log_min, log_max, n_bands + 1)
    x_edges = 10**log_edges
    
    band_results = []
    
    for i in range(n_bands):
        x_low = x_edges[i]
        x_high = x_edges[i + 1]
        
        # Filtrar datos en esta banda
        band_mask = (df['x'] >= x_low) & (df['x'] < x_high)
        band_data = df[band_mask].copy()
        
        if len(band_data) < 5:  # Mínimo de puntos
            continue
            
        # Calcular ratios en esta banda
        ratios = band_data['psi_x_ref'] / band_data['spec_value']
        
        # Estimador robusto para esta banda
        robust_stats = robust_scale_estimator(ratios)
        
        band_results.append({
            'band_id': i + 1,
            'x_range': [x_low, x_high],
            'n_points': len(band_data),
            'k_median': robust_stats['k_median'],
            'k_std': robust_stats['k_std'],
            'cv_percent': (robust_stats['k_std'] / robust_stats['k_median']) * 100
        })
    
    # Análisis de variabilidad entre bandas
    k_medians = [b['k_median'] for b in band_results]
    global_k_median = np.median(k_medians)
    max_deviation = max([abs(k - global_k_median) / global_k_median for k in k_medians]) * 100
    
    return {
        'bands': band_results,
        'global_k_median': float(global_k_median),
        'max_deviation_percent': float(max_deviation),
        'is_consistent': bool(max_deviation < 2.0)  # Criterio < 2%
    }

def calculate_residual_metrics(psi_spec_scaled, psi_ref, x_values):
    """Calcula métricas de residuales después del escalado"""
    # Residuales absolutos y relativos
    r_abs = np.abs(psi_spec_scaled - psi_ref)
    r_rel = r_abs / np.maximum(1, psi_ref)
    
    # Métricas estadísticas
    metrics = {
        'median_abs': float(np.median(r_abs)),
        'median_rel': float(np.median(r_rel)),
        'p95_abs': float(np.percentile(r_abs, 95)),
        'p95_rel': float(np.percentile(r_rel, 95)),
        'max_abs': float(np.max(r_abs)),
        'max_rel': float(np.max(r_rel)),
        'iqr_rel': float(np.percentile(r_rel, 75) - np.percentile(r_rel, 25))
    }
    
    # Sesgo (media del signo)
    signs = np.sign(psi_spec_scaled - psi_ref)
    bias = np.mean(signs)
    
    # Convergencia (pendiente de log10(r_rel) vs log10(x))
    log_x = np.log10(x_values)
    log_r_rel = np.log10(r_rel + 1e-10)  # Evitar log(0)
    
    # Regresión lineal para la pendiente
    slope, intercept, r_value, p_value, std_err = stats.linregress(log_x, log_r_rel)
    
    metrics.update({
        'bias': float(bias),
        'convergence_slope': float(slope),
        'convergence_r2': float(r_value**2),
        'convergence_p_value': float(p_value)
    })
    
    return metrics

def evaluate_go_criteria(metrics):
    """Evalúa criterios GO/NO-GO"""
    criteria = {
        'median_rel_threshold': 0.002,  # 0.2%
        'p95_rel_threshold': 0.006,     # 0.6%
        'slope_threshold': -0.3,        # ≤ -0.3
        'bias_threshold': 0.15          # ≤ 0.15
    }
    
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
        'decision': 'GO' if all_pass else 'NO-GO',
        'passed_tests': sum(results.values()),
        'total_tests': len(results)
    }

def main():
    print("=== ANÁLISIS RIGUROSO DE FACTOR DE ESCALA ψ(x) ===")
    print(f"Inicio: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Timestamp para archivos
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    # 1. Cargar datos de comparación base
    comparison_file = "compare_psi_table_20250816_000240.csv"
    print(f"\n1. Cargando datos de comparación: {comparison_file}")
    
    if not Path(comparison_file).exists():
        print(f"ERROR: No se encuentra {comparison_file}")
        return
    
    df = pd.read_csv(comparison_file)
    print(f"   Datos cargados: {len(df)} puntos")
    
    # Filtrar x >= 200
    df_filtered = df[df['x'] >= 200].copy()
    print(f"   Puntos válidos (x ≥ 200): {len(df_filtered)}")
    
    # 2. Calcular ratios punto a punto
    print("\n2. Calculando ratios r_i = ψ_ref(x_i) / ψ_spec(x_i)")
    ratios = df_filtered['psi_x_ref'] / df_filtered['spec_value']
    
    # 3. Estimador robusto de escala
    print("\n3. Estimador robusto con filtro IQR")
    robust_stats = robust_scale_estimator(ratios)
    
    k_med = robust_stats['k_median']
    print(f"   k_median = {k_med:.6f}")
    print(f"   k_mean = {robust_stats['k_mean']:.6f}")
    print(f"   k_std = {robust_stats['k_std']:.6f}")
    print(f"   Outliers removidos: {robust_stats['outliers_removed']} ({robust_stats['outlier_fraction']:.1%})")
    
    # 4. Contraste por mínimos cuadrados
    print("\n4. Contraste por mínimos cuadrados sin intercepto")
    ls_stats = least_squares_scale(df_filtered['spec_value'], df_filtered['psi_x_ref'])
    
    k_ls = ls_stats['k_ls']
    print(f"   k_LS = {k_ls:.6f}")
    print(f"   R² = {ls_stats['r_squared']:.6f}")
    
    # Comparar estimadores
    k_diff_percent = abs(k_med - k_ls) / k_med * 100
    print(f"   Diferencia |k_med - k_LS|: {k_diff_percent:.3f}%")
    
    # Seleccionar k final
    if k_diff_percent <= 1.0:
        k_final = k_med
        k_method = "median_robust"
        print(f"   ✓ Estimadores coinciden (≤1%), usando k = k_median = {k_final:.6f}")
    else:
        k_final = k_med  # Preferir robusto
        k_method = "median_robust_preferred"
        print(f"   ⚠ Estimadores difieren (>{k_diff_percent:.1f}%), usando k_median = {k_final:.6f}")
    
    # 5. Análisis de constancia por subrangos
    print("\n5. Análisis de constancia por subrangos")
    consistency_analysis = analyze_scale_consistency(df_filtered, n_bands=5)
    
    print(f"   k_median global: {consistency_analysis['global_k_median']:.6f}")
    print(f"   Máxima desviación: {consistency_analysis['max_deviation_percent']:.2f}%")
    print(f"   Constancia: {'✓ PASS' if consistency_analysis['is_consistent'] else '✗ FAIL'}")
    
    for band in consistency_analysis['bands']:
        x_low, x_high = band['x_range']
        print(f"     Banda {band['band_id']}: [{x_low:.0f}, {x_high:.0f}] → k={band['k_median']:.6f} (CV={band['cv_percent']:.2f}%)")
    
    # 6. Re-normalización
    print(f"\n6. Re-normalización con k = {k_final:.6f}")
    
    # Cargar datos operativos originales
    operational_file = "psi_fejer_operativo.csv"
    if not Path(operational_file).exists():
        print(f"ERROR: No se encuentra {operational_file}")
        return
    
    df_op = pd.read_csv(operational_file)
    print(f"   Datos operativos cargados: {len(df_op)} puntos")
    
    # Aplicar escalado
    df_op['psi_spec_scaled'] = k_final * df_op['psi_fejer']
    df_op['scale_factor_k'] = k_final
    df_op['scale_method'] = k_method
    
    # Guardar datos escalados
    scaled_file = f"psi_fejer_operativo_scaled_{timestamp}.csv"
    df_op.to_csv(scaled_file, index=False)
    print(f"   Datos escalados guardados: {scaled_file}")
    
    # 7. Re-evaluación de residuales
    print("\n7. Re-evaluación de residuales")
    
    # Interpolar datos escalados en puntos de comparación
    from scipy.interpolate import interp1d
    
    # Crear interpolador
    interp_func = interp1d(df_op['x'], df_op['psi_spec_scaled'], 
                          kind='linear', bounds_error=False, fill_value='extrapolate')
    
    # Evaluar en puntos de comparación
    psi_spec_scaled_interp = interp_func(df_filtered['x'])
    
    # Calcular métricas
    metrics = calculate_residual_metrics(psi_spec_scaled_interp, 
                                       df_filtered['psi_x_ref'], 
                                       df_filtered['x'])
    
    print(f"   Mediana residual relativa: {metrics['median_rel']:.6f} ({metrics['median_rel']*100:.3f}%)")
    print(f"   P95 residual relativa: {metrics['p95_rel']:.6f} ({metrics['p95_rel']*100:.3f}%)")
    print(f"   Sesgo: {metrics['bias']:.6f}")
    print(f"   Pendiente convergencia: {metrics['convergence_slope']:.6f}")
    
    # 8. Evaluación GO/NO-GO
    print("\n8. Evaluación GO/NO-GO")
    go_evaluation = evaluate_go_criteria(metrics)
    
    print(f"   Decisión: {go_evaluation['decision']}")
    print(f"   Tests pasados: {go_evaluation['passed_tests']}/{go_evaluation['total_tests']}")
    
    for test, passed in go_evaluation['results'].items():
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"     {test}: {status}")
    
    # 9. Generar tabla de comparación escalada
    print("\n9. Generando artefactos de trazabilidad")
    
    # Tabla de comparación escalada
    df_comparison_scaled = df_filtered.copy()
    df_comparison_scaled['spec_value_scaled'] = psi_spec_scaled_interp
    df_comparison_scaled['residual_abs_scaled'] = np.abs(psi_spec_scaled_interp - df_filtered['psi_x_ref'])
    df_comparison_scaled['residual_rel_scaled'] = df_comparison_scaled['residual_abs_scaled'] / np.maximum(1, df_filtered['psi_x_ref'])
    df_comparison_scaled['scale_factor_k'] = k_final
    
    comparison_scaled_file = f"compare_psi_table_scaled_{timestamp}.csv"
    df_comparison_scaled.to_csv(comparison_scaled_file, index=False)
    print(f"   Tabla de comparación escalada: {comparison_scaled_file}")
    
    # Resumen JSON
    summary = {
        'timestamp': timestamp,
        'analysis_type': 'rigorous_scale_analysis',
        'input_files': {
            'comparison_base': comparison_file,
            'operational_data': operational_file
        },
        'scale_analysis': {
            'robust_estimator': {
                'k_median': k_med,
                'k_mean': robust_stats['k_mean'],
                'k_std': robust_stats['k_std'],
                'outliers_removed': robust_stats['outliers_removed'],
                'outlier_fraction': robust_stats['outlier_fraction']
            },
            'least_squares': {
                'k_ls': k_ls,
                'r_squared': ls_stats['r_squared']
            },
            'final_selection': {
                'k_final': k_final,
                'method': k_method,
                'estimator_agreement_percent': k_diff_percent
            },
            'consistency_analysis': consistency_analysis
        },
        'residual_metrics': metrics,
        'go_evaluation': go_evaluation,
        'output_files': {
            'scaled_operational': scaled_file,
            'comparison_table': comparison_scaled_file
        }
    }
    
    summary_file = f"compare_psi_summary_scaled_{timestamp}.json"
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"   Resumen JSON: {summary_file}")
    
    # 10. Generar gráficos
    print("\n10. Generando gráficos")
    
    # Gráfico de comparación escalada
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
    
    # Comparación directa
    ax1.loglog(df_filtered['x'], df_filtered['psi_x_ref'], 'b-', label='ψ_ref(x)', alpha=0.8)
    ax1.loglog(df_filtered['x'], psi_spec_scaled_interp, 'r--', label=f'ψ_spec_scaled(x) (k={k_final:.4f})', alpha=0.8)
    ax1.set_xlabel('x')
    ax1.set_ylabel('ψ(x)')
    ax1.set_title('Comparación ψ(x) Escalada')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Residuales absolutos
    ax2.loglog(df_filtered['x'], df_comparison_scaled['residual_abs_scaled'], 'g-', alpha=0.7)
    ax2.set_xlabel('x')
    ax2.set_ylabel('|ψ_spec_scaled - ψ_ref|')
    ax2.set_title('Residuales Absolutos Escalados')
    ax2.grid(True, alpha=0.3)
    
    # Residuales relativos
    ax3.semilogx(df_filtered['x'], df_comparison_scaled['residual_rel_scaled'] * 100, 'purple', alpha=0.7)
    ax3.axhline(y=0.2, color='red', linestyle='--', alpha=0.8, label='Umbral GO (0.2%)')
    ax3.axhline(y=0.6, color='orange', linestyle='--', alpha=0.8, label='Umbral P95 (0.6%)')
    ax3.set_xlabel('x')
    ax3.set_ylabel('Residual Relativo (%)')
    ax3.set_title('Residuales Relativos Escalados')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Histograma de residuales relativos
    ax4.hist(df_comparison_scaled['residual_rel_scaled'] * 100, bins=50, alpha=0.7, color='skyblue', edgecolor='black')
    ax4.axvline(x=metrics['median_rel'] * 100, color='red', linestyle='-', label=f'Mediana ({metrics["median_rel"]*100:.3f}%)')
    ax4.axvline(x=metrics['p95_rel'] * 100, color='orange', linestyle='-', label=f'P95 ({metrics["p95_rel"]*100:.3f}%)')
    ax4.set_xlabel('Residual Relativo (%)')
    ax4.set_ylabel('Frecuencia')
    ax4.set_title('Distribución de Residuales Relativos')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    plot_file = f"psi_comparison_scaled_{timestamp}.png"
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   Gráfico de comparación: {plot_file}")
    
    # 11. Generar provenance
    print("\n11. Generando provenance")
    
    provenance = {
        'timestamp': timestamp,
        'analysis_type': 'rigorous_scale_analysis_psi',
        'input_files_md5': {
            comparison_file: calculate_md5(comparison_file),
            operational_file: calculate_md5(operational_file)
        },
        'output_files_md5': {
            scaled_file: calculate_md5(scaled_file),
            comparison_scaled_file: calculate_md5(comparison_scaled_file),
            summary_file: calculate_md5(summary_file),
            plot_file: calculate_md5(plot_file)
        },
        'parameters': {
            'cutoff_x': 200,
            'iqr_multiplier': 1.5,
            'n_consistency_bands': 5,
            'go_criteria': go_evaluation['criteria']
        },
        'results_summary': {
            'scale_factor_k': k_final,
            'scale_method': k_method,
            'median_rel_error_percent': metrics['median_rel'] * 100,
            'p95_rel_error_percent': metrics['p95_rel'] * 100,
            'go_decision': go_evaluation['decision']
        }
    }
    
    provenance_file = f"provenance_scale_analysis_{timestamp}.json"
    with open(provenance_file, 'w', encoding='utf-8') as f:
        json.dump(provenance, f, indent=2, ensure_ascii=False)
    print(f"   Provenance: {provenance_file}")
    
    # 12. Actualizar configuración operativa
    print("\n12. Actualizando config_operativa.json")
    
    config_file = "config_operativa.json"
    if Path(config_file).exists():
        with open(config_file, 'r', encoding='utf-8') as f:
            config = json.load(f)
    else:
        config = {}
    
    # Actualizar sección psi
    config['psi'] = {
        'kernel': 'fejer',
        'bw_default_frac': 0.10,
        'bw_sanity_fracs': [0.08, 0.12],
        'cutoff_x': 200,
        'scale_factor_k': k_final,
        'scale_source': 'median_ratio_vs_ref',
        'scale_method': k_method,
        'scale_analysis_timestamp': timestamp,
        'status': 'operational'
    }
    
    with open(config_file, 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    print(f"   Configuración actualizada: {config_file}")
    
    # 13. Actualizar run_lock.json
    print("\n13. Actualizando run_lock.json")
    
    lock_file = "run_lock.json"
    if Path(lock_file).exists():
        with open(lock_file, 'r', encoding='utf-8') as f:
            lock_data = json.load(f)
    else:
        lock_data = {}
    
    # Actualizar hashes
    lock_data.update({
        f'psi_scaled_{timestamp}': calculate_md5(scaled_file),
        f'comparison_scaled_{timestamp}': calculate_md5(comparison_scaled_file),
        f'summary_scaled_{timestamp}': calculate_md5(summary_file)
    })
    
    with open(lock_file, 'w', encoding='utf-8') as f:
        json.dump(lock_data, f, indent=2, ensure_ascii=False)
    print(f"   Run lock actualizado: {lock_file}")
    
    # Resumen final
    print(f"\n=== RESUMEN FINAL ===")
    print(f"Factor de escala óptimo: k = {k_final:.6f}")
    print(f"Método: {k_method}")
    print(f"Error mediano: {metrics['median_rel']*100:.3f}% (objetivo: ≤0.2%)")
    print(f"Error P95: {metrics['p95_rel']*100:.3f}% (objetivo: ≤0.6%)")
    print(f"Sesgo: {metrics['bias']:.6f} (objetivo: ≤0.15)")
    print(f"Pendiente: {metrics['convergence_slope']:.6f} (objetivo: ≤-0.3)")
    print(f"Decisión GO/NO-GO: {go_evaluation['decision']}")
    print(f"\nArtefactos generados:")
    print(f"  - {scaled_file}")
    print(f"  - {comparison_scaled_file}")
    print(f"  - {summary_file}")
    print(f"  - {plot_file}")
    print(f"  - {provenance_file}")
    print(f"\nFin: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

if __name__ == "__main__":
    main()