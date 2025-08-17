#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Correción del Factor de Escala para ψ(x)

El análisis anterior calculó k = psi_ref/psi_spec ≈ 0.88, pero para escalar
necesitamos el factor inverso: k_corrected = psi_spec/psi_ref ≈ 1.14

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
    print("=== CORRECCIÓN DEL FACTOR DE ESCALA ψ(x) ===")
    print(f"Inicio: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Timestamp para archivos
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    # 1. Cargar datos de comparación base
    comparison_file = "compare_psi_table_20250816_000240.csv"
    print(f"\n1. Cargando datos de comparación base: {comparison_file}")
    
    if not Path(comparison_file).exists():
        print(f"ERROR: No se encuentra {comparison_file}")
        return
    
    df = pd.read_csv(comparison_file)
    print(f"   Datos cargados: {len(df)} puntos")
    
    # Filtrar x >= 200
    df_filtered = df[df['x'] >= 200].copy()
    print(f"   Puntos válidos (x ≥ 200): {len(df_filtered)}")
    
    # 2. Calcular factor de escala correcto
    print("\n2. Calculando factor de escala correcto")
    
    # Factor original (incorrecto): k_orig = psi_ref / psi_spec
    ratios_orig = df_filtered['psi_x_ref'] / df_filtered['spec_value']
    k_orig = np.median(ratios_orig)
    
    # Factor correcto: k_corrected = psi_spec / psi_ref = 1 / k_orig
    ratios_corrected = df_filtered['spec_value'] / df_filtered['psi_x_ref']
    k_corrected = np.median(ratios_corrected)
    k_corrected_alt = 1.0 / k_orig
    
    print(f"   Factor original (incorrecto): k_orig = {k_orig:.6f}")
    print(f"   Factor correcto (método 1): k_corrected = {k_corrected:.6f}")
    print(f"   Factor correcto (método 2): k_alt = 1/k_orig = {k_corrected_alt:.6f}")
    print(f"   Diferencia entre métodos: {abs(k_corrected - k_corrected_alt):.8f}")
    
    # Usar el factor correcto
    k_final = k_corrected
    
    # Verificación conceptual
    print(f"\n   Verificación conceptual:")
    print(f"   - psi_spec promedio: {df_filtered['spec_value'].mean():.2f}")
    print(f"   - psi_ref promedio: {df_filtered['psi_x_ref'].mean():.2f}")
    print(f"   - Ratio psi_spec/psi_ref: {df_filtered['spec_value'].mean() / df_filtered['psi_x_ref'].mean():.6f}")
    print(f"   - Factor k_corrected: {k_final:.6f}")
    print(f"   - Después del escalado: psi_spec * k = {df_filtered['spec_value'].mean() * k_final:.2f}")
    
    # 3. Cargar datos operativos y aplicar corrección
    print(f"\n3. Aplicando corrección a datos operativos")
    
    operational_file = "psi_fejer_operativo.csv"
    if not Path(operational_file).exists():
        print(f"ERROR: No se encuentra {operational_file}")
        return
    
    df_op = pd.read_csv(operational_file)
    print(f"   Datos operativos cargados: {len(df_op)} puntos")
    
    # Aplicar factor correcto
    df_op['psi_spec_corrected'] = k_final * df_op['psi_fejer']
    df_op['scale_factor_k'] = k_final
    df_op['scale_method'] = 'corrected_inverse'
    
    # Estadísticas del escalado
    print(f"   Rango original: [{df_op['psi_fejer'].min():.2f}, {df_op['psi_fejer'].max():.2f}]")
    print(f"   Rango corregido: [{df_op['psi_spec_corrected'].min():.2f}, {df_op['psi_spec_corrected'].max():.2f}]")
    
    # Guardar datos corregidos
    corrected_file = f"psi_fejer_operativo_corrected_{timestamp}.csv"
    df_op.to_csv(corrected_file, index=False)
    print(f"   Datos corregidos guardados: {corrected_file}")
    
    # 4. Re-evaluación de residuales
    print("\n4. Re-evaluación de residuales con factor corregido")
    
    # Interpolar datos corregidos en puntos de comparación
    interp_func = interp1d(df_op['x'], df_op['psi_spec_corrected'], 
                          kind='linear', bounds_error=False, fill_value='extrapolate')
    
    # Evaluar en puntos de comparación
    psi_spec_corrected_interp = interp_func(df_filtered['x'])
    
    # Calcular métricas
    metrics = calculate_residual_metrics(psi_spec_corrected_interp, 
                                       df_filtered['psi_x_ref'], 
                                       df_filtered['x'])
    
    print(f"   Mediana residual relativa: {metrics['median_rel']:.6f} ({metrics['median_rel']*100:.3f}%)")
    print(f"   P95 residual relativa: {metrics['p95_rel']:.6f} ({metrics['p95_rel']*100:.3f}%)")
    print(f"   Sesgo: {metrics['bias']:.6f}")
    print(f"   Pendiente convergencia: {metrics['convergence_slope']:.6f}")
    
    # 5. Evaluación GO/NO-GO
    print("\n5. Evaluación GO/NO-GO")
    go_evaluation = evaluate_go_criteria(metrics)
    
    print(f"   Decisión: {go_evaluation['decision']}")
    print(f"   Tests pasados: {go_evaluation['passed_tests']}/{go_evaluation['total_tests']}")
    
    for test, passed in go_evaluation['results'].items():
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"     {test}: {status}")
    
    # 6. Generar tabla de comparación corregida
    print("\n6. Generando tabla de comparación corregida")
    
    df_comparison_corrected = df_filtered.copy()
    df_comparison_corrected['spec_value_corrected'] = psi_spec_corrected_interp
    df_comparison_corrected['residual_abs_corrected'] = np.abs(psi_spec_corrected_interp - df_filtered['psi_x_ref'])
    df_comparison_corrected['residual_rel_corrected'] = df_comparison_corrected['residual_abs_corrected'] / np.maximum(1, df_filtered['psi_x_ref'])
    df_comparison_corrected['scale_factor_k'] = k_final
    
    comparison_corrected_file = f"compare_psi_table_corrected_{timestamp}.csv"
    df_comparison_corrected.to_csv(comparison_corrected_file, index=False)
    print(f"   Tabla de comparación corregida: {comparison_corrected_file}")
    
    # 7. Generar resumen JSON
    print("\n7. Generando resumen JSON")
    
    summary = {
        'timestamp': timestamp,
        'analysis_type': 'corrected_scale_analysis',
        'input_files': {
            'comparison_base': comparison_file,
            'operational_data': operational_file
        },
        'scale_correction': {
            'k_original_incorrect': float(k_orig),
            'k_corrected': float(k_final),
            'correction_method': 'inverse_ratio',
            'conceptual_verification': {
                'psi_spec_mean': float(df_filtered['spec_value'].mean()),
                'psi_ref_mean': float(df_filtered['psi_x_ref'].mean()),
                'expected_ratio': float(df_filtered['spec_value'].mean() / df_filtered['psi_x_ref'].mean())
            }
        },
        'residual_metrics': metrics,
        'go_evaluation': go_evaluation,
        'output_files': {
            'corrected_operational': corrected_file,
            'comparison_table': comparison_corrected_file
        }
    }
    
    summary_file = f"compare_psi_summary_corrected_{timestamp}.json"
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"   Resumen JSON: {summary_file}")
    
    # 8. Generar gráficos
    print("\n8. Generando gráficos de comparación")
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
    
    # Comparación directa
    ax1.loglog(df_filtered['x'], df_filtered['psi_x_ref'], 'b-', label='ψ_ref(x)', alpha=0.8, linewidth=2)
    ax1.loglog(df_filtered['x'], psi_spec_corrected_interp, 'r--', label=f'ψ_spec_corrected(x) (k={k_final:.4f})', alpha=0.8, linewidth=2)
    ax1.set_xlabel('x')
    ax1.set_ylabel('ψ(x)')
    ax1.set_title('Comparación ψ(x) Corregida')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Residuales absolutos
    ax2.loglog(df_filtered['x'], df_comparison_corrected['residual_abs_corrected'], 'g-', alpha=0.7, linewidth=1.5)
    ax2.set_xlabel('x')
    ax2.set_ylabel('|ψ_spec_corrected - ψ_ref|')
    ax2.set_title('Residuales Absolutos Corregidos')
    ax2.grid(True, alpha=0.3)
    
    # Residuales relativos
    ax3.semilogx(df_filtered['x'], df_comparison_corrected['residual_rel_corrected'] * 100, 'purple', alpha=0.7, linewidth=1.5)
    ax3.axhline(y=0.2, color='red', linestyle='--', alpha=0.8, label='Umbral GO (0.2%)')
    ax3.axhline(y=0.6, color='orange', linestyle='--', alpha=0.8, label='Umbral P95 (0.6%)')
    ax3.set_xlabel('x')
    ax3.set_ylabel('Residual Relativo (%)')
    ax3.set_title('Residuales Relativos Corregidos')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Histograma de residuales relativos
    ax4.hist(df_comparison_corrected['residual_rel_corrected'] * 100, bins=50, alpha=0.7, color='lightgreen', edgecolor='black')
    ax4.axvline(x=metrics['median_rel'] * 100, color='red', linestyle='-', linewidth=2, label=f'Mediana ({metrics["median_rel"]*100:.3f}%)')
    ax4.axvline(x=metrics['p95_rel'] * 100, color='orange', linestyle='-', linewidth=2, label=f'P95 ({metrics["p95_rel"]*100:.3f}%)')
    ax4.axvline(x=0.2, color='red', linestyle='--', alpha=0.8, label='Umbral GO (0.2%)')
    ax4.set_xlabel('Residual Relativo (%)')
    ax4.set_ylabel('Frecuencia')
    ax4.set_title('Distribución de Residuales Relativos Corregidos')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    plot_file = f"psi_comparison_corrected_{timestamp}.png"
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   Gráfico de comparación: {plot_file}")
    
    # 9. Actualizar configuración operativa
    print("\n9. Actualizando config_operativa.json")
    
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
        'scale_factor_k': float(k_final),
        'scale_source': 'corrected_inverse_ratio',
        'scale_method': 'corrected_inverse',
        'scale_analysis_timestamp': timestamp,
        'status': 'operational_corrected'
    }
    
    with open(config_file, 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    print(f"   Configuración actualizada: {config_file}")
    
    # Resumen final
    print(f"\n=== RESUMEN FINAL ===")
    print(f"Factor de escala corregido: k = {k_final:.6f}")
    print(f"Error mediano: {metrics['median_rel']*100:.3f}% (objetivo: ≤0.2%)")
    print(f"Error P95: {metrics['p95_rel']*100:.3f}% (objetivo: ≤0.6%)")
    print(f"Sesgo: {metrics['bias']:.6f} (objetivo: ≤0.15)")
    print(f"Pendiente: {metrics['convergence_slope']:.6f} (objetivo: ≤-0.3)")
    print(f"Decisión GO/NO-GO: {go_evaluation['decision']}")
    print(f"\nArtefactos generados:")
    print(f"  - {corrected_file}")
    print(f"  - {comparison_corrected_file}")
    print(f"  - {summary_file}")
    print(f"  - {plot_file}")
    print(f"\nFin: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

if __name__ == "__main__":
    main()