#!/usr/bin/env python3
"""
Diagnóstico de calidad de datos para entender errores altos en Spec+
Analiza psi_ref_corrected_20250817_004936.csv para identificar problemas fundamentales
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import json

def analyze_data_quality():
    """Análisis completo de calidad de datos"""
    
    # Cargar datos
    print("📊 Cargando datos corregidos del pipeline A/B...")
    df = pd.read_csv('psi_ref_corrected_20250817_004936.csv')
    
    # Extraer columnas
    x = df['x'].values
    psi_ref = df['psi_ref_sin_k'].values
    psi_spec = df['psi_mi_implementacion'].values
    
    print(f"   Datos cargados: {len(x)} puntos")
    print(f"   Rango x: [{x.min():.1f}, {x.max():.1f}]")
    print(f"   Rango psi_ref: [{psi_ref.min():.1f}, {psi_ref.max():.1f}]")
    print(f"   Rango psi_spec: [{psi_spec.min():.1f}, {psi_spec.max():.1f}]")
    
    # Calcular errores relativos
    rel_error = 100 * np.abs(psi_spec - psi_ref) / np.abs(psi_ref)
    
    # Estadísticas básicas
    print("\n📈 ESTADÍSTICAS DE ERROR RELATIVO:")
    print(f"   Mediana: {np.median(rel_error):.3f}%")
    print(f"   Media: {np.mean(rel_error):.3f}%")
    print(f"   P95: {np.percentile(rel_error, 95):.3f}%")
    print(f"   P99: {np.percentile(rel_error, 99):.3f}%")
    print(f"   Máximo: {np.max(rel_error):.3f}%")
    print(f"   Desv. estándar: {np.std(rel_error):.3f}%")
    
    # Análisis de outliers
    q75 = np.percentile(rel_error, 75)
    q25 = np.percentile(rel_error, 25)
    iqr = q75 - q25
    outlier_threshold = q75 + 1.5 * iqr
    outliers = rel_error > outlier_threshold
    
    print(f"\n🔍 ANÁLISIS DE OUTLIERS:")
    print(f"   Q25: {q25:.3f}%")
    print(f"   Q75: {q75:.3f}%")
    print(f"   IQR: {iqr:.3f}%")
    print(f"   Umbral outliers: {outlier_threshold:.3f}%")
    print(f"   Outliers detectados: {np.sum(outliers)} ({100*np.sum(outliers)/len(rel_error):.1f}%)")
    
    # Análisis por rangos
    print(f"\n📊 ANÁLISIS POR RANGOS DE X:")
    n_bins = 5
    x_bins = np.linspace(x.min(), x.max(), n_bins + 1)
    
    for i in range(n_bins):
        mask = (x >= x_bins[i]) & (x < x_bins[i+1])
        if np.sum(mask) > 0:
            range_errors = rel_error[mask]
            print(f"   Rango [{x_bins[i]:.0f}, {x_bins[i+1]:.0f}]: ")
            print(f"     Puntos: {np.sum(mask)}")
            print(f"     Mediana: {np.median(range_errors):.3f}%")
            print(f"     P95: {np.percentile(range_errors, 95):.3f}%")
    
    # Calcular k-factor
    k_factor = np.median(psi_ref / psi_spec)
    print(f"\n🔧 K-FACTOR ANALYSIS:")
    print(f"   K-factor (mediana): {k_factor:.6f}")
    print(f"   K-factor (media): {np.mean(psi_ref / psi_spec):.6f}")
    
    # Análisis de tendencias
    from scipy import stats
    slope, intercept, r_value, p_value, std_err = stats.linregress(x, rel_error)
    print(f"\n📉 ANÁLISIS DE TENDENCIAS:")
    print(f"   Pendiente error vs x: {slope:.6f}")
    print(f"   R²: {r_value**2:.6f}")
    print(f"   P-value: {p_value:.6f}")
    
    # Generar gráficos diagnósticos
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Gráfico 1: Series temporales
    axes[0,0].plot(x, psi_ref, 'b-', label='psi_ref_sin_k', alpha=0.7)
    axes[0,0].plot(x, psi_spec, 'r-', label='psi_mi_implementacion', alpha=0.7)
    axes[0,0].set_xlabel('x')
    axes[0,0].set_ylabel('ψ(x)')
    axes[0,0].set_title('Comparación de Series')
    axes[0,0].legend()
    axes[0,0].grid(True, alpha=0.3)
    
    # Gráfico 2: Error relativo vs x
    axes[0,1].plot(x, rel_error, 'g-', alpha=0.7)
    axes[0,1].axhline(y=np.median(rel_error), color='r', linestyle='--', label=f'Mediana: {np.median(rel_error):.2f}%')
    axes[0,1].axhline(y=np.percentile(rel_error, 95), color='orange', linestyle='--', label=f'P95: {np.percentile(rel_error, 95):.2f}%')
    axes[0,1].set_xlabel('x')
    axes[0,1].set_ylabel('Error Relativo (%)')
    axes[0,1].set_title('Error Relativo vs x')
    axes[0,1].legend()
    axes[0,1].grid(True, alpha=0.3)
    
    # Gráfico 3: Histograma de errores
    axes[1,0].hist(rel_error, bins=50, alpha=0.7, color='purple', edgecolor='black')
    axes[1,0].axvline(x=np.median(rel_error), color='r', linestyle='--', label=f'Mediana: {np.median(rel_error):.2f}%')
    axes[1,0].axvline(x=0.15, color='green', linestyle='--', label='Objetivo Spec+: 0.15%')
    axes[1,0].set_xlabel('Error Relativo (%)')
    axes[1,0].set_ylabel('Frecuencia')
    axes[1,0].set_title('Distribución de Errores')
    axes[1,0].legend()
    axes[1,0].grid(True, alpha=0.3)
    
    # Gráfico 4: Scatter plot
    axes[1,1].scatter(psi_ref, psi_spec, alpha=0.6, s=20)
    min_val = min(psi_ref.min(), psi_spec.min())
    max_val = max(psi_ref.max(), psi_spec.max())
    axes[1,1].plot([min_val, max_val], [min_val, max_val], 'r--', label='Línea perfecta')
    axes[1,1].set_xlabel('psi_ref_sin_k')
    axes[1,1].set_ylabel('psi_mi_implementacion')
    axes[1,1].set_title('Correlación Ref vs Spec')
    axes[1,1].legend()
    axes[1,1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    plt.savefig(f'data_quality_diagnosis_{timestamp}.png', dpi=300, bbox_inches='tight')
    print(f"\n📊 Gráfico guardado: data_quality_diagnosis_{timestamp}.png")
    
    # Generar reporte JSON
    report = {
        'timestamp': timestamp,
        'objective': 'Data Quality Diagnosis',
        'data_source': 'psi_ref_corrected_20250817_004936.csv',
        'data_points': len(x),
        'x_range': [float(x.min()), float(x.max())],
        'psi_ref_range': [float(psi_ref.min()), float(psi_ref.max())],
        'psi_spec_range': [float(psi_spec.min()), float(psi_spec.max())],
        'error_statistics': {
            'median_pct': float(np.median(rel_error)),
            'mean_pct': float(np.mean(rel_error)),
            'p95_pct': float(np.percentile(rel_error, 95)),
            'p99_pct': float(np.percentile(rel_error, 99)),
            'max_pct': float(np.max(rel_error)),
            'std_pct': float(np.std(rel_error))
        },
        'outlier_analysis': {
            'q25_pct': float(q25),
            'q75_pct': float(q75),
            'iqr_pct': float(iqr),
            'outlier_threshold_pct': float(outlier_threshold),
            'outliers_count': int(np.sum(outliers)),
            'outliers_percentage': float(100*np.sum(outliers)/len(rel_error))
        },
        'k_factor_analysis': {
            'k_median': float(k_factor),
            'k_mean': float(np.mean(psi_ref / psi_spec))
        },
        'trend_analysis': {
            'slope': float(slope),
            'r_squared': float(r_value**2),
            'p_value': float(p_value)
        },
        'spec_plus_comparison': {
            'median_target': 0.15,
            'median_actual': float(np.median(rel_error)),
            'median_ratio': float(np.median(rel_error) / 0.15),
            'p95_target': 0.30,
            'p95_actual': float(np.percentile(rel_error, 95)),
            'p95_ratio': float(np.percentile(rel_error, 95) / 0.30)
        }
    }
    
    report_file = f'data_quality_diagnosis_{timestamp}.json'
    with open(report_file, 'w') as f:
        json.dump(report, f, indent=2)
    
    print(f"📄 Reporte guardado: {report_file}")
    
    # Conclusiones
    print(f"\n🎯 CONCLUSIONES:")
    print(f"   • Error mediano actual: {np.median(rel_error):.3f}% (objetivo: 0.15%)")
    print(f"   • Ratio vs objetivo: {np.median(rel_error)/0.15:.1f}x mayor")
    print(f"   • P95 actual: {np.percentile(rel_error, 95):.3f}% (objetivo: 0.30%)")
    print(f"   • Ratio P95 vs objetivo: {np.percentile(rel_error, 95)/0.30:.1f}x mayor")
    
    if np.median(rel_error) > 10:
        print(f"   ⚠️  ERROR CRÍTICO: Errores >10% indican problema fundamental")
        print(f"   🔧 RECOMENDACIÓN: Revisar implementación espectral base")
    elif np.median(rel_error) > 1:
        print(f"   ⚠️  ERROR ALTO: Errores >1% requieren optimización agresiva")
        print(f"   🔧 RECOMENDACIÓN: Aplicar filtros y correcciones avanzadas")
    else:
        print(f"   ✅ ERROR MODERADO: Optimización fina puede resolver Spec+")
    
    return report

if __name__ == "__main__":
    print("🔍 DIAGNÓSTICO DE CALIDAD DE DATOS")
    print("=" * 60)
    
    try:
        report = analyze_data_quality()
        print("\n✅ Diagnóstico completado exitosamente")
    except Exception as e:
        print(f"\n❌ Error en diagnóstico: {e}")
        import traceback
        traceback.print_exc()