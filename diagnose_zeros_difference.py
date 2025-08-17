#!/usr/bin/env python3
"""
Diagnóstico: Diferencia entre ceros simulados vs reales en Plan C

Este script compara:
1. Plan C original (ceros simulados, n=500)
2. Implementación actual (ceros reales de zeros_ref.csv)

Objetivo: Identificar por qué la implementación actual produce errores ~13.5%
"""

import pandas as pd
import numpy as np
import json
from datetime import datetime
import matplotlib.pyplot as plt

def load_zeros_data():
    """Cargar ceros reales de zeros_ref.csv"""
    try:
        zeros_df = pd.read_csv('data/zeros_ref.csv')
        print(f"   ✓ Cargados {len(zeros_df)} ceros reales")
        return zeros_df['gamma'].values
    except FileNotFoundError:
        print("   ❌ No se encontró data/zeros_ref.csv")
        return None

def generate_simulated_zeros(n_zeros, Tc):
    """Generar ceros simulados como en Plan C original"""
    zeros_simulated = np.linspace(14.134, Tc, n_zeros)
    print(f"   ✓ Generados {n_zeros} ceros simulados hasta γ = {Tc:.1f}")
    return zeros_simulated

def compute_psi_plan_c_exact(x_values, gamma_values, Tc, bandwidth=None):
    """
    Implementación exacta del Plan C con correcciones teóricas
    """
    if bandwidth is None:
        bandwidth = Tc / 2
    
    # Filtrar ceros relevantes (como en Plan C)
    gamma_filtered = gamma_values[gamma_values <= 2 * bandwidth]
    
    psi_values = np.zeros_like(x_values, dtype=float)
    
    for i, x in enumerate(x_values):
        if x <= 1:
            psi_values[i] = 0
            continue
            
        # Suma espectral con kernel Fejér triangular
        suma_espectral = 0.0
        for gamma in gamma_filtered:
            if gamma > 0:
                # Kernel Fejér triangular
                u = gamma / bandwidth
                if u <= 1:
                    kernel = 1 - u
                    suma_espectral += kernel * np.cos(gamma * np.log(x))
        
        # Término principal
        psi_principal = x
        
        # Corrección espectral
        psi_espectral = -2 * suma_espectral
        
        # Correcciones teóricas (Plan C)
        correccion_log2pi = -np.log(2 * np.pi)
        
        # Término log(1-x^{-2}) con manejo seguro
        if x > 1.01:  # Evitar singularidad
            correccion_log_term = -0.5 * np.log(1 - x**(-2))
        else:
            correccion_log_term = 0
        
        # Suma total
        psi_values[i] = psi_principal + psi_espectral + correccion_log2pi + correccion_log_term
    
    return psi_values

def main():
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    print(f"=== DIAGNÓSTICO: CEROS SIMULADOS vs REALES ===\nInicio: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # 1. Cargar configuración y datos de referencia
    print("1. Cargando configuración...")
    with open('config_operativa.json', 'r', encoding='utf-8') as f:
        config = json.load(f)
    
    Tc = config['tc_canonico']['Tc_ref']
    print(f"   📊 Tc canónico: {Tc:.6f}")
    
    # Cargar datos de referencia
    ref_file = 'psi_theoretically_correct_20250816_010408.csv'
    df_ref = pd.read_csv(ref_file)
    x_values = df_ref['x'].values
    psi_ref = df_ref['psi_theoretically_correct'].values
    print(f"   📁 Referencia: {ref_file} ({len(x_values)} puntos)")
    
    # 2. Cargar ceros reales
    print("\n2. Cargando ceros reales...")
    gamma_real = load_zeros_data()
    if gamma_real is None:
        return
    
    # 3. Generar ceros simulados (Plan C original)
    print("\n3. Generando ceros simulados (Plan C original)...")
    n_zeros_plan_c = 500
    gamma_simulated = generate_simulated_zeros(n_zeros_plan_c, Tc)
    
    # 4. Calcular ψ(x) con ambos enfoques
    print("\n4. Calculando ψ(x) con ambos enfoques...")
    
    # Plan C original (ceros simulados)
    print("   🔄 Plan C original (ceros simulados)...")
    psi_plan_c_sim = compute_psi_plan_c_exact(x_values, gamma_simulated, Tc)
    
    # Implementación actual (ceros reales)
    print("   🔄 Implementación actual (ceros reales)...")
    psi_plan_c_real = compute_psi_plan_c_exact(x_values, gamma_real, Tc)
    
    # 5. Comparar resultados
    print("\n5. Comparando resultados...")
    
    # Máscara de evaluación (x >= 200)
    mask_eval = x_values >= 200
    x_eval = x_values[mask_eval]
    psi_ref_eval = psi_ref[mask_eval]
    psi_sim_eval = psi_plan_c_sim[mask_eval]
    psi_real_eval = psi_plan_c_real[mask_eval]
    
    # Residuales relativos
    residual_sim = np.abs(psi_ref_eval - psi_sim_eval) / psi_ref_eval
    residual_real = np.abs(psi_ref_eval - psi_real_eval) / psi_ref_eval
    
    # Métricas
    metrics_sim = {
        'median_rel_pct': float(np.median(residual_sim) * 100),
        'p95_rel_pct': float(np.percentile(residual_sim, 95) * 100),
        'k_empirico': float(np.median(psi_ref_eval / psi_sim_eval))
    }
    
    metrics_real = {
        'median_rel_pct': float(np.median(residual_real) * 100),
        'p95_rel_pct': float(np.percentile(residual_real, 95) * 100),
        'k_empirico': float(np.median(psi_ref_eval / psi_real_eval))
    }
    
    print(f"   📊 Plan C original (ceros simulados):")
    print(f"      k empírico: {metrics_sim['k_empirico']:.6f}")
    print(f"      Mediana: {metrics_sim['median_rel_pct']:.3f}%")
    print(f"      P95: {metrics_sim['p95_rel_pct']:.3f}%")
    
    print(f"   📊 Implementación actual (ceros reales):")
    print(f"      k empírico: {metrics_real['k_empirico']:.6f}")
    print(f"      Mediana: {metrics_real['median_rel_pct']:.3f}%")
    print(f"      P95: {metrics_real['p95_rel_pct']:.3f}%")
    
    # Diferencia absoluta entre enfoques
    diff_abs = np.abs(psi_sim_eval - psi_real_eval)
    diff_rel = diff_abs / psi_ref_eval
    
    print(f"   📊 Diferencia entre enfoques:")
    print(f"      Diferencia absoluta media: {np.mean(diff_abs):.3f}")
    print(f"      Diferencia relativa media: {np.mean(diff_rel) * 100:.3f}%")
    print(f"      Diferencia máxima: {np.max(diff_abs):.3f}")
    
    # 6. Análisis de ceros utilizados
    print("\n6. Análisis de ceros utilizados...")
    bandwidth = Tc / 2
    gamma_sim_filtered = gamma_simulated[gamma_simulated <= 2 * bandwidth]
    gamma_real_filtered = gamma_real[gamma_real <= 2 * bandwidth]
    
    print(f"   📊 Ceros simulados filtrados: {len(gamma_sim_filtered)} (hasta γ = {np.max(gamma_sim_filtered):.1f})")
    print(f"   📊 Ceros reales filtrados: {len(gamma_real_filtered)} (hasta γ = {np.max(gamma_real_filtered):.1f})")
    
    # 7. Generar gráficos
    print("\n7. Generando gráficos de comparación...")
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
    
    # Gráfico 1: Comparación de ψ(x)
    mask_plot = x_values <= 3000
    ax1.loglog(x_values[mask_plot], psi_ref[mask_plot], 'b-', label='ψ_ref', linewidth=2)
    ax1.loglog(x_values[mask_plot], psi_plan_c_sim[mask_plot], 'r--', label='Plan C (sim)', linewidth=2)
    ax1.loglog(x_values[mask_plot], psi_plan_c_real[mask_plot], 'g:', label='Plan C (real)', linewidth=2)
    ax1.set_xlabel('x')
    ax1.set_ylabel('ψ(x)')
    ax1.set_title('Comparación: Ceros Simulados vs Reales')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Gráfico 2: Residuales relativos
    ax2.loglog(x_eval, residual_sim * 100, 'r-', label='Plan C (sim)', linewidth=2)
    ax2.loglog(x_eval, residual_real * 100, 'g-', label='Plan C (real)', linewidth=2)
    ax2.axhline(y=0.10, color='black', linestyle='--', alpha=0.7, label='Objetivo (0.10%)')
    ax2.set_xlabel('x')
    ax2.set_ylabel('Residual relativo (%)')
    ax2.set_title('Residuales Relativos')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Gráfico 3: Diferencia entre enfoques
    ax3.loglog(x_eval, diff_rel * 100, 'purple', linewidth=2)
    ax3.set_xlabel('x')
    ax3.set_ylabel('Diferencia relativa (%)')
    ax3.set_title('Diferencia: Simulados vs Reales')
    ax3.grid(True, alpha=0.3)
    
    # Gráfico 4: Distribución de ceros
    ax4.hist(gamma_sim_filtered, bins=50, alpha=0.5, label=f'Simulados ({len(gamma_sim_filtered)})', color='red')
    ax4.hist(gamma_real_filtered[:len(gamma_sim_filtered)*2], bins=50, alpha=0.5, label=f'Reales (primeros {len(gamma_sim_filtered)*2})', color='green')
    ax4.set_xlabel('γ (altura de ceros)')
    ax4.set_ylabel('Frecuencia')
    ax4.set_title('Distribución de Ceros Utilizados')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plot_file = f'diagnose_zeros_difference_{timestamp}.png'
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    print(f"   💾 {plot_file}")
    
    # 8. Generar resumen
    summary = {
        'timestamp': timestamp,
        'diagnostico': 'Ceros simulados vs reales en Plan C',
        'configuracion': {
            'Tc': Tc,
            'bandwidth': bandwidth,
            'n_zeros_simulados': n_zeros_plan_c,
            'n_zeros_reales_filtrados': len(gamma_real_filtered)
        },
        'metricas_plan_c_simulados': metrics_sim,
        'metricas_plan_c_reales': metrics_real,
        'diferencia_enfoques': {
            'diferencia_absoluta_media': float(np.mean(diff_abs)),
            'diferencia_relativa_media_pct': float(np.mean(diff_rel) * 100),
            'diferencia_maxima': float(np.max(diff_abs))
        },
        'conclusion': {
            'problema_identificado': metrics_real['median_rel_pct'] > 1.0,
            'causa_probable': 'Diferencia en conjunto de ceros utilizados',
            'recomendacion': 'Usar ceros simulados como en Plan C original'
        },
        'archivos_generados': {
            'grafico': plot_file
        }
    }
    
    summary_file = f'diagnose_zeros_summary_{timestamp}.json'
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"   💾 {summary_file}")
    
    print(f"\n=== DIAGNÓSTICO COMPLETADO ===\n")
    print(f"🎯 Conclusión: {'PROBLEMA IDENTIFICADO' if summary['conclusion']['problema_identificado'] else 'SIN PROBLEMAS DETECTADOS'}")
    print(f"📊 Causa probable: {summary['conclusion']['causa_probable']}")
    print(f"💡 Recomendación: {summary['conclusion']['recomendacion']}")

if __name__ == '__main__':
    main()