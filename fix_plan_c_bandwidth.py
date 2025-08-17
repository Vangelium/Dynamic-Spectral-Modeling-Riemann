#!/usr/bin/env python3
"""
Corrección crítica: Bandwidth Plan C

Este script corrige el bandwidth de Tc/2 a Tc/10 como en el Plan C original exitoso
y verifica que reproduce los resultados con k≈1.0
"""

import pandas as pd
import numpy as np
import json
from datetime import datetime
import matplotlib.pyplot as plt

def compute_psi_plan_c_corrected(x_values, gamma_values, Tc):
    """
    Implementación CORREGIDA del Plan C con bandwidth = Tc/10
    """
    # CORRECCIÓN CRÍTICA: bandwidth = Tc/10 (no Tc/2)
    bandwidth = Tc / 10
    
    # Filtrar ceros relevantes (como en Plan C)
    gamma_filtered = gamma_values[gamma_values <= 2 * bandwidth]
    
    print(f"   Bandwidth corregido: {bandwidth:.3f} (era {Tc/2:.3f})")
    print(f"   Ceros filtrados: {len(gamma_filtered)} (límite: {2*bandwidth:.1f})")
    
    psi_values = np.zeros_like(x_values, dtype=float)
    
    for i, x in enumerate(x_values):
        if x <= 1:
            psi_values[i] = 0
            continue
            
        # Suma espectral con kernel Fejér triangular
        suma_espectral = 0.0
        for gamma in gamma_filtered:
            if gamma > 0:
                # Kernel Fejér triangular (Plan C)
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

def compute_psi_plan_c_incorrect(x_values, gamma_values, Tc):
    """
    Implementación INCORRECTA con bandwidth = Tc/2 (para comparación)
    """
    # IMPLEMENTACIÓN INCORRECTA: bandwidth = Tc/2
    bandwidth = Tc / 2
    
    # Filtrar ceros relevantes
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
        
        # Correcciones teóricas
        correccion_log2pi = -np.log(2 * np.pi)
        
        # Término log(1-x^{-2}) con manejo seguro
        if x > 1.01:
            correccion_log_term = -0.5 * np.log(1 - x**(-2))
        else:
            correccion_log_term = 0
        
        # Suma total
        psi_values[i] = psi_principal + psi_espectral + correccion_log2pi + correccion_log_term
    
    return psi_values

def main():
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    print(f"=== CORRECCIÓN CRÍTICA: BANDWIDTH PLAN C ===\nInicio: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # 1. Cargar configuración y datos
    print("1. Cargando datos...")
    with open('config_operativa.json', 'r', encoding='utf-8') as f:
        config = json.load(f)
    
    Tc = config['tc_canonico']['Tc_ref']
    print(f"   📊 Tc canónico: {Tc:.6f}")
    
    # Cargar datos de referencia del Plan C exitoso
    ref_file = 'psi_theoretically_correct_20250816_010408.csv'
    df_ref = pd.read_csv(ref_file)
    x_values = df_ref['x'].values
    psi_ref = df_ref['psi_theoretically_correct'].values
    print(f"   📁 Referencia Plan C: {ref_file} ({len(x_values)} puntos)")
    
    # Cargar ceros
    zeros_df = pd.read_csv('data/zeros_ref.csv')
    gamma_values = zeros_df['gamma'].values
    print(f"   📊 Ceros cargados: {len(gamma_values)}")
    
    # 2. Calcular con bandwidth corregido
    print("\n2. Calculando con bandwidth CORREGIDO (Tc/10)...")
    psi_corrected = compute_psi_plan_c_corrected(x_values, gamma_values, Tc)
    
    # 3. Calcular con bandwidth incorrecto (para comparación)
    print("\n3. Calculando con bandwidth INCORRECTO (Tc/2)...")
    psi_incorrect = compute_psi_plan_c_incorrect(x_values, gamma_values, Tc)
    
    # 4. Evaluar métricas
    print("\n4. Evaluando métricas...")
    
    # Máscara de evaluación (x >= 200)
    mask_eval = x_values >= 200
    x_eval = x_values[mask_eval]
    psi_ref_eval = psi_ref[mask_eval]
    psi_corrected_eval = psi_corrected[mask_eval]
    psi_incorrect_eval = psi_incorrect[mask_eval]
    
    # Residuales relativos
    residual_corrected = np.abs(psi_ref_eval - psi_corrected_eval) / psi_ref_eval
    residual_incorrect = np.abs(psi_ref_eval - psi_incorrect_eval) / psi_ref_eval
    
    # Métricas
    metrics_corrected = {
        'median_rel_pct': float(np.median(residual_corrected) * 100),
        'p95_rel_pct': float(np.percentile(residual_corrected, 95) * 100),
        'k_empirico': float(np.median(psi_ref_eval / psi_corrected_eval))
    }
    
    metrics_incorrect = {
        'median_rel_pct': float(np.median(residual_incorrect) * 100),
        'p95_rel_pct': float(np.percentile(residual_incorrect, 95) * 100),
        'k_empirico': float(np.median(psi_ref_eval / psi_incorrect_eval))
    }
    
    print(f"   📊 Bandwidth CORREGIDO (Tc/10):")
    print(f"      k empírico: {metrics_corrected['k_empirico']:.6f}")
    print(f"      Mediana: {metrics_corrected['median_rel_pct']:.3f}%")
    print(f"      P95: {metrics_corrected['p95_rel_pct']:.3f}%")
    print(f"      Objetivo k: {'✓ ALCANZADO' if abs(metrics_corrected['k_empirico'] - 1.0) <= 0.005 else '✗ NO ALCANZADO'}")
    
    print(f"   📊 Bandwidth INCORRECTO (Tc/2):")
    print(f"      k empírico: {metrics_incorrect['k_empirico']:.6f}")
    print(f"      Mediana: {metrics_incorrect['median_rel_pct']:.3f}%")
    print(f"      P95: {metrics_incorrect['p95_rel_pct']:.3f}%")
    print(f"      Objetivo k: {'✓ ALCANZADO' if abs(metrics_incorrect['k_empirico'] - 1.0) <= 0.005 else '✗ NO ALCANZADO'}")
    
    # Mejora lograda
    mejora_k = abs(1.0 - metrics_incorrect['k_empirico']) / abs(1.0 - metrics_corrected['k_empirico']) if metrics_corrected['k_empirico'] != 1.0 else float('inf')
    mejora_mediana = metrics_incorrect['median_rel_pct'] / metrics_corrected['median_rel_pct'] if metrics_corrected['median_rel_pct'] > 0 else float('inf')
    
    print(f"   📈 Mejora lograda:")
    print(f"      Factor k: {mejora_k:.2f}x mejor")
    print(f"      Mediana: {mejora_mediana:.2f}x mejor")
    
    # 5. Verificar criterios Spec+
    print("\n5. Verificando criterios Spec+...")
    
    # Sesgo de signo
    residual_raw = psi_ref_eval - psi_corrected_eval
    signo_medio = np.mean(np.sign(residual_raw))
    
    # Pendiente
    from scipy import stats
    log_x = np.log10(x_eval)
    log_resid = np.log10(residual_corrected + 1e-10)
    slope, _, _, _, _ = stats.linregress(log_x, log_resid)
    
    # Evaluación de criterios
    criterios = {
        'median_rel_pass': bool(metrics_corrected['median_rel_pct'] <= 0.10),
        'p95_rel_pass': bool(metrics_corrected['p95_rel_pct'] <= 0.30),
        'k_pass': bool(abs(metrics_corrected['k_empirico'] - 1.0) <= 0.005),
        'signo_pass': bool(abs(signo_medio) <= 0.10),
        'slope_pass': bool(slope <= -0.5)
    }
    
    tests_passed = sum(criterios.values())
    spec_plus_pass = tests_passed >= 4
    
    print(f"   📊 Criterios Spec+:")
    print(f"      Mediana ≤0.10%: {'✓' if criterios['median_rel_pass'] else '✗'} ({metrics_corrected['median_rel_pct']:.3f}%)")
    print(f"      P95 ≤0.30%: {'✓' if criterios['p95_rel_pass'] else '✗'} ({metrics_corrected['p95_rel_pct']:.3f}%)")
    print(f"      k ≈ 1.000: {'✓' if criterios['k_pass'] else '✗'} ({metrics_corrected['k_empirico']:.6f})")
    print(f"      Sesgo ≤0.10: {'✓' if criterios['signo_pass'] else '✗'} ({abs(signo_medio):.3f})")
    print(f"      Pendiente ≤-0.5: {'✓' if criterios['slope_pass'] else '✗'} ({slope:.3f})")
    
    print(f"   🎯 Resultado: {'✅ SPEC+ PASS' if spec_plus_pass else '❌ SPEC+ FAIL'} ({tests_passed}/5)")
    
    # 6. Generar gráficos
    print("\n6. Generando gráficos de comparación...")
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
    
    # Gráfico 1: Comparación de ψ(x)
    mask_plot = x_values <= 3000
    ax1.loglog(x_values[mask_plot], psi_ref[mask_plot], 'b-', label='ψ_ref', linewidth=2)
    ax1.loglog(x_values[mask_plot], psi_corrected[mask_plot], 'g--', label='Corregido (Tc/10)', linewidth=2)
    ax1.loglog(x_values[mask_plot], psi_incorrect[mask_plot], 'r:', label='Incorrecto (Tc/2)', linewidth=2)
    ax1.set_xlabel('x')
    ax1.set_ylabel('ψ(x)')
    ax1.set_title('Comparación: Bandwidth Corregido vs Incorrecto')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Gráfico 2: Residuales relativos
    ax2.loglog(x_eval, residual_corrected * 100, 'g-', label='Corregido (Tc/10)', linewidth=2)
    ax2.loglog(x_eval, residual_incorrect * 100, 'r-', label='Incorrecto (Tc/2)', linewidth=2)
    ax2.axhline(y=0.10, color='black', linestyle='--', alpha=0.7, label='Objetivo (0.10%)')
    ax2.set_xlabel('x')
    ax2.set_ylabel('Residual relativo (%)')
    ax2.set_title('Residuales Relativos')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Gráfico 3: Factor k empírico
    k_values = [metrics_corrected['k_empirico'], metrics_incorrect['k_empirico']]
    k_labels = ['Corregido\n(Tc/10)', 'Incorrecto\n(Tc/2)']
    colors = ['green', 'red']
    
    ax3.bar(k_labels, k_values, alpha=0.7, color=colors)
    ax3.axhline(y=1.0, color='black', linestyle='-', alpha=0.7, label='k = 1 (ideal)')
    ax3.axhline(y=1.005, color='gray', linestyle='--', alpha=0.5, label='k = 1 ± 0.5%')
    ax3.axhline(y=0.995, color='gray', linestyle='--', alpha=0.5)
    ax3.set_ylabel('Factor k empírico')
    ax3.set_title('Factor k: Corregido vs Incorrecto')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Gráfico 4: Diferencia entre implementaciones
    diff_implementations = np.abs(psi_corrected_eval - psi_incorrect_eval)
    ax4.loglog(x_eval, diff_implementations, 'purple', linewidth=2)
    ax4.set_xlabel('x')
    ax4.set_ylabel('|ψ_corrected - ψ_incorrect|')
    ax4.set_title('Diferencia Absoluta entre Implementaciones')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plot_file = f'fix_plan_c_bandwidth_{timestamp}.png'
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    print(f"   💾 {plot_file}")
    
    # 7. Generar datos corregidos
    print("\n7. Generando datos corregidos...")
    
    # Datos operativos corregidos
    df_corrected = pd.DataFrame({
        'x': x_values,
        'psi_plan_c_corrected': psi_corrected
    })
    
    corrected_file = f'psi_plan_c_corrected_{timestamp}.csv'
    df_corrected.to_csv(corrected_file, index=False)
    print(f"   💾 {corrected_file}")
    
    # 8. Generar resumen
    summary = {
        'timestamp': timestamp,
        'correccion': 'Bandwidth Plan C: Tc/10 vs Tc/2',
        'configuracion': {
            'Tc': Tc,
            'bandwidth_corrected': Tc / 10,
            'bandwidth_incorrect': Tc / 2,
            'factor_diferencia': 5.0
        },
        'metricas_corrected': metrics_corrected,
        'metricas_incorrect': metrics_incorrect,
        'mejora': {
            'factor_k_mejora': float(mejora_k),
            'mediana_mejora': float(mejora_mediana)
        },
        'criterios_spec_plus': {
            'criterios': criterios,
            'tests_passed': f'{tests_passed}/5',
            'spec_plus_pass': bool(spec_plus_pass)
        },
        'conclusion': {
            'problema_resuelto': bool(spec_plus_pass),
            'causa_identificada': 'Bandwidth incorrecto (Tc/2 en lugar de Tc/10)',
            'solucion_aplicada': 'Corrección a bandwidth = Tc/10 como en Plan C original'
        },
        'archivos_generados': {
            'datos_corregidos': corrected_file,
            'grafico': plot_file
        }
    }
    
    summary_file = f'fix_plan_c_summary_{timestamp}.json'
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"   💾 {summary_file}")
    
    print(f"\n=== CORRECCIÓN COMPLETADA ===\n")
    print(f"🎯 Resultado: {'✅ PROBLEMA RESUELTO' if spec_plus_pass else '❌ REQUIERE MÁS TRABAJO'}")
    print(f"📊 Causa identificada: {summary['conclusion']['causa_identificada']}")
    print(f"💡 Solución aplicada: {summary['conclusion']['solucion_aplicada']}")
    
    if spec_plus_pass:
        print(f"\n🎉 ¡ÉXITO! Plan C corregido exitosamente")
        print(f"   k empírico: {metrics_corrected['k_empirico']:.6f} (objetivo: 1.000 ± 0.005)")
        print(f"   Mediana: {metrics_corrected['median_rel_pct']:.3f}% (objetivo: ≤0.10%)")
        print(f"   Criterios Spec+: {tests_passed}/5")
    else:
        print(f"\n⚠️ Mejora significativa lograda, pero requiere refinamiento adicional")
        print(f"   Criterios Spec+ cumplidos: {tests_passed}/5")

if __name__ == '__main__':
    main()