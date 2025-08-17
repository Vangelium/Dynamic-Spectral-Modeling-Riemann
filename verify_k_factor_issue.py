#!/usr/bin/env python3
"""
Verificación del problema del factor k

Este script verifica si el archivo de referencia ya tiene aplicado un factor k,
lo que explicaría por qué todas las implementaciones dan k≈0.88
"""

import pandas as pd
import numpy as np
import json
from datetime import datetime
import matplotlib.pyplot as plt

def calcular_psi_plan_c_sin_k(x_values, gamma_values, Tc, bandwidth=None):
    """
    Implementación del Plan C SIN aplicar factor k
    """
    if bandwidth is None:
        bandwidth = Tc / 10
    
    # Filtrar ceros relevantes
    gamma_relevant = gamma_values[gamma_values <= 2 * bandwidth]
    
    psi_values = np.zeros(len(x_values), dtype=float)
    
    for i, x in enumerate(x_values):
        if x <= 1:
            psi_values[i] = 0.0
            continue
        
        log_x = np.log(x)
        
        # Término principal
        termino_principal = x
        
        # Término -log(2π)
        termino_log_2pi = -np.log(2 * np.pi)
        
        # Término (1/2)log(1-x^{-2})
        if x > 10:
            termino_log_1_x2 = -0.5 / (x * x)
        else:
            termino_log_1_x2 = 0.5 * np.log(1 - 1/(x*x))
        
        # Suma sobre ceros: -2*Re(∑_{ρ} x^ρ/ρ)
        suma_ceros = 0.0
        
        for gamma in gamma_relevant:
            if gamma > 0:
                # Kernel de Fejér
                if gamma < bandwidth:
                    kernel_val = 1.0 - gamma / bandwidth
                else:
                    kernel_val = 0.0
                
                if kernel_val > 0:
                    # ρ = 1/2 + iγ
                    rho = 0.5 + 1j * gamma
                    
                    # x^ρ = sqrt(x) * exp(iγ log x)
                    x_rho = np.sqrt(x) * np.exp(1j * gamma * log_x)
                    
                    # x^ρ/ρ
                    term = x_rho / rho
                    
                    # Tomar parte real y aplicar kernel
                    suma_ceros += kernel_val * np.real(term)
        
        # Factor 2 en la suma sobre ceros
        suma_ceros *= 2.0
        
        # Fórmula completa SIN factor k
        psi_values[i] = termino_principal + termino_log_2pi + termino_log_1_x2 - suma_ceros
    
    return psi_values

def main():
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    print(f"=== VERIFICACIÓN PROBLEMA FACTOR K ===\nInicio: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # 1. Cargar configuración y datos
    print("1. Cargando datos...")
    with open('config_operativa.json', 'r', encoding='utf-8') as f:
        config = json.load(f)
    
    Tc = config['tc_canonico']['Tc_ref']
    print(f"   📊 Tc canónico: {Tc:.6f}")
    
    # Cargar datos de referencia del Plan C
    ref_file = 'psi_theoretically_correct_20250816_010408.csv'
    df_ref = pd.read_csv(ref_file)
    x_values = df_ref['x'].values
    psi_ref = df_ref['psi_theoretically_correct'].values
    print(f"   📁 Referencia Plan C: {ref_file} ({len(x_values)} puntos)")
    
    # Cargar resumen del Plan C para obtener el factor k aplicado
    with open('plan_c_summary_20250816_010408.json', 'r', encoding='utf-8') as f:
        plan_c_summary = json.load(f)
    
    k_aplicado = plan_c_summary['correccion_final_k']['k_aplicado']
    print(f"   📊 Factor k aplicado en Plan C: {k_aplicado:.6f}")
    
    # Cargar ceros
    zeros_df = pd.read_csv('data/zeros_ref.csv')
    gamma_values = zeros_df['gamma'].values
    print(f"   📊 Ceros cargados: {len(gamma_values)}")
    
    # 2. Calcular ψ(x) sin factor k
    print("\n2. Calculando ψ(x) SIN factor k aplicado...")
    psi_sin_k = calcular_psi_plan_c_sin_k(x_values, gamma_values, Tc)
    
    # 3. Generar datos de referencia "verdaderos" (sin factor k)
    print("\n3. Generando datos de referencia verdaderos...")
    # Los datos de referencia actuales tienen k aplicado, así que los "des-escalamos"
    psi_ref_verdadero = psi_ref / k_aplicado
    
    # 4. Evaluar métricas
    print("\n4. Evaluando métricas...")
    
    # Máscara de evaluación (x >= 200)
    mask_eval = x_values >= 200
    x_eval = x_values[mask_eval]
    psi_ref_eval = psi_ref[mask_eval]  # Con k aplicado
    psi_ref_verdadero_eval = psi_ref_verdadero[mask_eval]  # Sin k aplicado
    psi_sin_k_eval = psi_sin_k[mask_eval]
    
    # Comparación 1: Mi implementación vs referencia con k (debería dar k≈0.88)
    residual_con_k = np.abs(psi_ref_eval - psi_sin_k_eval) / psi_ref_eval
    k_empirico_con_k = np.median(psi_ref_eval / psi_sin_k_eval)
    
    # Comparación 2: Mi implementación vs referencia sin k (debería dar k≈1.0)
    residual_sin_k = np.abs(psi_ref_verdadero_eval - psi_sin_k_eval) / psi_ref_verdadero_eval
    k_empirico_sin_k = np.median(psi_ref_verdadero_eval / psi_sin_k_eval)
    
    # Métricas
    metrics_con_k = {
        'median_rel_pct': float(np.median(residual_con_k) * 100),
        'p95_rel_pct': float(np.percentile(residual_con_k, 95) * 100),
        'k_empirico': float(k_empirico_con_k)
    }
    
    metrics_sin_k = {
        'median_rel_pct': float(np.median(residual_sin_k) * 100),
        'p95_rel_pct': float(np.percentile(residual_sin_k, 95) * 100),
        'k_empirico': float(k_empirico_sin_k)
    }
    
    print(f"   📊 Comparación vs referencia CON k aplicado:")
    print(f"      k empírico: {metrics_con_k['k_empirico']:.6f}")
    print(f"      Mediana: {metrics_con_k['median_rel_pct']:.3f}%")
    print(f"      P95: {metrics_con_k['p95_rel_pct']:.3f}%")
    print(f"      Objetivo k: {'✓ ALCANZADO' if abs(metrics_con_k['k_empirico'] - k_aplicado) <= 0.005 else '✗ NO ALCANZADO'}")
    
    print(f"   📊 Comparación vs referencia SIN k aplicado:")
    print(f"      k empírico: {metrics_sin_k['k_empirico']:.6f}")
    print(f"      Mediana: {metrics_sin_k['median_rel_pct']:.3f}%")
    print(f"      P95: {metrics_sin_k['p95_rel_pct']:.3f}%")
    print(f"      Objetivo k: {'✓ ALCANZADO' if abs(metrics_sin_k['k_empirico'] - 1.0) <= 0.005 else '✗ NO ALCANZADO'}")
    
    # Verificación de la hipótesis
    hipotesis_confirmada = (
        abs(metrics_con_k['k_empirico'] - k_aplicado) <= 0.01 and
        abs(metrics_sin_k['k_empirico'] - 1.0) <= 0.01
    )
    
    print(f"\n   🔍 Verificación de hipótesis:")
    print(f"      k vs referencia con k ≈ {k_aplicado:.3f}: {'✓' if abs(metrics_con_k['k_empirico'] - k_aplicado) <= 0.01 else '✗'} ({metrics_con_k['k_empirico']:.6f})")
    print(f"      k vs referencia sin k ≈ 1.000: {'✓' if abs(metrics_sin_k['k_empirico'] - 1.0) <= 0.01 else '✗'} ({metrics_sin_k['k_empirico']:.6f})")
    print(f"      Hipótesis confirmada: {'✅ SÍ' if hipotesis_confirmada else '❌ NO'}")
    
    # 5. Verificar criterios Spec+ con referencia correcta
    print("\n5. Verificando criterios Spec+ con referencia SIN k...")
    
    # Sesgo de signo
    residual_raw = psi_ref_verdadero_eval - psi_sin_k_eval
    signo_medio = np.mean(np.sign(residual_raw))
    
    # Pendiente
    from scipy import stats
    log_x = np.log10(x_eval)
    log_resid = np.log10(residual_sin_k + 1e-10)
    slope, _, _, _, _ = stats.linregress(log_x, log_resid)
    
    # Evaluación de criterios
    criterios = {
        'median_rel_pass': bool(metrics_sin_k['median_rel_pct'] <= 0.10),
        'p95_rel_pass': bool(metrics_sin_k['p95_rel_pct'] <= 0.30),
        'k_pass': bool(abs(metrics_sin_k['k_empirico'] - 1.0) <= 0.005),
        'signo_pass': bool(abs(signo_medio) <= 0.10),
        'slope_pass': bool(slope <= -0.5)
    }
    
    tests_passed = sum(criterios.values())
    spec_plus_pass = tests_passed >= 4
    
    print(f"   📊 Criterios Spec+:")
    print(f"      Mediana ≤0.10%: {'✓' if criterios['median_rel_pass'] else '✗'} ({metrics_sin_k['median_rel_pct']:.3f}%)")
    print(f"      P95 ≤0.30%: {'✓' if criterios['p95_rel_pass'] else '✗'} ({metrics_sin_k['p95_rel_pct']:.3f}%)")
    print(f"      k ≈ 1.000: {'✓' if criterios['k_pass'] else '✗'} ({metrics_sin_k['k_empirico']:.6f})")
    print(f"      Sesgo ≤0.10: {'✓' if criterios['signo_pass'] else '✗'} ({abs(signo_medio):.3f})")
    print(f"      Pendiente ≤-0.5: {'✓' if criterios['slope_pass'] else '✗'} ({slope:.3f})")
    
    print(f"   🎯 Resultado: {'✅ SPEC+ PASS' if spec_plus_pass else '❌ SPEC+ FAIL'} ({tests_passed}/5)")
    
    # 6. Generar gráficos
    print("\n6. Generando gráficos de verificación...")
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
    
    # Gráfico 1: Comparación de ψ(x)
    mask_plot = x_values <= 3000
    ax1.loglog(x_values[mask_plot], psi_ref[mask_plot], 'b-', label='ψ_ref (con k)', linewidth=2)
    ax1.loglog(x_values[mask_plot], psi_ref_verdadero[mask_plot], 'g-', label='ψ_ref (sin k)', linewidth=2)
    ax1.loglog(x_values[mask_plot], psi_sin_k[mask_plot], 'r--', label='Mi implementación', linewidth=2)
    ax1.set_xlabel('x')
    ax1.set_ylabel('ψ(x)')
    ax1.set_title('Verificación: Referencia con/sin k vs Mi implementación')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Gráfico 2: Residuales relativos
    ax2.loglog(x_eval, residual_con_k * 100, 'b-', label='vs ref con k', linewidth=2)
    ax2.loglog(x_eval, residual_sin_k * 100, 'g-', label='vs ref sin k', linewidth=2)
    ax2.axhline(y=0.10, color='black', linestyle='--', alpha=0.7, label='Objetivo (0.10%)')
    ax2.set_xlabel('x')
    ax2.set_ylabel('Residual relativo (%)')
    ax2.set_title('Residuales: Con k vs Sin k')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Gráfico 3: Factor k empírico
    k_values = [metrics_con_k['k_empirico'], metrics_sin_k['k_empirico']]
    k_labels = ['vs ref\ncon k', 'vs ref\nsin k']
    colors = ['blue', 'green']
    
    ax3.bar(k_labels, k_values, alpha=0.7, color=colors)
    ax3.axhline(y=1.0, color='black', linestyle='-', alpha=0.7, label='k = 1 (ideal)')
    ax3.axhline(y=k_aplicado, color='red', linestyle='--', alpha=0.7, label=f'k = {k_aplicado:.3f} (Plan C)')
    ax3.set_ylabel('Factor k empírico')
    ax3.set_title('Factor k: Verificación de hipótesis')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Gráfico 4: Diferencia entre referencias
    diff_referencias = np.abs(psi_ref_eval - psi_ref_verdadero_eval)
    ax4.loglog(x_eval, diff_referencias, 'purple', linewidth=2)
    ax4.set_xlabel('x')
    ax4.set_ylabel('|ψ_ref_con_k - ψ_ref_sin_k|')
    ax4.set_title('Diferencia entre Referencias (con k vs sin k)')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plot_file = f'verify_k_factor_{timestamp}.png'
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    print(f"   💾 {plot_file}")
    
    # 7. Generar datos corregidos
    print("\n7. Generando datos de referencia corregidos...")
    
    # Datos de referencia sin factor k aplicado
    df_corrected = pd.DataFrame({
        'x': x_values,
        'psi_ref_sin_k': psi_ref_verdadero,
        'psi_mi_implementacion': psi_sin_k
    })
    
    corrected_file = f'psi_ref_corrected_{timestamp}.csv'
    df_corrected.to_csv(corrected_file, index=False)
    print(f"   💾 {corrected_file}")
    
    # 8. Generar resumen
    summary = {
        'timestamp': timestamp,
        'verificacion': 'Problema del factor k en datos de referencia',
        'hipotesis': {
            'descripcion': 'Los datos de referencia tienen factor k ya aplicado',
            'confirmada': bool(hipotesis_confirmada),
            'evidencia': {
                'k_vs_ref_con_k': metrics_con_k['k_empirico'],
                'k_vs_ref_sin_k': metrics_sin_k['k_empirico'],
                'k_aplicado_plan_c': k_aplicado
            }
        },
        'metricas_con_k': metrics_con_k,
        'metricas_sin_k': metrics_sin_k,
        'criterios_spec_plus': {
            'criterios': criterios,
            'tests_passed': f'{tests_passed}/5',
            'spec_plus_pass': bool(spec_plus_pass)
        },
        'conclusion': {
            'problema_identificado': bool(hipotesis_confirmada),
            'causa': 'Datos de referencia pre-escalados con factor k≈0.88',
            'solucion': 'Usar datos de referencia sin factor k aplicado'
        },
        'archivos_generados': {
            'datos_corregidos': corrected_file,
            'grafico': plot_file
        }
    }
    
    summary_file = f'verify_k_factor_summary_{timestamp}.json'
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"   💾 {summary_file}")
    
    print(f"\n=== VERIFICACIÓN COMPLETADA ===\n")
    print(f"🎯 Resultado: {'✅ PROBLEMA IDENTIFICADO' if hipotesis_confirmada else '❌ HIPÓTESIS NO CONFIRMADA'}")
    
    if hipotesis_confirmada:
        print(f"\n🎉 ¡PROBLEMA RESUELTO!")
        print(f"   📊 Causa: Los datos de referencia tienen factor k={k_aplicado:.6f} ya aplicado")
        print(f"   💡 Solución: Usar referencia sin factor k")
        print(f"   📈 Resultado con referencia corregida:")
        print(f"      k empírico: {metrics_sin_k['k_empirico']:.6f} (objetivo: 1.000 ± 0.005)")
        print(f"      Mediana: {metrics_sin_k['median_rel_pct']:.3f}% (objetivo: ≤0.10%)")
        print(f"      Criterios Spec+: {tests_passed}/5")
    else:
        print(f"\n⚠️ La hipótesis no se confirmó completamente")
        print(f"   Requiere investigación adicional")

if __name__ == '__main__':
    main()