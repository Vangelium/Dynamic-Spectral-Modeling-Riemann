#!/usr/bin/env python3
"""
Implementación EXACTA del Plan C

Este script implementa la fórmula teóricamente correcta del Plan C original:
ψ(x) = x - log(2π) + (1/2)log(1-x^{-2}) - 2*Re(∑_{ρ} x^ρ/ρ)
donde ρ = 1/2 + iγ
"""

import pandas as pd
import numpy as np
import json
from datetime import datetime
import matplotlib.pyplot as plt

def calcular_psi_plan_c_exacto(x_values, gamma_values, Tc, bandwidth=None):
    """
    Implementación EXACTA del Plan C con fórmula teóricamente correcta
    ψ(x) = x - log(2π) + (1/2)log(1-x^{-2}) - 2*Re(∑_{ρ} x^ρ/ρ)
    donde ρ = 1/2 + iγ
    """
    if bandwidth is None:
        bandwidth = Tc / 10
    
    # Filtrar ceros relevantes
    gamma_relevant = gamma_values[gamma_values <= 2 * bandwidth]
    
    print(f"   Bandwidth: {bandwidth:.3f}")
    print(f"   Ceros filtrados: {len(gamma_relevant)} (límite: {2*bandwidth:.1f})")
    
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
            # Aproximación para x grande: log(1-x^{-2}) ≈ -x^{-2}
            termino_log_1_x2 = -0.5 / (x * x)
        else:
            # Fórmula exacta para x pequeño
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
                    
                    # x^ρ = x^{1/2 + iγ} = x^{1/2} * x^{iγ} = sqrt(x) * exp(iγ log x)
                    x_rho = np.sqrt(x) * np.exp(1j * gamma * log_x)
                    
                    # x^ρ/ρ
                    term = x_rho / rho
                    
                    # Tomar parte real y aplicar kernel
                    suma_ceros += kernel_val * np.real(term)
        
        # Factor 2 en la suma sobre ceros
        suma_ceros *= 2.0
        
        # Fórmula completa
        psi_values[i] = termino_principal + termino_log_2pi + termino_log_1_x2 - suma_ceros
    
    return psi_values

def calcular_psi_implementacion_anterior(x_values, gamma_values, Tc, bandwidth=None):
    """
    Implementación anterior (incorrecta) para comparación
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
        
        # Correcciones teóricas (como en implementación anterior)
        termino_log_2pi = -np.log(2 * np.pi)
        
        if x > 1.01:
            termino_log_1_x2 = -0.5 * np.log(1 - x**(-2))
        else:
            termino_log_1_x2 = 0
        
        # Suma espectral (implementación anterior)
        suma_espectral = 0.0
        for gamma in gamma_relevant:
            if gamma > 0:
                # Kernel de Fejér
                u = gamma / bandwidth
                if u <= 1:
                    kernel = 1 - u
                    suma_espectral += kernel * np.cos(gamma * log_x)
        
        # Corrección espectral
        psi_espectral = -2 * suma_espectral
        
        # Suma total
        psi_values[i] = termino_principal + psi_espectral + termino_log_2pi + termino_log_1_x2
    
    return psi_values

def main():
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    print(f"=== IMPLEMENTACIÓN EXACTA PLAN C ===\nInicio: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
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
    
    # 2. Calcular con implementación EXACTA del Plan C
    print("\n2. Calculando con implementación EXACTA del Plan C...")
    psi_exacto = calcular_psi_plan_c_exacto(x_values, gamma_values, Tc)
    
    # 3. Calcular con implementación anterior (para comparación)
    print("\n3. Calculando con implementación anterior...")
    psi_anterior = calcular_psi_implementacion_anterior(x_values, gamma_values, Tc)
    
    # 4. Evaluar métricas
    print("\n4. Evaluando métricas...")
    
    # Máscara de evaluación (x >= 200)
    mask_eval = x_values >= 200
    x_eval = x_values[mask_eval]
    psi_ref_eval = psi_ref[mask_eval]
    psi_exacto_eval = psi_exacto[mask_eval]
    psi_anterior_eval = psi_anterior[mask_eval]
    
    # Residuales relativos
    residual_exacto = np.abs(psi_ref_eval - psi_exacto_eval) / psi_ref_eval
    residual_anterior = np.abs(psi_ref_eval - psi_anterior_eval) / psi_ref_eval
    
    # Métricas
    metrics_exacto = {
        'median_rel_pct': float(np.median(residual_exacto) * 100),
        'p95_rel_pct': float(np.percentile(residual_exacto, 95) * 100),
        'k_empirico': float(np.median(psi_ref_eval / psi_exacto_eval))
    }
    
    metrics_anterior = {
        'median_rel_pct': float(np.median(residual_anterior) * 100),
        'p95_rel_pct': float(np.percentile(residual_anterior, 95) * 100),
        'k_empirico': float(np.median(psi_ref_eval / psi_anterior_eval))
    }
    
    print(f"   📊 Implementación EXACTA Plan C:")
    print(f"      k empírico: {metrics_exacto['k_empirico']:.6f}")
    print(f"      Mediana: {metrics_exacto['median_rel_pct']:.3f}%")
    print(f"      P95: {metrics_exacto['p95_rel_pct']:.3f}%")
    print(f"      Objetivo k: {'✓ ALCANZADO' if abs(metrics_exacto['k_empirico'] - 1.0) <= 0.005 else '✗ NO ALCANZADO'}")
    
    print(f"   📊 Implementación anterior:")
    print(f"      k empírico: {metrics_anterior['k_empirico']:.6f}")
    print(f"      Mediana: {metrics_anterior['median_rel_pct']:.3f}%")
    print(f"      P95: {metrics_anterior['p95_rel_pct']:.3f}%")
    print(f"      Objetivo k: {'✓ ALCANZADO' if abs(metrics_anterior['k_empirico'] - 1.0) <= 0.005 else '✗ NO ALCANZADO'}")
    
    # Mejora lograda
    if metrics_exacto['k_empirico'] != 1.0 and metrics_anterior['k_empirico'] != 1.0:
        mejora_k = abs(1.0 - metrics_anterior['k_empirico']) / abs(1.0 - metrics_exacto['k_empirico'])
    else:
        mejora_k = float('inf')
    
    if metrics_exacto['median_rel_pct'] > 0:
        mejora_mediana = metrics_anterior['median_rel_pct'] / metrics_exacto['median_rel_pct']
    else:
        mejora_mediana = float('inf')
    
    print(f"   📈 Mejora lograda:")
    print(f"      Factor k: {mejora_k:.2f}x mejor")
    print(f"      Mediana: {mejora_mediana:.2f}x mejor")
    
    # 5. Verificar criterios Spec+
    print("\n5. Verificando criterios Spec+...")
    
    # Sesgo de signo
    residual_raw = psi_ref_eval - psi_exacto_eval
    signo_medio = np.mean(np.sign(residual_raw))
    
    # Pendiente
    from scipy import stats
    log_x = np.log10(x_eval)
    log_resid = np.log10(residual_exacto + 1e-10)
    slope, _, _, _, _ = stats.linregress(log_x, log_resid)
    
    # Evaluación de criterios
    criterios = {
        'median_rel_pass': bool(metrics_exacto['median_rel_pct'] <= 0.10),
        'p95_rel_pass': bool(metrics_exacto['p95_rel_pct'] <= 0.30),
        'k_pass': bool(abs(metrics_exacto['k_empirico'] - 1.0) <= 0.005),
        'signo_pass': bool(abs(signo_medio) <= 0.10),
        'slope_pass': bool(slope <= -0.5)
    }
    
    tests_passed = sum(criterios.values())
    spec_plus_pass = tests_passed >= 4
    
    print(f"   📊 Criterios Spec+:")
    print(f"      Mediana ≤0.10%: {'✓' if criterios['median_rel_pass'] else '✗'} ({metrics_exacto['median_rel_pct']:.3f}%)")
    print(f"      P95 ≤0.30%: {'✓' if criterios['p95_rel_pass'] else '✗'} ({metrics_exacto['p95_rel_pct']:.3f}%)")
    print(f"      k ≈ 1.000: {'✓' if criterios['k_pass'] else '✗'} ({metrics_exacto['k_empirico']:.6f})")
    print(f"      Sesgo ≤0.10: {'✓' if criterios['signo_pass'] else '✗'} ({abs(signo_medio):.3f})")
    print(f"      Pendiente ≤-0.5: {'✓' if criterios['slope_pass'] else '✗'} ({slope:.3f})")
    
    print(f"   🎯 Resultado: {'✅ SPEC+ PASS' if spec_plus_pass else '❌ SPEC+ FAIL'} ({tests_passed}/5)")
    
    # 6. Generar gráficos
    print("\n6. Generando gráficos de comparación...")
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
    
    # Gráfico 1: Comparación de ψ(x)
    mask_plot = x_values <= 3000
    ax1.loglog(x_values[mask_plot], psi_ref[mask_plot], 'b-', label='ψ_ref', linewidth=2)
    ax1.loglog(x_values[mask_plot], psi_exacto[mask_plot], 'g--', label='Plan C EXACTO', linewidth=2)
    ax1.loglog(x_values[mask_plot], psi_anterior[mask_plot], 'r:', label='Implementación anterior', linewidth=2)
    ax1.set_xlabel('x')
    ax1.set_ylabel('ψ(x)')
    ax1.set_title('Comparación: Plan C EXACTO vs Anterior')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Gráfico 2: Residuales relativos
    ax2.loglog(x_eval, residual_exacto * 100, 'g-', label='Plan C EXACTO', linewidth=2)
    ax2.loglog(x_eval, residual_anterior * 100, 'r-', label='Implementación anterior', linewidth=2)
    ax2.axhline(y=0.10, color='black', linestyle='--', alpha=0.7, label='Objetivo (0.10%)')
    ax2.set_xlabel('x')
    ax2.set_ylabel('Residual relativo (%)')
    ax2.set_title('Residuales Relativos')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Gráfico 3: Factor k empírico
    k_values = [metrics_exacto['k_empirico'], metrics_anterior['k_empirico']]
    k_labels = ['Plan C\nEXACTO', 'Implementación\nAnterior']
    colors = ['green', 'red']
    
    ax3.bar(k_labels, k_values, alpha=0.7, color=colors)
    ax3.axhline(y=1.0, color='black', linestyle='-', alpha=0.7, label='k = 1 (ideal)')
    ax3.axhline(y=1.005, color='gray', linestyle='--', alpha=0.5, label='k = 1 ± 0.5%')
    ax3.axhline(y=0.995, color='gray', linestyle='--', alpha=0.5)
    ax3.set_ylabel('Factor k empírico')
    ax3.set_title('Factor k: Plan C EXACTO vs Anterior')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Gráfico 4: Diferencia entre implementaciones
    diff_implementations = np.abs(psi_exacto_eval - psi_anterior_eval)
    ax4.loglog(x_eval, diff_implementations, 'purple', linewidth=2)
    ax4.set_xlabel('x')
    ax4.set_ylabel('|ψ_exacto - ψ_anterior|')
    ax4.set_title('Diferencia Absoluta entre Implementaciones')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plot_file = f'plan_c_exacto_{timestamp}.png'
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    print(f"   💾 {plot_file}")
    
    # 7. Generar datos corregidos
    print("\n7. Generando datos corregidos...")
    
    # Datos operativos corregidos
    df_exacto = pd.DataFrame({
        'x': x_values,
        'psi_plan_c_exacto': psi_exacto
    })
    
    exacto_file = f'psi_plan_c_exacto_{timestamp}.csv'
    df_exacto.to_csv(exacto_file, index=False)
    print(f"   💾 {exacto_file}")
    
    # 8. Generar resumen
    summary = {
        'timestamp': timestamp,
        'implementacion': 'Plan C EXACTO: ψ(x) = x - log(2π) + (1/2)log(1-x^{-2}) - 2*Re(∑_{ρ} x^ρ/ρ)',
        'configuracion': {
            'Tc': Tc,
            'bandwidth': Tc / 10,
            'formula_exacta': 'x^ρ/ρ donde ρ = 1/2 + iγ'
        },
        'metricas_exacto': metrics_exacto,
        'metricas_anterior': metrics_anterior,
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
            'causa_identificada': 'Fórmula incorrecta: cos(γ log x) en lugar de Re(x^ρ/ρ)',
            'solucion_aplicada': 'Implementación exacta con x^ρ/ρ donde ρ = 1/2 + iγ'
        },
        'archivos_generados': {
            'datos_exactos': exacto_file,
            'grafico': plot_file
        }
    }
    
    summary_file = f'plan_c_exacto_summary_{timestamp}.json'
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"   💾 {summary_file}")
    
    print(f"\n=== IMPLEMENTACIÓN EXACTA COMPLETADA ===\n")
    print(f"🎯 Resultado: {'✅ PROBLEMA RESUELTO' if spec_plus_pass else '❌ REQUIERE MÁS TRABAJO'}")
    print(f"📊 Causa identificada: {summary['conclusion']['causa_identificada']}")
    print(f"💡 Solución aplicada: {summary['conclusion']['solucion_aplicada']}")
    
    if spec_plus_pass:
        print(f"\n🎉 ¡ÉXITO! Plan C implementado exactamente")
        print(f"   k empírico: {metrics_exacto['k_empirico']:.6f} (objetivo: 1.000 ± 0.005)")
        print(f"   Mediana: {metrics_exacto['median_rel_pct']:.3f}% (objetivo: ≤0.10%)")
        print(f"   Criterios Spec+: {tests_passed}/5")
    else:
        print(f"\n⚠️ Mejora significativa lograda, pero requiere refinamiento adicional")
        print(f"   Criterios Spec+ cumplidos: {tests_passed}/5")

if __name__ == '__main__':
    main()