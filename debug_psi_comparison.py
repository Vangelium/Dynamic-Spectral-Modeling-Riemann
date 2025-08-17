#!/usr/bin/env python3
"""
Script de diagnóstico para comparar implementaciones de ψ(x)
Identifica diferencias entre la implementación actual y el Plan C exitoso
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def compute_psi_plan_c_exact(x_vals, gamma_zeros, T_c):
    """Implementación EXACTA del Plan C que logró k=1.000"""
    
    # Bandwidth para kernel Fejér triangular (EXACTO como Plan C)
    bandwidth = T_c / 10
    
    # Filtrar ceros relevantes (EXACTO como Plan C)
    mask_relevant = gamma_zeros <= 2 * bandwidth
    gamma_relevant = gamma_zeros[mask_relevant]
    
    print(f"Plan C: T_c={T_c}, bandwidth={bandwidth:.3f}, ceros relevantes={len(gamma_relevant)}")
    
    # Inicializar resultado
    psi_values = np.zeros(len(x_vals))
    
    for i, x in enumerate(x_vals):
        if x <= 1:
            psi_values[i] = 0.0
            continue
        
        log_x = np.log(x)
        
        # Suma sobre ceros no triviales
        suma_ceros = 0.0
        
        for gamma in gamma_relevant:
            # Kernel de Fejér normalizado (EXACTO como Plan C)
            if gamma < bandwidth:
                kernel_val = 1.0 - gamma / bandwidth
            else:
                kernel_val = 0.0
            
            # Fórmula teóricamente correcta (EXACTA del Plan C):
            # ψ(x) = x - log(2π) - (1/2)log(1-x^{-2}) - ∑_{ρ} x^ρ/ρ
            # Para ρ = 1/2 + iγ: x^ρ/ρ = x^{1/2} * x^{iγ} / (1/2 + iγ)
            
            rho = 0.5 + 1j * gamma  # ρ = 1/2 + iγ
            x_rho = (x ** 0.5) * np.exp(1j * gamma * log_x)  # x^ρ
            term = x_rho / rho  # x^ρ/ρ
            
            # Tomar parte real y aplicar kernel
            suma_ceros += kernel_val * np.real(term)
        
        # Fórmula explícita completa de ψ(x) (EXACTA del Plan C)
        # ψ(x) = x - log(2π) - (1/2)log(1-x^{-2}) - 2*Re(∑_{ρ} x^ρ/ρ)
        
        termino_principal = x
        termino_log_2pi = np.log(2 * np.pi)
        
        # Término log(1-x^{-2}) ≈ -x^{-2}/2 para x grande (EXACTO como Plan C)
        if x > 10:
            termino_log_1_x2 = -0.5 / (x * x)
        else:
            termino_log_1_x2 = 0.5 * np.log(1 - 1/(x*x))
        
        # Factor 2 en la suma sobre ceros (EXACTO como Plan C)
        suma_ceros *= 2.0
        
        psi_values[i] = termino_principal - termino_log_2pi + termino_log_1_x2 - suma_ceros
    
    return psi_values

def compute_psi_simple_test(x_vals, gamma_zeros, T_c):
    """Implementación simplificada para test"""
    
    # Usar solo primeros 1000 ceros
    gamma_subset = gamma_zeros[:1000]
    
    print(f"Test simple: T_c={T_c}, ceros usados={len(gamma_subset)}")
    
    psi_values = np.zeros(len(x_vals))
    
    for i, x in enumerate(x_vals):
        if x <= 1:
            psi_values[i] = 0.0
            continue
        
        log_x = np.log(x)
        
        # Suma básica sin kernel
        suma_ceros = 0.0
        
        for gamma in gamma_subset:
            rho = 0.5 + 1j * gamma
            x_rho = (x ** 0.5) * np.exp(1j * gamma * log_x)
            term = x_rho / rho
            suma_ceros += np.real(term)
        
        # Fórmula básica
        termino_principal = x
        termino_log_2pi = np.log(2 * np.pi)
        termino_log_1_x2 = -0.5 / (x * x) if x > 10 else 0.5 * np.log(1 - 1/(x*x))
        
        suma_ceros *= 2.0
        
        psi_values[i] = termino_principal - termino_log_2pi + termino_log_1_x2 - suma_ceros
    
    return psi_values

def main():
    print("=== DIAGNÓSTICO DE IMPLEMENTACIÓN ψ(x) ===")
    
    # Cargar datos
    print("\n1. Cargando datos...")
    
    # Datos de referencia del Plan C
    psi_ref_df = pd.read_csv('psi_theoretically_correct_20250816_010408.csv')
    x_vals = psi_ref_df['x'].values
    psi_ref = psi_ref_df['psi_theoretically_correct'].values
    
    # Ceros de Riemann
    zeros_df = pd.read_csv('data/zeros_ref.csv')
    gamma_zeros = zeros_df['gamma'].values
    
    # Parámetros
    T_c = 10000  # Valor típico usado en experimentos
    
    print(f"Datos cargados: {len(x_vals)} puntos x, {len(gamma_zeros)} ceros")
    print(f"Rango x: {x_vals.min():.1f} - {x_vals.max():.1f}")
    print(f"T_c usado: {T_c}")
    
    # Tomar muestra pequeña para diagnóstico rápido
    n_sample = 100
    indices = np.linspace(0, len(x_vals)-1, n_sample, dtype=int)
    x_sample = x_vals[indices]
    psi_ref_sample = psi_ref[indices]
    
    print(f"\nUsando muestra de {n_sample} puntos para diagnóstico")
    
    # Implementación Plan C exacta
    print("\n2. Calculando con implementación Plan C exacta...")
    psi_plan_c = compute_psi_plan_c_exact(x_sample, gamma_zeros, T_c)
    
    # Implementación simple
    print("\n3. Calculando con implementación simple...")
    psi_simple = compute_psi_simple_test(x_sample, gamma_zeros, T_c)
    
    # Análisis de diferencias
    print("\n4. Análisis de diferencias...")
    
    # vs referencia Plan C
    diff_ref = psi_plan_c - psi_ref_sample
    rel_error_ref = np.abs(diff_ref / psi_ref_sample) * 100
    
    print(f"\nPlan C vs Referencia:")
    print(f"  Error absoluto medio: {np.mean(np.abs(diff_ref)):.6f}")
    print(f"  Error relativo mediano: {np.median(rel_error_ref):.3f}%")
    print(f"  Error relativo P95: {np.percentile(rel_error_ref, 95):.3f}%")
    
    # vs simple
    diff_simple = psi_simple - psi_ref_sample
    rel_error_simple = np.abs(diff_simple / psi_ref_sample) * 100
    
    print(f"\nSimple vs Referencia:")
    print(f"  Error absoluto medio: {np.mean(np.abs(diff_simple)):.6f}")
    print(f"  Error relativo mediano: {np.median(rel_error_simple):.3f}%")
    print(f"  Error relativo P95: {np.percentile(rel_error_simple, 95):.3f}%")
    
    # Comparar implementaciones entre sí
    diff_implementations = psi_plan_c - psi_simple
    print(f"\nPlan C vs Simple:")
    print(f"  Diferencia absoluta media: {np.mean(np.abs(diff_implementations)):.6f}")
    print(f"  Diferencia máxima: {np.max(np.abs(diff_implementations)):.6f}")
    
    # Mostrar algunos valores específicos
    print(f"\n5. Valores específicos (primeros 5 puntos):")
    for i in range(min(5, len(x_sample))):
        print(f"  x={x_sample[i]:.1f}: ref={psi_ref_sample[i]:.6f}, plan_c={psi_plan_c[i]:.6f}, simple={psi_simple[i]:.6f}")
    
    # Gráfico de comparación
    print("\n6. Generando gráfico de comparación...")
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Gráfico 1: Valores
    ax1.plot(x_sample, psi_ref_sample, 'k-', label='Referencia Plan C', linewidth=2)
    ax1.plot(x_sample, psi_plan_c, 'r--', label='Implementación Plan C', alpha=0.8)
    ax1.plot(x_sample, psi_simple, 'b:', label='Implementación Simple', alpha=0.8)
    ax1.set_xlabel('x')
    ax1.set_ylabel('ψ(x)')
    ax1.set_title('Comparación de Implementaciones')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Gráfico 2: Errores relativos
    ax2.semilogy(x_sample, rel_error_ref, 'r-', label='Plan C vs Ref', linewidth=2)
    ax2.semilogy(x_sample, rel_error_simple, 'b--', label='Simple vs Ref', alpha=0.8)
    ax2.set_xlabel('x')
    ax2.set_ylabel('Error Relativo (%)')
    ax2.set_title('Errores Relativos')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('debug_psi_comparison.png', dpi=150, bbox_inches='tight')
    print("  Gráfico guardado: debug_psi_comparison.png")
    
    print("\n=== DIAGNÓSTICO COMPLETADO ===")

if __name__ == '__main__':
    main()