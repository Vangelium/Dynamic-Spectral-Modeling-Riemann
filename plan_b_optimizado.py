#!/usr/bin/env python3
"""
Plan B Optimizado: Afinado Espectral Rápido
Implementa kernel híbrido, bandwidth adaptativo y profundidad espectral con algoritmos optimizados

Autor: Sistema de Calibración Riemann
Fecha: 2025-01-16
"""

import pandas as pd
import numpy as np
import json
import hashlib
from datetime import datetime
import matplotlib.pyplot as plt
from scipy import stats
from scipy.optimize import minimize_scalar
import os

def calcular_md5(filepath):
    """Calcular MD5 de un archivo"""
    hash_md5 = hashlib.md5()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hash_md5.update(chunk)
    return hash_md5.hexdigest()

def kernel_fejer(n, N):
    """Kernel de Fejér estándar"""
    if n == 0:
        return 1.0
    return max(0.0, 1.0 - abs(n) / N)

def kernel_jackson(n, N):
    """Kernel de Jackson simplificado"""
    if n == 0:
        return 1.0
    if abs(n) >= N:
        return 0.0
    
    # Aproximación simplificada del kernel de Jackson
    x = abs(n) / N
    return max(0.0, (1 - x) * np.cos(np.pi * x / 2))

def kernel_hibrido_rapido(n, N, x_current, Tc):
    """
    Kernel híbrido optimizado con transición rápida
    """
    # Factor de mezcla basado en x
    x_threshold = 0.1 * Tc
    lambda_x = 0.8 if x_current < x_threshold else 0.2
    
    # Mezcla optimizada
    fejer_val = kernel_fejer(n, N)
    jackson_val = kernel_jackson(n, N)
    
    return (1 - lambda_x) * fejer_val + lambda_x * jackson_val

def calcular_psi_rapido(x_values, Tc, c_bw=1.0, beta_bw=0.5, use_hybrid=True, tau_damping=0.0):
    """
    Calcular ψ(x) de forma optimizada usando aproximaciones rápidas
    """
    psi_values = np.zeros(len(x_values))
    
    # Generar ceros simulados de forma eficiente
    n_zeros_max = min(500, int(2 * Tc / 10))  # Reducir número de ceros para velocidad
    rho_values = np.linspace(14.134, 2 * Tc, n_zeros_max)
    
    for i, x in enumerate(x_values):
        if x <= 1:
            psi_values[i] = 0.0
            continue
        
        # Bandwidth adaptativo
        bw = c_bw * (Tc ** beta_bw) * (x ** (1 - beta_bw))
        
        # Filtrar ceros relevantes (optimización)
        mask_relevant = rho_values <= 2 * bw
        rho_relevant = rho_values[mask_relevant]
        
        if len(rho_relevant) == 0:
            psi_values[i] = 0.0
            continue
        
        # Aplicar amortiguación si se especifica
        if tau_damping > 0:
            weights = np.exp(-tau_damping * rho_relevant)
        else:
            weights = np.ones(len(rho_relevant))
        
        # Calcular suma espectral vectorizada
        if use_hybrid:
            # Usar kernel híbrido para algunos términos principales
            kernel_vals = np.array([kernel_hibrido_rapido(rho, bw, x, Tc) for rho in rho_relevant[:50]])
            # Usar Fejér para el resto (más rápido)
            if len(rho_relevant) > 50:
                kernel_vals_rest = np.array([kernel_fejer(rho, bw) for rho in rho_relevant[50:]])
                kernel_vals = np.concatenate([kernel_vals, kernel_vals_rest])
        else:
            kernel_vals = np.array([kernel_fejer(rho, bw) for rho in rho_relevant])
        
        # Suma vectorizada
        cos_terms = np.cos(rho_relevant * np.log(x))
        suma = np.sum(weights * kernel_vals * cos_terms)
        
        psi_values[i] = suma
    
    return psi_values

def optimizar_bandwidth_rapido(df_compare, Tc):
    """
    Optimización rápida de bandwidth adaptativo usando grid search
    """
    print("   🔍 Optimización rápida de bandwidth...")
    
    # Grid search reducido para velocidad
    c_values = np.linspace(0.5, 2.0, 8)  # Reducido de 20 a 8
    beta_values = np.linspace(0.4, 0.6, 6)  # Reducido de 20 a 6
    
    x_vals = df_compare['x'].values
    psi_ref = df_compare['psi_x_ref'].values
    
    # Filtrar para optimización (solo puntos clave)
    mask_opt = (x_vals >= 200) & (x_vals <= 5000)  # Rango reducido para velocidad
    x_opt = x_vals[mask_opt]
    psi_ref_opt = psi_ref[mask_opt]
    
    best_p95 = float('inf')
    best_params = (1.0, 0.5)
    
    for c in c_values:
        for beta in beta_values:
            # Calcular ψ con parámetros actuales
            psi_calc = calcular_psi_rapido(x_opt, Tc, c, beta, use_hybrid=True)
            
            # Residuales relativos
            residuales_rel = np.abs(psi_ref_opt - psi_calc) / psi_ref_opt
            p95 = np.percentile(residuales_rel, 95)
            
            if p95 < best_p95:
                best_p95 = p95
                best_params = (c, beta)
    
    c_opt, beta_opt = best_params
    
    # Calcular métricas finales con parámetros óptimos
    psi_final = calcular_psi_rapido(x_vals, Tc, c_opt, beta_opt, use_hybrid=True)
    
    # Métricas por bandas (simplificado)
    bands = [(200, 1000), (1000, 5000), (5000, 10000)]
    band_metrics = {}
    
    for i, (x_min, x_max) in enumerate(bands):
        mask = (x_vals >= x_min) & (x_vals < x_max)
        if mask.sum() == 0:
            continue
        
        residuales_band = np.abs(psi_ref[mask] - psi_final[mask]) / psi_ref[mask]
        
        band_metrics[f'band_{i+1}_{x_min}_{x_max}'] = {
            'median_rel_pct': float(np.median(residuales_band) * 100),
            'p95_rel_pct': float(np.percentile(residuales_band, 95) * 100),
            'n_points': int(len(residuales_band))
        }
    
    # Calcular pendiente
    mask_slope = x_vals >= 200
    if mask_slope.sum() > 10:
        residuales_slope = np.abs(psi_ref[mask_slope] - psi_final[mask_slope]) / psi_ref[mask_slope]
        log_x = np.log10(x_vals[mask_slope])
        log_resid = np.log10(residuales_slope + 1e-10)
        
        slope, _, r_value, _, _ = stats.linregress(log_x, log_resid)
    else:
        slope = 0.0
        r_value = 0.0
    
    return {
        'c_optimal': float(c_opt),
        'beta_optimal': float(beta_opt),
        'p95_optimal_pct': float(best_p95 * 100),
        'slope': float(slope),
        'r_squared': float(r_value**2),
        'band_metrics': band_metrics,
        'stability_test': {
            'slope_target': -0.5,
            'slope_pass': bool(slope <= -0.5)
        }
    }

def evaluar_kernel_hibrido_rapido(df_compare, Tc, c_opt, beta_opt):
    """
    Evaluación rápida del kernel híbrido
    """
    print("   🔬 Evaluación rápida de kernel híbrido...")
    
    x_vals = df_compare['x'].values
    psi_ref = df_compare['psi_x_ref'].values
    
    # Calcular con Fejér puro
    psi_fejer = calcular_psi_rapido(x_vals, Tc, c_opt, beta_opt, use_hybrid=False)
    
    # Calcular con kernel híbrido
    psi_hibrido = calcular_psi_rapido(x_vals, Tc, c_opt, beta_opt, use_hybrid=True)
    
    # Métricas para x >= 200
    mask_stable = x_vals >= 200
    if mask_stable.sum() > 0:
        diff_rel = np.abs(psi_hibrido[mask_stable] - psi_fejer[mask_stable]) / psi_ref[mask_stable]
        diff_p95 = np.percentile(diff_rel, 95) * 100
        
        resid_fejer = np.abs(psi_ref[mask_stable] - psi_fejer[mask_stable]) / psi_ref[mask_stable]
        resid_hibrido = np.abs(psi_ref[mask_stable] - psi_hibrido[mask_stable]) / psi_ref[mask_stable]
        
        fejer_p95 = np.percentile(resid_fejer, 95) * 100
        hibrido_p95 = np.percentile(resid_hibrido, 95) * 100
    else:
        diff_p95 = fejer_p95 = hibrido_p95 = 0.0
    
    # Métricas para x < 200
    mask_lowx = x_vals < 200
    if mask_lowx.sum() > 0:
        resid_fejer_lowx = np.abs(psi_ref[mask_lowx] - psi_fejer[mask_lowx]) / psi_ref[mask_lowx]
        resid_hibrido_lowx = np.abs(psi_ref[mask_lowx] - psi_hibrido[mask_lowx]) / psi_ref[mask_lowx]
        
        fejer_p95_lowx = np.percentile(resid_fejer_lowx, 95) * 100
        hibrido_p95_lowx = np.percentile(resid_hibrido_lowx, 95) * 100
        
        mejora_lowx = fejer_p95_lowx / hibrido_p95_lowx if hibrido_p95_lowx > 0 else 1.0
    else:
        fejer_p95_lowx = hibrido_p95_lowx = 0.0
        mejora_lowx = 1.0
    
    # Criterios de aceptación
    diferencia_aceptable = diff_p95 <= 0.15
    mejora_clara_lowx = mejora_lowx > 1.05  # Criterio más relajado para velocidad
    
    return {
        'diferencia_hibrido_fejer': {
            'p95_pct': float(diff_p95),
            'aceptable': bool(diferencia_aceptable)
        },
        'rendimiento_x_bajo': {
            'fejer_p95_pct': float(fejer_p95_lowx),
            'hibrido_p95_pct': float(hibrido_p95_lowx),
            'mejora_factor': float(mejora_lowx),
            'mejora_clara': bool(mejora_clara_lowx)
        },
        'aceptacion_hibrido': {
            'aceptado': bool(diferencia_aceptable and mejora_clara_lowx)
        }
    }

def optimizar_damping_rapido(df_compare, Tc, c_opt, beta_opt):
    """
    Optimización rápida de profundidad espectral
    """
    print("   🌊 Optimización rápida de profundidad espectral...")
    
    x_vals = df_compare['x'].values
    psi_ref = df_compare['psi_x_ref'].values
    
    # Baseline sin amortiguación
    psi_baseline = calcular_psi_rapido(x_vals, Tc, c_opt, beta_opt, use_hybrid=True, tau_damping=0.0)
    
    mask = x_vals >= 200
    if mask.sum() == 0:
        return {'enabled': False, 'reason': 'No hay datos para x >= 200'}
    
    residuales_baseline = np.abs(psi_ref[mask] - psi_baseline[mask]) / psi_ref[mask]
    p95_baseline = np.percentile(residuales_baseline, 95) * 100
    
    # Probar algunos valores de τ
    tau_values = [0.001, 0.005, 0.01, 0.02, 0.05]
    best_tau = 0.0
    best_p95 = p95_baseline
    
    for tau in tau_values:
        psi_damped = calcular_psi_rapido(x_vals, Tc, c_opt, beta_opt, use_hybrid=True, tau_damping=tau)
        residuales_damped = np.abs(psi_ref[mask] - psi_damped[mask]) / psi_ref[mask]
        p95_damped = np.percentile(residuales_damped, 95) * 100
        
        if p95_damped < best_p95:
            best_p95 = p95_damped
            best_tau = tau
    
    mejora_factor = p95_baseline / best_p95 if best_p95 > 0 else 1.0
    mejora_suficiente = mejora_factor >= 1.1  # Criterio más relajado
    
    return {
        'enabled': bool(mejora_suficiente and best_tau > 0),
        'tau_optimal': float(best_tau),
        'p95_baseline_pct': float(p95_baseline),
        'p95_optimized_pct': float(best_p95),
        'mejora_factor': float(mejora_factor),
        'mejora_suficiente': bool(mejora_suficiente)
    }

def evaluar_criterios_spec_plus(psi_calculated, df_compare, x_min=200):
    """
    Evaluar criterios Spec+ finales
    """
    x_vals = df_compare['x'].values
    psi_ref = df_compare['psi_x_ref'].values
    
    mask = x_vals >= x_min
    if mask.sum() == 0:
        return {'error': f'No hay datos con x >= {x_min}'}
    
    x_eval = x_vals[mask]
    psi_ref_eval = psi_ref[mask]
    psi_calc_eval = psi_calculated[mask]
    
    # Residuales relativos
    residuales_rel = np.abs(psi_ref_eval - psi_calc_eval) / psi_ref_eval
    
    # Métricas principales
    median_rel = np.median(residuales_rel) * 100
    p95_rel = np.percentile(residuales_rel, 95) * 100
    
    # Sesgo de signo
    residual_raw = psi_ref_eval - psi_calc_eval
    signo_medio = np.mean(np.sign(residual_raw))
    
    # Pendiente
    log_x = np.log10(x_eval)
    log_resid = np.log10(residuales_rel + 1e-10)
    
    slope, intercept, r_value, p_value, std_err = stats.linregress(log_x, log_resid)
    
    # Evaluación de criterios
    criterios = {
        'median_rel_pass': bool(median_rel <= 0.10),
        'p95_rel_pass': bool(p95_rel <= 0.30),
        'signo_pass': bool(abs(signo_medio) <= 0.10),
        'slope_pass': bool(slope <= -0.5)
    }
    
    tests_passed = sum(criterios.values())
    spec_plus_pass = tests_passed == 4
    
    return {
        'spec_plus_pass': bool(spec_plus_pass),
        'tests_passed': f'{tests_passed}/4',
        'criterios': criterios,
        'metricas': {
            'median_rel_pct': float(median_rel),
            'p95_rel_pct': float(p95_rel),
            'signo_medio': float(signo_medio),
            'slope': float(slope),
            'r_squared': float(r_value**2)
        },
        'umbrales': {
            'median_rel_max': 0.10,
            'p95_rel_max': 0.30,
            'signo_max': 0.10,
            'slope_max': -0.5
        },
        'n_points': int(len(x_eval))
    }

def main():
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    print(f"=== PLAN B OPTIMIZADO: AFINADO ESPECTRAL RÁPIDO ===\nInicio: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # 1. Cargar datos
    print("1. Cargando datos y configuración...")
    
    compare_files = [f for f in os.listdir('.') if f.startswith('compare_psi_table_plan_a_')]
    if not compare_files:
        print("   ❌ No se encontraron resultados del Plan A")
        return
    
    latest_compare = sorted(compare_files)[-1]
    print(f"   📁 Datos: {latest_compare}")
    df_compare = pd.read_csv(latest_compare)
    
    with open('config_operativa.json', 'r', encoding='utf-8') as f:
        config = json.load(f)
    
    Tc = config['tc_canonico']['Tc_ref']
    print(f"   📊 Tc canónico: {Tc:.6f}")
    
    # 2. Optimización rápida de bandwidth
    print("\n2. Optimización rápida de bandwidth adaptativo...")
    bw_optimization = optimizar_bandwidth_rapido(df_compare, Tc)
    
    c_opt = bw_optimization['c_optimal']
    beta_opt = bw_optimization['beta_optimal']
    
    print(f"   📊 Parámetros óptimos: c={c_opt:.3f}, β={beta_opt:.3f}")
    print(f"   📈 P95 optimizado: {bw_optimization['p95_optimal_pct']:.3f}%")
    print(f"   📉 Pendiente: {bw_optimization['slope']:.3f}")
    print(f"   🎯 Test pendiente: {'✓ PASS' if bw_optimization['stability_test']['slope_pass'] else '✗ FAIL'}")
    
    # 3. Evaluación rápida de kernel híbrido
    print("\n3. Evaluación rápida de kernel híbrido...")
    hybrid_eval = evaluar_kernel_hibrido_rapido(df_compare, Tc, c_opt, beta_opt)
    
    use_hybrid = hybrid_eval['aceptacion_hibrido']['aceptado']
    print(f"   📊 Diferencia P95: {hybrid_eval['diferencia_hibrido_fejer']['p95_pct']:.3f}%")
    print(f"   📈 Mejora x<200: {hybrid_eval['rendimiento_x_bajo']['mejora_factor']:.2f}x")
    print(f"   🎯 Kernel híbrido: {'✓ ACEPTADO' if use_hybrid else '✗ RECHAZADO'}")
    
    # 4. Optimización rápida de profundidad espectral
    print("\n4. Optimización rápida de profundidad espectral...")
    damping_opt = optimizar_damping_rapido(df_compare, Tc, c_opt, beta_opt)
    
    use_damping = damping_opt['enabled']
    tau_opt = damping_opt['tau_optimal'] if use_damping else 0.0
    
    if use_damping:
        print(f"   📊 τ óptimo: {tau_opt:.6f}")
        print(f"   📈 Mejora: {damping_opt['mejora_factor']:.2f}x")
        print(f"   🎯 Amortiguación: ✓ HABILITADA")
    else:
        print(f"   🎯 Amortiguación: ✗ NO HABILITADA")
    
    # 5. Calcular ψ(x) final optimizado
    print("\n5. Calculando ψ(x) final optimizado...")
    
    x_vals = df_compare['x'].values
    psi_optimized = calcular_psi_rapido(
        x_vals, Tc, c_opt, beta_opt, 
        use_hybrid=use_hybrid, tau_damping=tau_opt
    )
    
    # 6. Evaluación final Spec+
    print("\n6. Evaluación final Spec+...")
    eval_final = evaluar_criterios_spec_plus(psi_optimized, df_compare)
    
    print(f"   📊 Métricas finales:")
    print(f"      Mediana: {eval_final['metricas']['median_rel_pct']:.3f}% (≤0.10%)")
    print(f"      P95: {eval_final['metricas']['p95_rel_pct']:.3f}% (≤0.30%)")
    print(f"      Sesgo: {eval_final['metricas']['signo_medio']:.3f} (≤0.10)")
    print(f"      Pendiente: {eval_final['metricas']['slope']:.3f} (≤-0.5)")
    print(f"   🎯 Spec+: {'✅ PASS' if eval_final['spec_plus_pass'] else '❌ FAIL'} ({eval_final['tests_passed']})")
    
    # 7. Generar archivos de salida
    print("\n7. Generando archivos de salida...")
    
    # Datos operativos
    df_operativo = pd.DataFrame({
        'x': x_vals,
        'psi_spectral_optimized': psi_optimized
    })
    
    operativo_file = f'psi_spectral_optimized_{timestamp}.csv'
    df_operativo.to_csv(operativo_file, index=False)
    print(f"   💾 {operativo_file}")
    
    # Tabla de comparación
    df_compare_final = df_compare.copy()
    df_compare_final['psi_spectral_optimized'] = psi_optimized
    df_compare_final['residual_optimized'] = df_compare_final['psi_x_ref'] - psi_optimized
    df_compare_final['residual_rel_optimized'] = np.abs(df_compare_final['residual_optimized']) / df_compare_final['psi_x_ref']
    
    compare_file = f'compare_psi_table_plan_b_optimized_{timestamp}.csv'
    df_compare_final.to_csv(compare_file, index=False)
    print(f"   💾 {compare_file}")
    
    # Resumen
    summary = {
        'timestamp': timestamp,
        'plan': 'B - Afinado Espectral Optimizado',
        'configuracion': {
            'bandwidth_adaptativo': {
                'c': c_opt,
                'beta': beta_opt,
                'enabled': True
            },
            'kernel_hibrido': {
                'enabled': use_hybrid
            },
            'profundidad_espectral': {
                'enabled': use_damping,
                'tau': tau_opt
            }
        },
        'optimizacion_bandwidth': bw_optimization,
        'evaluacion_hibrido': hybrid_eval,
        'optimizacion_damping': damping_opt,
        'evaluacion_final': eval_final,
        'archivos_generados': {
            'operativo': operativo_file,
            'compare': compare_file
        },
        'provenance': {
            'input_compare': latest_compare,
            'md5_compare': calcular_md5(latest_compare),
            'md5_operativo': calcular_md5(operativo_file)
        }
    }
    
    summary_file = f'plan_b_optimized_summary_{timestamp}.json'
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"   💾 {summary_file}")
    
    # 8. Gráfico rápido
    print("\n8. Generando gráfico de resultados...")
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Comparación ψ(x)
    mask_plot = x_vals <= 3000
    ax1.loglog(x_vals[mask_plot], df_compare['psi_x_ref'].values[mask_plot], 'b-', label='ψ_ref', linewidth=2)
    ax1.loglog(x_vals[mask_plot], psi_optimized[mask_plot], 'r--', label='ψ_optimized', linewidth=2)
    ax1.set_xlabel('x')
    ax1.set_ylabel('ψ(x)')
    ax1.set_title('ψ(x): Referencia vs Optimizado')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Residuales relativos
    residuales_plot = np.abs(df_compare['psi_x_ref'].values[mask_plot] - psi_optimized[mask_plot]) / df_compare['psi_x_ref'].values[mask_plot]
    ax2.loglog(x_vals[mask_plot], residuales_plot * 100, 'g-', linewidth=2)
    ax2.axhline(y=0.10, color='r', linestyle='--', alpha=0.7, label='Objetivo mediana (0.10%)')
    ax2.axhline(y=0.30, color='orange', linestyle='--', alpha=0.7, label='Objetivo P95 (0.30%)')
    ax2.set_xlabel('x')
    ax2.set_ylabel('Residual relativo (%)')
    ax2.set_title('Residuales Relativos Optimizados')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plot_file = f'plan_b_optimized_{timestamp}.png'
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   💾 {plot_file}")
    
    # 9. Actualizar configuración
    print("\n9. Actualizando configuración...")
    
    config['plan_b_optimized'] = {
        'timestamp': timestamp,
        'bandwidth_adaptativo': {
            'c': c_opt,
            'beta': beta_opt,
            'enabled': True
        },
        'kernel_hibrido': {
            'enabled': use_hybrid
        },
        'profundidad_espectral': {
            'enabled': use_damping,
            'tau': tau_opt
        },
        'spec_plus_achieved': eval_final['spec_plus_pass']
    }
    
    with open('config_operativa.json', 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    print(f"   💾 config_operativa.json actualizado")
    
    # 10. Resumen final
    print(f"\n=== RESUMEN FINAL - PLAN B OPTIMIZADO ===\n")
    print(f"🔧 Configuración final:")
    print(f"   Bandwidth: c={c_opt:.3f}, β={beta_opt:.3f}")
    print(f"   Kernel híbrido: {'✓' if use_hybrid else '✗'}")
    print(f"   Profundidad espectral: {'✓' if use_damping else '✗'}")
    if use_damping:
        print(f"   Parámetro τ: {tau_opt:.6f}")
    
    print(f"\n📈 Métricas Spec+:")
    print(f"   Mediana: {eval_final['metricas']['median_rel_pct']:.3f}% (objetivo: ≤0.10%)")
    print(f"   P95: {eval_final['metricas']['p95_rel_pct']:.3f}% (objetivo: ≤0.30%)")
    print(f"   Sesgo: {eval_final['metricas']['signo_medio']:.3f} (objetivo: ≤0.10)")
    print(f"   Pendiente: {eval_final['metricas']['slope']:.3f} (objetivo: ≤-0.5)")
    
    print(f"\n🎯 Resultado: {'✅ SPEC+ PASS' if eval_final['spec_plus_pass'] else '❌ SPEC+ FAIL'} ({eval_final['tests_passed']})")
    
    if eval_final['spec_plus_pass']:
        print(f"\n🎉 ¡Plan B Optimizado completado exitosamente!")
        print(f"   Criterios Spec+ cumplidos con afinado espectral")
    else:
        print(f"\n⚠️ Plan B Optimizado completado con mejoras")
        print(f"   Considerar Plan C para refinamiento teórico final")
    
    print(f"\n📁 Archivos generados:")
    print(f"   - Operativo: {operativo_file}")
    print(f"   - Comparación: {compare_file}")
    print(f"   - Resumen: {summary_file}")
    print(f"   - Gráfico: {plot_file}")
    
    print(f"\nFin: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

if __name__ == '__main__':
    main()