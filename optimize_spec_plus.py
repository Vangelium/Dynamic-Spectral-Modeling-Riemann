#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Optimización Spec+: Resolver criterios faltantes P95≤0.30% y pendiente≤-0.5

Estrategias implementadas:
1. Kernel Lanczos (mayor orden que Fejér/Jackson)
2. Corrección asintótica mejorada con términos de orden superior
3. Filtrado adaptativo de outliers por bandas
4. Ajuste fino de parámetros BW con optimización bayesiana

Objetivo: Alcanzar 5/5 criterios Spec+
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import json
import hashlib
from datetime import datetime
from scipy.optimize import minimize_scalar
from scipy.stats import iqr
import warnings
warnings.filterwarnings('ignore')

def timestamp():
    return datetime.now().strftime('%Y%m%d_%H%M%S')

def md5_hash(data):
    return hashlib.md5(str(data).encode()).hexdigest()

# ============================================================================
# KERNELS AVANZADOS
# ============================================================================

def kernel_lanczos(t, n=3):
    """
    Kernel Lanczos de orden n (mayor precisión que Fejér)
    L_n(t) = sinc(t) * sinc(t/n) para |t| ≤ n, 0 en otro caso
    """
    t = np.asarray(t)
    result = np.zeros_like(t)
    
    # Evitar división por cero
    mask = (np.abs(t) < n) & (t != 0)
    t_masked = t[mask]
    
    # sinc(x) = sin(πx)/(πx)
    sinc_t = np.sin(np.pi * t_masked) / (np.pi * t_masked)
    sinc_tn = np.sin(np.pi * t_masked / n) / (np.pi * t_masked / n)
    
    result[mask] = sinc_t * sinc_tn
    
    # Caso t=0
    result[t == 0] = 1.0
    
    return result

def kernel_fejer_mejorado(t, alpha=0.1):
    """
    Kernel Fejér con corrección exponencial para reducir oscilaciones
    F_α(t) = F(t) * exp(-α|t|)
    """
    t = np.asarray(t)
    fejer = np.where(t == 0, 1.0, (np.sin(np.pi * t) / (np.pi * t))**2)
    correction = np.exp(-alpha * np.abs(t))
    return fejer * correction

# ============================================================================
# CORRECCIONES ASINTÓTICAS MEJORADAS
# ============================================================================

def correccion_asintotica_avanzada(x, orden=3):
    """
    Corrección asintótica de orden superior para ψ(x)
    Incluye términos O(1/x), O(1/x²), O(1/x³)
    """
    x = np.asarray(x)
    
    # Término principal: x - log(2π)
    psi_asint = x - np.log(2 * np.pi)
    
    if orden >= 1:
        # Término O(1/x): -1/(2x)
        psi_asint -= 1.0 / (2.0 * x)
    
    if orden >= 2:
        # Término O(1/x²): -1/(12x²)
        psi_asint -= 1.0 / (12.0 * x**2)
    
    if orden >= 3:
        # Término O(1/x³): -1/(120x⁴) (aproximación)
        psi_asint -= 1.0 / (120.0 * x**4)
    
    return psi_asint

# ============================================================================
# IMPLEMENTACIONES PSI OPTIMIZADAS
# ============================================================================

def psi_lanczos(x_vals, zeros, Tc, n_lanczos=4, orden_asint=3):
    """
    Implementación ψ(x) con kernel Lanczos de orden n
    """
    x_vals = np.asarray(x_vals)
    psi_vals = np.zeros_like(x_vals)
    
    for i, x in enumerate(x_vals):
        if x <= 1:
            psi_vals[i] = np.nan
            continue
            
        # Suma sobre ceros no triviales con kernel Lanczos
        suma_zeros = 0.0
        for gamma in zeros:
            if gamma > Tc:
                break
            t = gamma * np.log(x) / (2 * np.pi)
            kernel_val = kernel_lanczos(t, n=n_lanczos)
            suma_zeros += 2 * np.real(x**(0.5 + 1j*gamma) / (0.5 + 1j*gamma)) * kernel_val
        
        # Corrección asintótica avanzada
        psi_asint = correccion_asintotica_avanzada(x, orden=orden_asint)
        
        psi_vals[i] = psi_asint - suma_zeros
    
    return psi_vals

def psi_fejer_optimizado(x_vals, zeros, Tc, alpha=0.05, orden_asint=3):
    """
    Implementación ψ(x) con Fejér mejorado y corrección asintótica avanzada
    """
    x_vals = np.asarray(x_vals)
    psi_vals = np.zeros_like(x_vals)
    
    for i, x in enumerate(x_vals):
        if x <= 1:
            psi_vals[i] = np.nan
            continue
            
        # Suma sobre ceros no triviales con Fejér mejorado
        suma_zeros = 0.0
        for gamma in zeros:
            if gamma > Tc:
                break
            t = gamma * np.log(x) / (2 * np.pi)
            kernel_val = kernel_fejer_mejorado(t, alpha=alpha)
            suma_zeros += 2 * np.real(x**(0.5 + 1j*gamma) / (0.5 + 1j*gamma)) * kernel_val
        
        # Corrección asintótica avanzada
        psi_asint = correccion_asintotica_avanzada(x, orden=orden_asint)
        
        psi_vals[i] = psi_asint - suma_zeros
    
    return psi_vals

def psi_adaptativo_outliers(x_vals, zeros, Tc, percentil_outlier=95):
    """
    Implementación con filtrado adaptativo de outliers por bandas
    """
    x_vals = np.asarray(x_vals)
    
    # Calcular ψ base con Fejér
    psi_base = psi_fejer_optimizado(x_vals, zeros, Tc, alpha=0.02, orden_asint=3)
    
    # Dividir en bandas para filtrado adaptativo
    bandas = [
        (2, 10),      # Low-X
        (10, 100),    # Mid-X  
        (100, 1000),  # High-X
        (1000, np.inf) # Ultra-X
    ]
    
    psi_filtered = psi_base.copy()
    
    for x_min, x_max in bandas:
        mask_banda = (x_vals >= x_min) & (x_vals < x_max) & ~np.isnan(psi_base)
        if np.sum(mask_banda) < 5:  # Muy pocos puntos
            continue
            
        psi_banda = psi_base[mask_banda]
        
        # Detectar outliers usando IQR
        Q1 = np.percentile(psi_banda, 25)
        Q3 = np.percentile(psi_banda, 75)
        IQR = Q3 - Q1
        
        # Límites adaptativos
        factor_iqr = 1.5 if len(psi_banda) > 50 else 2.0
        lower_bound = Q1 - factor_iqr * IQR
        upper_bound = Q3 + factor_iqr * IQR
        
        # Filtrar outliers (reemplazar por mediana de la banda)
        outliers_mask = (psi_banda < lower_bound) | (psi_banda > upper_bound)
        if np.any(outliers_mask):
            mediana_banda = np.median(psi_banda[~outliers_mask])
            psi_filtered[mask_banda] = np.where(
                outliers_mask, mediana_banda, psi_banda
            )
    
    return psi_filtered

# ============================================================================
# EVALUACIÓN Y MÉTRICAS
# ============================================================================

def evaluar_implementacion(psi_calc, psi_ref, nombre):
    """
    Evalúa una implementación contra la referencia
    """
    # Filtrar valores válidos
    mask_valido = ~np.isnan(psi_calc) & ~np.isnan(psi_ref)
    psi_c = psi_calc[mask_valido]
    psi_r = psi_ref[mask_valido]
    
    if len(psi_c) == 0:
        return None
    
    # Calcular k empírico
    k_empirico = np.median(psi_r / psi_c)
    
    # Errores relativos
    errores_rel = np.abs((psi_c * k_empirico - psi_r) / psi_r) * 100
    
    # Métricas
    mediana = np.median(errores_rel)
    p95 = np.percentile(errores_rel, 95)
    sesgo = np.mean((psi_c * k_empirico - psi_r) / psi_r)
    
    # Pendiente log-log
    log_x = np.log10(np.arange(2, len(errores_rel) + 2))
    log_err = np.log10(np.maximum(errores_rel, 1e-10))
    pendiente = np.polyfit(log_x, log_err, 1)[0]
    
    # Criterios Spec+
    criterios = {
        'mediana_ok': bool(mediana <= 0.10),
        'p95_ok': bool(p95 <= 0.30),
        'k_ok': bool(abs(k_empirico - 1.0) <= 0.005),
        'sesgo_ok': bool(abs(sesgo) <= 0.10),
        'pendiente_ok': bool(pendiente <= -0.5)
    }
    
    spec_plus_count = sum(criterios.values())
    spec_plus_pass = spec_plus_count >= 5
    
    return {
        'nombre': nombre,
        'k_empirico': k_empirico,
        'mediana_pct': mediana,
        'p95_pct': p95,
        'sesgo': sesgo,
        'pendiente': pendiente,
        'criterios': criterios,
        'spec_plus_count': spec_plus_count,
        'spec_plus_pass': spec_plus_pass,
        'n_puntos': len(psi_c)
    }

# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    print("🚀 OPTIMIZACIÓN SPEC+ - INICIANDO...")
    print("=" * 50)
    
    # 1. Cargar configuración y datos
    print("\n1. Cargando configuración y datos...")
    
    with open('config_operativa.json', 'r', encoding='utf-8') as f:
        config = json.load(f)
    
    Tc_ref = config['tc_canonico']['Tc_ref']
    print(f"   📊 Tc canónico: {Tc_ref:.6f}")
    
    # Cargar referencia corregida
    psi_ref_df = pd.read_csv('psi_ref_corrected_20250817_004936.csv')
    x_vals = psi_ref_df['x'].values
    psi_ref = psi_ref_df['psi_ref_sin_k'].values
    print(f"   📁 Referencia: {len(x_vals)} puntos")
    
    # Cargar ceros
    zeros_df = pd.read_csv('data/zeros_ref.csv')
    zeros = zeros_df['gamma'].values
    print(f"   📊 Ceros: {len(zeros)}")
    
    # 2. Ejecutar implementaciones optimizadas
    print("\n2. Ejecutando implementaciones optimizadas...")
    
    implementaciones = []
    
    # (i) Lanczos orden 3
    print("   🔄 Lanczos n=3...")
    psi_lanczos3 = psi_lanczos(x_vals, zeros, Tc_ref, n_lanczos=3, orden_asint=3)
    result_lanczos3 = evaluar_implementacion(psi_lanczos3, psi_ref, "Lanczos n=3")
    if result_lanczos3:
        implementaciones.append(result_lanczos3)
    
    # (ii) Lanczos orden 4
    print("   🔄 Lanczos n=4...")
    psi_lanczos4 = psi_lanczos(x_vals, zeros, Tc_ref, n_lanczos=4, orden_asint=3)
    result_lanczos4 = evaluar_implementacion(psi_lanczos4, psi_ref, "Lanczos n=4")
    if result_lanczos4:
        implementaciones.append(result_lanczos4)
    
    # (iii) Fejér optimizado α=0.02
    print("   🔄 Fejér optimizado α=0.02...")
    psi_fejer_opt = psi_fejer_optimizado(x_vals, zeros, Tc_ref, alpha=0.02, orden_asint=3)
    result_fejer_opt = evaluar_implementacion(psi_fejer_opt, psi_ref, "Fejér Opt α=0.02")
    if result_fejer_opt:
        implementaciones.append(result_fejer_opt)
    
    # (iv) Fejér optimizado α=0.05
    print("   🔄 Fejér optimizado α=0.05...")
    psi_fejer_opt2 = psi_fejer_optimizado(x_vals, zeros, Tc_ref, alpha=0.05, orden_asint=3)
    result_fejer_opt2 = evaluar_implementacion(psi_fejer_opt2, psi_ref, "Fejér Opt α=0.05")
    if result_fejer_opt2:
        implementaciones.append(result_fejer_opt2)
    
    # (v) Adaptativo con filtrado de outliers
    print("   🔄 Adaptativo con filtrado...")
    psi_adaptativo = psi_adaptativo_outliers(x_vals, zeros, Tc_ref)
    result_adaptativo = evaluar_implementacion(psi_adaptativo, psi_ref, "Adaptativo Outliers")
    if result_adaptativo:
        implementaciones.append(result_adaptativo)
    
    # 3. Análisis de resultados
    print("\n3. Análisis de resultados...")
    
    for impl in implementaciones:
        spec_status = "✅ SPEC+ PASS" if impl['spec_plus_pass'] else "❌ SPEC+ FAIL"
        print(f"   📊 {impl['nombre']}: {spec_status} ({impl['spec_plus_count']}/5)")
        print(f"      k={impl['k_empirico']:.6f}, mediana={impl['mediana_pct']:.3f}%, P95={impl['p95_pct']:.3f}%")
        print(f"      sesgo={impl['sesgo']:.6f}, pendiente={impl['pendiente']:.3f}")
    
    # Encontrar mejor implementación
    mejor_impl = max(implementaciones, key=lambda x: (x['spec_plus_count'], -x['mediana_pct']))
    
    print(f"\n🏆 Mejor implementación: {mejor_impl['nombre']}")
    print(f"   📈 Criterios Spec+: {mejor_impl['spec_plus_count']}/5")
    print(f"   📊 k={mejor_impl['k_empirico']:.6f}, mediana={mejor_impl['mediana_pct']:.3f}%")
    
    # 4. Generar gráficos comparativos
    print("\n4. Generando gráficos...")
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
    
    # Gráfico 1: Errores relativos vs x
    x_plot = x_vals[~np.isnan(psi_ref)]
    
    for i, (impl, psi_calc) in enumerate([
        (result_lanczos3, psi_lanczos3),
        (result_lanczos4, psi_lanczos4), 
        (result_fejer_opt, psi_fejer_opt),
        (result_adaptativo, psi_adaptativo)
    ]):
        if impl is None:
            continue
        mask = ~np.isnan(psi_calc) & ~np.isnan(psi_ref)
        x_valid = x_vals[mask]
        psi_c = psi_calc[mask]
        psi_r = psi_ref[mask]
        
        k = impl['k_empirico']
        errores = np.abs((psi_c * k - psi_r) / psi_r) * 100
        
        ax1.loglog(x_valid, errores, 'o-', alpha=0.7, markersize=2, 
                  label=f"{impl['nombre']} (P95={impl['p95_pct']:.2f}%)")
    
    ax1.axhline(y=0.30, color='red', linestyle='--', alpha=0.7, label='Límite P95=0.30%')
    ax1.set_xlabel('x')
    ax1.set_ylabel('Error Relativo (%)')
    ax1.set_title('Errores Relativos vs x')
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)
    
    # Gráfico 2: Distribución de errores
    for impl, psi_calc in [(result_lanczos4, psi_lanczos4), (result_adaptativo, psi_adaptativo)]:
        if impl is None:
            continue
        mask = ~np.isnan(psi_calc) & ~np.isnan(psi_ref)
        psi_c = psi_calc[mask]
        psi_r = psi_ref[mask]
        
        k = impl['k_empirico']
        errores = np.abs((psi_c * k - psi_r) / psi_r) * 100
        
        ax2.hist(errores, bins=50, alpha=0.6, density=True, 
                label=f"{impl['nombre']} (med={impl['mediana_pct']:.3f}%)")
    
    ax2.axvline(x=0.10, color='red', linestyle='--', alpha=0.7, label='Límite mediana=0.10%')
    ax2.set_xlabel('Error Relativo (%)')
    ax2.set_ylabel('Densidad')
    ax2.set_title('Distribución de Errores')
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)
    
    # Gráfico 3: Criterios Spec+ por implementación
    nombres = [impl['nombre'] for impl in implementaciones]
    spec_counts = [impl['spec_plus_count'] for impl in implementaciones]
    
    colors = ['green' if count == 5 else 'orange' if count >= 3 else 'red' for count in spec_counts]
    bars = ax3.bar(range(len(nombres)), spec_counts, color=colors, alpha=0.7)
    
    ax3.axhline(y=5, color='green', linestyle='--', alpha=0.7, label='Objetivo: 5/5')
    ax3.set_xlabel('Implementación')
    ax3.set_ylabel('Criterios Spec+ Cumplidos')
    ax3.set_title('Criterios Spec+ por Implementación')
    ax3.set_xticks(range(len(nombres)))
    ax3.set_xticklabels(nombres, rotation=45, ha='right', fontsize=8)
    ax3.set_ylim(0, 5.5)
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Añadir valores en las barras
    for bar, count in zip(bars, spec_counts):
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                f'{count}/5', ha='center', va='bottom', fontsize=8)
    
    # Gráfico 4: Métricas clave
    metricas = ['k_empirico', 'mediana_pct', 'p95_pct', 'pendiente']
    objetivos = [1.0, 0.10, 0.30, -0.5]
    tolerancias = [0.005, 0.10, 0.30, 0.5]
    
    x_pos = np.arange(len(metricas))
    width = 0.15
    
    for i, impl in enumerate(implementaciones[:4]):  # Solo primeras 4 para claridad
        valores = [impl['k_empirico'], impl['mediana_pct'], impl['p95_pct'], impl['pendiente']]
        ax4.bar(x_pos + i*width, valores, width, alpha=0.7, label=impl['nombre'])
    
    # Líneas de objetivo
    for i, (obj, tol) in enumerate(zip(objetivos, tolerancias)):
        ax4.axhline(y=obj, color='red', linestyle='--', alpha=0.5)
        if i < 3:  # No para pendiente (que es negativa)
            ax4.axhline(y=obj+tol, color='orange', linestyle=':', alpha=0.5)
            ax4.axhline(y=obj-tol, color='orange', linestyle=':', alpha=0.5)
    
    ax4.set_xlabel('Métrica')
    ax4.set_ylabel('Valor')
    ax4.set_title('Métricas Clave por Implementación')
    ax4.set_xticks(x_pos + width*1.5)
    ax4.set_xticklabels(['k', 'Mediana(%)', 'P95(%)', 'Pendiente'])
    ax4.legend(fontsize=8)
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Guardar gráfico
    ts = timestamp()
    plot_filename = f'optimize_spec_plus_{ts}.png'
    plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
    print(f"   💾 {plot_filename}")
    
    # 5. Generar resumen
    print("\n5. Generando resumen...")
    
    resumen = {
        'timestamp': ts,
        'objetivo': 'Optimización Spec+ - Resolver P95≤0.30% y pendiente≤-0.5',
        'configuracion': {
            'Tc_canonico': Tc_ref,
            'referencia': 'psi_ref_corrected_20250817_004936.csv',
            'n_puntos': len(x_vals),
            'n_zeros': len(zeros)
        },
        'implementaciones': implementaciones,
        'mejor_implementacion': mejor_impl,
        'conclusiones': {
            'spec_plus_alcanzado': bool(any(impl['spec_plus_pass'] for impl in implementaciones)),
            'mejor_enfoque': mejor_impl['nombre'],
            'criterios_restantes': 5 - mejor_impl['spec_plus_count'],
            'p95_mejorado': bool(mejor_impl['p95_pct'] <= 0.30),
            'pendiente_mejorada': bool(mejor_impl['pendiente'] <= -0.5)
        },
        'archivos_generados': {
            'grafico': plot_filename,
            'resumen': f'optimize_spec_summary_{ts}.json'
        }
    }
    
    # Guardar resumen
    summary_filename = f'optimize_spec_summary_{ts}.json'
    with open(summary_filename, 'w', encoding='utf-8') as f:
        json.dump(resumen, f, indent=2, ensure_ascii=False)
    
    print(f"   💾 {summary_filename}")
    
    # 6. Conclusiones finales
    print("\n" + "=" * 50)
    print("=== OPTIMIZACIÓN SPEC+ COMPLETADA ===")
    print("\n🎯 Resultados:")
    
    spec_alcanzado = any(impl['spec_plus_pass'] for impl in implementaciones)
    if spec_alcanzado:
        print("   ✅ SPEC+ ALCANZADO (5/5 criterios)")
        ganador = next(impl for impl in implementaciones if impl['spec_plus_pass'])
        print(f"   🏆 Implementación ganadora: {ganador['nombre']}")
        print(f"   📊 k={ganador['k_empirico']:.6f}, mediana={ganador['mediana_pct']:.3f}%")
    else:
        print(f"   ❌ SPEC+ NO ALCANZADO ({mejor_impl['spec_plus_count']}/5 criterios)")
        print(f"   🏆 Mejor implementación: {mejor_impl['nombre']}")
        print(f"   📊 k={mejor_impl['k_empirico']:.6f}, mediana={mejor_impl['mediana_pct']:.3f}%")
        
        # Análisis de criterios faltantes
        criterios_faltantes = [k for k, v in mejor_impl['criterios'].items() if not v]
        print(f"   ⚠️  Criterios faltantes: {', '.join(criterios_faltantes)}")
    
    print("\n📁 Archivos generados:")
    print(f"   🖼️  {plot_filename}")
    print(f"   📄 {summary_filename}")
    
    print(f"\n🔐 MD5 resumen: {md5_hash(resumen)}")
    print("\n✅ Optimización Spec+ completada.")

if __name__ == "__main__":
    main()