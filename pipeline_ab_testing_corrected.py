#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pipeline A/B Testing con Línea Base Corregida
==============================================

Compara tres implementaciones usando la referencia sin factor k:
(i) Fejér puro corregido (línea base k≈1.0)
(ii) Híbrido low-x 
(iii) Híbrido+BW adaptativo

Métricas por bandas y globales contra nueva línea base teóricamente correcta.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime
import json
import hashlib
import os
from scipy.optimize import minimize_scalar

# ============================================================================
# CONFIGURACIÓN Y CONSTANTES
# ============================================================================

print("=== PIPELINE A/B TESTING CON LÍNEA BASE CORREGIDA ===")
print(f"Inicio: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

# Cargar configuración operativa
with open('config_operativa.json', 'r', encoding='utf-8') as f:
    config = json.load(f)
    
Tc_canonico = config['tc_canonico']['Tc_ref']
print(f"\n1. Configuración cargada...")
print(f"   📊 Tc canónico: {Tc_canonico}")

# Cargar datos de referencia CORREGIDOS (sin factor k)
ref_corrected_file = 'psi_ref_corrected_20250817_004936.csv'
if not os.path.exists(ref_corrected_file):
    print(f"   ❌ ERROR: Archivo de referencia corregido no encontrado: {ref_corrected_file}")
    exit(1)
    
df_ref = pd.read_csv(ref_corrected_file)
x_values = df_ref['x'].values
psi_ref = df_ref['psi_ref_sin_k'].values

print(f"   📁 Referencia corregida: {ref_corrected_file} ({len(x_values)} puntos)")

# Cargar ceros
zeros_df = pd.read_csv('data/zeros_ref.csv')
zeros = zeros_df['gamma'].values
print(f"   📊 Ceros cargados: {len(zeros)}")

# ============================================================================
# IMPLEMENTACIONES A COMPARAR
# ============================================================================

def fejer_kernel(t, bandwidth):
    """Kernel de Fejér normalizado"""
    if abs(t) >= bandwidth:
        return 0.0
    return (1 - abs(t) / bandwidth) / bandwidth

def jackson_kernel(t, bandwidth):
    """Kernel de Jackson normalizado"""
    if abs(t) >= bandwidth:
        return 0.0
    x = np.pi * t / bandwidth
    if abs(x) < 1e-10:
        return 1.0 / bandwidth
    return np.sin(x)**2 / (x**2 * bandwidth)

def calcular_psi_fejer_puro(x_vals, zeros, Tc, bandwidth=None):
    """Implementación (i): Fejér puro corregido - LÍNEA BASE"""
    if bandwidth is None:
        bandwidth = Tc / 10
    
    psi_values = []
    
    for x in x_vals:
        if x <= 1:
            psi_values.append(0.0)
            continue
            
        # Término principal
        termino_principal = x
        
        # Constantes teóricas
        termino_log_2pi = -np.log(2 * np.pi)
        termino_log_1_x2 = -0.5 * np.log(1 - x**(-2)) if x > 1 else 0
        
        # Suma sobre ceros no triviales
        suma_ceros = 0.0
        for gamma in zeros:
            if abs(gamma) <= Tc:
                rho = 0.5 + 1j * gamma
                x_rho = x**rho
                term = x_rho / rho
                
                # Aplicar kernel de Fejér
                kernel_weight = fejer_kernel(gamma, bandwidth)
                suma_ceros += kernel_weight * term.real
        
        # Fórmula teóricamente correcta
        psi_x = termino_principal + termino_log_2pi + termino_log_1_x2 - 2 * suma_ceros
        psi_values.append(psi_x)
    
    return np.array(psi_values)

def calcular_psi_hibrido_lowx(x_vals, zeros, Tc, x_transition=100, bandwidth=None):
    """Implementación (ii): Híbrido low-x (Fejér→Jackson)"""
    if bandwidth is None:
        bandwidth = Tc / 10
    
    psi_values = []
    
    for x in x_vals:
        if x <= 1:
            psi_values.append(0.0)
            continue
            
        # Término principal
        termino_principal = x
        
        # Constantes teóricas
        termino_log_2pi = -np.log(2 * np.pi)
        termino_log_1_x2 = -0.5 * np.log(1 - x**(-2)) if x > 1 else 0
        
        # Suma sobre ceros no triviales con kernel híbrido
        suma_ceros = 0.0
        for gamma in zeros:
            if abs(gamma) <= Tc:
                rho = 0.5 + 1j * gamma
                x_rho = x**rho
                term = x_rho / rho
                
                # Kernel híbrido: Jackson para x < x_transition, Fejér para x >= x_transition
                if x < x_transition:
                    kernel_weight = jackson_kernel(gamma, bandwidth)
                else:
                    kernel_weight = fejer_kernel(gamma, bandwidth)
                    
                suma_ceros += kernel_weight * term.real
        
        # Fórmula teóricamente correcta
        psi_x = termino_principal + termino_log_2pi + termino_log_1_x2 - 2 * suma_ceros
        psi_values.append(psi_x)
    
    return np.array(psi_values)

def calcular_psi_hibrido_bw_adaptativo(x_vals, zeros, Tc, x_transition=100, beta=0.45):
    """Implementación (iii): Híbrido + BW adaptativo"""
    psi_values = []
    
    for x in x_vals:
        if x <= 1:
            psi_values.append(0.0)
            continue
            
        # Bandwidth adaptativo
        bandwidth = (Tc / 10) * (x / 100)**(-beta) if x >= 100 else Tc / 10
        
        # Término principal
        termino_principal = x
        
        # Constantes teóricas
        termino_log_2pi = -np.log(2 * np.pi)
        termino_log_1_x2 = -0.5 * np.log(1 - x**(-2)) if x > 1 else 0
        
        # Suma sobre ceros no triviales con kernel híbrido + BW adaptativo
        suma_ceros = 0.0
        for gamma in zeros:
            if abs(gamma) <= Tc:
                rho = 0.5 + 1j * gamma
                x_rho = x**rho
                term = x_rho / rho
                
                # Kernel híbrido: Jackson para x < x_transition, Fejér para x >= x_transition
                if x < x_transition:
                    kernel_weight = jackson_kernel(gamma, bandwidth)
                else:
                    kernel_weight = fejer_kernel(gamma, bandwidth)
                    
                suma_ceros += kernel_weight * term.real
        
        # Fórmula teóricamente correcta
        psi_x = termino_principal + termino_log_2pi + termino_log_1_x2 - 2 * suma_ceros
        psi_values.append(psi_x)
    
    return np.array(psi_values)

# ============================================================================
# EJECUCIÓN DE IMPLEMENTACIONES
# ============================================================================

print("\n2. Ejecutando implementaciones...")

# (i) Fejér puro corregido - LÍNEA BASE
print("   🔄 (i) Fejér puro corregido...")
psi_fejer = calcular_psi_fejer_puro(x_values, zeros, Tc_canonico)

# (ii) Híbrido low-x
print("   🔄 (ii) Híbrido low-x...")
psi_hibrido = calcular_psi_hibrido_lowx(x_values, zeros, Tc_canonico)

# (iii) Híbrido + BW adaptativo
print("   🔄 (iii) Híbrido + BW adaptativo...")
psi_hibrido_bw = calcular_psi_hibrido_bw_adaptativo(x_values, zeros, Tc_canonico)

# ============================================================================
# EVALUACIÓN DE MÉTRICAS
# ============================================================================

def evaluar_metricas(psi_calc, psi_ref, nombre):
    """Evalúa métricas completas para una implementación"""
    # Filtrar valores válidos
    mask = (psi_ref > 0) & (psi_calc > 0) & np.isfinite(psi_calc) & np.isfinite(psi_ref)
    psi_calc_clean = psi_calc[mask]
    psi_ref_clean = psi_ref[mask]
    
    if len(psi_calc_clean) == 0:
        return None
    
    # Errores relativos
    rel_errors = np.abs(psi_calc_clean - psi_ref_clean) / psi_ref_clean
    rel_errors_pct = rel_errors * 100
    
    # Factor k empírico
    k_empirico = np.median(psi_calc_clean / psi_ref_clean)
    
    # Sesgo
    signed_errors = (psi_calc_clean - psi_ref_clean) / psi_ref_clean
    sesgo = np.mean(signed_errors)
    
    # Pendiente log-log
    x_clean = x_values[mask]
    log_x = np.log10(x_clean)
    log_rel_err = np.log10(rel_errors + 1e-10)
    
    # Ajuste lineal robusto
    try:
        coef = np.polyfit(log_x, log_rel_err, 1)
        pendiente = coef[0]
    except:
        pendiente = 0.0
    
    # Métricas
    mediana = np.median(rel_errors_pct)
    p95 = np.percentile(rel_errors_pct, 95)
    
    # Criterios Spec+
    criterios = {
        'mediana_ok': bool(mediana <= 0.10),
        'p95_ok': bool(p95 <= 0.30),
        'k_ok': bool(abs(k_empirico - 1.0) <= 0.005),
        'sesgo_ok': bool(abs(sesgo) <= 0.10),
        'pendiente_ok': bool(pendiente <= -0.5)
    }
    
    spec_plus_count = sum(criterios.values())
    spec_plus_pass = spec_plus_count >= 4
    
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
        'n_puntos': len(psi_calc_clean)
    }

print("\n3. Evaluando métricas...")

# Evaluar cada implementación
resultados = []

result_fejer = evaluar_metricas(psi_fejer, psi_ref, "Fejér Puro")
if result_fejer:
    resultados.append(result_fejer)
    print(f"   📊 {result_fejer['nombre']}: k={result_fejer['k_empirico']:.6f}, mediana={result_fejer['mediana_pct']:.3f}%, P95={result_fejer['p95_pct']:.3f}%, Spec+={result_fejer['spec_plus_count']}/5")

result_hibrido = evaluar_metricas(psi_hibrido, psi_ref, "Híbrido Low-X")
if result_hibrido:
    resultados.append(result_hibrido)
    print(f"   📊 {result_hibrido['nombre']}: k={result_hibrido['k_empirico']:.6f}, mediana={result_hibrido['mediana_pct']:.3f}%, P95={result_hibrido['p95_pct']:.3f}%, Spec+={result_hibrido['spec_plus_count']}/5")

result_hibrido_bw = evaluar_metricas(psi_hibrido_bw, psi_ref, "Híbrido+BW Adaptativo")
if result_hibrido_bw:
    resultados.append(result_hibrido_bw)
    print(f"   📊 {result_hibrido_bw['nombre']}: k={result_hibrido_bw['k_empirico']:.6f}, mediana={result_hibrido_bw['mediana_pct']:.3f}%, P95={result_hibrido_bw['p95_pct']:.3f}%, Spec+={result_hibrido_bw['spec_plus_count']}/5")

# ============================================================================
# ANÁLISIS POR BANDAS
# ============================================================================

print("\n4. Análisis por bandas...")

# Definir bandas
bandas = [
    (2, 10, "Low-X"),
    (10, 100, "Mid-X"),
    (100, 1000, "High-X"),
    (1000, max(x_values), "Ultra-X")
]

analisis_bandas = []

for x_min, x_max, banda_nombre in bandas:
    mask_banda = (x_values >= x_min) & (x_values < x_max)
    if not np.any(mask_banda):
        continue
        
    print(f"   📊 Banda {banda_nombre} ({x_min}-{x_max}):")
    
    for resultado in resultados:
        nombre = resultado['nombre']
        
        if nombre == "Fejér Puro":
            psi_calc = psi_fejer
        elif nombre == "Híbrido Low-X":
            psi_calc = psi_hibrido
        else:
            psi_calc = psi_hibrido_bw
            
        # Evaluar en la banda
        psi_calc_banda = psi_calc[mask_banda]
        psi_ref_banda = psi_ref[mask_banda]
        
        mask_valid = (psi_ref_banda > 0) & (psi_calc_banda > 0) & np.isfinite(psi_calc_banda)
        if not np.any(mask_valid):
            continue
            
        psi_calc_clean = psi_calc_banda[mask_valid]
        psi_ref_clean = psi_ref_banda[mask_valid]
        
        rel_errors = np.abs(psi_calc_clean - psi_ref_clean) / psi_ref_clean * 100
        k_banda = np.median(psi_calc_clean / psi_ref_clean)
        
        mediana_banda = np.median(rel_errors)
        p95_banda = np.percentile(rel_errors, 95)
        
        print(f"      {nombre}: k={k_banda:.4f}, mediana={mediana_banda:.3f}%, P95={p95_banda:.3f}%")
        
        analisis_bandas.append({
            'implementacion': nombre,
            'banda': banda_nombre,
            'x_min': x_min,
            'x_max': x_max,
            'k_banda': k_banda,
            'mediana_banda': mediana_banda,
            'p95_banda': p95_banda,
            'n_puntos_banda': len(psi_calc_clean)
        })

# ============================================================================
# GENERACIÓN DE GRÁFICOS
# ============================================================================

print("\n5. Generando gráficos...")

timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

# Gráfico 1: Comparación de errores relativos
fig, axes = plt.subplots(2, 2, figsize=(15, 12))
fig.suptitle('Pipeline A/B Testing - Línea Base Corregida', fontsize=16, fontweight='bold')

# Errores relativos vs x
ax1 = axes[0, 0]
for i, resultado in enumerate(resultados):
    nombre = resultado['nombre']
    if nombre == "Fejér Puro":
        psi_calc = psi_fejer
        color = 'blue'
        marker = 'o'
    elif nombre == "Híbrido Low-X":
        psi_calc = psi_hibrido
        color = 'green'
        marker = 's'
    else:
        psi_calc = psi_hibrido_bw
        color = 'red'
        marker = '^'
        
    mask = (psi_ref > 0) & (psi_calc > 0) & np.isfinite(psi_calc)
    x_clean = x_values[mask]
    rel_errors = np.abs(psi_calc[mask] - psi_ref[mask]) / psi_ref[mask] * 100
    
    ax1.loglog(x_clean, rel_errors, marker, alpha=0.6, markersize=3, 
               color=color, label=f'{nombre} (k={resultado["k_empirico"]:.4f})')

ax1.axhline(y=0.1, color='red', linestyle='--', alpha=0.7, label='Objetivo mediana (0.1%)')
ax1.axhline(y=0.3, color='orange', linestyle='--', alpha=0.7, label='Objetivo P95 (0.3%)')
ax1.set_xlabel('x')
ax1.set_ylabel('Error Relativo (%)')
ax1.set_title('Errores Relativos vs x')
ax1.legend()
ax1.grid(True, alpha=0.3)

# Histograma de errores
ax2 = axes[0, 1]
for i, resultado in enumerate(resultados):
    nombre = resultado['nombre']
    if nombre == "Fejér Puro":
        psi_calc = psi_fejer
        color = 'blue'
    elif nombre == "Híbrido Low-X":
        psi_calc = psi_hibrido
        color = 'green'
    else:
        psi_calc = psi_hibrido_bw
        color = 'red'
        
    mask = (psi_ref > 0) & (psi_calc > 0) & np.isfinite(psi_calc)
    rel_errors = np.abs(psi_calc[mask] - psi_ref[mask]) / psi_ref[mask] * 100
    
    ax2.hist(rel_errors, bins=50, alpha=0.6, color=color, label=nombre, density=True)

ax2.axvline(x=0.1, color='red', linestyle='--', alpha=0.7)
ax2.axvline(x=0.3, color='orange', linestyle='--', alpha=0.7)
ax2.set_xlabel('Error Relativo (%)')
ax2.set_ylabel('Densidad')
ax2.set_title('Distribución de Errores')
ax2.legend()
ax2.grid(True, alpha=0.3)

# Comparación k-factors
ax3 = axes[1, 0]
nombres = [r['nombre'] for r in resultados]
k_values = [r['k_empirico'] for r in resultados]
colors = ['blue', 'green', 'red']

bars = ax3.bar(nombres, k_values, color=colors, alpha=0.7)
ax3.axhline(y=1.0, color='black', linestyle='-', alpha=0.8, label='k objetivo = 1.0')
ax3.axhline(y=0.995, color='red', linestyle='--', alpha=0.7, label='Límites ±0.005')
ax3.axhline(y=1.005, color='red', linestyle='--', alpha=0.7)
ax3.set_ylabel('Factor k empírico')
ax3.set_title('Comparación Factores k')
ax3.legend()
ax3.grid(True, alpha=0.3)

# Añadir valores en las barras
for bar, k_val in zip(bars, k_values):
    height = bar.get_height()
    ax3.text(bar.get_x() + bar.get_width()/2., height + 0.0001,
             f'{k_val:.6f}', ha='center', va='bottom', fontsize=10)

# Métricas Spec+ por implementación
ax4 = axes[1, 1]
spec_counts = [r['spec_plus_count'] for r in resultados]
bars = ax4.bar(nombres, spec_counts, color=colors, alpha=0.7)
ax4.axhline(y=4, color='red', linestyle='--', alpha=0.7, label='Mínimo Spec+ (4/5)')
ax4.set_ylabel('Criterios Spec+ cumplidos')
ax4.set_title('Criterios Spec+ por Implementación')
ax4.set_ylim(0, 5)
ax4.legend()
ax4.grid(True, alpha=0.3)

# Añadir valores en las barras
for bar, count in zip(bars, spec_counts):
    height = bar.get_height()
    ax4.text(bar.get_x() + bar.get_width()/2., height + 0.05,
             f'{count}/5', ha='center', va='bottom', fontsize=12, fontweight='bold')

plt.tight_layout()
plot_filename = f'pipeline_ab_testing_{timestamp}.png'
plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
print(f"   💾 {plot_filename}")
plt.close()

# ============================================================================
# GENERACIÓN DE RESUMEN
# ============================================================================

print("\n6. Generando resumen...")

# Determinar mejor implementación
mejor_implementacion = max(resultados, key=lambda x: x['spec_plus_count'])

# Crear resumen completo
resumen = {
    'timestamp': timestamp,
    'configuracion': {
        'Tc_canonico': Tc_canonico,
        'referencia_corregida': ref_corrected_file,
        'n_puntos': len(x_values),
        'n_zeros': len(zeros)
    },
    'implementaciones': resultados,
    'analisis_bandas': analisis_bandas,
    'mejor_implementacion': {
        'nombre': mejor_implementacion['nombre'],
        'spec_plus_count': mejor_implementacion['spec_plus_count'],
        'k_empirico': mejor_implementacion['k_empirico'],
        'mediana_pct': mejor_implementacion['mediana_pct'],
        'p95_pct': mejor_implementacion['p95_pct']
    },
    'conclusiones': {
        'linea_base_corregida': bool(True),
        'k_factor_resuelto': bool(all(abs(r['k_empirico'] - 1.0) <= 0.01 for r in resultados)),
        'spec_plus_alcanzado': bool(any(r['spec_plus_pass'] for r in resultados)),
        'mejor_enfoque': mejor_implementacion['nombre']
    },
    'archivos_generados': {
        'grafico': plot_filename,
        'resumen': f'pipeline_ab_summary_{timestamp}.json'
    }
}

# Guardar resumen
summary_filename = f'pipeline_ab_summary_{timestamp}.json'
with open(summary_filename, 'w') as f:
    json.dump(resumen, f, indent=2, ensure_ascii=False)

print(f"   💾 {summary_filename}")

# ============================================================================
# CONCLUSIONES
# ============================================================================

print("\n=== PIPELINE A/B TESTING COMPLETADO ===")
print(f"\n🎯 Resultados:")

for resultado in resultados:
    status = "✅ SPEC+ PASS" if resultado['spec_plus_pass'] else "❌ SPEC+ FAIL"
    print(f"   📊 {resultado['nombre']}: {status} ({resultado['spec_plus_count']}/5)")
    print(f"      k={resultado['k_empirico']:.6f}, mediana={resultado['mediana_pct']:.3f}%, P95={resultado['p95_pct']:.3f}%")

print(f"\n🏆 Mejor implementación: {mejor_implementacion['nombre']}")
print(f"   📈 Criterios Spec+: {mejor_implementacion['spec_plus_count']}/5")
print(f"   📊 k={mejor_implementacion['k_empirico']:.6f}, mediana={mejor_implementacion['mediana_pct']:.3f}%")

if resumen['conclusiones']['spec_plus_alcanzado']:
    print(f"\n🎉 ¡SPEC+ ALCANZADO!")
else:
    print(f"\n⚠️  Spec+ no alcanzado. Requiere optimización adicional.")

print(f"\n📁 Archivos generados:")
print(f"   🖼️  {plot_filename}")
print(f"   📄 {summary_filename}")

# Calcular MD5 del resumen
with open(summary_filename, 'rb') as f:
    md5_hash = hashlib.md5(f.read()).hexdigest()
    
print(f"\n🔐 MD5 resumen: {md5_hash}")
print(f"\n✅ Pipeline A/B testing completado exitosamente.")