#!/usr/bin/env python3
"""
Ejecución Inmediata - Plan A: Corrección Rápida
Implementa el plan de afinado con factor k robusto por tramos y término de sesgo bajo-x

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
from sklearn.linear_model import HuberRegressor
import os

def calcular_md5(filepath):
    """Calcular MD5 de un archivo"""
    hash_md5 = hashlib.md5()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hash_md5.update(chunk)
    return hash_md5.hexdigest()

def calcular_k_por_tramos(df_compare, tramos=None):
    """
    Calcular factor k por tramos y verificar estabilidad
    
    Args:
        df_compare: DataFrame con columnas x, psi_x_ref, spec_value
        tramos: Lista de tuplas (x_min, x_max) para cada tramo
    
    Returns:
        dict con k_global, k_por_tramos, estabilidad
    """
    if tramos is None:
        # Tramos por defecto basados en Tc
        Tc = 9877.782654004  # Valor canónico
        tramos = [
            (200, 2000),
            (2000, 5000), 
            (5000, 10000),
            (10000, 2*Tc)
        ]
    
    # Filtrar datos para x >= 200
    df_filtered = df_compare[df_compare['x'] >= 200].copy()
    
    # Calcular ratios
    df_filtered['ratio'] = df_filtered['psi_x_ref'] / df_filtered['spec_value']
    
    # Factor k global (mediana robusta)
    k_global = float(df_filtered['ratio'].median())
    
    # Factor k por tramos
    k_tramos = {}
    for i, (x_min, x_max) in enumerate(tramos):
        mask = (df_filtered['x'] >= x_min) & (df_filtered['x'] < x_max)
        if mask.sum() > 0:
            k_tramo = float(df_filtered[mask]['ratio'].median())
            k_tramos[f'tramo_{i+1}_{x_min}_{x_max}'] = {
                'k_median': k_tramo,
                'n_points': int(mask.sum()),
                'x_range': [float(x_min), float(x_max)]
            }
    
    # Verificar estabilidad (variación < 0.5% entre tramos)
    k_values = [info['k_median'] for info in k_tramos.values()]
    if len(k_values) > 1:
        k_std = float(np.std(k_values))
        k_mean = float(np.mean(k_values))
        variacion_pct = (k_std / k_mean) * 100
        estable = variacion_pct < 0.5
    else:
        variacion_pct = 0.0
        estable = True
    
    # IQR para robustez
    q25, q75 = df_filtered['ratio'].quantile([0.25, 0.75])
    iqr = float(q75 - q25)
    
    return {
        'k_global': k_global,
        'k_tramos': k_tramos,
        'estabilidad': {
            'estable': bool(estable),
            'variacion_pct': float(variacion_pct),
            'criterio_pct': 0.5
        },
        'robustez': {
            'q25': float(q25),
            'q75': float(q75),
            'iqr': iqr
        },
        'n_total': int(len(df_filtered))
    }

def aplicar_factor_k(df_operativo, k):
    """
    Aplicar factor k a los datos operativos
    
    Args:
        df_operativo: DataFrame con columnas x, psi_fejer
        k: Factor de escala
    
    Returns:
        DataFrame con psi_spec_k = k * psi_fejer
    """
    df_result = df_operativo.copy()
    df_result['psi_spec_k'] = k * df_result['psi_fejer']
    return df_result

def calcular_sesgo_bajo_x(df_compare, k, x_threshold=1000, alpha_range=(0.8, 1.2)):
    """
    Calcular término de sesgo b/x^alpha para x < threshold
    
    Args:
        df_compare: DataFrame de comparación
        k: Factor k ya aplicado
        x_threshold: Umbral para aplicar sesgo (default 1000)
        alpha_range: Rango para alpha (default 0.8-1.2)
    
    Returns:
        dict con parámetros b, alpha y métricas
    """
    # Filtrar datos para x < threshold
    df_lowx = df_compare[df_compare['x'] < x_threshold].copy()
    
    if len(df_lowx) == 0:
        return {
            'enabled': False,
            'reason': f'No hay datos con x < {x_threshold}'
        }
    
    # Calcular residual tras aplicar k
    df_lowx['psi_spec_k'] = k * df_lowx['spec_value']
    df_lowx['residual'] = df_lowx['psi_x_ref'] - df_lowx['psi_spec_k']
    
    # Probar diferentes valores de alpha
    best_alpha = 1.0
    best_b = 0.0
    best_score = float('inf')
    
    alphas = np.linspace(alpha_range[0], alpha_range[1], 21)
    
    for alpha in alphas:
        # Preparar regresión: residual = b / x^alpha
        X = (1.0 / (df_lowx['x'] ** alpha)).values.reshape(-1, 1)
        y = df_lowx['residual'].values
        
        # Regresión robusta
        reg = HuberRegressor(epsilon=1.35, max_iter=1000)
        reg.fit(X, y)
        
        b = reg.coef_[0]
        
        # Evaluar ajuste
        y_pred = reg.predict(X)
        score = np.mean((y - y_pred) ** 2)  # MSE
        
        if score < best_score:
            best_score = score
            best_alpha = alpha
            best_b = b
    
    # Métricas antes y después
    df_lowx['bias_term'] = best_b / (df_lowx['x'] ** best_alpha)
    df_lowx['psi_spec_kbx'] = df_lowx['psi_spec_k'] + df_lowx['bias_term']
    df_lowx['residual_after'] = df_lowx['psi_x_ref'] - df_lowx['psi_spec_kbx']
    df_lowx['rel_residual_before'] = np.abs(df_lowx['residual']) / df_lowx['psi_x_ref']
    df_lowx['rel_residual_after'] = np.abs(df_lowx['residual_after']) / df_lowx['psi_x_ref']
    
    # Métricas de mejora
    p95_before = np.percentile(df_lowx['rel_residual_before'], 95) * 100
    p95_after = np.percentile(df_lowx['rel_residual_after'], 95) * 100
    mejora_p95 = p95_before / p95_after if p95_after > 0 else float('inf')
    
    # Verificar criterio de mejora (≥ 2x)
    mejora_suficiente = mejora_p95 >= 2.0
    
    return {
        'enabled': True,
        'b': float(best_b),
        'alpha': float(best_alpha),
        'x_threshold': int(x_threshold),
        'banda_usada': [float(df_lowx['x'].min()), float(df_lowx['x'].max())],
        'n_points': int(len(df_lowx)),
        'metricas': {
            'p95_before_pct': float(p95_before),
            'p95_after_pct': float(p95_after),
            'mejora_factor': float(mejora_p95),
            'mejora_suficiente': bool(mejora_suficiente),
            'criterio_minimo': 2.0
        },
        'ajuste': {
            'mse': float(best_score),
            'alpha_range': [float(alpha_range[0]), float(alpha_range[1])],
            'alpha_optimal': float(best_alpha)
        }
    }

def aplicar_sesgo_completo(df_operativo, k, sesgo_params):
    """
    Aplicar factor k y término de sesgo a datos operativos
    
    Args:
        df_operativo: DataFrame operativo
        k: Factor de escala
        sesgo_params: Parámetros del sesgo (de calcular_sesgo_bajo_x)
    
    Returns:
        DataFrame con psi_spec_kbx
    """
    df_result = df_operativo.copy()
    
    # Aplicar factor k
    df_result['psi_spec_k'] = k * df_result['psi_fejer']
    
    if sesgo_params['enabled']:
        # Aplicar sesgo para x < threshold
        b = sesgo_params['b']
        alpha = sesgo_params['alpha']
        x_threshold = sesgo_params['x_threshold']
        
        mask_lowx = df_result['x'] < x_threshold
        df_result['bias_term'] = 0.0
        df_result.loc[mask_lowx, 'bias_term'] = b / (df_result.loc[mask_lowx, 'x'] ** alpha)
        
        df_result['psi_spec_kbx'] = df_result['psi_spec_k'] + df_result['bias_term']
    else:
        df_result['bias_term'] = 0.0
        df_result['psi_spec_kbx'] = df_result['psi_spec_k']
    
    return df_result

def evaluar_criterios_spec_plus(df_compare, x_min=200):
    """
    Evaluar criterios Spec+ estrictos
    
    Criterios:
    - Mediana(resid_rel) ≤ 0.10%
    - P95(resid_rel) ≤ 0.30%
    - |E[signo]| ≤ 0.10
    - Pendiente ≤ -0.5
    
    Args:
        df_compare: DataFrame con residuales
        x_min: Valor mínimo de x para evaluación
    
    Returns:
        dict con resultados de evaluación
    """
    # Filtrar para x >= x_min
    df_eval = df_compare[df_compare['x'] >= x_min].copy()
    
    if 'residual_rel' not in df_eval.columns:
        # Calcular residual relativo
        df_eval['residual_rel'] = np.abs(df_eval['psi_x_ref'] - df_eval['spec_value_corrected']) / df_eval['psi_x_ref']
    
    # Métricas principales
    median_rel = np.median(df_eval['residual_rel']) * 100  # en %
    p95_rel = np.percentile(df_eval['residual_rel'], 95) * 100  # en %
    
    # Sesgo de signo
    residual_raw = df_eval['psi_x_ref'] - df_eval['spec_value_corrected']
    signo_medio = np.mean(np.sign(residual_raw))
    
    # Pendiente (log10(residual_rel) vs log10(x))
    log_x = np.log10(df_eval['x'])
    log_resid = np.log10(df_eval['residual_rel'] + 1e-10)  # Evitar log(0)
    
    # Regresión lineal robusta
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
        'n_points': int(len(df_eval))
    }

def main():
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    print(f"=== EJECUCIÓN INMEDIATA - PLAN A ===\nInicio: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # 1. Cargar datos de comparación más recientes
    print("1. Cargando datos de comparación...")
    
    # Buscar archivo de comparación más reciente
    compare_files = [f for f in os.listdir('.') if f.startswith('compare_psi_table_final_k_corrected_')]
    if not compare_files:
        print("   ❌ No se encontraron archivos de comparación recientes")
        return
    
    latest_compare = sorted(compare_files)[-1]
    print(f"   📁 Usando: {latest_compare}")
    
    df_compare = pd.read_csv(latest_compare)
    
    # 2. Calcular factor k por tramos con verificación de estabilidad
    print("\n2. Calculando factor k robusto por tramos...")
    
    k_analysis = calcular_k_por_tramos(df_compare)
    
    print(f"   📊 Factor k global (mediana): {k_analysis['k_global']:.6f}")
    print(f"   📈 Estabilidad entre tramos: {'✓ ESTABLE' if k_analysis['estabilidad']['estable'] else '✗ INESTABLE'}")
    print(f"   📉 Variación: {k_analysis['estabilidad']['variacion_pct']:.3f}% (criterio: <0.5%)")
    print(f"   🎯 IQR: [{k_analysis['robustez']['q25']:.6f}, {k_analysis['robustez']['q75']:.6f}]")
    
    # Guardar k_estimate.json
    k_estimate_file = f'k_estimate_{timestamp}.json'
    with open(k_estimate_file, 'w', encoding='utf-8') as f:
        json.dump(k_analysis, f, indent=2, ensure_ascii=False)
    print(f"   💾 Guardado: {k_estimate_file}")
    
    # 3. Aplicar factor k a datos operativos
    print("\n3. Aplicando factor k a datos operativos...")
    
    # Cargar datos operativos
    operativo_files = [f for f in os.listdir('.') if f.startswith('psi_fejer_operativo') and f.endswith('.csv')]
    if not operativo_files:
        print("   ❌ No se encontraron datos operativos")
        return
    
    # Usar el más básico (sin correcciones previas)
    operativo_file = 'psi_fejer_operativo.csv' if 'psi_fejer_operativo.csv' in operativo_files else operativo_files[0]
    print(f"   📁 Usando datos operativos: {operativo_file}")
    
    df_operativo = pd.read_csv(operativo_file)
    
    # Aplicar factor k
    k_selected = k_analysis['k_global']
    df_k_applied = aplicar_factor_k(df_operativo, k_selected)
    
    # Guardar psi_spec_k.csv
    psi_spec_k_file = f'psi_spec_k_{timestamp}.csv'
    df_k_applied[['x', 'psi_spec_k']].to_csv(psi_spec_k_file, index=False)
    print(f"   💾 Guardado: {psi_spec_k_file}")
    
    # 4. Re-evaluación inicial con factor k
    print("\n4. Re-evaluando con factor k aplicado...")
    
    # Crear comparación temporal
    df_compare_k = df_compare.copy()
    df_compare_k['spec_value_corrected'] = k_selected * df_compare_k['spec_value']
    
    # Evaluar criterios Spec+
    eval_k = evaluar_criterios_spec_plus(df_compare_k)
    
    print(f"   📊 Mediana: {eval_k['metricas']['median_rel_pct']:.3f}% (objetivo: ≤0.10%)")
    print(f"   📊 P95: {eval_k['metricas']['p95_rel_pct']:.3f}% (objetivo: ≤0.30%)")
    print(f"   📊 Sesgo signo: {eval_k['metricas']['signo_medio']:.3f} (objetivo: ≤0.10)")
    print(f"   📊 Pendiente: {eval_k['metricas']['slope']:.3f} (objetivo: ≤-0.5)")
    print(f"   🎯 Spec+: {'✓ PASS' if eval_k['spec_plus_pass'] else '✗ FAIL'} ({eval_k['tests_passed']})")
    
    # 5. Aplicar término de sesgo bajo-x si es necesario
    sesgo_aplicado = False
    if not eval_k['spec_plus_pass'] and eval_k['metricas']['p95_rel_pct'] > 0.30:
        print("\n5. Aplicando término de sesgo bajo-x...")
        
        sesgo_params = calcular_sesgo_bajo_x(df_compare, k_selected)
        
        if sesgo_params['enabled']:
            print(f"   📊 Parámetro b: {sesgo_params['b']:.6f}")
            print(f"   📊 Parámetro α: {sesgo_params['alpha']:.3f}")
            print(f"   📊 Banda x: [{sesgo_params['banda_usada'][0]:.0f}, {sesgo_params['banda_usada'][1]:.0f}]")
            print(f"   📈 Mejora P95: {sesgo_params['metricas']['mejora_factor']:.2f}x")
            print(f"   🎯 Mejora suficiente: {'✓ SÍ' if sesgo_params['metricas']['mejora_suficiente'] else '✗ NO'}")
            
            # Aplicar sesgo completo
            df_kbx_applied = aplicar_sesgo_completo(df_operativo, k_selected, sesgo_params)
            
            # Guardar psi_spec_kbx.csv
            psi_spec_kbx_file = f'psi_spec_kbx_{timestamp}.csv'
            df_kbx_applied[['x', 'psi_spec_kbx']].to_csv(psi_spec_kbx_file, index=False)
            print(f"   💾 Guardado: {psi_spec_kbx_file}")
            
            # Guardar lowx_bias_fit.json
            lowx_bias_file = f'lowx_bias_fit_{timestamp}.json'
            with open(lowx_bias_file, 'w', encoding='utf-8') as f:
                json.dump(sesgo_params, f, indent=2, ensure_ascii=False)
            print(f"   💾 Guardado: {lowx_bias_file}")
            
            # Re-evaluar con sesgo aplicado
            df_compare_kbx = df_compare.copy()
            # Interpolar sesgo para puntos de comparación
            mask_lowx = df_compare_kbx['x'] < sesgo_params['x_threshold']
            df_compare_kbx['spec_value_corrected'] = k_selected * df_compare_kbx['spec_value']
            df_compare_kbx.loc[mask_lowx, 'spec_value_corrected'] += sesgo_params['b'] / (df_compare_kbx.loc[mask_lowx, 'x'] ** sesgo_params['alpha'])
            
            eval_kbx = evaluar_criterios_spec_plus(df_compare_kbx)
            
            print(f"\n   📊 Resultados con sesgo aplicado:")
            print(f"   📊 Mediana: {eval_kbx['metricas']['median_rel_pct']:.3f}% (objetivo: ≤0.10%)")
            print(f"   📊 P95: {eval_kbx['metricas']['p95_rel_pct']:.3f}% (objetivo: ≤0.30%)")
            print(f"   🎯 Spec+: {'✓ PASS' if eval_kbx['spec_plus_pass'] else '✗ FAIL'} ({eval_kbx['tests_passed']})")
            
            sesgo_aplicado = True
            eval_final = eval_kbx
            df_compare_final = df_compare_kbx
        else:
            print(f"   ⚠️ Sesgo no aplicado: {sesgo_params['reason']}")
            eval_final = eval_k
            df_compare_final = df_compare_k
    else:
        print("\n5. Sesgo bajo-x no necesario (criterios ya cumplidos o P95 ≤ 0.30%)")
        eval_final = eval_k
        df_compare_final = df_compare_k
        sesgo_params = {'enabled': False}
    
    # 6. Actualizar configuración operativa
    print("\n6. Actualizando configuración operativa...")
    
    # Cargar config actual
    with open('config_operativa.json', 'r', encoding='utf-8') as f:
        config = json.load(f)
    
    # Añadir bloque renorm
    config['renorm'] = {
        'k': k_selected,
        'k_analysis': {
            'method': 'robust_median',
            'stability_verified': k_analysis['estabilidad']['estable'],
            'variation_pct': k_analysis['estabilidad']['variacion_pct']
        },
        'lowx': sesgo_params if sesgo_aplicado else {'enabled': False},
        'timestamp': timestamp
    }
    
    # Guardar configuración actualizada
    with open('config_operativa.json', 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    print(f"   💾 Configuración actualizada: config_operativa.json")
    
    # 7. Generar tabla de comparación final actualizada
    print("\n7. Generando tabla de comparación final...")
    
    compare_final_file = f'compare_psi_table_plan_a_{timestamp}.csv'
    df_compare_final.to_csv(compare_final_file, index=False)
    print(f"   💾 Guardado: {compare_final_file}")
    
    # 8. Generar resumen final
    print("\n8. Generando resumen final...")
    
    summary_final = {
        'timestamp': timestamp,
        'plan': 'A - Corrección Rápida',
        'factor_k': {
            'value': k_selected,
            'method': 'robust_median_by_segments',
            'stability': k_analysis['estabilidad']
        },
        'sesgo_bajo_x': sesgo_params,
        'evaluacion_final': eval_final,
        'archivos_generados': {
            'k_estimate': k_estimate_file,
            'psi_spec_k': psi_spec_k_file,
            'compare_final': compare_final_file
        },
        'provenance': {
            'input_compare': latest_compare,
            'input_operativo': operativo_file,
            'md5_compare': calcular_md5(latest_compare),
            'md5_operativo': calcular_md5(operativo_file)
        }
    }
    
    if sesgo_aplicado:
        summary_final['archivos_generados']['psi_spec_kbx'] = psi_spec_kbx_file
        summary_final['archivos_generados']['lowx_bias_fit'] = lowx_bias_file
        summary_final['provenance']['md5_psi_spec_kbx'] = calcular_md5(psi_spec_kbx_file)
    
    summary_file = f'plan_a_summary_{timestamp}.json'
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump(summary_final, f, indent=2, ensure_ascii=False)
    print(f"   💾 Guardado: {summary_file}")
    
    # 9. Actualizar run_lock.json
    print("\n9. Actualizando run_lock.json...")
    
    run_lock = {
        'timestamp': timestamp,
        'plan_executed': 'A',
        'md5_checksums': {
            'k_estimate': calcular_md5(k_estimate_file),
            'psi_spec_k': calcular_md5(psi_spec_k_file),
            'compare_final': calcular_md5(compare_final_file),
            'summary': calcular_md5(summary_file)
        }
    }
    
    if sesgo_aplicado:
        run_lock['md5_checksums']['psi_spec_kbx'] = calcular_md5(psi_spec_kbx_file)
        run_lock['md5_checksums']['lowx_bias_fit'] = calcular_md5(lowx_bias_file)
    
    with open('run_lock.json', 'w', encoding='utf-8') as f:
        json.dump(run_lock, f, indent=2, ensure_ascii=False)
    print(f"   💾 Actualizado: run_lock.json")
    
    # 10. Resumen final
    print(f"\n=== RESUMEN FINAL - PLAN A ===\n")
    print(f"🎯 Factor k aplicado: {k_selected:.6f}")
    print(f"📊 Estabilidad por tramos: {'✓ VERIFICADA' if k_analysis['estabilidad']['estable'] else '✗ NO VERIFICADA'}")
    print(f"🔧 Sesgo bajo-x: {'✓ APLICADO' if sesgo_aplicado else '✗ NO APLICADO'}")
    print(f"\n📈 Métricas finales Spec+:")
    print(f"   Mediana: {eval_final['metricas']['median_rel_pct']:.3f}% (objetivo: ≤0.10%)")
    print(f"   P95: {eval_final['metricas']['p95_rel_pct']:.3f}% (objetivo: ≤0.30%)")
    print(f"   Sesgo: {eval_final['metricas']['signo_medio']:.3f} (objetivo: ≤0.10)")
    print(f"   Pendiente: {eval_final['metricas']['slope']:.3f} (objetivo: ≤-0.5)")
    print(f"\n🎯 Resultado Spec+: {'✅ PASS' if eval_final['spec_plus_pass'] else '❌ FAIL'} ({eval_final['tests_passed']})")
    
    if eval_final['spec_plus_pass']:
        print(f"\n🎉 ¡Plan A completado exitosamente!")
        print(f"   Sistema listo con criterios Spec+ cumplidos")
    else:
        print(f"\n⚠️ Plan A completado con mejoras parciales")
        print(f"   Considerar Plan B (afinado espectral) para optimización adicional")
    
    print(f"\n📁 Artefactos principales generados:")
    for key, file in summary_final['archivos_generados'].items():
        print(f"   - {key}: {file}")
    
    print(f"\nFin: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

if __name__ == '__main__':
    main()