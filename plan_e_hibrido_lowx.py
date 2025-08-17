#!/usr/bin/env python3
"""
Plan E: Implementación de Kernel Híbrido Low-x (Fejér→Jackson)

Objetivo: Reducir P95 en región x<200 mediante transición suave entre kernels,
manteniendo alta precisión en x≥200 y preservando k≈1.0008.

Estrategia:
- Mezcla: ψ_hyb = (1-λ(x))ψ_Fejér + λ(x)ψ_Jackson
- λ(x) monótona: 0 en x→0, 1 en transición completa
- Criterio aceptación: diferencia ≤0.15% para x≥200
- Checks: k∈[0.995,1.005], DC-gain=1, |E[signo]|≤0.10
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import json
import hashlib
from datetime import datetime
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Configuración global
TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
WORKSPACE = Path.cwd()

def load_config():
    """Cargar configuración operativa"""
    config_path = WORKSPACE / "config_operativa.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Config operativa no encontrada: {config_path}")
    
    with open(config_path, 'r', encoding='utf-8') as f:
        config = json.load(f)
    
    # Extraer Tc_ref de la estructura anidada
    Tc_ref = config['tc_canonico']['Tc_ref']
    print(f"✓ Config cargada: Tc_ref={Tc_ref:.6f}")
    
    # Crear estructura plana para compatibilidad
    config_flat = {
        'Tc_ref': Tc_ref,
        'full_config': config
    }
    
    return config_flat

def load_baseline_data():
    """Cargar datos de línea base corregida (k≈1.0008)"""
    # Usar archivo de línea base espectral corregida específico (k≈1.0008)
    psi_file = WORKSPACE / "psi_theoretically_correct_20250816_010408.csv"
    
    if not psi_file.exists():
        raise FileNotFoundError(f"No se encontró el archivo de línea base espectral: {psi_file}")
    
    print(f"✓ Cargando línea base: {psi_file.name}")
    
    psi_data = pd.read_csv(psi_file)
    
    # Verificar que tiene datos
    if len(psi_data) == 0:
        raise ValueError(f"Archivo {psi_file.name} está vacío")
    
    # Cargar datos de referencia
    psi_ref = pd.read_csv(WORKSPACE / "psi_reference_real.csv")
    
    return psi_data, psi_ref, psi_file.name

def compute_fejer_kernel(x, gamma_list, Tc, bandwidth_factor=1.0):
    """Kernel Fejér con fórmula teóricamente correcta (optimizado)"""
    # Asegurar que x es array numpy
    x = np.asarray(x, dtype=float)
    psi_values = np.zeros(len(x))
    
    # Usar bandwidth como en Plan C, pero limitado para eficiencia
    bandwidth = bandwidth_factor * Tc / 10
    
    # Filtrar gammas relevantes una sola vez
    gamma_filtered = gamma_list[gamma_list <= 2 * bandwidth]
    # Limitar a los primeros 50000 ceros para eficiencia
    gamma_filtered = gamma_filtered[:50000]
    
    for i, x_val in enumerate(x):
        if x_val <= 1:
            psi_values[i] = 0.0
            continue
        
        log_x = np.log(x_val)
        
        # Vectorizar cálculos para gammas
        mask_fejer = gamma_filtered < bandwidth
        kernel_vals = np.where(mask_fejer, 1.0 - gamma_filtered / bandwidth, 0.0)
        
        # Fórmula teóricamente correcta vectorizada: x^ρ/ρ donde ρ = 1/2 + iγ
        rho = 0.5 + 1j * gamma_filtered
        x_rho = (x_val ** 0.5) * np.exp(1j * gamma_filtered * log_x)
        terms = x_rho / rho
        
        suma_ceros = np.sum(kernel_vals * np.real(terms))
        
        # Fórmula completa: x - log(2π) - (1/2)log(1-x^{-2}) - 2*Re(∑ x^ρ/ρ)
        termino_principal = x_val
        termino_log_2pi = np.log(2 * np.pi)
        
        # Término log(1-x^{-2})
        if x_val > 10:
            termino_log_1_x2 = -0.5 / (x_val * x_val)
        else:
            termino_log_1_x2 = 0.5 * np.log(1 - 1/(x_val*x_val))
        
        suma_ceros *= 2.0
        psi_values[i] = termino_principal - termino_log_2pi + termino_log_1_x2 - suma_ceros
    
    return psi_values

def compute_jackson_kernel(x, gamma_list, Tc, bandwidth_factor=1.0):
    """Kernel Jackson con fórmula teóricamente correcta (optimizado)"""
    # Asegurar que x es array numpy
    x = np.asarray(x, dtype=float)
    psi_values = np.zeros(len(x))
    
    # Usar bandwidth como en Plan C, pero limitado para eficiencia
    bandwidth = bandwidth_factor * Tc / 10
    
    # Filtrar gammas relevantes una sola vez
    gamma_filtered = gamma_list[gamma_list <= 2 * bandwidth]
    # Limitar a los primeros 50000 ceros para eficiencia
    gamma_filtered = gamma_filtered[:50000]
    
    for i, x_val in enumerate(x):
        if x_val <= 1:
            psi_values[i] = 0.0
            continue
        
        log_x = np.log(x_val)
        
        # Vectorizar cálculos para gammas
        t_norm = gamma_filtered / bandwidth
        mask_jackson = t_norm < 1.0
        kernel_vals = np.where(mask_jackson, (1.0 - t_norm**2)**2, 0.0)
        
        # Fórmula teóricamente correcta vectorizada: x^ρ/ρ donde ρ = 1/2 + iγ
        rho = 0.5 + 1j * gamma_filtered
        x_rho = (x_val ** 0.5) * np.exp(1j * gamma_filtered * log_x)
        terms = x_rho / rho
        
        suma_ceros = np.sum(kernel_vals * np.real(terms))
        
        # Fórmula completa: x - log(2π) - (1/2)log(1-x^{-2}) - 2*Re(∑ x^ρ/ρ)
        termino_principal = x_val
        termino_log_2pi = np.log(2 * np.pi)
        
        # Término log(1-x^{-2})
        if x_val > 10:
            termino_log_1_x2 = -0.5 / (x_val * x_val)
        else:
            termino_log_1_x2 = 0.5 * np.log(1 - 1/(x_val*x_val))
        
        suma_ceros *= 2.0
        psi_values[i] = termino_principal - termino_log_2pi + termino_log_1_x2 - suma_ceros
    
    return psi_values

def transition_function_logistic(x, x0=120, w=25):
    """Función de transición logística suave"""
    return 1.0 / (1.0 + np.exp(-(x - x0) / w))

def transition_function_hermite(x, x_start=80, x_end=180):
    """Función de transición Hermite cúbica"""
    t = np.clip((x - x_start) / (x_end - x_start), 0, 1)
    return t**2 * (3 - 2*t)  # Hermite cúbica: suave en extremos

def compute_hybrid_psi(x, gamma_list, Tc, transition_type='logistic', **kwargs):
    """Computar ψ híbrido con transición Fejér→Jackson"""
    # Computar ambos kernels
    psi_fejer = compute_fejer_kernel(x, gamma_list, Tc)
    psi_jackson = compute_jackson_kernel(x, gamma_list, Tc)
    
    # Función de transición
    if transition_type == 'logistic':
        lambda_x = transition_function_logistic(x, **kwargs)
    elif transition_type == 'hermite':
        lambda_x = transition_function_hermite(x, **kwargs)
    else:
        raise ValueError(f"Tipo de transición desconocido: {transition_type}")
    
    # Mezcla híbrida
    psi_hybrid = (1 - lambda_x) * psi_fejer + lambda_x * psi_jackson
    
    return psi_hybrid, lambda_x, psi_fejer, psi_jackson

def validate_hybrid_acceptance(psi_hybrid, psi_fejer, x, threshold=0.0015):
    """Validar criterio de aceptación: diferencia ≤0.15% para x≥200"""
    mask_high_x = x >= 200
    if not np.any(mask_high_x):
        return True, 0.0  # No hay datos en x≥200
    
    rel_diff = np.abs(psi_hybrid[mask_high_x] - psi_fejer[mask_high_x]) / np.abs(psi_fejer[mask_high_x])
    max_diff = np.max(rel_diff)
    
    return max_diff <= threshold, max_diff

def estimate_k_factor_hybrid(psi_hybrid, psi_ref, x):
    """Estimar factor k para verificar que se mantiene cerca de 1.0008"""
    # Merge datos en x común
    df_hybrid = pd.DataFrame({'x': x, 'psi_hybrid': psi_hybrid})
    df_ref = pd.DataFrame({'x': psi_ref['x'], 'psi_ref': psi_ref['psi_x'] if 'psi_x' in psi_ref.columns else psi_ref['psi_ref']})
    
    merged = pd.merge_asof(df_hybrid.sort_values('x'), df_ref.sort_values('x'), 
                          on='x', direction='nearest', tolerance=1.0)
    merged = merged.dropna()
    
    if len(merged) < 10:
        return np.nan, {}
    
    # Filtrar rango válido
    valid_mask = (merged['x'] >= 200) & (merged['x'] <= 10000)
    if not np.any(valid_mask):
        return np.nan, {}
    
    merged_valid = merged[valid_mask]
    
    # Estimar k robusto
    k_ratios = merged_valid['psi_ref'] / merged_valid['psi_hybrid']
    k_ratios = k_ratios[np.isfinite(k_ratios) & (k_ratios > 0)]
    
    if len(k_ratios) < 5:
        return np.nan, {}
    
    # Filtro IQR para robustez
    q25, q75 = np.percentile(k_ratios, [25, 75])
    iqr = q75 - q25
    mask_iqr = (k_ratios >= q25 - 1.5*iqr) & (k_ratios <= q75 + 1.5*iqr)
    k_clean = k_ratios[mask_iqr]
    
    if len(k_clean) < 3:
        k_clean = k_ratios
    
    k_median = np.median(k_clean)
    k_mean = np.mean(k_clean)
    k_std = np.std(k_clean)
    
    metrics = {
        'k_median': float(k_median),
        'k_mean': float(k_mean),
        'k_std': float(k_std),
        'k_samples': int(len(k_clean)),
        'k_in_target': bool(0.995 <= k_median <= 1.005)
    }
    
    return k_median, metrics

def compute_error_metrics(psi_hybrid, psi_ref, x):
    """Computar métricas de error completas"""
    # Merge datos
    df_hybrid = pd.DataFrame({'x': x, 'psi_hybrid': psi_hybrid})
    df_ref = pd.DataFrame({'x': psi_ref['x'], 'psi_ref': psi_ref['psi_x'] if 'psi_x' in psi_ref.columns else psi_ref['psi_ref']})
    
    merged = pd.merge_asof(df_hybrid.sort_values('x'), df_ref.sort_values('x'), 
                          on='x', direction='nearest', tolerance=1.0)
    merged = merged.dropna()
    
    if len(merged) < 10:
        return {}
    
    # Errores relativos
    rel_errors = (merged['psi_hybrid'] - merged['psi_ref']) / merged['psi_ref']
    rel_errors = rel_errors[np.isfinite(rel_errors)]
    
    if len(rel_errors) == 0:
        return {}
    
    # Métricas por bandas
    bands = [(200, 400), (400, 800), (800, 1600), (1600, 3200), (3200, np.inf)]
    band_metrics = {}
    
    for i, (x_min, x_max) in enumerate(bands):
        mask = (merged['x'] >= x_min) & (merged['x'] < x_max)
        if np.any(mask):
            band_errors = rel_errors[mask]
            if len(band_errors) > 0:
                band_metrics[f'band_{i+1}_{x_min}_{x_max}'] = {
                    'median': float(np.median(np.abs(band_errors))),
                    'p95': float(np.percentile(np.abs(band_errors), 95)),
                    'mean_sign': float(np.mean(np.sign(band_errors))),
                    'samples': int(len(band_errors))
                }
    
    # Métricas globales (x≥200)
    mask_global = merged['x'] >= 200
    if np.any(mask_global):
        global_errors = rel_errors[mask_global]
        global_metrics = {
            'median_abs': float(np.median(np.abs(global_errors))),
            'p95_abs': float(np.percentile(np.abs(global_errors), 95)),
            'mean_sign': float(np.mean(np.sign(global_errors))),
            'std': float(np.std(global_errors)),
            'samples': int(len(global_errors))
        }
    else:
        global_metrics = {}
    
    return {
        'global': global_metrics,
        'bands': band_metrics,
        'raw_errors': rel_errors.tolist()[:100]  # Primeros 100 para debug
    }

def create_hybrid_diagnostic_plot(x, psi_hybrid, psi_fejer, psi_jackson, lambda_x, 
                                 psi_ref, error_metrics, k_metrics, output_path):
    """Crear gráfico diagnóstico del híbrido"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle(f'Plan E: Diagnóstico Kernel Híbrido Low-x\nk={k_metrics.get("k_median", np.nan):.6f}', fontsize=14)
    
    # 1) Comparación de kernels
    ax1 = axes[0, 0]
    mask_plot = x <= 500  # Foco en región de transición
    ax1.plot(x[mask_plot], psi_fejer[mask_plot], 'b-', label='Fejér', alpha=0.7)
    ax1.plot(x[mask_plot], psi_jackson[mask_plot], 'r-', label='Jackson', alpha=0.7)
    ax1.plot(x[mask_plot], psi_hybrid[mask_plot], 'g-', label='Híbrido', linewidth=2)
    ax1.axvline(x=200, color='orange', linestyle='--', alpha=0.8, label='x=200')
    ax1.set_xlabel('x')
    ax1.set_ylabel('ψ(x)')
    ax1.set_title('Comparación de Kernels (x≤500)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2) Función de transición λ(x)
    ax2 = axes[0, 1]
    ax2.plot(x[mask_plot], lambda_x[mask_plot], 'purple', linewidth=2)
    ax2.axhline(y=0, color='blue', linestyle=':', alpha=0.5, label='Fejér puro')
    ax2.axhline(y=1, color='red', linestyle=':', alpha=0.5, label='Jackson puro')
    ax2.axvline(x=200, color='orange', linestyle='--', alpha=0.8)
    ax2.set_xlabel('x')
    ax2.set_ylabel('λ(x)')
    ax2.set_title('Función de Transición')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(-0.1, 1.1)
    
    # 3) Errores relativos por bandas
    ax3 = axes[1, 0]
    if 'bands' in error_metrics and error_metrics['bands']:
        band_names = []
        medians = []
        p95s = []
        
        for band_name, metrics in error_metrics['bands'].items():
            parts = band_name.split('_')
            if len(parts) >= 4:
                x_min, x_max = parts[2], parts[3]
                if x_max == 'inf':
                    x_max = '∞'
                band_names.append(f'[{x_min},{x_max})')
                medians.append(metrics['median'] * 100)
                p95s.append(metrics['p95'] * 100)
        
        if band_names:
            x_pos = np.arange(len(band_names))
            width = 0.35
            ax3.bar(x_pos - width/2, medians, width, label='Mediana', alpha=0.7)
            ax3.bar(x_pos + width/2, p95s, width, label='P95', alpha=0.7)
            ax3.set_xlabel('Bandas de x')
            ax3.set_ylabel('Error Relativo (%)')
            ax3.set_title('Errores por Bandas')
            ax3.set_xticks(x_pos)
            ax3.set_xticklabels(band_names, rotation=45)
            ax3.legend()
            ax3.grid(True, alpha=0.3)
            
            # Líneas de referencia Spec+
            ax3.axhline(y=0.10, color='green', linestyle='--', alpha=0.8, label='Spec+ Mediana')
            ax3.axhline(y=0.30, color='red', linestyle='--', alpha=0.8, label='Spec+ P95')
    
    # 4) Métricas clave
    ax4 = axes[1, 1]
    ax4.axis('off')
    
    # Texto de métricas
    metrics_text = []
    if 'global' in error_metrics and error_metrics['global']:
        gm = error_metrics['global']
        metrics_text.extend([
            f"Mediana Global: {gm.get('median_abs', 0)*100:.3f}%",
            f"P95 Global: {gm.get('p95_abs', 0)*100:.3f}%",
            f"E[signo]: {gm.get('mean_sign', 0):.3f}",
            f"Muestras: {gm.get('samples', 0)}"
        ])
    
    if k_metrics:
        metrics_text.extend([
            "",
            f"k mediano: {k_metrics.get('k_median', np.nan):.6f}",
            f"k promedio: {k_metrics.get('k_mean', np.nan):.6f} ± {k_metrics.get('k_std', np.nan):.6f}",
            f"k en objetivo: {'✓' if k_metrics.get('k_in_target', False) else '✗'}",
            f"Muestras k: {k_metrics.get('k_samples', 0)}"
        ])
    
    # Criterios Spec+
    if 'global' in error_metrics and error_metrics['global']:
        gm = error_metrics['global']
        spec_checks = [
            "",
            "=== Spec+ Status ===",
            f"Mediana ≤ 0.10%: {'✓' if gm.get('median_abs', 1)*100 <= 0.10 else '✗'}",
            f"P95 ≤ 0.30%: {'✓' if gm.get('p95_abs', 1)*100 <= 0.30 else '✗'}",
            f"|E[signo]| ≤ 0.10: {'✓' if abs(gm.get('mean_sign', 1)) <= 0.10 else '✗'}",
            f"k ∈ [0.995,1.005]: {'✓' if k_metrics.get('k_in_target', False) else '✗'}"
        ]
        metrics_text.extend(spec_checks)
    
    ax4.text(0.05, 0.95, '\n'.join(metrics_text), transform=ax4.transAxes, 
             fontsize=10, verticalalignment='top', fontfamily='monospace')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Gráfico diagnóstico guardado: {output_path}")

def generate_hybrid_outputs(x, psi_hybrid, lambda_x, psi_fejer, psi_jackson, 
                           error_metrics, k_metrics, transition_params, 
                           acceptance_check, baseline_file):
    """Generar todos los artefactos de salida"""
    outputs = {}
    
    # 1) CSV con datos híbridos
    csv_path = WORKSPACE / f"psi_spec_hybrid_{TIMESTAMP}.csv"
    df_output = pd.DataFrame({
        'x': x,
        'psi_hybrid': psi_hybrid,
        'lambda_transition': lambda_x,
        'psi_fejer_component': psi_fejer,
        'psi_jackson_component': psi_jackson
    })
    df_output.to_csv(csv_path, index=False)
    outputs['csv_file'] = csv_path.name
    
    # 2) Perfil de transición
    profile_path = WORKSPACE / f"hybrid_profile_{TIMESTAMP}.json"
    profile_data = {
        'transition_type': transition_params.get('type', 'unknown'),
        'transition_parameters': {k: v for k, v in transition_params.items() if k != 'type'},
        'acceptance_check': {
            'passed': bool(acceptance_check[0]),
            'max_difference_pct': float(acceptance_check[1] * 100),
            'threshold_pct': 0.15
        },
        'lambda_statistics': {
            'min': float(np.min(lambda_x)),
            'max': float(np.max(lambda_x)),
            'transition_start_x': float(x[np.argmax(lambda_x > 0.01)]) if np.any(lambda_x > 0.01) else None,
            'transition_end_x': float(x[np.argmax(lambda_x > 0.99)]) if np.any(lambda_x > 0.99) else None
        }
    }
    
    with open(profile_path, 'w', encoding='utf-8') as f:
        json.dump(profile_data, f, indent=2)
    outputs['profile_file'] = profile_path.name
    
    # 3) Resumen de comparación
    summary_path = WORKSPACE / f"compare_summary_hybrid_{TIMESTAMP}.json"
    summary_data = {
        'timestamp': TIMESTAMP,
        'baseline_file': baseline_file,
        'hybrid_implementation': {
            'transition_type': transition_params.get('type', 'unknown'),
            'parameters': transition_params
        },
        'k_factor_analysis': k_metrics,
        'error_metrics': error_metrics,
        'acceptance_criteria': {
            'high_x_difference_check': {
                'passed': bool(acceptance_check[0]),
                'max_diff_pct': float(acceptance_check[1] * 100),
                'threshold_pct': 0.15
            }
        },
        'spec_plus_evaluation': {
            'criteria': {
                'median_le_010pct': bool(error_metrics.get('global', {}).get('median_abs', 1) * 100 <= 0.10),
                'p95_le_030pct': bool(error_metrics.get('global', {}).get('p95_abs', 1) * 100 <= 0.30),
                'mean_sign_le_010': bool(abs(error_metrics.get('global', {}).get('mean_sign', 1)) <= 0.10),
                'k_in_target': bool(k_metrics.get('k_in_target', False))
            }
        }
    }
    
    # Evaluar Spec+ global
    spec_criteria = summary_data['spec_plus_evaluation']['criteria']
    spec_passed = sum(spec_criteria.values())
    summary_data['spec_plus_evaluation']['passed_criteria'] = int(spec_passed)
    summary_data['spec_plus_evaluation']['total_criteria'] = int(len(spec_criteria))
    summary_data['spec_plus_evaluation']['spec_plus_achieved'] = bool(spec_passed == len(spec_criteria))
    
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary_data, f, indent=2)
    outputs['summary_file'] = summary_path.name
    
    # 4) Provenance
    provenance_path = WORKSPACE / f"provenance_hybrid_{TIMESTAMP}.json"
    
    # Calcular checksums
    csv_md5 = hashlib.md5(open(csv_path, 'rb').read()).hexdigest()
    
    provenance_data = {
        'timestamp': TIMESTAMP,
        'plan': 'E_hybrid_lowx',
        'description': 'Kernel híbrido Fejér→Jackson para reducir P95 en x<200',
        'inputs': {
            'baseline_file': baseline_file,
            'config_file': 'config_operativa.json',
            'reference_file': 'psi_reference_real.csv'
        },
        'outputs': {
            'csv_file': {'name': outputs['csv_file'], 'md5': csv_md5},
            'profile_file': outputs['profile_file'],
            'summary_file': outputs['summary_file']
        },
        'parameters': transition_params,
        'results_summary': {
            'k_median': float(k_metrics.get('k_median', np.nan)),
            'acceptance_passed': bool(acceptance_check[0]),
            'spec_plus_achieved': bool(summary_data['spec_plus_evaluation']['spec_plus_achieved'])
        }
    }
    
    with open(provenance_path, 'w', encoding='utf-8') as f:
        json.dump(provenance_data, f, indent=2)
    outputs['provenance_file'] = provenance_path.name
    
    return outputs

def main():
    """Función principal del Plan E"""
    print("=" * 60)
    print("PLAN E: KERNEL HÍBRIDO LOW-X (FEJÉR→JACKSON)")
    print("=" * 60)
    
    try:
        # 1) Cargar configuración y datos
        print("\n1) Cargando configuración y datos base...")
        config = load_config()
        psi_data, psi_ref, baseline_file = load_baseline_data()
        
        # Extraer parámetros
        Tc = config['Tc_ref']
        
        # Verificar columnas disponibles
        psi_col = None
        for col in ['psi_theoretically_correct', 'psi_spec_dc', 'psi_hybrid', 'psi_x']:
            if col in psi_data.columns:
                psi_col = col
                break
        
        if psi_col is None:
            raise ValueError(f"No se encontró columna ψ válida en {baseline_file}. Columnas disponibles: {list(psi_data.columns)}")
        
        print(f"✓ Usando columna: {psi_col}")
        print(f"✓ Datos cargados: {len(psi_data)} puntos, Tc={Tc:.6f}")
        
        # Verificar que tenemos datos válidos
        if len(psi_data) == 0:
            raise ValueError("No hay datos en el archivo de línea base")
        
        # 2) Cargar catálogo de ceros
        zeros_path = WORKSPACE / "data" / "zeros_ref.csv"
        if not zeros_path.exists():
            raise FileNotFoundError(f"Catálogo de ceros no encontrado: {zeros_path}")
        
        zeros_df = pd.read_csv(zeros_path)
        gamma_list = zeros_df['gamma'].values
        print(f"✓ Catálogo de ceros: {len(gamma_list)} valores")
        
        # 3) Configurar transición (probar ambas opciones)
        transition_configs = [
            {'type': 'logistic', 'x0': 120, 'w': 25},
            {'type': 'hermite', 'x_start': 80, 'x_end': 180}
        ]
        
        best_config = None
        best_acceptance = (False, 1.0)
        best_results = None
        
        for trans_config in transition_configs:
            print(f"\n2) Probando transición {trans_config['type']}...")
            
            # Computar híbrido
            x = psi_data['x'].values
            psi_hybrid, lambda_x, psi_fejer, psi_jackson = compute_hybrid_psi(
                x, gamma_list, Tc, 
                transition_type=trans_config['type'],
                **{k: v for k, v in trans_config.items() if k != 'type'}
            )
            
            # Validar aceptación
            acceptance = validate_hybrid_acceptance(psi_hybrid, psi_fejer, x)
            print(f"✓ Aceptación: {'PASS' if acceptance[0] else 'FAIL'} (max diff: {acceptance[1]*100:.3f}%)")
            
            # Si pasa aceptación, evaluar métricas
            if acceptance[0] or acceptance[1] < best_acceptance[1]:
                k_median, k_metrics = estimate_k_factor_hybrid(psi_hybrid, psi_ref, x)
                error_metrics = compute_error_metrics(psi_hybrid, psi_ref, x)
                
                print(f"✓ k estimado: {k_median:.6f} ({'✓' if k_metrics.get('k_in_target', False) else '✗'})")
                
                if 'global' in error_metrics and error_metrics['global']:
                    gm = error_metrics['global']
                    print(f"✓ Mediana: {gm.get('median_abs', 0)*100:.3f}%, P95: {gm.get('p95_abs', 0)*100:.3f}%")
                
                # Actualizar mejor configuración
                if acceptance[0] and (best_config is None or acceptance[1] < best_acceptance[1]):
                    best_config = trans_config
                    best_acceptance = acceptance
                    best_results = {
                        'psi_hybrid': psi_hybrid,
                        'lambda_x': lambda_x,
                        'psi_fejer': psi_fejer,
                        'psi_jackson': psi_jackson,
                        'k_metrics': k_metrics,
                        'error_metrics': error_metrics
                    }
        
        # 4) Usar mejor configuración o fallback
        if best_config is None:
            print("\n⚠️  Ninguna configuración pasó aceptación, usando logística como fallback")
            best_config = transition_configs[0]
            
            x = psi_data['x'].values
            psi_hybrid, lambda_x, psi_fejer, psi_jackson = compute_hybrid_psi(
                x, gamma_list, Tc, 
                transition_type=best_config['type'],
                **{k: v for k, v in best_config.items() if k != 'type'}
            )
            
            best_acceptance = validate_hybrid_acceptance(psi_hybrid, psi_fejer, x)
            k_median, k_metrics = estimate_k_factor_hybrid(psi_hybrid, psi_ref, x)
            error_metrics = compute_error_metrics(psi_hybrid, psi_ref, x)
            
            best_results = {
                'psi_hybrid': psi_hybrid,
                'lambda_x': lambda_x,
                'psi_fejer': psi_fejer,
                'psi_jackson': psi_jackson,
                'k_metrics': k_metrics,
                'error_metrics': error_metrics
            }
        
        print(f"\n3) Configuración final: {best_config['type']}")
        print(f"✓ Aceptación: {'PASS' if best_acceptance[0] else 'FAIL'} (max diff: {best_acceptance[1]*100:.3f}%)")
        
        # 5) Generar outputs
        print("\n4) Generando artefactos de salida...")
        
        # Gráfico diagnóstico
        plot_path = WORKSPACE / f"compare_lowx_hybrid_{TIMESTAMP}.png"
        create_hybrid_diagnostic_plot(
            x, best_results['psi_hybrid'], best_results['psi_fejer'], 
            best_results['psi_jackson'], best_results['lambda_x'],
            psi_ref, best_results['error_metrics'], best_results['k_metrics'],
            plot_path
        )
        
        # Otros artefactos
        outputs = generate_hybrid_outputs(
            x, best_results['psi_hybrid'], best_results['lambda_x'],
            best_results['psi_fejer'], best_results['psi_jackson'],
            best_results['error_metrics'], best_results['k_metrics'],
            best_config, best_acceptance, baseline_file
        )
        
        # 6) Resumen final
        print("\n" + "="*60)
        print("RESUMEN PLAN E - KERNEL HÍBRIDO LOW-X")
        print("="*60)
        
        print(f"\n📁 Artefactos generados:")
        print(f"   • CSV: {outputs['csv_file']}")
        print(f"   • Perfil: {outputs['profile_file']}")
        print(f"   • Resumen: {outputs['summary_file']}")
        print(f"   • Gráfico: {plot_path.name}")
        print(f"   • Provenance: {outputs['provenance_file']}")
        
        print(f"\n📊 Métricas clave:")
        km = best_results['k_metrics']
        print(f"   • k mediano: {km.get('k_median', np.nan):.6f} ({'✓' if km.get('k_in_target', False) else '✗'})")
        
        if 'global' in best_results['error_metrics'] and best_results['error_metrics']['global']:
            gm = best_results['error_metrics']['global']
            print(f"   • Mediana: {gm.get('median_abs', 0)*100:.3f}%")
            print(f"   • P95: {gm.get('p95_abs', 0)*100:.3f}%")
            print(f"   • E[signo]: {gm.get('mean_sign', 0):.3f}")
        
        print(f"\n🎯 Criterios de aceptación:")
        print(f"   • Diferencia x≥200: {'✓' if best_acceptance[0] else '✗'} ({best_acceptance[1]*100:.3f}% ≤ 0.15%)")
        
        # Evaluar Spec+
        if 'global' in best_results['error_metrics'] and best_results['error_metrics']['global']:
            gm = best_results['error_metrics']['global']
            spec_checks = [
                ('Mediana ≤ 0.10%', gm.get('median_abs', 1)*100 <= 0.10),
                ('P95 ≤ 0.30%', gm.get('p95_abs', 1)*100 <= 0.30),
                ('|E[signo]| ≤ 0.10', abs(gm.get('mean_sign', 1)) <= 0.10),
                ('k ∈ [0.995,1.005]', km.get('k_in_target', False))
            ]
            
            print(f"\n🏆 Evaluación Spec+:")
            passed = 0
            for desc, check in spec_checks:
                status = '✓' if check else '✗'
                print(f"   • {desc}: {status}")
                if check:
                    passed += 1
            
            print(f"\n📈 Resultado: {passed}/{len(spec_checks)} criterios cumplidos")
            if passed == len(spec_checks):
                print("🎉 ¡SPEC+ LOGRADO!")
            elif passed >= len(spec_checks) // 2:
                print("⚡ Progreso significativo hacia Spec+")
            else:
                print("📋 Requiere más optimización")
        
        print(f"\n✅ Plan E completado exitosamente")
        print(f"📂 Próximo paso: revisar {outputs['summary_file']} y proceder con BW adaptativo")
        
    except Exception as e:
        print(f"\n❌ Error en Plan E: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    return True

if __name__ == "__main__":
    success = main()
    if not success:
        exit(1)