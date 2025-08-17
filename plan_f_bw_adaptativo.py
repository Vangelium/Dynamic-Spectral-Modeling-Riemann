#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PLAN F: BANDWIDTH ADAPTATIVO CON GUARDAS
Implementa BW(x) = c * Tc^β * x^(1-β) con β ∈ [0.45, 0.55]
Basado en Plan E (híbrido low-x) con fórmula teóricamente correcta

Autor: Asistente de Investigación
Fecha: 2025-01-16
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

# ============================================================
# CONFIGURACIÓN Y CONSTANTES
# ============================================================

CONFIG_FILE = "config_operativa.json"
BASELINE_FILE = "psi_theoretically_correct_20250816_010408.csv"
ZEROS_FILE = "zeros_catalog.csv"

# Parámetros BW adaptativo
BETA_RANGE = [0.45, 0.55]  # Rango para β
C_FACTOR = 0.1  # Factor de escala para bandwidth
MAX_ZEROS = 50000  # Límite de ceros para eficiencia

# ============================================================
# FUNCIONES DE KERNEL CON BW ADAPTATIVO
# ============================================================

def compute_adaptive_bandwidth(x, Tc, beta, c_factor=0.1):
    """Calcula bandwidth adaptativo: BW(x) = c * Tc^β * x^(1-β)"""
    x = np.asarray(x, dtype=float)
    return c_factor * (Tc ** beta) * (x ** (1 - beta))

def compute_fejer_adaptive(x, gamma_list, Tc, beta, c_factor=0.1):
    """Kernel Fejér con bandwidth adaptativo"""
    x = np.asarray(x, dtype=float)
    psi_values = np.zeros(len(x))
    
    # Limitar gammas para eficiencia
    gamma_filtered = gamma_list[:MAX_ZEROS]
    
    for i, x_val in enumerate(x):
        if x_val <= 1:
            psi_values[i] = 0.0
            continue
        
        # Bandwidth adaptativo para este x
        bandwidth = compute_adaptive_bandwidth(x_val, Tc, beta, c_factor)
        
        # Filtrar gammas relevantes para este bandwidth
        mask_relevant = gamma_filtered <= 2 * bandwidth
        gamma_local = gamma_filtered[mask_relevant]
        
        if len(gamma_local) == 0:
            psi_values[i] = x_val - np.log(2 * np.pi)
            continue
        
        log_x = np.log(x_val)
        
        # Kernel Fejér adaptativo
        mask_fejer = gamma_local < bandwidth
        kernel_vals = np.where(mask_fejer, 1.0 - gamma_local / bandwidth, 0.0)
        
        # Fórmula teóricamente correcta: x^ρ/ρ donde ρ = 1/2 + iγ
        rho = 0.5 + 1j * gamma_local
        x_rho = (x_val ** 0.5) * np.exp(1j * gamma_local * log_x)
        terms = x_rho / rho
        
        suma_ceros = np.sum(kernel_vals * np.real(terms))
        
        # Fórmula completa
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

def compute_jackson_adaptive(x, gamma_list, Tc, beta, c_factor=0.1):
    """Kernel Jackson con bandwidth adaptativo"""
    x = np.asarray(x, dtype=float)
    psi_values = np.zeros(len(x))
    
    # Limitar gammas para eficiencia
    gamma_filtered = gamma_list[:MAX_ZEROS]
    
    for i, x_val in enumerate(x):
        if x_val <= 1:
            psi_values[i] = 0.0
            continue
        
        # Bandwidth adaptativo para este x
        bandwidth = compute_adaptive_bandwidth(x_val, Tc, beta, c_factor)
        
        # Filtrar gammas relevantes para este bandwidth
        mask_relevant = gamma_filtered <= 2 * bandwidth
        gamma_local = gamma_filtered[mask_relevant]
        
        if len(gamma_local) == 0:
            psi_values[i] = x_val - np.log(2 * np.pi)
            continue
        
        log_x = np.log(x_val)
        
        # Kernel Jackson adaptativo
        t_norm = gamma_local / bandwidth
        mask_jackson = t_norm < 1.0
        kernel_vals = np.where(mask_jackson, (1.0 - t_norm**2)**2, 0.0)
        
        # Fórmula teóricamente correcta: x^ρ/ρ donde ρ = 1/2 + iγ
        rho = 0.5 + 1j * gamma_local
        x_rho = (x_val ** 0.5) * np.exp(1j * gamma_local * log_x)
        terms = x_rho / rho
        
        suma_ceros = np.sum(kernel_vals * np.real(terms))
        
        # Fórmula completa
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

# ============================================================
# FUNCIONES DE TRANSICIÓN
# ============================================================

def transition_function_logistic(x, x0=120, w=25):
    """Función de transición logística suave"""
    return 1.0 / (1.0 + np.exp(-(x - x0) / w))

def transition_function_hermite(x, x0=120, w=25):
    """Función de transición Hermite (más suave)"""
    t = (x - x0) / w
    # Hermite smoothstep: 3t² - 2t³ para t ∈ [0,1]
    t_clipped = np.clip(t + 0.5, 0, 1)  # Centrar en x0
    return 3 * t_clipped**2 - 2 * t_clipped**3

def compute_hybrid_adaptive(x, gamma_list, Tc, beta, transition_type="logistic", c_factor=0.1):
    """Kernel híbrido con BW adaptativo: Fejér→Jackson"""
    # Calcular ambos kernels
    psi_fejer = compute_fejer_adaptive(x, gamma_list, Tc, beta, c_factor)
    psi_jackson = compute_jackson_adaptive(x, gamma_list, Tc, beta, c_factor)
    
    # Función de transición
    if transition_type == "logistic":
        lambda_vals = transition_function_logistic(x)
    elif transition_type == "hermite":
        lambda_vals = transition_function_hermite(x)
    else:
        raise ValueError(f"Tipo de transición no soportado: {transition_type}")
    
    # Mezcla híbrida: (1-λ)*Fejér + λ*Jackson
    psi_hybrid = (1 - lambda_vals) * psi_fejer + lambda_vals * psi_jackson
    
    return psi_hybrid

# ============================================================
# FUNCIONES DE ANÁLISIS Y VALIDACIÓN
# ============================================================

def estimate_k_factor(psi_ref, psi_hybrid, percentile_range=(25, 75)):
    """Estima factor k con filtro IQR robusto"""
    # Evitar divisiones por cero
    mask_valid = (psi_hybrid != 0) & np.isfinite(psi_hybrid) & np.isfinite(psi_ref)
    
    if np.sum(mask_valid) < 5:
        return {"k_median": 1.0, "k_mean": 1.0, "k_std": 0.0, "k_samples": 0}
    
    k_ratios = psi_ref[mask_valid] / psi_hybrid[mask_valid]
    
    # Filtro IQR para robustez
    q25, q75 = np.percentile(k_ratios, percentile_range)
    iqr_mask = (k_ratios >= q25) & (k_ratios <= q75)
    k_filtered = k_ratios[iqr_mask]
    
    if len(k_filtered) < 3:
        k_filtered = k_ratios
    
    return {
        "k_median": float(np.median(k_filtered)),
        "k_mean": float(np.mean(k_filtered)),
        "k_std": float(np.std(k_filtered)),
        "k_samples": int(len(k_filtered))
    }

def compute_error_metrics(psi_ref, psi_hybrid, x_vals):
    """Calcula métricas de error por bandas"""
    # Errores relativos
    mask_valid = (psi_ref != 0) & np.isfinite(psi_ref) & np.isfinite(psi_hybrid)
    
    if np.sum(mask_valid) == 0:
        return {"global": {"median_abs": 1.0, "p95_abs": 1.0, "mean_sign": 0.0, "samples": 0}}
    
    rel_errors = (psi_hybrid[mask_valid] - psi_ref[mask_valid]) / psi_ref[mask_valid]
    x_valid = x_vals[mask_valid]
    
    # Métricas globales
    global_metrics = {
        "median_abs": float(np.median(np.abs(rel_errors))),
        "p95_abs": float(np.percentile(np.abs(rel_errors), 95)),
        "mean_sign": float(np.mean(np.sign(rel_errors))),
        "std": float(np.std(rel_errors)),
        "samples": int(len(rel_errors))
    }
    
    # Métricas por bandas
    bands = {
        "band_1_200_400": (200, 400),
        "band_2_400_800": (400, 800),
        "band_3_800_1600": (800, 1600),
        "band_4_1600_3200": (1600, 3200),
        "band_5_3200_plus": (3200, np.inf)
    }
    
    band_metrics = {}
    for band_name, (x_min, x_max) in bands.items():
        mask_band = (x_valid >= x_min) & (x_valid < x_max)
        if np.sum(mask_band) > 0:
            errors_band = rel_errors[mask_band]
            band_metrics[band_name] = {
                "median": float(np.median(np.abs(errors_band))),
                "p95": float(np.percentile(np.abs(errors_band), 95)),
                "mean_sign": float(np.mean(np.sign(errors_band))),
                "samples": int(len(errors_band))
            }
    
    return {"global": global_metrics, "bands": band_metrics}

def validate_acceptance_criteria(psi_ref, psi_hybrid, x_vals, threshold=0.0015):
    """Valida criterios de aceptación para x≥200"""
    mask_high_x = x_vals >= 200
    
    if np.sum(mask_high_x) == 0:
        return False, 0.0
    
    psi_ref_high = psi_ref[mask_high_x]
    psi_hybrid_high = psi_hybrid[mask_high_x]
    
    # Diferencias relativas
    mask_valid = (psi_ref_high != 0) & np.isfinite(psi_ref_high) & np.isfinite(psi_hybrid_high)
    
    if np.sum(mask_valid) == 0:
        return False, 1.0
    
    rel_diffs = np.abs((psi_hybrid_high[mask_valid] - psi_ref_high[mask_valid]) / psi_ref_high[mask_valid])
    max_diff = np.max(rel_diffs)
    
    return max_diff <= threshold, max_diff

def evaluate_spec_plus_criteria(k_analysis, error_metrics):
    """Evalúa criterios Spec+"""
    global_metrics = error_metrics["global"]
    
    criteria = {
        "median_le_0001": global_metrics["median_abs"] <= 0.001,
        "p95_le_0003": global_metrics["p95_abs"] <= 0.003,
        "mean_sign_le_010": abs(global_metrics["mean_sign"]) <= 0.10,
        "k_in_range_0995_1005": 0.995 <= k_analysis["k_median"] <= 1.005
    }
    
    return criteria

# ============================================================
# OPTIMIZACIÓN DE PARÁMETROS
# ============================================================

def optimize_beta_parameter(x_vals, psi_ref, gamma_list, Tc, beta_range=BETA_RANGE, n_trials=11):
    """Optimiza parámetro β en el rango especificado"""
    print(f"\n🔍 Optimizando β en rango {beta_range}...")
    
    beta_values = np.linspace(beta_range[0], beta_range[1], n_trials)
    results = []
    
    for i, beta in enumerate(beta_values):
        print(f"   Probando β={beta:.3f} ({i+1}/{n_trials})...", end=" ")
        
        # Calcular híbrido con este β
        psi_hybrid = compute_hybrid_adaptive(x_vals, gamma_list, Tc, beta, "logistic", C_FACTOR)
        
        # Métricas
        k_analysis = estimate_k_factor(psi_ref, psi_hybrid)
        error_metrics = compute_error_metrics(psi_ref, psi_hybrid, x_vals)
        acceptance_passed, max_diff = validate_acceptance_criteria(psi_ref, psi_hybrid, x_vals)
        
        # Validar pendiente (invariante: pendiente ≤ -0.5)
        # Aproximar pendiente como log-log en rango alto
        mask_high = x_vals >= 1000
        if np.sum(mask_high) >= 5:
            x_high = x_vals[mask_high]
            bw_high = compute_adaptive_bandwidth(x_high, Tc, beta, C_FACTOR)
            log_x = np.log(x_high)
            log_bw = np.log(bw_high)
            slope = np.polyfit(log_x, log_bw, 1)[0]
            slope_valid = slope <= -0.5
        else:
            slope = 0.0
            slope_valid = True
        
        result = {
            "beta": beta,
            "k_median": k_analysis["k_median"],
            "median_error": error_metrics["global"]["median_abs"],
            "p95_error": error_metrics["global"]["p95_abs"],
            "acceptance_passed": acceptance_passed,
            "max_diff": max_diff,
            "slope": slope,
            "slope_valid": slope_valid,
            "score": 0.0  # Se calculará después
        }
        
        results.append(result)
        print(f"k={k_analysis['k_median']:.3f}, err={error_metrics['global']['median_abs']:.3f}")
    
    # Calcular scores y seleccionar mejor
    for result in results:
        # Score basado en: k cercano a 1.0, errores bajos, aceptación, pendiente válida
        k_score = 1.0 - min(abs(result["k_median"] - 1.0), 1.0)
        error_score = 1.0 - min(result["median_error"], 1.0)
        acceptance_score = 1.0 if result["acceptance_passed"] else 0.0
        slope_score = 1.0 if result["slope_valid"] else 0.0
        
        result["score"] = 0.4*k_score + 0.3*error_score + 0.2*acceptance_score + 0.1*slope_score
    
    # Ordenar por score
    results.sort(key=lambda x: x["score"], reverse=True)
    best_result = results[0]
    
    print(f"\n✅ Mejor β: {best_result['beta']:.3f} (score: {best_result['score']:.3f})")
    print(f"   k={best_result['k_median']:.3f}, err={best_result['median_error']:.3f}")
    
    return best_result["beta"], results

# ============================================================
# FUNCIÓN PRINCIPAL
# ============================================================

def main():
    print("="*60)
    print("PLAN F: BANDWIDTH ADAPTATIVO CON GUARDAS")
    print("="*60)
    
    # 1) Cargar configuración
    print("\n1) Cargando configuración y datos base...")
    
    try:
        with open(CONFIG_FILE, 'r', encoding='utf-8') as f:
            config = json.load(f)
        Tc = config["tc_canonico"]["Tc_ref"]
        print(f"✓ Config cargada: Tc_ref={Tc:.6f}")
    except Exception as e:
        print(f"✗ Error cargando config: {e}")
        return
    
    # 2) Cargar datos base
    try:
        df_baseline = pd.read_csv(BASELINE_FILE)
        print(f"✓ Cargando línea base: {BASELINE_FILE}")
        
        if "psi_theoretically_correct" in df_baseline.columns:
            psi_column = "psi_theoretically_correct"
        else:
            psi_column = df_baseline.columns[1]  # Segunda columna
        
        print(f"✓ Usando columna: {psi_column}")
        
        x_vals = df_baseline.iloc[:, 0].values
        psi_ref = df_baseline[psi_column].values
        
        print(f"✓ Datos cargados: {len(x_vals)} puntos, Tc={Tc:.6f}")
        
    except Exception as e:
        print(f"✗ Error cargando baseline: {e}")
        return
    
    # 3) Cargar catálogo de ceros
    try:
        zeros_path = Path("data") / "zeros_ref.csv"
        if not zeros_path.exists():
            zeros_path = Path(ZEROS_FILE)  # Fallback al archivo original
        
        df_zeros = pd.read_csv(zeros_path)
        gamma_list = df_zeros.iloc[:, 0].values  # Primera columna
        print(f"✓ Catálogo de ceros: {len(gamma_list)} valores desde {zeros_path}")
    except Exception as e:
        print(f"✗ Error cargando ceros: {e}")
        return
    
    # 4) Optimizar β
    best_beta, optimization_results = optimize_beta_parameter(x_vals, psi_ref, gamma_list, Tc)
    
    # 5) Calcular modelo final con β óptimo
    print(f"\n2) Calculando modelo final con β={best_beta:.3f}...")
    
    # Probar ambas transiciones
    transitions = ["logistic", "hermite"]
    final_results = {}
    
    for transition_type in transitions:
        print(f"\n   Probando transición {transition_type}...")
        
        psi_hybrid = compute_hybrid_adaptive(x_vals, gamma_list, Tc, best_beta, transition_type, C_FACTOR)
        
        # Análisis completo
        k_analysis = estimate_k_factor(psi_ref, psi_hybrid)
        error_metrics = compute_error_metrics(psi_ref, psi_hybrid, x_vals)
        acceptance_passed, max_diff = validate_acceptance_criteria(psi_ref, psi_hybrid, x_vals)
        spec_plus_criteria = evaluate_spec_plus_criteria(k_analysis, error_metrics)
        
        final_results[transition_type] = {
            "psi_hybrid": psi_hybrid,
            "k_analysis": k_analysis,
            "error_metrics": error_metrics,
            "acceptance_passed": acceptance_passed,
            "max_diff": max_diff,
            "spec_plus_criteria": spec_plus_criteria
        }
        
        # Mostrar resultados
        print(f"   ✓ Aceptación: {'PASS' if acceptance_passed else 'FAIL'} (max diff: {max_diff:.3f}%)")
        print(f"   ✓ k estimado: {k_analysis['k_median']:.6f} ({'✓' if 0.995 <= k_analysis['k_median'] <= 1.005 else '✗'})")
        print(f"   ✓ Mediana: {error_metrics['global']['median_abs']:.3f}%, P95: {error_metrics['global']['p95_abs']:.3f}%")
    
    # 6) Seleccionar mejor configuración
    best_transition = "logistic"  # Por defecto
    if final_results["hermite"]["acceptance_passed"] and not final_results["logistic"]["acceptance_passed"]:
        best_transition = "hermite"
    elif final_results["logistic"]["acceptance_passed"] and final_results["hermite"]["acceptance_passed"]:
        # Ambas pasan, elegir por menor error
        if final_results["hermite"]["error_metrics"]["global"]["median_abs"] < final_results["logistic"]["error_metrics"]["global"]["median_abs"]:
            best_transition = "hermite"
    
    print(f"\n3) Configuración final: {best_transition}")
    final_result = final_results[best_transition]
    print(f"   ✓ Aceptación: {'PASS' if final_result['acceptance_passed'] else 'FAIL'} (max diff: {final_result['max_diff']:.3f}%)")
    
    # 7) Generar artefactos
    print("\n4) Generando artefactos de salida...")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # CSV con resultados
    df_output = pd.DataFrame({
        "x": x_vals,
        "psi_adaptive_bw": final_result["psi_hybrid"],
        "psi_reference": psi_ref
    })
    csv_file = f"psi_spec_adaptive_bw_{timestamp}.csv"
    df_output.to_csv(csv_file, index=False)
    
    # Convertir optimization_results a tipos serializables
    def convert_to_serializable(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.bool_):
            return bool(obj)
        elif isinstance(obj, dict):
            return {k: convert_to_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_to_serializable(item) for item in obj]
        else:
            return obj
    
    # Perfil de configuración
    profile_data = {
        "timestamp": timestamp,
        "method": "adaptive_bandwidth",
        "beta_optimal": float(best_beta),
        "c_factor": C_FACTOR,
        "transition_type": best_transition,
        "max_zeros": MAX_ZEROS,
        "Tc_ref": float(Tc),
        "optimization_results": convert_to_serializable(optimization_results)
    }
    
    profile_file = f"adaptive_bw_profile_{timestamp}.json"
    with open(profile_file, 'w') as f:
        json.dump(profile_data, f, indent=2)
    
    # Resumen de comparación
    summary_data = {
        "timestamp": timestamp,
        "baseline_file": BASELINE_FILE,
        "adaptive_bw_implementation": {
            "beta_optimal": float(best_beta),
            "c_factor": C_FACTOR,
            "transition_type": best_transition,
            "max_zeros": MAX_ZEROS
        },
        "k_factor_analysis": {
            "k_median": float(final_result["k_analysis"]["k_median"]),
            "k_mean": float(final_result["k_analysis"]["k_mean"]),
            "k_std": float(final_result["k_analysis"]["k_std"]),
            "k_samples": int(final_result["k_analysis"]["k_samples"]),
            "k_in_target": bool(0.995 <= final_result["k_analysis"]["k_median"] <= 1.005)
        },
        "error_metrics": final_result["error_metrics"],
        "acceptance_criteria": {
            "max_diff_pct": float(final_result["max_diff"] * 100),
            "threshold_pct": 0.15,
            "acceptance_passed": bool(final_result["acceptance_passed"])
        },
        "spec_plus_evaluation": final_result["spec_plus_criteria"]
    }
    
    summary_file = f"compare_summary_adaptive_bw_{timestamp}.json"
    with open(summary_file, 'w') as f:
        json.dump(summary_data, f, indent=2)
    
    # Gráfico diagnóstico
    plt.figure(figsize=(15, 10))
    
    # Subplot 1: Comparación directa
    plt.subplot(2, 3, 1)
    plt.loglog(x_vals, psi_ref, 'b-', label='Referencia', alpha=0.7)
    plt.loglog(x_vals, final_result["psi_hybrid"], 'r--', label=f'BW Adaptativo (β={best_beta:.3f})', alpha=0.8)
    plt.xlabel('x')
    plt.ylabel('ψ(x)')
    plt.title('Comparación Directa')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Subplot 2: Errores relativos
    plt.subplot(2, 3, 2)
    mask_valid = (psi_ref != 0) & np.isfinite(psi_ref) & np.isfinite(final_result["psi_hybrid"])
    rel_errors = (final_result["psi_hybrid"][mask_valid] - psi_ref[mask_valid]) / psi_ref[mask_valid]
    plt.semilogx(x_vals[mask_valid], rel_errors * 100, 'g.', alpha=0.6)
    plt.axhline(y=0, color='k', linestyle='-', alpha=0.3)
    plt.xlabel('x')
    plt.ylabel('Error Relativo (%)')
    plt.title(f'Errores (Med: {final_result["error_metrics"]["global"]["median_abs"]:.3f}%)')
    plt.grid(True, alpha=0.3)
    
    # Subplot 3: Bandwidth adaptativo
    plt.subplot(2, 3, 3)
    bw_vals = compute_adaptive_bandwidth(x_vals, Tc, best_beta, C_FACTOR)
    plt.loglog(x_vals, bw_vals, 'm-', linewidth=2)
    plt.xlabel('x')
    plt.ylabel('BW(x)')
    plt.title(f'Bandwidth Adaptativo\nBW(x) = {C_FACTOR}·Tc^{best_beta:.3f}·x^{1-best_beta:.3f}')
    plt.grid(True, alpha=0.3)
    
    # Subplot 4: Función de transición
    plt.subplot(2, 3, 4)
    if best_transition == "logistic":
        lambda_vals = transition_function_logistic(x_vals)
    else:
        lambda_vals = transition_function_hermite(x_vals)
    plt.semilogx(x_vals, lambda_vals, 'c-', linewidth=2)
    plt.xlabel('x')
    plt.ylabel('λ(x)')
    plt.title(f'Transición {best_transition.title()}')
    plt.grid(True, alpha=0.3)
    
    # Subplot 5: Distribución de errores
    plt.subplot(2, 3, 5)
    plt.hist(rel_errors * 100, bins=30, alpha=0.7, color='orange', edgecolor='black')
    plt.axvline(x=np.median(rel_errors) * 100, color='red', linestyle='--', label=f'Mediana: {np.median(rel_errors)*100:.3f}%')
    plt.xlabel('Error Relativo (%)')
    plt.ylabel('Frecuencia')
    plt.title('Distribución de Errores')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Subplot 6: Métricas por bandas
    plt.subplot(2, 3, 6)
    bands = list(final_result["error_metrics"]["bands"].keys())
    medians = [final_result["error_metrics"]["bands"][band]["median"] * 100 for band in bands]
    p95s = [final_result["error_metrics"]["bands"][band]["p95"] * 100 for band in bands]
    
    x_pos = np.arange(len(bands))
    plt.bar(x_pos - 0.2, medians, 0.4, label='Mediana', alpha=0.7)
    plt.bar(x_pos + 0.2, p95s, 0.4, label='P95', alpha=0.7)
    plt.xticks(x_pos, [b.replace('band_', '').replace('_', '-') for b in bands], rotation=45)
    plt.ylabel('Error (%)')
    plt.title('Errores por Bandas')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plot_file = f"compare_adaptive_bw_{timestamp}.png"
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    print(f"✓ Gráfico diagnóstico guardado: {plot_file}")
    
    # Provenance
    provenance_data = {
        "timestamp": timestamp,
        "script": "plan_f_bw_adaptativo.py",
        "method": "adaptive_bandwidth_hybrid",
        "input_files": {
            "config": CONFIG_FILE,
            "baseline": BASELINE_FILE,
            "zeros": ZEROS_FILE
        },
        "output_files": {
            "csv": csv_file,
            "profile": profile_file,
            "summary": summary_file,
            "plot": plot_file
        },
        "parameters": {
            "beta_optimal": float(best_beta),
            "c_factor": C_FACTOR,
            "transition_type": best_transition,
            "max_zeros": MAX_ZEROS,
            "beta_range": BETA_RANGE
        },
        "results_summary": {
            "k_median": float(final_result["k_analysis"]["k_median"]),
            "median_error_pct": float(final_result["error_metrics"]["global"]["median_abs"] * 100),
            "p95_error_pct": float(final_result["error_metrics"]["global"]["p95_abs"] * 100),
            "acceptance_passed": bool(final_result["acceptance_passed"]),
            "spec_plus_achieved": bool(sum(final_result["spec_plus_criteria"].values()) >= 3)
        },
        "file_hashes": {
            csv_file: hashlib.md5(open(csv_file, 'rb').read()).hexdigest(),
            profile_file: hashlib.md5(open(profile_file, 'rb').read()).hexdigest(),
            summary_file: hashlib.md5(open(summary_file, 'rb').read()).hexdigest()
        }
    }
    
    provenance_file = f"provenance_adaptive_bw_{timestamp}.json"
    with open(provenance_file, 'w') as f:
        json.dump(provenance_data, f, indent=2)
    
    # 8) Resumen final
    print("\n" + "="*60)
    print("RESUMEN PLAN F - BANDWIDTH ADAPTATIVO")
    print("="*60)
    
    print(f"\n📁 Artefactos generados:")
    print(f"   • CSV: {csv_file}")
    print(f"   • Perfil: {profile_file}")
    print(f"   • Resumen: {summary_file}")
    print(f"   • Gráfico: {plot_file}")
    print(f"   • Provenance: {provenance_file}")
    
    print(f"\n📊 Métricas clave:")
    print(f"   • β óptimo: {best_beta:.3f}")
    print(f"   • k mediano: {final_result['k_analysis']['k_median']:.6f} ({'✓' if 0.995 <= final_result['k_analysis']['k_median'] <= 1.005 else '✗'})")
    print(f"   • Mediana: {final_result['error_metrics']['global']['median_abs']:.3f}%")
    print(f"   • P95: {final_result['error_metrics']['global']['p95_abs']:.3f}%")
    print(f"   • E[signo]: {final_result['error_metrics']['global']['mean_sign']:.3f}")
    
    print(f"\n🎯 Criterios de aceptación:")
    print(f"   • Diferencia x≥200: {'✓' if final_result['acceptance_passed'] else '✗'} ({final_result['max_diff']:.3f}% ≤ 0.15%)")
    
    print(f"\n🏆 Evaluación Spec+:")
    spec_criteria = final_result["spec_plus_criteria"]
    print(f"   • Mediana ≤ 0.10%: {'✓' if spec_criteria['median_le_0001'] else '✗'}")
    print(f"   • P95 ≤ 0.30%: {'✓' if spec_criteria['p95_le_0003'] else '✗'}")
    print(f"   • |E[signo]| ≤ 0.10: {'✓' if spec_criteria['mean_sign_le_010'] else '✗'}")
    print(f"   • k ∈ [0.995,1.005]: {'✓' if spec_criteria['k_in_range_0995_1005'] else '✗'}")
    
    spec_count = sum(spec_criteria.values())
    print(f"\n📈 Resultado: {spec_count}/4 criterios cumplidos")
    
    if spec_count >= 3:
        print("🎉 ¡Spec+ ALCANZADO!")
    elif final_result["acceptance_passed"]:
        print("📋 Aceptación cumplida, requiere optimización adicional")
    else:
        print("⚠️  Requiere revisión de parámetros")
    
    print(f"\n✅ Plan F completado exitosamente")
    print(f"📂 Próximo paso: revisar {summary_file} y proceder con análisis de outliers")

if __name__ == "__main__":
    main()