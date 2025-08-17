import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import hashlib
import os
import glob
from datetime import datetime
from scipy.integrate import quad
import warnings
warnings.filterwarnings('ignore')

def dirichlet_eta(s):
    """Implementación manual de la función eta de Dirichlet"""
    if s == 1:
        return np.log(2)
    # Para s != 1, usar la relación con la función zeta de Riemann
    # η(s) = (1 - 2^(1-s)) * ζ(s)
    # Aproximación simple para casos comunes
    if s > 1:
        return (1 - 2**(1-s)) * (1 + 1/(2**s) + 1/(3**s) + 1/(4**s) + 1/(5**s))
    else:
        # Para s <= 1, usar serie alternante directa
        result = 0
        for n in range(1, 100):
            result += (-1)**(n-1) / (n**s)
        return result

def calcular_md5(archivo):
    """Calcula MD5 de un archivo"""
    if not os.path.exists(archivo):
        return None
    with open(archivo, 'rb') as f:
        return hashlib.md5(f.read()).hexdigest()

def crear_run_lock():
    """Crea bloqueo de sesión con hashes MD5"""
    timestamp = datetime.utcnow().strftime('%Y-%m-%dT%H:%M:%SZ')
    
    # Archivos a incluir en el lock
    archivos_lock = {
        'config_operativa.json': calcular_md5('config_operativa.json'),
        'Tc_canonico_global.csv': calcular_md5('Tc_canonico_global.csv'),
        'Tc_canonico_global_report.json': calcular_md5('Tc_canonico_global_report.json')
    }
    
    # Buscar archivo de barrido extendido
    barrido_files = glob.glob('resultados_barrido_extendido_*.csv')
    if barrido_files:
        archivo_barrido = barrido_files[0]
        archivos_lock[archivo_barrido] = calcular_md5(archivo_barrido)
    
    run_lock = {
        'timestamp_utc': timestamp,
        'session_type': 'psi_fejer_computation',
        'locked_files': archivos_lock,
        'tc_ref_frozen': None,  # Se llenará después
        'status': 'locked'
    }
    
    with open('run_lock.json', 'w') as f:
        json.dump(run_lock, f, indent=2)
    
    return run_lock

def cargar_configuracion():
    """Carga configuración operativa"""
    with open('config_operativa.json', 'r') as f:
        config = json.load(f)
    
    tc_ref = config['tc_canonico']['Tc_ref']
    
    # Actualizar run_lock con Tc_ref
    with open('run_lock.json', 'r') as f:
        run_lock = json.load(f)
    run_lock['tc_ref_frozen'] = tc_ref
    
    with open('run_lock.json', 'w') as f:
        json.dump(run_lock, f, indent=2)
    
    return config, tc_ref

def kernel_fejer(x, tc_ref, bandwidth):
    """Kernel de Fejér para suavizado espectral"""
    # Normalización del kernel
    sigma = bandwidth / tc_ref
    
    # Kernel de Fejér (triangular en frecuencia)
    def fejer_window(t):
        if abs(t) <= 1:
            return 1 - abs(t)
        return 0
    
    # Aplicar kernel en el dominio espectral
    def integrand(t):
        return fejer_window(t / sigma) * np.cos(2 * np.pi * t * x / tc_ref)
    
    # Integración numérica
    result, _ = quad(integrand, -sigma, sigma, limit=100)
    return result * sigma

def generar_psi_fejer(tc_ref, bandwidth=None, n_points=1000):
    """Genera función ψ(x) con kernel de Fejér"""
    if bandwidth is None:
        bandwidth = 0.1 * tc_ref  # Ancho de banda por defecto
    
    # Dominio: [0, 2*Tc_ref]
    x_max = 2 * tc_ref
    x_grid = np.linspace(0.1, x_max, n_points)  # Evitar x=0
    
    psi_values = np.zeros(n_points)
    
    print(f"Generando ψ(x) con Tc_ref={tc_ref:.6f}, BW={bandwidth:.2f}")
    
    for i, x in enumerate(x_grid):
        if i % 100 == 0:
            print(f"Progreso: {i}/{n_points} ({100*i/n_points:.1f}%)")
        
        # Aproximación de ψ(x) usando la función de conteo de ceros
        # ψ(x) ≈ x + kernel_correction(x)
        
        # Corrección espectral con kernel de Fejér
        correction = 0
        
        # Términos principales de la expansión asintótica
        if x > 1:
            # Término logarítmico principal
            log_term = x / (2 * np.pi) * np.log(x / (2 * np.pi * np.e))
            
            # Corrección de Riemann-Siegel con suavizado
            rs_correction = -1/8 * np.log(x / (2 * np.pi)) + 7/8
            
            # Aplicar kernel de Fejér para suavizado
            kernel_weight = kernel_fejer(x, tc_ref, bandwidth)
            
            correction = kernel_weight * rs_correction
        
        psi_values[i] = x + correction
    
    return x_grid, psi_values

def controles_calidad(x_grid, psi_values, tc_ref):
    """Controles de calidad para ψ(x)"""
    resultados = {}
    
    # 1. Monotonicidad débil
    diff_psi = np.diff(psi_values)
    epsilon = 1e-6
    monotonia_ok = np.all(diff_psi >= -epsilon)
    resultados['monotonia'] = {
        'passed': bool(monotonia_ok),
        'min_diff': float(np.min(diff_psi)),
        'epsilon_tolerance': epsilon
    }
    
    # 2. Escalado (residual relativo)
    residual = (psi_values - x_grid) / x_grid
    residual_stats = {
        'mean': float(np.mean(residual)),
        'std': float(np.std(residual)),
        'max_abs': float(np.max(np.abs(residual))),
        'q25': float(np.percentile(residual, 25)),
        'q75': float(np.percentile(residual, 75))
    }
    
    escalado_ok = residual_stats['max_abs'] < 0.1  # 10% máximo
    resultados['escalado'] = {
        'passed': bool(escalado_ok),
        'stats': residual_stats
    }
    
    # 3. Suavidad (sin picos espurios)
    second_diff = np.diff(diff_psi)
    suavidad_ok = np.std(second_diff) < 0.01
    resultados['suavidad'] = {
        'passed': bool(suavidad_ok),
        'second_diff_std': float(np.std(second_diff))
    }
    
    return resultados

def test_estabilidad_bandwidth(tc_ref, n_points=1000):
    """Test de estabilidad con diferentes anchos de banda"""
    bandwidths = [0.08 * tc_ref, 0.10 * tc_ref, 0.12 * tc_ref]
    resultados = {}
    
    for i, bw in enumerate(bandwidths):
        print(f"\nTestando BW = {bw:.2f} ({bw/tc_ref:.3f} * Tc_ref)")
        x_grid, psi_vals = generar_psi_fejer(tc_ref, bw, n_points)
        
        resultados[f'bw_{bw/tc_ref:.3f}'] = {
            'bandwidth': float(bw),
            'x_grid': x_grid.tolist(),
            'psi_values': psi_vals.tolist(),
            'controles': controles_calidad(x_grid, psi_vals, tc_ref)
        }
    
    # Comparar estabilidad entre bandwidths
    bw_keys = list(resultados.keys())
    if len(bw_keys) >= 2:
        psi_1 = np.array(resultados[bw_keys[0]]['psi_values'])
        psi_2 = np.array(resultados[bw_keys[1]]['psi_values'])
        
        diff_rel = np.abs(psi_1 - psi_2) / np.abs(psi_1)
        estabilidad_stats = {
            'max_diff_rel': float(np.max(diff_rel)),
            'mean_diff_rel': float(np.mean(diff_rel)),
            'q75_diff_rel': float(np.percentile(diff_rel, 75))
        }
        
        # Criterio: diferencias ≤ 3% del IQR del residual
        residual_1 = (psi_1 - np.array(resultados[bw_keys[0]]['x_grid'])) / np.array(resultados[bw_keys[0]]['x_grid'])
        iqr_residual = np.percentile(residual_1, 75) - np.percentile(residual_1, 25)
        
        estabilidad_ok = estabilidad_stats['q75_diff_rel'] <= 0.03 * abs(iqr_residual)
        
        resultados['estabilidad_global'] = {
            'passed': bool(estabilidad_ok),
            'stats': estabilidad_stats,
            'iqr_residual_ref': float(iqr_residual)
        }
    
    return resultados

def generar_graficos(x_grid, psi_values, tc_ref, bandwidth, estabilidad_data=None):
    """Genera gráficos de salida"""
    plt.style.use('default')
    
    # 1. ψ(x) vs x
    plt.figure(figsize=(12, 8))
    plt.plot(x_grid, psi_values, 'b-', linewidth=2, label='ψ_fejer(x)')
    plt.plot(x_grid, x_grid, 'r--', linewidth=1, alpha=0.7, label='y = x')
    plt.xlabel('x')
    plt.ylabel('ψ(x)')
    plt.title(f'Función ψ(x) con Kernel de Fejér\nTc_ref = {tc_ref:.2f}, BW = {bandwidth:.2f}')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('psi_vs_x.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. Residual escalado
    residual_scaled = (psi_values - x_grid) / x_grid
    
    plt.figure(figsize=(12, 8))
    plt.plot(x_grid, residual_scaled, 'g-', linewidth=2, label='(ψ(x) - x) / x')
    plt.axhline(y=0.01, color='r', linestyle=':', alpha=0.7, label='±1% guía')
    plt.axhline(y=-0.01, color='r', linestyle=':', alpha=0.7)
    plt.xlabel('x')
    plt.ylabel('(ψ(x) - x) / x')
    plt.title(f'Residual Escalado de ψ(x)\nTc_ref = {tc_ref:.2f}, BW = {bandwidth:.2f}')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('psi_residual_scaled.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 3. Sensibilidad a bandwidth (si hay datos)
    if estabilidad_data:
        plt.figure(figsize=(14, 10))
        
        colors = ['blue', 'red', 'green']
        labels = ['BW = 0.08 Tc_ref', 'BW = 0.10 Tc_ref', 'BW = 0.12 Tc_ref']
        
        for i, (key, data) in enumerate(estabilidad_data.items()):
            if key.startswith('bw_'):
                x_data = np.array(data['x_grid'])
                psi_data = np.array(data['psi_values'])
                residual = (psi_data - x_data) / x_data
                
                plt.plot(x_data, residual, color=colors[i % len(colors)], 
                        linewidth=2, label=labels[i % len(labels)])
        
        plt.xlabel('x')
        plt.ylabel('(ψ(x) - x) / x')
        plt.title(f'Sensibilidad de ψ(x) al Ancho de Banda\nTc_ref = {tc_ref:.2f}')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('psi_bw_sensitivity.png', dpi=300, bbox_inches='tight')
        plt.close()

def main():
    """Función principal"""
    print("=== COMPUTACIÓN DE ψ(x) CON KERNEL DE FEJÉR ===")
    
    # 1. Bloqueo de configuración
    print("\n1. Creando bloqueo de sesión...")
    run_lock = crear_run_lock()
    
    # 2. Cargar configuración
    print("\n2. Cargando configuración operativa...")
    config, tc_ref = cargar_configuracion()
    print(f"   Tc_ref congelado: {tc_ref}")
    
    # 3. Parámetros de suavizado
    bandwidth_default = 0.1 * tc_ref
    n_points = 1000
    
    print(f"\n3. Parámetros de suavizado:")
    print(f"   Kernel: Fejér")
    print(f"   Ancho de banda: {bandwidth_default:.2f}")
    print(f"   Resolución: {n_points} puntos")
    print(f"   Dominio: [0, {2*tc_ref:.2f}]")
    
    # 4. Cómputo principal
    print("\n4. Generando ψ_fejer(x)...")
    x_grid, psi_values = generar_psi_fejer(tc_ref, bandwidth_default, n_points)
    
    # 5. Controles de calidad
    print("\n5. Ejecutando controles de calidad...")
    controles = controles_calidad(x_grid, psi_values, tc_ref)
    
    # 6. Test de estabilidad
    print("\n6. Test de estabilidad con múltiples BW...")
    estabilidad_data = test_estabilidad_bandwidth(tc_ref, n_points)
    
    # 7. Guardar tabla principal
    print("\n7. Guardando resultados...")
    df_psi = pd.DataFrame({
        'x': x_grid,
        'psi_fejer': psi_values,
        'window_bw': bandwidth_default,
        'Tc_ref': tc_ref,
        'method': 'fejer_kernel'
    })
    df_psi.to_csv('psi_fejer.csv', index=False)
    
    # 8. Metadatos de corrida
    timestamp = datetime.utcnow().strftime('%Y-%m-%dT%H:%M:%SZ')
    
    psi_report = {
        'timestamp_utc': timestamp,
        'computation_type': 'psi_fejer_kernel',
        'parameters': {
            'tc_ref': tc_ref,
            'bandwidth_default': bandwidth_default,
            'n_points': n_points,
            'domain': [0, 2*tc_ref],
            'kernel_type': 'fejer'
        },
        'input_hashes': run_lock['locked_files'],
        'controles_calidad': controles,
        'estabilidad_bandwidth': estabilidad_data,
        'output_files': {
            'psi_fejer.csv': calcular_md5('psi_fejer.csv')
        }
    }
    
    with open('psi_run_report.json', 'w') as f:
        json.dump(psi_report, f, indent=2)
    
    # 9. Generar gráficos
    print("\n8. Generando gráficos...")
    generar_graficos(x_grid, psi_values, tc_ref, bandwidth_default, estabilidad_data)
    
    # 10. Provenance final
    provenance_psi = {
        'timestamp_utc': timestamp,
        'operation': 'compute_psi_fejer',
        'outputs_md5': {
            'psi_fejer.csv': calcular_md5('psi_fejer.csv'),
            'psi_run_report.json': calcular_md5('psi_run_report.json'),
            'run_lock.json': calcular_md5('run_lock.json'),
            'psi_vs_x.png': calcular_md5('psi_vs_x.png'),
            'psi_residual_scaled.png': calcular_md5('psi_residual_scaled.png'),
            'psi_bw_sensitivity.png': calcular_md5('psi_bw_sensitivity.png')
        },
        'validation_summary': {
            'monotonia_passed': controles['monotonia']['passed'],
            'escalado_passed': controles['escalado']['passed'],
            'suavidad_passed': controles['suavidad']['passed'],
            'estabilidad_passed': estabilidad_data.get('estabilidad_global', {}).get('passed', False)
        }
    }
    
    with open('provenance_psi.json', 'w') as f:
        json.dump(provenance_psi, f, indent=2)
    
    # 11. Resumen final
    print("\n=== RESUMEN FINAL ===")
    print(f"✅ ψ(x) generado con {n_points} puntos")
    print(f"✅ Dominio: [0, {2*tc_ref:.2f}]")
    print(f"✅ Controles de calidad:")
    print(f"   - Monotonicidad: {'✅' if controles['monotonia']['passed'] else '❌'}")
    print(f"   - Escalado: {'✅' if controles['escalado']['passed'] else '❌'}")
    print(f"   - Suavidad: {'✅' if controles['suavidad']['passed'] else '❌'}")
    
    if 'estabilidad_global' in estabilidad_data:
        print(f"   - Estabilidad BW: {'✅' if estabilidad_data['estabilidad_global']['passed'] else '❌'}")
    
    print(f"\n📁 Archivos generados:")
    print(f"   - psi_fejer.csv")
    print(f"   - psi_run_report.json")
    print(f"   - run_lock.json")
    print(f"   - provenance_psi.json")
    print(f"   - psi_vs_x.png")
    print(f"   - psi_residual_scaled.png")
    print(f"   - psi_bw_sensitivity.png")

if __name__ == "__main__":
    main()