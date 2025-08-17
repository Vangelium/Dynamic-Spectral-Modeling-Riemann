#!/usr/bin/env python3
"""
Generador de archivos de referencia de ejemplo para testing
Crea pi_reference.csv y psi_reference.csv con datos sintéticos
basados en aproximaciones conocidas de π(x) y ψ(x)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def aproximacion_pi(x):
    """Aproximación de π(x) usando expansión asintótica"""
    # Para x grandes: π(x) ≈ x/ln(x) * (1 + 1/ln(x) + 2.51/ln²(x) + ...)
    
    result = np.zeros_like(x, dtype=float)
    mask = x >= 2
    
    if np.any(mask):
        x_valid = x[mask]
        ln_x = np.log(x_valid)
        
        # Aproximación asintótica mejorada
        term1 = x_valid / ln_x
        term2 = x_valid / (ln_x**2)
        term3 = 2.51 * x_valid / (ln_x**3)
        term4 = 5.15 * x_valid / (ln_x**4)
        
        result[mask] = term1 + term2 + term3 + term4
        
        # Ajuste empírico para mejorar precisión en el rango de interés
        correction = 1 - 0.08/ln_x + 0.02/(ln_x**2) - 0.005/(ln_x**3)
        result[mask] *= correction
    
    return result

def aproximacion_psi(x):
    """Aproximación de ψ(x) usando relación con π(x)"""
    # ψ(x) = Σ π(x^(1/k)) para k=1,2,3,...
    # Aproximación: ψ(x) ≈ π(x) + π(√x)/2 + π(∛x)/3 + ...
    
    result = np.zeros_like(x, dtype=float)
    mask = x >= 2
    
    if np.any(mask):
        x_valid = x[mask]
        
        # Término principal
        result[mask] = aproximacion_pi(x_valid)
        
        # Correcciones de potencias
        for k in range(2, 8):  # Hasta x^(1/7)
            x_root = x_valid**(1.0/k)
            mask_root = x_root >= 2
            if np.any(mask_root):
                correction = np.zeros_like(x_valid)
                correction[mask_root] = aproximacion_pi(x_root[mask_root]) / k
                result[mask] += correction
    
    return result

def generar_referencias_ejemplo(x_min=200, x_max=20000, n_puntos=1000):
    """Generar archivos de referencia de ejemplo"""
    print(f"Generando referencias de ejemplo en [{x_min}, {x_max}] con {n_puntos} puntos")
    
    # Malla logarítmica para mejor cobertura
    x_log = np.logspace(np.log10(x_min), np.log10(x_max), n_puntos)
    x_lin = np.linspace(x_min, x_max, n_puntos//2)
    x_combined = np.unique(np.concatenate([x_log, x_lin]))
    x_combined = x_combined[(x_combined >= x_min) & (x_combined <= x_max)]
    x_combined = np.sort(x_combined)
    
    print(f"Malla final: {len(x_combined)} puntos únicos")
    
    # Calcular π(x) y ψ(x)
    pi_x = aproximacion_pi(x_combined)
    psi_x = aproximacion_psi(x_combined)
    
    # Añadir ruido realista (muy pequeño)
    np.random.seed(42)  # Reproducibilidad
    noise_pi = np.random.normal(0, 0.001 * np.sqrt(x_combined), len(x_combined))
    noise_psi = np.random.normal(0, 0.002 * np.sqrt(x_combined), len(x_combined))
    
    pi_x += noise_pi
    psi_x += noise_psi
    
    # Asegurar monotonicidad aproximada
    pi_x = np.maximum.accumulate(pi_x)
    psi_x = np.maximum.accumulate(psi_x)
    
    # Crear DataFrames
    df_pi = pd.DataFrame({
        'x': x_combined,
        'pi_x': pi_x
    })
    
    df_psi = pd.DataFrame({
        'x': x_combined,
        'psi_x': psi_x
    })
    
    # Generar cotas (opcional)
    lower_bound = 0.95 * psi_x  # Cota inferior conservadora
    upper_bound = 1.05 * psi_x  # Cota superior conservadora
    
    df_bounds = pd.DataFrame({
        'x': x_combined,
        'lower': lower_bound,
        'upper': upper_bound
    })
    
    # Guardar archivos
    df_pi.to_csv('pi_reference.csv', index=False)
    df_psi.to_csv('psi_reference.csv', index=False)
    df_bounds.to_csv('bounds_reference.csv', index=False)
    
    print(f"✓ pi_reference.csv: {len(df_pi)} puntos")
    print(f"✓ psi_reference.csv: {len(df_psi)} puntos")
    print(f"✓ bounds_reference.csv: {len(df_bounds)} puntos")
    
    # Generar gráfica de verificación
    plt.figure(figsize=(12, 8))
    
    plt.subplot(2, 2, 1)
    plt.plot(x_combined, pi_x, 'b-', alpha=0.8, label='π(x) sintético')
    plt.xlabel('x')
    plt.ylabel('π(x)')
    plt.title('Función π(x) de Referencia')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(2, 2, 2)
    plt.plot(x_combined, psi_x, 'r-', alpha=0.8, label='ψ(x) sintético')
    plt.fill_between(x_combined, lower_bound, upper_bound, alpha=0.2, color='gray', label='Cotas')
    plt.xlabel('x')
    plt.ylabel('ψ(x)')
    plt.title('Función ψ(x) de Referencia')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(2, 2, 3)
    ratio = psi_x / pi_x
    plt.plot(x_combined, ratio, 'g-', alpha=0.8)
    plt.xlabel('x')
    plt.ylabel('ψ(x)/π(x)')
    plt.title('Razón ψ(x)/π(x)')
    plt.grid(True, alpha=0.3)
    
    plt.subplot(2, 2, 4)
    # Densidad de puntos
    dx = np.diff(x_combined)
    x_mid = (x_combined[1:] + x_combined[:-1]) / 2
    plt.semilogy(x_mid, dx, 'k-', alpha=0.7)
    plt.xlabel('x')
    plt.ylabel('Δx')
    plt.title('Resolución de la Malla')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('referencias_ejemplo_verificacion.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Gráfica de verificación: referencias_ejemplo_verificacion.png")
    
    # Estadísticas de resumen
    print(f"\n=== ESTADÍSTICAS DE REFERENCIA ===")
    print(f"π(x): rango [{pi_x.min():.1f}, {pi_x.max():.1f}]")
    print(f"ψ(x): rango [{psi_x.min():.1f}, {psi_x.max():.1f}]")
    print(f"ψ(x)/π(x): rango [{ratio.min():.3f}, {ratio.max():.3f}]")
    print(f"Resolución media: {np.mean(dx):.2f}")
    print(f"Resolución mínima: {np.min(dx):.2f}")
    
    return True

def main():
    """Función principal"""
    print("GENERADOR DE REFERENCIAS DE EJEMPLO")
    print("===================================")
    
    # Parámetros por defecto (ajustables)
    tc_ref = 9877.782654004
    x_min = 200  # Cutoff operativo
    x_max = int(2 * tc_ref)  # 2 * Tc_ref
    n_puntos = 1500  # Densidad razonable
    
    print(f"\nParámetros:")
    print(f"  Tc_ref: {tc_ref}")
    print(f"  Rango: [{x_min}, {x_max}]")
    print(f"  Puntos objetivo: {n_puntos}")
    
    # Generar referencias
    exito = generar_referencias_ejemplo(x_min, x_max, n_puntos)
    
    if exito:
        print("\n🎯 Referencias de ejemplo generadas exitosamente")
        print("\nPuedes ahora ejecutar: python comparar_con_datos_reales.py")
        return True
    else:
        print("\n❌ Error generando referencias")
        return False

if __name__ == "__main__":
    main()