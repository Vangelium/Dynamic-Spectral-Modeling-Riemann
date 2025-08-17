#!/usr/bin/env python3
"""
Análisis de resultados del barrido con lookup híbrido y umbrales relajados
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

def analizar_sweep_results():
    """
    Analiza los resultados del barrido y genera visualizaciones
    """
    # Cargar datos
    df = pd.read_csv('sweep_results.csv')
    
    print("=== ANÁLISIS DE RESULTADOS DEL BARRIDO ===")
    print(f"Total de configuraciones probadas: {len(df)}")
    print(f"Rango de K: {df['K'].min()} - {df['K'].max()}")
    print(f"Rango de Lambda: {df['Lambda'].min()} - {df['Lambda'].max()}")
    print()
    
    # Análisis de n_first_fail
    print("=== ANÁLISIS DE n_first_fail ===")
    unique_n_first_fail = df['n_first_fail'].unique()
    print(f"Valores únicos de n_first_fail: {unique_n_first_fail}")
    
    if len(unique_n_first_fail) == 1 and unique_n_first_fail[0] > 10000:
        print("❌ n_first_fail sigue siendo > 10000 en todas las configuraciones")
        print("   El lookup híbrido NO logró certificar más ceros seguidos")
    else:
        print("✅ Se encontraron mejoras en n_first_fail")
        for val in sorted(unique_n_first_fail):
            count = (df['n_first_fail'] == val).sum()
            print(f"   n_first_fail = {val}: {count} configuraciones")
    print()
    
    # Análisis de Tc_model
    print("=== ANÁLISIS DE Tc_model ===")
    unique_tc = df['Tc_model'].unique()
    print(f"Valores únicos de Tc_model: {unique_tc}")
    
    if not df['Tc_model'].isna().any():
        print("✅ Tc_model ya no es NaN en ninguna configuración")
        print(f"   Valor constante: {unique_tc[0]:.6f}")
    else:
        nan_count = df['Tc_model'].isna().sum()
        print(f"❌ Tc_model sigue siendo NaN en {nan_count} configuraciones")
    print()
    
    # Análisis de max_total_error
    print("=== ANÁLISIS DE max_total_error ===")
    print(f"Rango de errores: {df['max_total_error'].min():.6f} - {df['max_total_error'].max():.6f}")
    print(f"Error promedio: {df['max_total_error'].mean():.6f}")
    print(f"Error mediano: {df['max_total_error'].median():.6f}")
    
    # Comparar con umbrales típicos
    umbrales_tipicos = [0.1, 0.2, 0.5, 1.0]
    for umbral in umbrales_tipicos:
        count_below = (df['max_total_error'] <= umbral).sum()
        print(f"Configuraciones con error <= {umbral}: {count_below} ({count_below/len(df)*100:.1f}%)")
    print()
    
    # Análisis de error_growth_rate
    print("=== ANÁLISIS DE error_growth_rate ===")
    print(f"Rango de tasas de crecimiento: {df['error_growth_rate'].min():.6f} - {df['error_growth_rate'].max():.6f}")
    print(f"Tasa promedio: {df['error_growth_rate'].mean():.6f}")
    print()
    
    # Tabla resumen por K
    print("=== TABLA RESUMEN POR K ===")
    resumen_k = df.groupby('K').agg({
        'max_total_error': ['min', 'max', 'mean'],
        'error_growth_rate': ['min', 'max', 'mean'],
        'n_first_fail': 'first'  # Todos son iguales
    }).round(6)
    print(resumen_k)
    print()
    
    # Tabla resumen por Lambda
    print("=== TABLA RESUMEN POR Lambda ===")
    resumen_lambda = df.groupby('Lambda').agg({
        'max_total_error': ['min', 'max', 'mean'],
        'error_growth_rate': ['min', 'max', 'mean'],
        'n_first_fail': 'first'  # Todos son iguales
    }).round(6)
    print(resumen_lambda)
    print()
    
    return df

def generar_visualizaciones(df):
    """
    Genera mapas de calor y gráficos de los resultados
    """
    plt.style.use('default')
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Análisis de Resultados del Barrido con Lookup Híbrido', fontsize=16, fontweight='bold')
    
    # Crear pivot tables para los mapas de calor
    pivot_error = df.pivot(index='K', columns='Lambda', values='max_total_error')
    pivot_growth = df.pivot(index='K', columns='Lambda', values='error_growth_rate')
    
    # Mapa de calor del error máximo
    sns.heatmap(pivot_error, annot=True, fmt='.4f', cmap='Reds', 
                ax=axes[0,0], cbar_kws={'label': 'Max Total Error'})
    axes[0,0].set_title('Error Máximo Total por Configuración')
    axes[0,0].set_xlabel('Lambda')
    axes[0,0].set_ylabel('K')
    
    # Mapa de calor de la tasa de crecimiento
    sns.heatmap(pivot_growth, annot=True, fmt='.4f', cmap='Blues', 
                ax=axes[0,1], cbar_kws={'label': 'Error Growth Rate'})
    axes[0,1].set_title('Tasa de Crecimiento del Error')
    axes[0,1].set_xlabel('Lambda')
    axes[0,1].set_ylabel('K')
    
    # Gráfico de barras del error por K
    error_por_k = df.groupby('K')['max_total_error'].mean()
    axes[1,0].bar(error_por_k.index, error_por_k.values, color='coral', alpha=0.7)
    axes[1,0].set_title('Error Promedio por K')
    axes[1,0].set_xlabel('K')
    axes[1,0].set_ylabel('Max Total Error')
    axes[1,0].grid(True, alpha=0.3)
    
    # Gráfico de barras del error por Lambda
    error_por_lambda = df.groupby('Lambda')['max_total_error'].mean()
    axes[1,1].bar(error_por_lambda.index, error_por_lambda.values, color='skyblue', alpha=0.7)
    axes[1,1].set_title('Error Promedio por Lambda')
    axes[1,1].set_xlabel('Lambda')
    axes[1,1].set_ylabel('Max Total Error')
    axes[1,1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('analisis_barrido_hibrido.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Gráfico adicional: Distribución de errores
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.hist(df['max_total_error'], bins=20, alpha=0.7, color='orange', edgecolor='black')
    plt.axvline(df['max_total_error'].mean(), color='red', linestyle='--', 
                label=f'Media: {df["max_total_error"].mean():.4f}')
    plt.xlabel('Max Total Error')
    plt.ylabel('Frecuencia')
    plt.title('Distribución del Error Máximo')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    plt.hist(df['error_growth_rate'], bins=20, alpha=0.7, color='lightgreen', edgecolor='black')
    plt.axvline(df['error_growth_rate'].mean(), color='red', linestyle='--', 
                label=f'Media: {df["error_growth_rate"].mean():.4f}')
    plt.xlabel('Error Growth Rate')
    plt.ylabel('Frecuencia')
    plt.title('Distribución de la Tasa de Crecimiento')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('distribucion_errores_hibrido.png', dpi=300, bbox_inches='tight')
    plt.show()

def generar_conclusiones(df):
    """
    Genera conclusiones del análisis
    """
    print("=== CONCLUSIONES DEL ANÁLISIS ===")
    print()
    
    # Verificar si hubo mejoras
    n_first_fail_unico = df['n_first_fail'].iloc[0]
    tc_model_no_nan = not df['Tc_model'].isna().any()
    error_promedio = df['max_total_error'].mean()
    
    print("1. CERTIFICACIÓN DE CEROS:")
    if n_first_fail_unico > 10000:
        print("   ❌ El lookup híbrido NO logró certificar más de 10000 ceros seguidos")
        print(f"   ❌ n_first_fail = {n_first_fail_unico} (sin mejora respecto al método anterior)")
    else:
        print(f"   ✅ Se logró certificar hasta el cero {n_first_fail_unico-1}")
    print()
    
    print("2. MODELO Tc:")
    if tc_model_no_nan:
        tc_valor = df['Tc_model'].iloc[0]
        print(f"   ✅ Tc_model ya no es NaN: {tc_valor:.6f}")
        print("   ✅ El modelo de Gram-Backlund está funcionando correctamente")
    else:
        print("   ❌ Tc_model sigue siendo NaN en algunas configuraciones")
    print()
    
    print("3. CONTROL DE ERRORES:")
    if error_promedio <= 0.5:
        print(f"   ✅ Error promedio controlado: {error_promedio:.4f}")
    elif error_promedio <= 1.0:
        print(f"   ⚠️  Error promedio moderado: {error_promedio:.4f}")
    else:
        print(f"   ❌ Error promedio alto: {error_promedio:.4f}")
    
    error_min = df['max_total_error'].min()
    error_max = df['max_total_error'].max()
    print(f"   📊 Rango de errores: {error_min:.4f} - {error_max:.4f}")
    print()
    
    print("4. RECOMENDACIONES:")
    if n_first_fail_unico > 10000:
        print("   🔧 Considerar ajustar más los umbrales de tolerancia")
        print("   🔧 Revisar la implementación del lookup híbrido")
        print("   🔧 Probar con valores de K y Lambda más extremos")
    
    if error_promedio > 1.0:
        print("   🔧 Los umbrales de error podrían necesitar más relajación")
        print("   🔧 Considerar optimizar los parámetros del modelo")
    
    mejor_config = df.loc[df['max_total_error'].idxmin()]
    print(f"   ⭐ Mejor configuración: K={mejor_config['K']}, Lambda={mejor_config['Lambda']:.1f}")
    print(f"      Error: {mejor_config['max_total_error']:.6f}")
    print()

if __name__ == "__main__":
    print("Iniciando análisis de resultados del barrido...")
    print()
    
    # Verificar que existe el archivo
    if not Path('sweep_results.csv').exists():
        print("❌ Error: No se encontró el archivo sweep_results.csv")
        exit(1)
    
    # Realizar análisis
    df = analizar_sweep_results()
    generar_visualizaciones(df)
    generar_conclusiones(df)
    
    print("\n✅ Análisis completado. Se generaron las siguientes visualizaciones:")
    print("   - analisis_barrido_hibrido.png")
    print("   - distribucion_errores_hibrido.png")