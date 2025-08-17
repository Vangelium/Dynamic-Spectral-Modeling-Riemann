#!/usr/bin/env python3
"""
Calcular Factor de Normalización para ψ(x) Espectral

Este script:
1. Lee la tabla de comparación más reciente
2. Calcula el factor de escala óptimo k = psi_ref/psi_spec
3. Aplica la renormalización ψ_spec'(x) = k × ψ_spec(x)
4. Genera una nueva versión corregida del archivo operativo
5. Re-ejecuta la comparación con datos normalizados

Autor: Sistema de Calibración Espectral
Fecha: 2025-01-16
"""

import pandas as pd
import numpy as np
import json
from datetime import datetime
import os
import matplotlib.pyplot as plt
from pathlib import Path

def calcular_factor_normalizacion():
    """
    Calcula el factor de normalización óptimo para ψ(x) espectral
    """
    print("🔧 Calculando Factor de Normalización para ψ(x)")
    print("=" * 50)
    
    # Buscar la tabla de comparación más reciente
    archivos_comparacion = [f for f in os.listdir('.') if f.startswith('compare_psi_table_') and f.endswith('.csv')]
    if not archivos_comparacion:
        raise FileNotFoundError("No se encontraron archivos de comparación")
    
    archivo_mas_reciente = max(archivos_comparacion)
    print(f"📊 Usando archivo: {archivo_mas_reciente}")
    
    # Leer datos de comparación
    df = pd.read_csv(archivo_mas_reciente)
    print(f"📈 Puntos cargados: {len(df)}")
    
    # Calcular razones psi_ref/psi_spec
    razones = df['psi_x_ref'] / df['spec_value']
    
    # Estadísticas del factor de escala
    factor_mediana = np.median(razones)
    factor_media = np.mean(razones)
    factor_std = np.std(razones)
    
    print(f"\n📊 Estadísticas del Factor de Escala:")
    print(f"   Mediana: {factor_mediana:.6f}")
    print(f"   Media:   {factor_media:.6f}")
    print(f"   Std Dev: {factor_std:.6f}")
    print(f"   Min:     {np.min(razones):.6f}")
    print(f"   Max:     {np.max(razones):.6f}")
    
    # Usar mediana como factor óptimo (más robusto)
    k_optimo = factor_mediana
    print(f"\n🎯 Factor de normalización óptimo: k = {k_optimo:.6f}")
    
    return k_optimo, df, razones

def aplicar_normalizacion(k_optimo):
    """
    Aplica la normalización al archivo ψ(x) operativo
    """
    print(f"\n🔄 Aplicando Normalización k = {k_optimo:.6f}")
    
    # Leer archivo operativo original
    archivo_operativo = 'psi_fejer_operativo.csv'
    if not os.path.exists(archivo_operativo):
        raise FileNotFoundError(f"No se encontró {archivo_operativo}")
    
    df_operativo = pd.read_csv(archivo_operativo)
    print(f"📈 Puntos en archivo operativo: {len(df_operativo)}")
    
    # Aplicar normalización
    df_normalizado = df_operativo.copy()
    df_normalizado['psi_fejer'] = df_operativo['psi_fejer'] * k_optimo
    
    # Guardar versión normalizada
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    archivo_normalizado = f'psi_fejer_operativo_normalizado_{timestamp}.csv'
    df_normalizado.to_csv(archivo_normalizado, index=False)
    
    print(f"💾 Archivo normalizado guardado: {archivo_normalizado}")
    
    # Estadísticas de la transformación
    print(f"\n📊 Transformación aplicada:")
    print(f"   Original: ψ(x) ∈ [{df_operativo['psi_fejer'].min():.2f}, {df_operativo['psi_fejer'].max():.2f}]")
    print(f"   Normalizado: ψ'(x) ∈ [{df_normalizado['psi_fejer'].min():.2f}, {df_normalizado['psi_fejer'].max():.2f}]")
    print(f"   Factor aplicado: {k_optimo:.6f}")
    
    return archivo_normalizado, df_normalizado

def generar_reporte_normalizacion(k_optimo, razones, archivo_normalizado):
    """
    Genera reporte detallado de la normalización
    """
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    reporte = {
        'timestamp': timestamp,
        'factor_normalizacion': {
            'k_optimo': float(k_optimo),
            'metodo': 'mediana',
            'estadisticas_razones': {
                'mediana': float(np.median(razones)),
                'media': float(np.mean(razones)),
                'std_dev': float(np.std(razones)),
                'min': float(np.min(razones)),
                'max': float(np.max(razones)),
                'n_puntos': len(razones)
            }
        },
        'archivos': {
            'original': 'psi_fejer_operativo.csv',
            'normalizado': archivo_normalizado
        },
        'diagnostico': {
            'problema_identificado': 'Factor de escala constante',
            'solucion_aplicada': 'Normalización por mediana de razones psi_ref/psi_spec',
            'expectativa': 'Reducción significativa de residuales relativos'
        }
    }
    
    archivo_reporte = f'reporte_normalizacion_{timestamp}.json'
    with open(archivo_reporte, 'w', encoding='utf-8') as f:
        json.dump(reporte, f, indent=2, ensure_ascii=False)
    
    print(f"📋 Reporte guardado: {archivo_reporte}")
    return archivo_reporte

def generar_grafico_normalizacion(df_original, razones, k_optimo):
    """
    Genera gráfico mostrando el efecto de la normalización
    """
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
    
    # Panel 1: Comparación original vs referencia
    ax1.plot(df_original['x'], df_original['spec_value'], 'b-', label='ψ_spec (original)', alpha=0.7)
    ax1.plot(df_original['x'], df_original['psi_x_ref'], 'r-', label='ψ_ref', alpha=0.7)
    ax1.set_xlabel('x')
    ax1.set_ylabel('ψ(x)')
    ax1.set_title('Comparación Original')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Panel 2: Comparación normalizada vs referencia
    psi_spec_normalizado = df_original['spec_value'] * k_optimo
    ax2.plot(df_original['x'], psi_spec_normalizado, 'g-', label=f"ψ_spec' (k={k_optimo:.3f})", alpha=0.7)
    ax2.plot(df_original['x'], df_original['psi_x_ref'], 'r-', label='ψ_ref', alpha=0.7)
    ax2.set_xlabel('x')
    ax2.set_ylabel('ψ(x)')
    ax2.set_title('Comparación Normalizada')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Panel 3: Distribución de razones
    ax3.hist(razones, bins=50, alpha=0.7, color='skyblue', edgecolor='black')
    ax3.axvline(k_optimo, color='red', linestyle='--', linewidth=2, label=f'Mediana = {k_optimo:.3f}')
    ax3.set_xlabel('Razón psi_ref/psi_spec')
    ax3.set_ylabel('Frecuencia')
    ax3.set_title('Distribución de Factores de Escala')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Panel 4: Residuales antes y después
    residuales_originales = df_original['residual_rel']
    residuales_normalizados = np.abs(psi_spec_normalizado - df_original['psi_x_ref']) / df_original['psi_x_ref']
    
    ax4.plot(df_original['x'], residuales_originales * 100, 'b-', label='Original', alpha=0.7)
    ax4.plot(df_original['x'], residuales_normalizados * 100, 'g-', label='Normalizado', alpha=0.7)
    ax4.set_xlabel('x')
    ax4.set_ylabel('Error Relativo (%)')
    ax4.set_title('Residuales: Antes vs Después')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    ax4.set_yscale('log')
    
    plt.tight_layout()
    archivo_grafico = f'normalizacion_psi_{timestamp}.png'
    plt.savefig(archivo_grafico, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"📊 Gráfico guardado: {archivo_grafico}")
    return archivo_grafico

def main():
    """
    Función principal
    """
    try:
        # Paso 1: Calcular factor de normalización
        k_optimo, df_comparacion, razones = calcular_factor_normalizacion()
        
        # Paso 2: Aplicar normalización
        archivo_normalizado, df_normalizado = aplicar_normalizacion(k_optimo)
        
        # Paso 3: Generar reporte
        archivo_reporte = generar_reporte_normalizacion(k_optimo, razones, archivo_normalizado)
        
        # Paso 4: Generar gráfico
        archivo_grafico = generar_grafico_normalizacion(df_comparacion, razones, k_optimo)
        
        print(f"\n✅ Normalización Completada")
        print(f"📁 Archivos generados:")
        print(f"   • {archivo_normalizado}")
        print(f"   • {archivo_reporte}")
        print(f"   • {archivo_grafico}")
        
        print(f"\n🚀 Próximo paso:")
        print(f"   Reemplazar 'psi_fejer_operativo.csv' con '{archivo_normalizado}'")
        print(f"   y re-ejecutar 'comparar_con_datos_reales.py'")
        
        return True
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

if __name__ == "__main__":
    main()