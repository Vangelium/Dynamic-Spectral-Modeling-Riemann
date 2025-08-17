#!/usr/bin/env python3
"""
Regenerar Figure_1.png con sincronización temporal estricta (±60s)
Este script regenera la figura usando los CSV actuales para asegurar
que las marcas de tiempo estén dentro del rango aceptable.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import os
import time

def cargar_datos():
    """Cargar todos los archivos CSV necesarios"""
    print("Cargando datos de los archivos CSV...")
    
    # Cargar puntos de transición
    puntos_transicion = pd.read_csv('puntos_transicion_riemann_siegel.csv')
    print(f"Puntos de transición: {len(puntos_transicion)} configuraciones")
    
    # Cargar resultados de calibración fina
    resultados_finos = pd.read_csv('calibracion_fina_resultados.csv')
    print(f"Resultados finos: {len(resultados_finos)} filas")
    
    # Cargar configuración de ajuste fino
    configuracion = pd.read_csv('configuracion_ajuste_fino.csv')
    print(f"Configuración: {len(configuracion)} configuraciones")
    
    return puntos_transicion, resultados_finos, configuracion

def preparar_datos_heatmap(puntos_transicion, resultados_finos):
    """Preparar datos para los heatmaps"""
    print("Preparando datos para heatmaps...")
    
    # Crear matriz para ceros certificados
    K_values = sorted(puntos_transicion['K'].unique())
    Lambda_values = sorted(puntos_transicion['Lambda'].unique())
    
    # Matriz de ceros certificados
    ceros_matrix = np.zeros((len(Lambda_values), len(K_values)))
    for i, lam in enumerate(Lambda_values):
        for j, k in enumerate(K_values):
            mask = (puntos_transicion['K'] == k) & (puntos_transicion['Lambda'] == lam)
            if mask.any():
                ceros_matrix[i, j] = puntos_transicion[mask]['ceros_certificados'].iloc[0]
    
    # Matriz de errores de transición
    error_matrix = np.zeros((len(Lambda_values), len(K_values)))
    for i, lam in enumerate(Lambda_values):
        for j, k in enumerate(K_values):
            mask = (puntos_transicion['K'] == k) & (puntos_transicion['Lambda'] == lam)
            if mask.any():
                error_matrix[i, j] = puntos_transicion[mask]['error_transicion'].iloc[0]
    
    return ceros_matrix, error_matrix, K_values, Lambda_values

def crear_figure1_regenerada(ceros_matrix, error_matrix, K_values, Lambda_values):
    """Crear Figure_1.png regenerada con el formato original"""
    print("Generando Figure_1.png regenerada...")
    
    # Configurar el estilo
    plt.style.use('default')
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(13.66, 6.55))
    
    # Heatmap 1: Ceros Certificados
    im1 = ax1.imshow(ceros_matrix, cmap='viridis', aspect='auto', origin='lower')
    ax1.set_title('Ceros Certificados por Configuración (K, Λ)', fontsize=12, fontweight='bold')
    ax1.set_xlabel('K')
    ax1.set_ylabel('Λ')
    ax1.set_xticks(range(len(K_values)))
    ax1.set_xticklabels(K_values)
    ax1.set_yticks(range(len(Lambda_values)))
    ax1.set_yticklabels([f'{lam:.1f}' for lam in Lambda_values])
    
    # Colorbar para heatmap 1
    cbar1 = plt.colorbar(im1, ax=ax1, shrink=0.8)
    cbar1.set_label('Ceros Certificados', rotation=270, labelpad=15)
    
    # Heatmap 2: Error de Transición
    im2 = ax2.imshow(error_matrix, cmap='plasma', aspect='auto', origin='lower')
    ax2.set_title('Error de Transición por Configuración (K, Λ)', fontsize=12, fontweight='bold')
    ax2.set_xlabel('K')
    ax2.set_ylabel('Λ')
    ax2.set_xticks(range(len(K_values)))
    ax2.set_xticklabels(K_values)
    ax2.set_yticks(range(len(Lambda_values)))
    ax2.set_yticklabels([f'{lam:.1f}' for lam in Lambda_values])
    
    # Colorbar para heatmap 2
    cbar2 = plt.colorbar(im2, ax=ax2, shrink=0.8)
    cbar2.set_label('Error de Transición', rotation=270, labelpad=15)
    
    # Gráfico de barras 1: Distribución de K
    k_counts = [np.sum(ceros_matrix[:, i] > 0) for i in range(len(K_values))]
    bars1 = ax3.bar(K_values, k_counts, color='skyblue', alpha=0.7, edgecolor='navy')
    ax3.set_title('Configuraciones Exitosas por K', fontsize=12, fontweight='bold')
    ax3.set_xlabel('K')
    ax3.set_ylabel('Configuraciones Exitosas')
    ax3.grid(True, alpha=0.3)
    
    # Añadir valores en las barras
    for bar, count in zip(bars1, k_counts):
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1, 
                str(count), ha='center', va='bottom', fontweight='bold')
    
    # Gráfico de barras 2: Distribución de Lambda
    lambda_counts = [np.sum(ceros_matrix[i, :] > 0) for i in range(len(Lambda_values))]
    bars2 = ax4.bar(Lambda_values, lambda_counts, color='lightcoral', alpha=0.7, edgecolor='darkred')
    ax4.set_title('Configuraciones Exitosas por Λ', fontsize=12, fontweight='bold')
    ax4.set_xlabel('Λ')
    ax4.set_ylabel('Configuraciones Exitosas')
    ax4.grid(True, alpha=0.3)
    
    # Añadir valores en las barras
    for bar, count in zip(bars2, lambda_counts):
        ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1, 
                str(count), ha='center', va='bottom', fontweight='bold')
    
    # Ajustar layout
    plt.tight_layout()
    
    # Guardar la figura
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    plt.savefig('Figure_1.png', dpi=100, bbox_inches='tight', facecolor='white')
    print(f"Figure_1.png regenerada exitosamente en {timestamp}")
    
    plt.close()
    return timestamp

def verificar_sincronizacion_temporal():
    """Verificar que las marcas de tiempo estén sincronizadas"""
    print("\nVerificando sincronización temporal...")
    
    archivos = [
        'puntos_transicion_riemann_siegel.csv',
        'calibracion_fina_resultados.csv', 
        'configuracion_ajuste_fino.csv',
        'Figure_1.png'
    ]
    
    tiempos = {}
    for archivo in archivos:
        if os.path.exists(archivo):
            stat = os.stat(archivo)
            tiempos[archivo] = stat.st_mtime
            fecha = datetime.fromtimestamp(stat.st_mtime)
            print(f"{archivo}: {fecha.strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Verificar diferencias temporales
    if len(tiempos) >= 2:
        tiempos_lista = list(tiempos.values())
        tiempo_min = min(tiempos_lista)
        tiempo_max = max(tiempos_lista)
        diferencia = tiempo_max - tiempo_min
        
        print(f"\nDiferencia temporal máxima: {diferencia:.1f} segundos")
        
        if diferencia <= 60:
            print("✓ SINCRONIZACIÓN TEMPORAL EXITOSA (≤60s)")
            return True
        else:
            print("⚠ ADVERTENCIA: Diferencia temporal > 60s")
            return False
    
    return False

def main():
    """Función principal"""
    print("=== REGENERACIÓN TEMPORAL ESTRICTA DE FIGURE_1.PNG ===")
    print(f"Iniciado: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    try:
        # Cargar datos
        puntos_transicion, resultados_finos, configuracion = cargar_datos()
        
        # Preparar datos para heatmaps
        ceros_matrix, error_matrix, K_values, Lambda_values = preparar_datos_heatmap(
            puntos_transicion, resultados_finos
        )
        
        # Crear figura regenerada
        timestamp = crear_figure1_regenerada(ceros_matrix, error_matrix, K_values, Lambda_values)
        
        # Verificar sincronización temporal
        sincronizado = verificar_sincronizacion_temporal()
        
        print(f"\n=== REGENERACIÓN COMPLETADA ===")
        print(f"Figura regenerada: Figure_1.png")
        print(f"Timestamp: {timestamp}")
        print(f"Sincronización temporal: {'✓ EXITOSA' if sincronizado else '⚠ PENDIENTE'}")
        
        return sincronizado
        
    except Exception as e:
        print(f"ERROR durante la regeneración: {e}")
        return False

if __name__ == "__main__":
    main()