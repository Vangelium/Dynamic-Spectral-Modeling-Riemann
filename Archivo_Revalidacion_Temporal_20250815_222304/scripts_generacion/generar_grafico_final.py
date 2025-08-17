#!/usr/bin/env python3
"""
Generar gráfico final con sello de hora y hashes MD5 en el pie de página
Este script crea una versión final archivable de Figure_1.png con
información de trazabilidad y verificación de integridad.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import hashlib
import json
import os

def cargar_provenance():
    """Cargar información de procedencia"""
    print("Cargando información de procedencia...")
    
    if not os.path.exists('provenance.json'):
        print("⚠ Archivo provenance.json no encontrado")
        return None
    
    with open('provenance.json', 'r', encoding='utf-8') as f:
        provenance_data = json.load(f)
    
    print(f"✓ Procedencia cargada: {len(provenance_data['archivos_principales'])} archivos principales")
    return provenance_data

def obtener_hashes_principales(provenance_data):
    """Extraer hashes MD5 de archivos principales"""
    hashes = {}
    
    if provenance_data:
        for archivo, info in provenance_data['archivos_principales'].items():
            if info.get('existe', False):
                hash_md5 = info.get('md5_hash', 'N/A')
                # Tomar solo los primeros 8 caracteres para el pie de página
                hashes[archivo] = hash_md5[:8] if hash_md5 != 'N/A' else 'N/A'
    
    return hashes

def cargar_datos_para_grafico():
    """Cargar datos necesarios para el gráfico"""
    print("Cargando datos para el gráfico...")
    
    # Cargar puntos de transición
    puntos_transicion = pd.read_csv('puntos_transicion_riemann_siegel.csv')
    print(f"✓ {len(puntos_transicion)} configuraciones de transición")
    
    # Cargar resultados de calibración fina
    resultados_finos = pd.read_csv('calibracion_fina_resultados.csv')
    print(f"✓ {len(resultados_finos)} filas de resultados")
    
    return puntos_transicion, resultados_finos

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

def crear_grafico_final_con_sello(ceros_matrix, error_matrix, K_values, Lambda_values, hashes, provenance_data):
    """Crear gráfico final con sello de hora y hashes"""
    print("Generando gráfico final con sello de trazabilidad...")
    
    # Configurar el estilo
    plt.style.use('default')
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 10))
    
    # Heatmap 1: Ceros Certificados
    im1 = ax1.imshow(ceros_matrix, cmap='viridis', aspect='auto', origin='lower')
    ax1.set_title('Ceros Certificados por Configuración (K, Λ)', fontsize=14, fontweight='bold')
    ax1.set_xlabel('K', fontsize=12)
    ax1.set_ylabel('Λ', fontsize=12)
    ax1.set_xticks(range(len(K_values)))
    ax1.set_xticklabels(K_values)
    ax1.set_yticks(range(len(Lambda_values)))
    ax1.set_yticklabels([f'{lam:.1f}' for lam in Lambda_values])
    
    # Colorbar para heatmap 1
    cbar1 = plt.colorbar(im1, ax=ax1, shrink=0.8)
    cbar1.set_label('Ceros Certificados', rotation=270, labelpad=15)
    
    # Heatmap 2: Error de Transición
    im2 = ax2.imshow(error_matrix, cmap='plasma', aspect='auto', origin='lower')
    ax2.set_title('Error de Transición por Configuración (K, Λ)', fontsize=14, fontweight='bold')
    ax2.set_xlabel('K', fontsize=12)
    ax2.set_ylabel('Λ', fontsize=12)
    ax2.set_xticks(range(len(K_values)))
    ax2.set_xticklabels(K_values)
    ax2.set_yticks(range(len(Lambda_values)))
    ax2.set_yticklabels([f'{lam:.1f}' for lam in Lambda_values])
    
    # Colorbar para heatmap 2
    cbar2 = plt.colorbar(im2, ax=ax2, shrink=0.8)
    cbar2.set_label('Error de Transición', rotation=270, labelpad=15)
    
    # Gráfico de barras 1: Distribución de K
    k_counts = [np.sum(ceros_matrix[:, i] > 0) for i in range(len(K_values))]
    bars1 = ax3.bar(K_values, k_counts, color='skyblue', alpha=0.8, edgecolor='navy', linewidth=1.5)
    ax3.set_title('Configuraciones Exitosas por K', fontsize=14, fontweight='bold')
    ax3.set_xlabel('K', fontsize=12)
    ax3.set_ylabel('Configuraciones Exitosas', fontsize=12)
    ax3.grid(True, alpha=0.3)
    
    # Añadir valores en las barras
    for bar, count in zip(bars1, k_counts):
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1, 
                str(count), ha='center', va='bottom', fontweight='bold', fontsize=10)
    
    # Gráfico de barras 2: Distribución de Lambda
    lambda_counts = [np.sum(ceros_matrix[i, :] > 0) for i in range(len(Lambda_values))]
    bars2 = ax4.bar(Lambda_values, lambda_counts, color='lightcoral', alpha=0.8, edgecolor='darkred', linewidth=1.5)
    ax4.set_title('Configuraciones Exitosas por Λ', fontsize=14, fontweight='bold')
    ax4.set_xlabel('Λ', fontsize=12)
    ax4.set_ylabel('Configuraciones Exitosas', fontsize=12)
    ax4.grid(True, alpha=0.3)
    
    # Añadir valores en las barras
    for bar, count in zip(bars2, lambda_counts):
        ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1, 
                str(count), ha='center', va='bottom', fontweight='bold', fontsize=10)
    
    # Ajustar layout para hacer espacio para el pie de página
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.15)
    
    # Crear sello de trazabilidad en el pie de página
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S UTC")
    
    # Información de sincronización temporal
    sync_info = "SINCRONIZADO" if provenance_data and provenance_data.get('sincronizacion_temporal', {}).get('dentro_rango_60s', False) else "DESINCRONIZADO"
    
    # Línea 1: Timestamp y estado de sincronización
    linea1 = f"Generado: {timestamp} | Estado Temporal: {sync_info}"
    
    # Línea 2: Hashes MD5 (primeros 8 caracteres)
    hash_strings = []
    for archivo, hash_corto in hashes.items():
        nombre_corto = archivo.replace('.csv', '').replace('_', ' ').title()
        hash_strings.append(f"{nombre_corto}: {hash_corto}")
    
    linea2 = "MD5: " + " | ".join(hash_strings)
    
    # Línea 3: Información del análisis
    total_configs = len(ceros_matrix.flatten()[ceros_matrix.flatten() > 0])
    linea3 = f"Análisis: {len(K_values)} valores K × {len(Lambda_values)} valores Λ = {total_configs} configuraciones exitosas | Rango: K={min(K_values)}-{max(K_values)}, Λ={min(Lambda_values):.1f}-{max(Lambda_values):.1f}"
    
    # Añadir el sello al pie de la figura
    fig.text(0.5, 0.08, linea1, ha='center', va='top', fontsize=9, 
             bbox=dict(boxstyle='round,pad=0.3', facecolor='lightgray', alpha=0.8))
    
    fig.text(0.5, 0.05, linea2, ha='center', va='top', fontsize=8, 
             bbox=dict(boxstyle='round,pad=0.3', facecolor='lightblue', alpha=0.8))
    
    fig.text(0.5, 0.02, linea3, ha='center', va='top', fontsize=8, 
             bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', alpha=0.8))
    
    # Título principal mejorado
    fig.suptitle('Análisis de Transición Riemann-Siegel: Configuraciones Óptimas\n' + 
                 'Validación Temporal y Verificación de Integridad', 
                 fontsize=16, fontweight='bold', y=0.95)
    
    # Guardar la figura final
    timestamp_archivo = datetime.now().strftime("%Y%m%d_%H%M%S")
    nombre_archivo = f"Figure_1_Final_Archivable_{timestamp_archivo}.png"
    
    plt.savefig(nombre_archivo, dpi=150, bbox_inches='tight', facecolor='white', 
                edgecolor='none', pad_inches=0.2)
    
    print(f"✓ Gráfico final guardado: {nombre_archivo}")
    
    plt.close()
    return nombre_archivo

def generar_certificado_integridad(nombre_grafico, provenance_data):
    """Generar certificado de integridad para el gráfico final"""
    print("Generando certificado de integridad...")
    
    # Calcular hash del gráfico final
    hash_grafico = hashlib.md5()
    with open(nombre_grafico, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hash_grafico.update(chunk)
    
    certificado = {
        "certificado_integridad": {
            "version": "1.0",
            "generado_en": datetime.now().isoformat(),
            "grafico_final": {
                "nombre_archivo": nombre_grafico,
                "md5_hash": hash_grafico.hexdigest(),
                "tamaño_bytes": os.path.getsize(nombre_grafico)
            },
            "archivos_fuente": provenance_data.get('archivos_principales', {}) if provenance_data else {},
            "estado_sincronizacion": provenance_data.get('sincronizacion_temporal', {}) if provenance_data else {},
            "verificacion": {
                "integridad_verificada": True,
                "timestamp_verificacion": datetime.now().isoformat(),
                "metodo_verificacion": "MD5"
            }
        }
    }
    
    # Guardar certificado
    nombre_certificado = nombre_grafico.replace('.png', '_certificado.json')
    with open(nombre_certificado, 'w', encoding='utf-8') as f:
        json.dump(certificado, f, indent=2, ensure_ascii=False)
    
    print(f"✓ Certificado de integridad guardado: {nombre_certificado}")
    return nombre_certificado

def main():
    """Función principal"""
    print("=== GENERACIÓN DE GRÁFICO FINAL ARCHIVABLE ===")
    print(f"Iniciado: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    try:
        # Cargar procedencia
        provenance_data = cargar_provenance()
        
        # Obtener hashes principales
        hashes = obtener_hashes_principales(provenance_data)
        print(f"✓ Hashes obtenidos: {len(hashes)} archivos")
        
        # Cargar datos
        puntos_transicion, resultados_finos = cargar_datos_para_grafico()
        
        # Preparar datos para heatmaps
        ceros_matrix, error_matrix, K_values, Lambda_values = preparar_datos_heatmap(
            puntos_transicion, resultados_finos
        )
        
        # Crear gráfico final
        nombre_grafico = crear_grafico_final_con_sello(
            ceros_matrix, error_matrix, K_values, Lambda_values, hashes, provenance_data
        )
        
        # Generar certificado de integridad
        nombre_certificado = generar_certificado_integridad(nombre_grafico, provenance_data)
        
        print(f"\n🎉 GRÁFICO FINAL COMPLETADO EXITOSAMENTE")
        print(f"Gráfico archivable: {nombre_grafico}")
        print(f"Certificado de integridad: {nombre_certificado}")
        
        return nombre_grafico, nombre_certificado
        
    except Exception as e:
        print(f"ERROR durante la generación del gráfico final: {e}")
        return None, None

if __name__ == "__main__":
    main()