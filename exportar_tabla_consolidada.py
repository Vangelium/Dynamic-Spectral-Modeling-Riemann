#!/usr/bin/env python3
"""
Exportar tabla consolidada CSV para auditoría
Este script combina datos de múltiples fuentes en un único CSV "plano"
con formato (K, Λ, nivel_umbral, ceros_certificados, error_transicion)
"""

import pandas as pd
import numpy as np
from datetime import datetime
import os

def cargar_y_validar_datos():
    """Cargar y validar todos los archivos de datos"""
    print("=== CARGA Y VALIDACIÓN DE DATOS ===")
    print(f"Iniciado: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Cargar puntos de transición
    print("\nCargando puntos_transicion_riemann_siegel.csv...")
    puntos_transicion = pd.read_csv('puntos_transicion_riemann_siegel.csv')
    print(f"  ✓ {len(puntos_transicion)} configuraciones de transición")
    print(f"  ✓ Columnas: {list(puntos_transicion.columns)}")
    
    # Cargar resultados de calibración fina
    print("\nCargando calibracion_fina_resultados.csv...")
    resultados_finos = pd.read_csv('calibracion_fina_resultados.csv')
    print(f"  ✓ {len(resultados_finos)} filas de resultados")
    print(f"  ✓ Columnas: {list(resultados_finos.columns)}")
    
    # Cargar configuración
    print("\nCargando configuracion_ajuste_fino.csv...")
    configuracion = pd.read_csv('configuracion_ajuste_fino.csv')
    print(f"  ✓ {len(configuracion)} configuraciones")
    print(f"  ✓ Columnas: {list(configuracion.columns)}")
    
    return puntos_transicion, resultados_finos, configuracion

def crear_tabla_consolidada(puntos_transicion, resultados_finos):
    """Crear tabla consolidada combinando todas las fuentes"""
    print("\n=== CREACIÓN DE TABLA CONSOLIDADA ===")
    
    # Lista para almacenar todas las filas consolidadas
    filas_consolidadas = []
    
    # Obtener niveles de umbral únicos de resultados_finos
    niveles_umbral = resultados_finos['nivel_umbral'].unique()
    print(f"Niveles de umbral encontrados: {list(niveles_umbral)}")
    
    # Para cada configuración (K, Lambda) en puntos_transicion
    for _, config_row in puntos_transicion.iterrows():
        K = config_row['K']
        Lambda = config_row['Lambda']
        error_transicion = config_row['error_transicion']
        ceros_certificados_base = config_row['ceros_certificados']
        
        print(f"\nProcesando configuración K={K}, Λ={Lambda}")
        
        # Buscar todas las filas correspondientes en resultados_finos
        mask_config = (resultados_finos['K'] == K) & (resultados_finos['Lambda'] == Lambda)
        filas_config = resultados_finos[mask_config]
        
        if len(filas_config) == 0:
            print(f"  ⚠ No se encontraron resultados finos para K={K}, Λ={Lambda}")
            # Crear fila básica solo con datos de puntos_transicion
            fila_consolidada = {
                'K': K,
                'Lambda': Lambda,
                'nivel_umbral': 'original',  # Valor por defecto
                'ceros_certificados': ceros_certificados_base,
                'error_transicion': error_transicion,
                'fuente_datos': 'puntos_transicion_solo',
                'gram_backlund_threshold': None,
                'riemann_siegel_threshold': None,
                'max_error_threshold': None,
                'exito': True if error_transicion == 0.0 else False
            }
            filas_consolidadas.append(fila_consolidada)
        else:
            print(f"  ✓ {len(filas_config)} resultados finos encontrados")
            
            # Para cada nivel de umbral en esta configuración
            for _, resultado_row in filas_config.iterrows():
                fila_consolidada = {
                    'K': K,
                    'Lambda': Lambda,
                    'nivel_umbral': resultado_row['nivel_umbral'],
                    'ceros_certificados': resultado_row['ceros_certificados'],
                    'error_transicion': error_transicion,  # De puntos_transicion
                    'fuente_datos': 'combinado',
                    'gram_backlund_threshold': resultado_row.get('gram_backlund_threshold', None),
                    'riemann_siegel_threshold': resultado_row.get('riemann_siegel_threshold', None),
                    'max_error_threshold': resultado_row.get('max_error_threshold', None),
                    'max_total_error': resultado_row.get('max_total_error', None),
                    'exito': resultado_row.get('exito', True)
                }
                filas_consolidadas.append(fila_consolidada)
    
    # Crear DataFrame consolidado
    df_consolidado = pd.DataFrame(filas_consolidadas)
    
    print(f"\n✓ Tabla consolidada creada: {len(df_consolidado)} filas")
    print(f"✓ Configuraciones únicas: {len(df_consolidado[['K', 'Lambda']].drop_duplicates())}")
    print(f"✓ Niveles de umbral únicos: {list(df_consolidado['nivel_umbral'].unique())}")
    
    return df_consolidado

def agregar_metadatos_auditoria(df_consolidado):
    """Agregar metadatos de auditoría a la tabla consolidada"""
    print("\n=== AGREGANDO METADATOS DE AUDITORÍA ===")
    
    # Agregar columnas de metadatos
    df_consolidado['timestamp_consolidacion'] = datetime.now().isoformat()
    df_consolidado['version_consolidacion'] = '1.0'
    
    # Estadísticas por configuración
    df_consolidado['total_configuraciones'] = len(df_consolidado[['K', 'Lambda']].drop_duplicates())
    df_consolidado['total_filas'] = len(df_consolidado)
    
    # Indicadores de calidad
    df_consolidado['configuracion_completa'] = df_consolidado.apply(
        lambda row: not pd.isna(row['gram_backlund_threshold']), axis=1
    )
    
    # Rango de valores
    df_consolidado['K_min'] = df_consolidado['K'].min()
    df_consolidado['K_max'] = df_consolidado['K'].max()
    df_consolidado['Lambda_min'] = df_consolidado['Lambda'].min()
    df_consolidado['Lambda_max'] = df_consolidado['Lambda'].max()
    
    print(f"✓ Metadatos agregados")
    print(f"✓ Rango K: {df_consolidado['K_min'].iloc[0]} - {df_consolidado['K_max'].iloc[0]}")
    print(f"✓ Rango Λ: {df_consolidado['Lambda_min'].iloc[0]} - {df_consolidado['Lambda_max'].iloc[0]}")
    
    return df_consolidado

def exportar_tabla_consolidada(df_consolidado):
    """Exportar la tabla consolidada a CSV"""
    print("\n=== EXPORTACIÓN DE TABLA CONSOLIDADA ===")
    
    # Nombre del archivo con timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    nombre_archivo = f"tabla_transicion_consolidada_{timestamp}.csv"
    
    # Reordenar columnas para auditoría
    columnas_principales = [
        'K', 'Lambda', 'nivel_umbral', 'ceros_certificados', 'error_transicion'
    ]
    
    columnas_adicionales = [
        'fuente_datos', 'exito', 'gram_backlund_threshold', 
        'riemann_siegel_threshold', 'max_error_threshold', 'max_total_error'
    ]
    
    columnas_metadatos = [
        'timestamp_consolidacion', 'version_consolidacion', 
        'total_configuraciones', 'total_filas', 'configuracion_completa',
        'K_min', 'K_max', 'Lambda_min', 'Lambda_max'
    ]
    
    # Verificar que todas las columnas existen
    columnas_finales = []
    for col in columnas_principales + columnas_adicionales + columnas_metadatos:
        if col in df_consolidado.columns:
            columnas_finales.append(col)
    
    df_exportar = df_consolidado[columnas_finales]
    
    # Exportar a CSV
    df_exportar.to_csv(nombre_archivo, index=False, encoding='utf-8')
    
    print(f"✓ Tabla consolidada exportada: {nombre_archivo}")
    print(f"✓ Filas exportadas: {len(df_exportar)}")
    print(f"✓ Columnas exportadas: {len(df_exportar.columns)}")
    
    # También crear una versión simplificada solo con columnas principales
    nombre_simple = f"tabla_transicion_simple_{timestamp}.csv"
    df_simple = df_consolidado[columnas_principales]
    df_simple.to_csv(nombre_simple, index=False, encoding='utf-8')
    
    print(f"✓ Tabla simplificada exportada: {nombre_simple}")
    
    return nombre_archivo, nombre_simple

def generar_resumen_consolidacion(df_consolidado, archivo_principal, archivo_simple):
    """Generar resumen de la consolidación"""
    print("\n=== RESUMEN DE CONSOLIDACIÓN ===")
    
    resumen = {
        "archivos_generados": {
            "tabla_completa": archivo_principal,
            "tabla_simple": archivo_simple
        },
        "estadisticas": {
            "total_filas": len(df_consolidado),
            "configuraciones_unicas": len(df_consolidado[['K', 'Lambda']].drop_duplicates()),
            "niveles_umbral_unicos": len(df_consolidado['nivel_umbral'].unique()),
            "rango_K": f"{df_consolidado['K'].min()} - {df_consolidado['K'].max()}",
            "rango_Lambda": f"{df_consolidado['Lambda'].min()} - {df_consolidado['Lambda'].max()}",
            "ceros_certificados_promedio": df_consolidado['ceros_certificados'].mean(),
            "error_transicion_promedio": df_consolidado['error_transicion'].mean()
        },
        "calidad_datos": {
            "filas_completas": df_consolidado['configuracion_completa'].sum(),
            "porcentaje_completitud": (df_consolidado['configuracion_completa'].sum() / len(df_consolidado)) * 100,
            "configuraciones_exitosas": df_consolidado['exito'].sum(),
            "tasa_exito": (df_consolidado['exito'].sum() / len(df_consolidado)) * 100
        }
    }
    
    for categoria, datos in resumen.items():
        print(f"\n{categoria.upper()}:")
        for clave, valor in datos.items():
            if isinstance(valor, float):
                print(f"  {clave}: {valor:.2f}")
            else:
                print(f"  {clave}: {valor}")
    
    return resumen

def main():
    """Función principal"""
    try:
        # Cargar datos
        puntos_transicion, resultados_finos, configuracion = cargar_y_validar_datos()
        
        # Crear tabla consolidada
        df_consolidado = crear_tabla_consolidada(puntos_transicion, resultados_finos)
        
        # Agregar metadatos de auditoría
        df_consolidado = agregar_metadatos_auditoria(df_consolidado)
        
        # Exportar tablas
        archivo_principal, archivo_simple = exportar_tabla_consolidada(df_consolidado)
        
        # Generar resumen
        resumen = generar_resumen_consolidacion(df_consolidado, archivo_principal, archivo_simple)
        
        print("\n🎉 CONSOLIDACIÓN COMPLETADA EXITOSAMENTE")
        print(f"Archivos generados: {archivo_principal}, {archivo_simple}")
        
        return archivo_principal, archivo_simple, resumen
        
    except Exception as e:
        print(f"ERROR durante la consolidación: {e}")
        return None, None, None

if __name__ == "__main__":
    main()