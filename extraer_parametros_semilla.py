#!/usr/bin/env python3
"""
Extracción de parámetros semilla desde sweep_results.csv
Filtra por n_c alto y max_total_error bajo para ajuste fino
"""

import pandas as pd
import numpy as np
from pathlib import Path

def extraer_parametros_semilla(csv_file='sweep_results.csv'):
    """
    Extrae los mejores parámetros del barrido para usar como semilla
    """
    print("=== EXTRACCIÓN DE PARÁMETROS SEMILLA ===")
    print(f"Procesando: {csv_file}")
    print()
    
    # Verificar que existe el archivo
    if not Path(csv_file).exists():
        print(f"❌ Error: No se encontró {csv_file}")
        return None
    
    # Cargar datos
    df = pd.read_csv(csv_file)
    print(f"📊 Datos cargados: {len(df)} configuraciones")
    print(f"Columnas: {list(df.columns)}")
    print()
    
    # Mostrar estadísticas básicas
    print("=== ESTADÍSTICAS BÁSICAS ===")
    if 'n_c' in df.columns:
        print(f"n_c - Rango: {df['n_c'].min()} - {df['n_c'].max()}")
        print(f"n_c - Valores únicos: {sorted(df['n_c'].unique())}")
    elif 'n_first_fail' in df.columns:
        # Calcular n_c como n_first_fail - 1
        df['n_c'] = df['n_first_fail'] - 1
        print(f"n_c calculado (n_first_fail - 1)")
        print(f"n_c - Rango: {df['n_c'].min()} - {df['n_c'].max()}")
        print(f"n_c - Valores únicos: {sorted(df['n_c'].unique())}")
    
    if 'max_total_error' in df.columns:
        print(f"max_total_error - Rango: {df['max_total_error'].min():.6f} - {df['max_total_error'].max():.6f}")
        print(f"max_total_error - Media: {df['max_total_error'].mean():.6f}")
    print()
    
    # Paso 1: Filtrar por n_c más alto
    print("=== PASO 1: FILTRAR POR n_c ALTO ===")
    
    # Encontrar el n_c máximo
    max_n_c = df['n_c'].max()
    print(f"n_c máximo encontrado: {max_n_c}")
    
    # Si todos tienen el mismo n_c (caso común), tomar todos
    # Si hay variación, tomar los del percentil 90 o superior
    if df['n_c'].nunique() == 1:
        df_filtrado_nc = df.copy()
        print(f"Todos tienen el mismo n_c ({max_n_c}), manteniendo todas las configuraciones")
    else:
        percentil_90_nc = df['n_c'].quantile(0.9)
        df_filtrado_nc = df[df['n_c'] >= percentil_90_nc].copy()
        print(f"Filtrando por n_c >= {percentil_90_nc} (percentil 90)")
        print(f"Configuraciones restantes: {len(df_filtrado_nc)}")
    print()
    
    # Paso 2: Filtrar por max_total_error bajo
    print("=== PASO 2: FILTRAR POR ERROR BAJO ===")
    
    if 'max_total_error' in df_filtrado_nc.columns:
        # Calcular percentiles de error
        error_min = df_filtrado_nc['max_total_error'].min()
        error_p25 = df_filtrado_nc['max_total_error'].quantile(0.25)
        error_p50 = df_filtrado_nc['max_total_error'].quantile(0.50)
        
        print(f"Error mínimo: {error_min:.6f}")
        print(f"Error P25: {error_p25:.6f}")
        print(f"Error P50: {error_p50:.6f}")
        
        # Filtrar por error bajo (percentil 25 o menor)
        df_filtrado_error = df_filtrado_nc[df_filtrado_nc['max_total_error'] <= error_p25].copy()
        print(f"Filtrando por error <= {error_p25:.6f} (percentil 25)")
        print(f"Configuraciones restantes: {len(df_filtrado_error)}")
    else:
        df_filtrado_error = df_filtrado_nc.copy()
        print("No se encontró columna max_total_error, manteniendo filtro por n_c")
    print()
    
    # Paso 3: Ordenar por criterios múltiples
    print("=== PASO 3: ORDENAR POR CRITERIOS MÚLTIPLES ===")
    
    # Criterios de ordenamiento (en orden de prioridad):
    # 1. n_c descendente (más ceros certificados)
    # 2. max_total_error ascendente (menor error)
    # 3. error_growth_rate ascendente (si existe)
    
    sort_columns = ['n_c']
    sort_ascending = [False]  # n_c descendente
    
    if 'max_total_error' in df_filtrado_error.columns:
        sort_columns.append('max_total_error')
        sort_ascending.append(True)  # error ascendente
    
    if 'error_growth_rate' in df_filtrado_error.columns:
        sort_columns.append('error_growth_rate')
        sort_ascending.append(True)  # tasa de crecimiento ascendente
    
    df_ordenado = df_filtrado_error.sort_values(sort_columns, ascending=sort_ascending)
    
    print(f"Ordenando por: {sort_columns}")
    print(f"Orden ascendente: {sort_ascending}")
    print()
    
    # Paso 4: Seleccionar top configuraciones
    print("=== PASO 4: TOP CONFIGURACIONES SEMILLA ===")
    
    # Tomar top 10 o todas si hay menos
    top_n = min(10, len(df_ordenado))
    top_configs = df_ordenado.head(top_n)
    
    print(f"Top {top_n} configuraciones semilla:")
    print()
    
    # Mostrar tabla formateada
    columnas_mostrar = ['K', 'Lambda']
    if 'n_c' in top_configs.columns:
        columnas_mostrar.append('n_c')
    if 'max_total_error' in top_configs.columns:
        columnas_mostrar.append('max_total_error')
    if 'error_growth_rate' in top_configs.columns:
        columnas_mostrar.append('error_growth_rate')
    if 'Tc_model' in top_configs.columns:
        columnas_mostrar.append('Tc_model')
    
    # Crear tabla de resultados
    tabla_resultados = top_configs[columnas_mostrar].copy()
    
    # Formatear números para mejor legibilidad
    if 'max_total_error' in tabla_resultados.columns:
        tabla_resultados['max_total_error'] = tabla_resultados['max_total_error'].round(6)
    if 'error_growth_rate' in tabla_resultados.columns:
        tabla_resultados['error_growth_rate'] = tabla_resultados['error_growth_rate'].round(6)
    if 'Tc_model' in tabla_resultados.columns:
        tabla_resultados['Tc_model'] = tabla_resultados['Tc_model'].round(2)
    
    print(tabla_resultados.to_string(index=False))
    print()
    
    # Paso 5: Generar parámetros para ajuste fino
    print("=== PASO 5: PARÁMETROS PARA AJUSTE FINO ===")
    
    # Extraer rangos únicos de K y Lambda
    k_values = sorted(top_configs['K'].unique())
    lambda_values = sorted(top_configs['Lambda'].unique())
    
    print(f"Valores de K recomendados: {k_values}")
    print(f"Valores de Lambda recomendados: {lambda_values}")
    print()
    
    # Generar configuración expandida para ajuste fino
    print("=== CONFIGURACIÓN EXPANDIDA PARA AJUSTE FINO ===")
    
    # Expandir ligeramente los rangos para el ajuste fino
    k_expandido = []
    for k in k_values:
        if k > 9:  # Solo expandir si K > 9
            k_expandido.extend([k-2, k, k+2])
        else:
            k_expandido.append(k)
    k_expandido = sorted(list(set([k for k in k_expandido if k >= 9])))  # Mantener K >= 9
    
    lambda_expandido = []
    for lam in lambda_values:
        # Expandir ±0.2 alrededor de cada Lambda
        lambda_expandido.extend([lam-0.2, lam-0.1, lam, lam+0.1, lam+0.2])
    lambda_expandido = sorted(list(set([round(l, 1) for l in lambda_expandido if l >= 1.0])))  # Mantener Lambda >= 1.0
    
    print(f"K expandido para ajuste fino: {k_expandido}")
    print(f"Lambda expandido para ajuste fino: {lambda_expandido}")
    print(f"Total combinaciones para ajuste fino: {len(k_expandido)} × {len(lambda_expandido)} = {len(k_expandido) * len(lambda_expandido)}")
    print()
    
    # Guardar resultados
    print("=== GUARDANDO RESULTADOS ===")
    
    # Guardar top configuraciones
    top_configs.to_csv('parametros_semilla_top.csv', index=False)
    print("✅ Top configuraciones guardadas en: parametros_semilla_top.csv")
    
    # Guardar configuración expandida
    config_expandida = {
        'K_values': k_expandido,
        'Lambda_values': lambda_expandido,
        'total_combinations': len(k_expandido) * len(lambda_expandido)
    }
    
    # Crear DataFrame con todas las combinaciones expandidas
    import itertools
    combinaciones_expandidas = list(itertools.product(k_expandido, lambda_expandido))
    df_expandido = pd.DataFrame(combinaciones_expandidas, columns=['K', 'Lambda'])
    df_expandido.to_csv('configuracion_ajuste_fino.csv', index=False)
    print("✅ Configuración expandida guardada en: configuracion_ajuste_fino.csv")
    
    print()
    print("=== RESUMEN FINAL ===")
    print(f"📊 Configuraciones originales: {len(df)}")
    print(f"🎯 Configuraciones semilla (top): {len(top_configs)}")
    print(f"🔧 Configuraciones para ajuste fino: {len(df_expandido)}")
    print()
    print("Archivos generados:")
    print("  - parametros_semilla_top.csv (mejores configuraciones)")
    print("  - configuracion_ajuste_fino.csv (grid expandido)")
    print()
    
    return {
        'top_configs': top_configs,
        'k_values': k_values,
        'lambda_values': lambda_values,
        'k_expandido': k_expandido,
        'lambda_expandido': lambda_expandido,
        'config_expandida': df_expandido
    }

def mostrar_recomendaciones(resultados):
    """
    Muestra recomendaciones basadas en los parámetros extraídos
    """
    if resultados is None:
        return
    
    print("=== RECOMENDACIONES PARA AJUSTE FINO ===")
    print()
    
    top_configs = resultados['top_configs']
    
    if len(top_configs) > 0:
        mejor_config = top_configs.iloc[0]
        print(f"🏆 MEJOR CONFIGURACIÓN SEMILLA:")
        print(f"   K = {mejor_config['K']}")
        print(f"   Lambda = {mejor_config['Lambda']}")
        if 'n_c' in mejor_config:
            print(f"   Ceros certificados = {mejor_config['n_c']}")
        if 'max_total_error' in mejor_config:
            print(f"   Error máximo = {mejor_config['max_total_error']:.6f}")
        print()
        
        print("🔧 ESTRATEGIA DE AJUSTE FINO:")
        print("   1. Usar la configuración expandida como punto de partida")
        print("   2. Aplicar umbrales progresivamente más estrictos")
        print("   3. Monitorear el punto de transición donde n_c cae")
        print("   4. Calibrar el salto a Riemann-Siegel en ese punto")
        print()
        
        print("📈 PRÓXIMOS PASOS:")
        print("   1. Ejecutar calibracion_fina_umbrales.py con estos parámetros")
        print("   2. Analizar los puntos de transición")
        print("   3. Implementar el switch automático a Riemann-Siegel")
        print()

if __name__ == "__main__":
    print("🎯 EXTRACTOR DE PARÁMETROS SEMILLA")
    print("Objetivo: Identificar las mejores configuraciones para ajuste fino")
    print()
    
    # Procesar sweep_results.csv
    resultados = extraer_parametros_semilla('sweep_results.csv')
    
    # Mostrar recomendaciones
    mostrar_recomendaciones(resultados)
    
    print("\n✅ EXTRACCIÓN COMPLETADA")