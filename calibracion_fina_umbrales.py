#!/usr/bin/env python3
"""
Calibración fina de umbrales desde la zona dulce identificada - VERSIÓN MULTIPROCESO
Reducción gradual de umbrales para encontrar el punto exacto de transición
Optimizado para análisis rápido de múltiples configuraciones
"""

import numpy as np
import pandas as pd
from pathlib import Path
import sys
from calibracion_espectral import (
    predict_gamma_from_model, 
    read_zeros_csv, 
    compute_block_metrics, 
    estimate_tc_model
)
import matplotlib.pyplot as plt
import seaborn as sns
from multiprocessing import Pool, cpu_count
from functools import partial
import time
from tqdm import tqdm

def simular_certificacion_ceros(n_c, K, Lambda, gram_backlund_threshold, 
                                riemann_siegel_threshold, max_error_threshold, 
                                P=350, seed=1234):
    """
    Simula la certificación de ceros usando las funciones de calibracion_espectral
    """
    try:
        # Cargar ceros de referencia
        ref_path = 'data/zeros_ref.csv'
        if not Path(ref_path).exists():
            raise FileNotFoundError(f"No se encontró {ref_path}")
        
        ref = read_zeros_csv(ref_path)
        ref = ref[ref['n'] <= n_c].reset_index(drop=True)
        
        # Generar predicciones usando el modelo híbrido
        n_vec = ref['n'].values
        g_pred = predict_gamma_from_model(n_vec, K=K, Lambda=Lambda, P=P, seed=seed)
        pred = pd.DataFrame({'n': n_vec, 'gamma': g_pred})
        
        # Calcular métricas por bloques
        df_blocks, err = compute_block_metrics(ref, pred, block=1000, large_shift_factor=0.5)
        
        # Estimar Tc_model usando los umbrales
        Tc, n_c_cert, last_block = estimate_tc_model(
            ref, df_blocks, 
            epsilon=max_error_threshold, 
            delta=gram_backlund_threshold
        )
        
        # Calcular métricas adicionales
        max_total_error = err.max() if len(err) > 0 else float('inf')
        error_growth_rate = np.std(err) / np.mean(err) if len(err) > 0 and np.mean(err) > 0 else float('inf')
        
        # Determinar n_first_fail
        n_first_fail = n_c_cert + 1 if n_c_cert > 0 else 1
        
        return {
            'n_first_fail': n_first_fail,
            'max_total_error': max_total_error,
            'error_growth_rate': error_growth_rate,
            'Tc_model': Tc if not np.isnan(Tc) else np.nan
        }
        
    except Exception as e:
        return {
            'n_first_fail': 1,
            'max_total_error': float('inf'),
            'error_growth_rate': float('inf'),
            'Tc_model': np.nan
        }

def procesar_configuracion_individual(args):
    """
    Procesa una configuración individual (K, Lambda, umbral) para multiprocesamiento
    """
    K, Lambda, nivel_umbral, umbrales, n_c = args
    
    # Obtener parámetros del umbral
    umbral_config = umbrales[nivel_umbral]
    gram_backlund_threshold = umbral_config['gram_backlund_threshold']
    riemann_siegel_threshold = umbral_config['riemann_siegel_threshold']
    max_error_threshold = umbral_config['max_error_threshold']
    
    try:
        # Ejecutar certificación
        resultado = simular_certificacion_ceros(
            n_c=n_c,
            K=K,
            Lambda=Lambda,
            gram_backlund_threshold=gram_backlund_threshold,
            riemann_siegel_threshold=riemann_siegel_threshold,
            max_error_threshold=max_error_threshold
        )
        
        return {
            'K': K,
            'Lambda': Lambda,
            'nivel_umbral': nivel_umbral,
            'gram_backlund_threshold': gram_backlund_threshold,
            'riemann_siegel_threshold': riemann_siegel_threshold,
            'max_error_threshold': max_error_threshold,
            'n_first_fail': resultado['n_first_fail'],
            'max_total_error': resultado['max_total_error'],
            'error_growth_rate': resultado['error_growth_rate'],
            'Tc_model': resultado['Tc_model'],
            'ceros_certificados': n_c if resultado['n_first_fail'] >= n_c else resultado['n_first_fail'],
            'exito': resultado['n_first_fail'] >= n_c
        }
        
    except Exception as e:
        return {
            'K': K,
            'Lambda': Lambda,
            'nivel_umbral': nivel_umbral,
            'gram_backlund_threshold': gram_backlund_threshold,
            'riemann_siegel_threshold': riemann_siegel_threshold,
            'max_error_threshold': max_error_threshold,
            'n_first_fail': 0,
            'max_total_error': float('inf'),
            'error_growth_rate': float('inf'),
            'Tc_model': 0,
            'ceros_certificados': 0,
            'exito': False,
            'error': str(e)
        }

def ejecutar_calibracion_fina_multiproceso(max_workers=None):
    """
    Ejecuta calibración fina de umbrales con multiprocesamiento
    Versión optimizada para análisis rápido de múltiples configuraciones
    """
    print("🔬 Iniciando calibración fina de umbrales (MODO MULTIPROCESO)...")
    
    # Determinar número de workers
    if max_workers is None:
        max_workers = min(cpu_count(), 8)  # Limitar a 8 para evitar sobrecarga
    
    print(f"⚡ Usando {max_workers} procesos paralelos")
    
    # Cargar configuraciones desde CSV o usar valores por defecto
    config_file = 'configuracion_ajuste_fino.csv'
    if Path(config_file).exists():
        print(f"📊 Cargando configuraciones desde {config_file}")
        config_df = pd.read_csv(config_file)
        k_values = sorted(config_df['K'].unique())
        lambda_values = sorted(config_df['Lambda'].unique())
    else:
        print("⚠️  Archivo de configuración no encontrado, usando grid expandido por defecto")
        # Grid expandido desde la zona dulce
        k_values = [9, 11, 13, 15]  # Expandido desde K=9,11,13
        lambda_values = [1.6, 1.7, 1.8, 1.9, 2.0, 2.1]  # Expandido desde 1.8,1.9
    
    print(f"🎯 Configuraciones: K={k_values}, Λ={lambda_values}")
    
    # Secuencia de umbrales decrecientes optimizada para detección de transición
    # Basada en el error máximo observado (~1.206) en las mejores configuraciones
    umbral_sequences = {
        'baseline_actual': {
            'gram_backlund_threshold': 1.5,  # Por encima del error observado
            'riemann_siegel_threshold': 2.0,
            'max_error_threshold': 1.8
        },
        'ligeramente_estricto': {
            'gram_backlund_threshold': 1.3,  # Cerca del error observado
            'riemann_siegel_threshold': 1.8,
            'max_error_threshold': 1.5
        },
        'punto_critico': {
            'gram_backlund_threshold': 1.2,  # Justo por debajo del error observado
            'riemann_siegel_threshold': 1.6,
            'max_error_threshold': 1.3
        },
        'moderado': {
            'gram_backlund_threshold': 1.0,
            'riemann_siegel_threshold': 1.4,
            'max_error_threshold': 1.2
        },
        'estricto': {
            'gram_backlund_threshold': 0.8,
            'riemann_siegel_threshold': 1.2,
            'max_error_threshold': 1.0
        },
        'muy_estricto': {
            'gram_backlund_threshold': 0.6,
            'riemann_siegel_threshold': 1.0,
            'max_error_threshold': 0.8
        },
        'original': {
            'gram_backlund_threshold': 0.3,
            'riemann_siegel_threshold': 0.5,
            'max_error_threshold': 0.4
        }
    }
    
    # Configuración del barrido
    n_c = 10000  # Número de ceros a certificar
    
    # Preparar argumentos para multiprocesamiento
    args_list = []
    for K in k_values:
        for Lambda in lambda_values:
            for nivel_umbral in umbral_sequences.keys():
                args_list.append((K, Lambda, nivel_umbral, umbral_sequences, n_c))
    
    total_configs = len(args_list)
    print(f"🚀 Procesando {total_configs} configuraciones en paralelo...")
    print(f"Objetivo: Detectar punto de transición donde n_c cae desde 10000")
    print()
    
    # Ejecutar en paralelo con barra de progreso
    start_time = time.time()
    
    with Pool(processes=max_workers) as pool:
        # Usar tqdm para mostrar progreso
        resultados = list(tqdm(
            pool.imap(procesar_configuracion_individual, args_list),
            total=total_configs,
            desc="Procesando configuraciones",
            unit="config"
        ))
    
    end_time = time.time()
    tiempo_total = end_time - start_time
    
    print(f"\n⏱️  Tiempo total: {tiempo_total:.2f} segundos")
    print(f"📊 Velocidad: {total_configs/tiempo_total:.2f} configuraciones/segundo")
    
    # Convertir a DataFrame
    df = pd.DataFrame(resultados)
    
    # Mostrar resumen de resultados
    exitosos = df['exito'].sum()
    fallidos = len(df) - exitosos
    
    print(f"\n📈 Resumen de resultados:")
    print(f"  ✅ Configuraciones exitosas: {exitosos}/{total_configs} ({100*exitosos/total_configs:.1f}%)")
    print(f"  ❌ Configuraciones fallidas: {fallidos}/{total_configs} ({100*fallidos/total_configs:.1f}%)")
    
    if exitosos > 0:
        print(f"  🎯 Ceros certificados promedio: {df[df['exito']]['ceros_certificados'].mean():.0f}")
        print(f"  📉 Error máximo promedio: {df[df['exito']]['max_total_error'].mean():.6f}")
    
    return df

def analizar_calibracion_fina(df):
    """
    Analiza los resultados de la calibración fina
    """
    print("=== ANÁLISIS DE CALIBRACIÓN FINA ===")
    print()
    
    # Resumen general
    total_configs = len(df)
    configs_exitosas = (df['exito'] == True).sum()
    print(f"Configuraciones totales: {total_configs}")
    print(f"Configuraciones exitosas: {configs_exitosas} ({configs_exitosas/total_configs*100:.1f}%)")
    print()
    
    # Análisis por nivel de umbral
    print("=== ANÁLISIS POR NIVEL DE UMBRAL ===")
    resumen_umbral = df.groupby('nivel_umbral').agg({
        'exito': ['sum', 'count'],
        'ceros_certificados': ['max', 'mean'],
        'max_total_error': ['min', 'mean']
    }).round(4)
    
    # Reordenar por severidad de umbral (actualizado)
    orden_umbral = ['baseline_actual', 'ligeramente_estricto', 'punto_critico', 'moderado', 'estricto', 'muy_estricto', 'original']
    resumen_umbral = resumen_umbral.reindex(orden_umbral)
    print(resumen_umbral)
    print()
    
    # Detectar puntos de transición automáticamente
    print("=== DETECCIÓN AUTOMÁTICA DE PUNTOS DE TRANSICIÓN ===")
    puntos_transicion = []
    
    for K in sorted(df['K'].unique()):
        for Lambda in sorted(df['Lambda'].unique()):
            subset = df[(df['K'] == K) & (df['Lambda'] == Lambda)].copy()
            subset = subset.set_index('nivel_umbral').reindex(orden_umbral)
            
            print(f"K={K}, Λ={Lambda}:")
            
            # Encontrar último nivel exitoso y primer fallo
            ultimo_exitoso = None
            primer_fallo = None
            umbral_transicion = None
            error_transicion = None
            
            for nivel in orden_umbral:
                if nivel in subset.index:
                    if subset.loc[nivel, 'exito']:
                        ultimo_exitoso = nivel
                        umbral_transicion = subset.loc[nivel, 'gram_backlund_threshold']
                        error_transicion = subset.loc[nivel, 'max_total_error']
                    else:
                        if ultimo_exitoso is not None:
                            primer_fallo = nivel
                            break
            
            if ultimo_exitoso and primer_fallo:
                print(f"  🎯 Transición detectada: {ultimo_exitoso} → {primer_fallo}")
                print(f"  📊 Último éxito: {subset.loc[ultimo_exitoso, 'ceros_certificados']} ceros")
                print(f"  📊 Umbral crítico GB: {umbral_transicion}")
                print(f"  📊 Error en transición: {error_transicion:.6f}")
                
                # Guardar punto de transición
                puntos_transicion.append({
                    'K': K,
                    'Lambda': Lambda,
                    'ultimo_exitoso': ultimo_exitoso,
                    'primer_fallo': primer_fallo,
                    'umbral_critico_gb': umbral_transicion,
                    'error_transicion': error_transicion,
                    'ceros_certificados': subset.loc[ultimo_exitoso, 'ceros_certificados']
                })
                
            elif ultimo_exitoso:
                print(f"  ✅ Exitoso hasta: {ultimo_exitoso}")
                print(f"  📊 Máximo: {subset.loc[ultimo_exitoso, 'ceros_certificados']} ceros")
                print(f"  📊 Umbral GB: {umbral_transicion}")
                
                # Guardar como configuración robusta
                puntos_transicion.append({
                    'K': K,
                    'Lambda': Lambda,
                    'ultimo_exitoso': ultimo_exitoso,
                    'primer_fallo': 'ninguno',
                    'umbral_critico_gb': umbral_transicion,
                    'error_transicion': error_transicion,
                    'ceros_certificados': subset.loc[ultimo_exitoso, 'ceros_certificados']
                })
            else:
                print(f"  ❌ Sin éxitos")
            print()
    
    # Generar recomendaciones de switch a Riemann-Siegel
    print("=== RECOMENDACIONES DE SWITCH A RIEMANN-SIEGEL ===")
    
    if puntos_transicion:
        # Convertir a DataFrame para análisis
        df_transicion = pd.DataFrame(puntos_transicion)
        
        # Ordenar por número de ceros certificados (descendente) y error (ascendente)
        df_transicion = df_transicion.sort_values(['ceros_certificados', 'error_transicion'], 
                                                 ascending=[False, True])
        
        print("Top 5 configuraciones para switch automático:")
        print(df_transicion.head().to_string(index=False))
        print()
        
        # Identificar configuración óptima
        config_optima = df_transicion.iloc[0]
        print(f"🎯 CONFIGURACIÓN ÓPTIMA DETECTADA:")
        print(f"   K = {config_optima['K']}, Λ = {config_optima['Lambda']}")
        print(f"   Umbral crítico GB: {config_optima['umbral_critico_gb']}")
        print(f"   Ceros certificados: {config_optima['ceros_certificados']}")
        print(f"   Error en transición: {config_optima['error_transicion']:.6f}")
        print()
        
        print("💡 RECOMENDACIÓN DE IMPLEMENTACIÓN:")
        print(f"   1. Usar híbrido GB hasta n = {config_optima['ceros_certificados']}")
        print(f"   2. Switch a Riemann-Siegel cuando error > {config_optima['umbral_critico_gb']}")
        print(f"   3. Parámetros: K={config_optima['K']}, Λ={config_optima['Lambda']}")
        print()
        
        # Guardar puntos de transición
        df_transicion.to_csv('puntos_transicion_riemann_siegel.csv', index=False)
        print("✅ Puntos de transición guardados en 'puntos_transicion_riemann_siegel.csv'")
    else:
        print("⚠️  No se detectaron puntos de transición claros.")
        print("   Considerar relajar umbrales o ajustar parámetros K/Λ.")
    
    print()
    return puntos_transicion
    
    # Mejores configuraciones
    print("=== MEJORES CONFIGURACIONES ===")
    mejores = df[df['exito'] == True].nlargest(5, 'ceros_certificados')
    if len(mejores) > 0:
        for idx, row in mejores.iterrows():
            print(f"🏆 K={row['K']}, Λ={row['Lambda']}, {row['nivel_umbral']}:")
            print(f"    Ceros certificados: {row['ceros_certificados']}")
            print(f"    Error máximo: {row['max_total_error']:.4f}")
            print(f"    Umbrales: GB={row['gram_backlund_threshold']}, RS={row['riemann_siegel_threshold']}, ME={row['max_error_threshold']}")
            print()
    else:
        print("❌ No se encontraron configuraciones exitosas")
        print()

def generar_visualizacion_transicion(df):
    """
    Genera visualización de la transición de umbrales
    """
    plt.style.use('default')
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Calibración Fina: Transición de Umbrales en Zona Dulce', fontsize=16, fontweight='bold')
    
    # Orden de umbrales para el eje
    orden_umbral = ['baseline_actual', 'relajado', 'moderado', 'estricto', 'muy_estricto', 'extremo', 'original']
    
    # Mapa de calor de ceros certificados
    pivot_ceros = df.pivot_table(index=['K', 'Lambda'], columns='nivel_umbral', 
                                values='ceros_certificados', aggfunc='first')
    pivot_ceros = pivot_ceros.reindex(columns=orden_umbral)
    
    sns.heatmap(pivot_ceros, annot=True, fmt='.0f', cmap='RdYlGn', 
                ax=axes[0,0], cbar_kws={'label': 'Ceros Certificados'})
    axes[0,0].set_title('Ceros Certificados por Configuración')
    axes[0,0].set_xlabel('Nivel de Umbral')
    axes[0,0].set_ylabel('K, Lambda')
    
    # Mapa de calor de errores
    pivot_error = df.pivot_table(index=['K', 'Lambda'], columns='nivel_umbral', 
                                values='max_total_error', aggfunc='first')
    pivot_error = pivot_error.reindex(columns=orden_umbral)
    
    # Reemplazar inf con NaN para mejor visualización
    pivot_error = pivot_error.replace([np.inf, -np.inf], np.nan)
    
    sns.heatmap(pivot_error, annot=True, fmt='.2f', cmap='Reds', 
                ax=axes[0,1], cbar_kws={'label': 'Error Máximo'})
    axes[0,1].set_title('Error Máximo por Configuración')
    axes[0,1].set_xlabel('Nivel de Umbral')
    axes[0,1].set_ylabel('K, Lambda')
    
    # Gráfico de transición por K,Lambda
    for i, (K, Lambda) in enumerate([(11, 2.1), (11, 2.2), (13, 2.1), (13, 2.2)]):
        subset = df[(df['K'] == K) & (df['Lambda'] == Lambda)]
        if len(subset) > 0:
            ax = axes[1, i//2] if i < 2 else axes[1, 1]
            
            # Ordenar por severidad de umbral
            subset_ordered = subset.set_index('nivel_umbral').reindex(orden_umbral)
            
            x_pos = range(len(orden_umbral))
            ceros = subset_ordered['ceros_certificados'].values
            
            bars = ax.bar(x_pos, ceros, alpha=0.7, 
                         color=['green' if c > 1 else 'red' for c in ceros])
            
            ax.set_title(f'Transición K={K}, Λ={Lambda}')
            ax.set_xlabel('Nivel de Umbral')
            ax.set_ylabel('Ceros Certificados')
            ax.set_xticks(x_pos)
            ax.set_xticklabels([u.replace('_', '\n') for u in orden_umbral], rotation=45)
            ax.grid(True, alpha=0.3)
            
            # Añadir valores en las barras
            for bar, valor in zip(bars, ceros):
                if valor > 0:
                    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 50,
                           f'{int(valor)}', ha='center', va='bottom', fontsize=8)
    
    plt.tight_layout()
    plt.savefig('calibracion_fina_transicion.png', dpi=300, bbox_inches='tight')
    plt.show()

# Función de compatibilidad hacia atrás
def ejecutar_calibracion_fina():
    """
    Función de compatibilidad - redirige a la versión multiproceso
    """
    return ejecutar_calibracion_fina_multiproceso()

def main(max_workers=None, modo_rapido=True):
    """
    Función principal que ejecuta la calibración fina completa
    
    Args:
        max_workers: Número máximo de procesos paralelos (None = automático)
        modo_rapido: Si True, usa multiprocesamiento; si False, usa modo secuencial
    """
    print("🔬 CALIBRACIÓN FINA DE UMBRALES - Análisis de Transición")
    print("=" * 60)
    
    if modo_rapido:
        print("⚡ MODO MULTIPROCESO ACTIVADO")
    else:
        print("🐌 Modo secuencial (para debugging)")
    
    try:
        # Ejecutar calibración fina
        if modo_rapido:
            df = ejecutar_calibracion_fina_multiproceso(max_workers=max_workers)
        else:
            # Versión secuencial para debugging
            df = ejecutar_calibracion_fina_secuencial()
        
        if df.empty:
            print("❌ No se obtuvieron resultados válidos")
            return
        
        print(f"\n📊 Procesadas {len(df)} configuraciones")
        
        # Guardar resultados
        output_file = 'calibracion_fina_resultados.csv'
        df.to_csv(output_file, index=False)
        print(f"💾 Resultados guardados en {output_file}")
        
        # Analizar resultados y detectar transiciones
        transiciones = analizar_calibracion_fina(df)
        
        if transiciones:
            print(f"\n🎯 Detectadas {len(transiciones)} transiciones:")
            for trans in transiciones:
                print(f"  K={trans['K']}, Λ={trans['Lambda']}:")
                print(f"    Último exitoso: {trans['ultimo_exitoso']}")
                print(f"    Primer fallo: {trans['primer_fallo']}")
                print(f"    Umbral crítico GB: {trans['umbral_critico_gb']}")
                print(f"    Error en transición: {trans['error_transicion']:.6f}")
                print(f"    Ceros certificados: {trans['ceros_certificados']}")
        else:
            print("\n⚠️  No se detectaron transiciones claras")
            print("    Todas las configuraciones fueron exitosas o todas fallaron")
        
        # Generar visualización
        generar_visualizacion_transicion(df)
        
        print("\n✅ Calibración fina completada exitosamente")
        
        return df
        
    except Exception as e:
        print(f"❌ Error durante la calibración: {e}")
        import traceback
        traceback.print_exc()
        return None

def ejecutar_calibracion_fina_secuencial():
    """
    Versión secuencial para debugging (sin multiprocesamiento)
    """
    print("🐌 Ejecutando en modo secuencial (debugging)...")
    
    # Cargar configuraciones
    config_file = 'configuracion_ajuste_fino.csv'
    if Path(config_file).exists():
        config_df = pd.read_csv(config_file)
        K_values = sorted(config_df['K'].unique())
        Lambda_values = sorted(config_df['Lambda'].unique())
    else:
        K_values = [9, 11, 13, 15]
        Lambda_values = [1.6, 1.7, 1.8, 1.9, 2.0, 2.1]
    
    # Definir umbrales
    orden_umbral = ['baseline_actual', 'relajado', 'moderado', 'estricto', 'muy_estricto', 'extremo', 'original']
    umbrales = {
        'baseline_actual': {'gram_backlund_threshold': 1.8, 'riemann_siegel_threshold': 2.0, 'max_error_threshold': 1.8},
        'relajado': {'gram_backlund_threshold': 1.5, 'riemann_siegel_threshold': 1.8, 'max_error_threshold': 1.5},
        'moderado': {'gram_backlund_threshold': 1.2, 'riemann_siegel_threshold': 1.5, 'max_error_threshold': 1.2},
        'estricto': {'gram_backlund_threshold': 0.9, 'riemann_siegel_threshold': 1.2, 'max_error_threshold': 0.9},
        'muy_estricto': {'gram_backlund_threshold': 0.6, 'riemann_siegel_threshold': 0.9, 'max_error_threshold': 0.6},
        'extremo': {'gram_backlund_threshold': 0.45, 'riemann_siegel_threshold': 0.6, 'max_error_threshold': 0.45},
        'original': {'gram_backlund_threshold': 0.3, 'riemann_siegel_threshold': 0.4, 'max_error_threshold': 0.4}
    }
    
    n_c = 10000
    resultados = []
    
    total_configs = len(K_values) * len(Lambda_values) * len(orden_umbral)
    config_count = 0
    
    for K in K_values:
        for Lambda in Lambda_values:
            for nivel_umbral in orden_umbral:
                config_count += 1
                print(f"[{config_count}/{total_configs}] K={K}, Λ={Lambda}, Umbral={nivel_umbral}")
                
                args = (K, Lambda, nivel_umbral, umbrales, n_c)
                resultado = procesar_configuracion_individual(args)
                resultados.append(resultado)
    
    return pd.DataFrame(resultados)

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Calibración fina de umbrales con multiprocesamiento')
    parser.add_argument('--workers', type=int, default=None, help='Número de procesos paralelos (default: automático)')
    parser.add_argument('--secuencial', action='store_true', help='Ejecutar en modo secuencial (debugging)')
    parser.add_argument('--test', action='store_true', help='Ejecutar solo una configuración de prueba')
    
    args = parser.parse_args()
    
    if args.test:
        print("🧪 MODO PRUEBA - Ejecutando una configuración")
        # Probar una sola configuración
        test_args = (9, 1.8, 'moderado', {
            'moderado': {'gram_backlund_threshold': 1.2, 'riemann_siegel_threshold': 1.5, 'max_error_threshold': 1.2}
        }, 1000)
        resultado = procesar_configuracion_individual(test_args)
        print(f"Resultado de prueba: {resultado}")
    else:
        main(max_workers=args.workers, modo_rapido=not args.secuencial)