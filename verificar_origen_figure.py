#!/usr/bin/env python3
"""
Script para verificar definitivamente el origen de Figure_1.png
Analiza metadatos, contenido, y correlación con datos oficiales
para asegurar que es el gráfico correcto del análisis de umbrales.
"""

import os
import datetime
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import numpy as np

def obtener_metadatos_archivo(ruta_archivo):
    """Obtiene metadatos detallados de un archivo"""
    if not os.path.exists(ruta_archivo):
        return None
    
    stat = os.stat(ruta_archivo)
    return {
        'ruta': ruta_archivo,
        'tamaño_bytes': stat.st_size,
        'tamaño_kb': round(stat.st_size / 1024, 2),
        'fecha_creacion': datetime.datetime.fromtimestamp(stat.st_ctime),
        'fecha_modificacion': datetime.datetime.fromtimestamp(stat.st_mtime),
        'fecha_acceso': datetime.datetime.fromtimestamp(stat.st_atime)
    }

def analizar_imagen_contenido(ruta_imagen):
    """Analiza el contenido visual de la imagen"""
    try:
        img = mpimg.imread(ruta_imagen)
        return {
            'dimensiones': img.shape,
            'tipo_imagen': 'RGB' if len(img.shape) == 3 and img.shape[2] == 3 else 'RGBA' if len(img.shape) == 3 and img.shape[2] == 4 else 'Grayscale',
            'rango_valores': f'{img.min():.3f} - {img.max():.3f}',
            'es_heatmap': detectar_heatmap(img)
        }
    except Exception as e:
        return {'error': str(e)}

def detectar_heatmap(img):
    """Detecta si la imagen parece ser un heatmap basado en patrones de color"""
    if len(img.shape) != 3:
        return False
    
    # Analizar variación de colores en diferentes regiones
    h, w = img.shape[:2]
    
    # Dividir imagen en cuadrantes y analizar variación de color
    cuadrantes = [
        img[:h//2, :w//2],  # Superior izquierdo
        img[:h//2, w//2:],  # Superior derecho
        img[h//2:, :w//2],  # Inferior izquierdo
        img[h//2:, w//2:]   # Inferior derecho
    ]
    
    variaciones = []
    for cuad in cuadrantes:
        # Calcular variación de color promedio
        var_r = np.var(cuad[:,:,0])
        var_g = np.var(cuad[:,:,1])
        var_b = np.var(cuad[:,:,2])
        variaciones.append(var_r + var_g + var_b)
    
    # Si hay alta variación de colores, probablemente es un heatmap
    variacion_promedio = np.mean(variaciones)
    return variacion_promedio > 0.01  # Umbral empírico

def verificar_correlacion_datos():
    """Verifica correlación con datos oficiales del análisis"""
    archivos_oficiales = {
        'puntos_transicion': 'puntos_transicion_riemann_siegel.csv',
        'resultados_fina': 'calibracion_fina_resultados.csv',
        'configuracion': 'configuracion_ajuste_fino.csv'
    }
    
    datos_correlacion = {}
    
    for nombre, archivo in archivos_oficiales.items():
        if os.path.exists(archivo):
            try:
                df = pd.read_csv(archivo)
                metadatos = obtener_metadatos_archivo(archivo)
                datos_correlacion[nombre] = {
                    'existe': True,
                    'filas': len(df),
                    'columnas': list(df.columns),
                    'fecha_creacion': metadatos['fecha_creacion'],
                    'fecha_modificacion': metadatos['fecha_modificacion'],
                    'muestra': df.head(2).to_dict('records') if len(df) > 0 else []
                }
            except Exception as e:
                datos_correlacion[nombre] = {'existe': True, 'error': str(e)}
        else:
            datos_correlacion[nombre] = {'existe': False}
    
    return datos_correlacion

def generar_grafico_referencia():
    """Genera un gráfico de referencia basado en los datos oficiales"""
    try:
        # Intentar cargar datos de transición
        if os.path.exists('puntos_transicion_riemann_siegel.csv'):
            df = pd.read_csv('puntos_transicion_riemann_siegel.csv')
            
            # Crear un heatmap simple de referencia
            plt.figure(figsize=(10, 6))
            
            # Crear matriz para heatmap
            k_values = sorted(df['K'].unique())
            lambda_values = sorted(df['Lambda'].unique())
            
            # Matriz de éxito (1) o fallo (0)
            matriz = np.zeros((len(k_values), len(lambda_values)))
            
            for i, k in enumerate(k_values):
                for j, lam in enumerate(lambda_values):
                    fila = df[(df['K'] == k) & (df['Lambda'] == lam)]
                    if len(fila) > 0:
                        # 1 si último exitoso es 'original', 0 si no
                        matriz[i, j] = 1 if fila.iloc[0]['ultimo_exitoso'] == 'original' else 0
            
            plt.imshow(matriz, cmap='RdYlGn', aspect='auto')
            plt.colorbar(label='Éxito (1) / Fallo (0)')
            plt.xticks(range(len(lambda_values)), [f'{lam:.1f}' for lam in lambda_values])
            plt.yticks(range(len(k_values)), k_values)
            plt.xlabel('Lambda')
            plt.ylabel('K')
            plt.title('Mapa de Transición - Referencia Oficial')
            
            # Guardar como referencia
            plt.savefig('referencia_transicion_temp.png', dpi=150, bbox_inches='tight')
            plt.close()
            
            return True, f'Generado con {len(df)} configuraciones'
        else:
            return False, 'No se encontró archivo de datos'
    except Exception as e:
        return False, f'Error: {str(e)}'

def comparar_con_graficos_oficiales():
    """Compara con gráficos oficiales conocidos"""
    graficos_oficiales = {
        'calibracion_fina_transicion.png': 'Gráfico oficial del análisis de umbrales',
        'analisis_barrido_hibrido.png': 'Análisis del barrido híbrido',
        'distribucion_errores_hibrido.png': 'Distribución de errores'
    }
    
    comparacion = {}
    
    for archivo, descripcion in graficos_oficiales.items():
        if os.path.exists(archivo):
            metadatos = obtener_metadatos_archivo(archivo)
            comparacion[archivo] = {
                'existe': True,
                'descripcion': descripcion,
                'tamaño_kb': metadatos['tamaño_kb'],
                'fecha_creacion': metadatos['fecha_creacion'],
                'fecha_modificacion': metadatos['fecha_modificacion']
            }
        else:
            comparacion[archivo] = {'existe': False, 'descripcion': descripcion}
    
    return comparacion

def main():
    print("=" * 70)
    print("🔍 VERIFICACIÓN DEFINITIVA: Figure_1.png")
    print("🎯 Asegurando que es el gráfico correcto del análisis de umbrales")
    print("=" * 70)
    
    # 1. Análisis básico del archivo
    figure_path = "Analisis de Resultados del barrido con lookup hibrido/2123/Figure_1.png"
    print("\n📊 1. ANÁLISIS DEL ARCHIVO OBJETIVO:")
    print("-" * 50)
    
    metadatos_figure = obtener_metadatos_archivo(figure_path)
    if not metadatos_figure:
        print("  ❌ ERROR: Figure_1.png no encontrado")
        return
    
    print(f"  📄 Archivo: {os.path.basename(figure_path)}")
    print(f"  📏 Tamaño: {metadatos_figure['tamaño_kb']} KB")
    print(f"  📅 Creado: {metadatos_figure['fecha_creacion']}")
    print(f"  📅 Modificado: {metadatos_figure['fecha_modificacion']}")
    
    # 2. Análisis del contenido visual
    print("\n🖼️  2. ANÁLISIS DEL CONTENIDO VISUAL:")
    print("-" * 50)
    
    contenido = analizar_imagen_contenido(figure_path)
    if 'error' in contenido:
        print(f"  ❌ Error al analizar imagen: {contenido['error']}")
    else:
        print(f"  📐 Dimensiones: {contenido['dimensiones']}")
        print(f"  🎨 Tipo: {contenido['tipo_imagen']}")
        print(f"  📊 Rango valores: {contenido['rango_valores']}")
        print(f"  🔥 Es heatmap: {'✅ SÍ' if contenido['es_heatmap'] else '❌ NO'}")
    
    # 3. Correlación con datos oficiales
    print("\n📈 3. CORRELACIÓN CON DATOS OFICIALES:")
    print("-" * 50)
    
    correlacion = verificar_correlacion_datos()
    
    for nombre, info in correlacion.items():
        if info['existe']:
            if 'error' in info:
                print(f"  📄 {nombre}: ❌ Error - {info['error']}")
            else:
                print(f"  📄 {nombre}: ✅ {info['filas']} filas")
                print(f"      📅 Creado: {info['fecha_creacion']}")
                if info['muestra']:
                    print(f"      🔍 Muestra: {info['muestra'][0]}")
        else:
            print(f"  📄 {nombre}: ❌ No existe")
    
    # 4. Comparación temporal con archivos oficiales
    print("\n⏰ 4. COMPARACIÓN CON GRÁFICOS OFICIALES:")
    print("-" * 50)
    
    comparacion = comparar_con_graficos_oficiales()
    
    for archivo, info in comparacion.items():
        if info['existe']:
            diff_tiempo = abs((metadatos_figure['fecha_creacion'] - info['fecha_creacion']).total_seconds())
            print(f"  📊 {archivo}:")
            print(f"      📏 Tamaño: {info['tamaño_kb']} KB (vs {metadatos_figure['tamaño_kb']} KB)")
            print(f"      📅 Creado: {info['fecha_creacion']}")
            print(f"      ⏱️  Diferencia: {diff_tiempo:.0f} segundos")
            
            if diff_tiempo < 300:  # 5 minutos
                print(f"      ✅ MISMO PROCESO (< 5 min diferencia)")
            else:
                print(f"      ⚠️  PROCESOS DIFERENTES (> 5 min diferencia)")
        else:
            print(f"  📊 {archivo}: ❌ No existe")
    
    # 5. Generar gráfico de referencia
    print("\n🎯 5. GENERACIÓN DE REFERENCIA:")
    print("-" * 50)
    
    ref_generada, ref_info = generar_grafico_referencia()
    if ref_generada:
        print(f"  ✅ Gráfico de referencia generado: {ref_info}")
        print(f"  📄 Archivo: referencia_transicion_temp.png")
        
        # Comparar tamaños
        if os.path.exists('referencia_transicion_temp.png'):
            meta_ref = obtener_metadatos_archivo('referencia_transicion_temp.png')
            print(f"  📏 Tamaño referencia: {meta_ref['tamaño_kb']} KB")
            print(f"  📏 Tamaño Figure_1: {metadatos_figure['tamaño_kb']} KB")
            
            ratio = metadatos_figure['tamaño_kb'] / meta_ref['tamaño_kb']
            if 0.5 < ratio < 2.0:
                print(f"  ✅ TAMAÑOS SIMILARES (ratio: {ratio:.2f})")
            else:
                print(f"  ⚠️  TAMAÑOS MUY DIFERENTES (ratio: {ratio:.2f})")
    else:
        print(f"  ❌ No se pudo generar referencia: {ref_info}")
    
    # 6. VEREDICTO FINAL
    print("\n" + "=" * 70)
    print("🏆 VEREDICTO FINAL:")
    print("=" * 70)
    
    # Criterios de evaluación
    criterios_cumplidos = 0
    total_criterios = 5
    
    print("\n📋 CRITERIOS DE VALIDACIÓN:")
    
    # Criterio 1: Existe y es imagen válida
    if metadatos_figure and 'error' not in contenido:
        print("  ✅ 1. Archivo existe y es imagen válida")
        criterios_cumplidos += 1
    else:
        print("  ❌ 1. Archivo no existe o imagen inválida")
    
    # Criterio 2: Correlación temporal con datos oficiales
    if correlacion.get('puntos_transicion', {}).get('existe', False):
        fecha_csv = correlacion['puntos_transicion']['fecha_creacion']
        diff = abs((metadatos_figure['fecha_creacion'] - fecha_csv).total_seconds())
        if diff < 3600:  # 1 hora
            print(f"  ✅ 2. Correlación temporal con datos oficiales ({diff:.0f}s)")
            criterios_cumplidos += 1
        else:
            print(f"  ❌ 2. Sin correlación temporal ({diff:.0f}s diferencia)")
    else:
        print("  ❌ 2. No hay datos oficiales para comparar")
    
    # Criterio 3: Es un heatmap (esperado para análisis de umbrales)
    if contenido.get('es_heatmap', False):
        print("  ✅ 3. Contenido visual es heatmap (esperado)")
        criterios_cumplidos += 1
    else:
        print("  ❌ 3. No parece ser un heatmap")
    
    # Criterio 4: Tamaño razonable para gráfico científico
    if 50 < metadatos_figure['tamaño_kb'] < 500:
        print(f"  ✅ 4. Tamaño razonable ({metadatos_figure['tamaño_kb']} KB)")
        criterios_cumplidos += 1
    else:
        print(f"  ❌ 4. Tamaño inusual ({metadatos_figure['tamaño_kb']} KB)")
    
    # Criterio 5: Dimensiones apropiadas
    if 'dimensiones' in contenido:
        h, w = contenido['dimensiones'][:2]
        if 400 < h < 2000 and 400 < w < 2000:
            print(f"  ✅ 5. Dimensiones apropiadas ({w}x{h})")
            criterios_cumplidos += 1
        else:
            print(f"  ❌ 5. Dimensiones inusuales ({w}x{h})")
    else:
        print("  ❌ 5. No se pudieron obtener dimensiones")
    
    # Resultado final
    porcentaje = (criterios_cumplidos / total_criterios) * 100
    print(f"\n📊 PUNTUACIÓN: {criterios_cumplidos}/{total_criterios} ({porcentaje:.0f}%)")
    
    if porcentaje >= 80:
        print("\n🎯 CONCLUSIÓN: ✅ ALTAMENTE PROBABLE que Figure_1.png sea del análisis de umbrales")
        print("   Recomendación: USAR este gráfico como referencia")
    elif porcentaje >= 60:
        print("\n🤔 CONCLUSIÓN: ⚠️  POSIBLEMENTE sea del análisis de umbrales")
        print("   Recomendación: Verificar manualmente o regenerar gráfico oficial")
    else:
        print("\n❌ CONCLUSIÓN: ❌ IMPROBABLE que sea del análisis de umbrales")
        print("   Recomendación: NO USAR, buscar o regenerar gráfico oficial")
    
    # Limpiar archivo temporal
    if os.path.exists('referencia_transicion_temp.png'):
        os.remove('referencia_transicion_temp.png')
    
    print("\n" + "=" * 70)

if __name__ == "__main__":
    main()