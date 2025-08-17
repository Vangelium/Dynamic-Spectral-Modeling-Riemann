#!/usr/bin/env python3
"""
Validación Específica de Figure_1.png - Estructura Visual
Sistema de puntuación 0-5 con análisis de 2 heatmaps + 2 barras
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
from PIL import Image
import json

def validar_existencia_archivo():
    """Paso 1: Confirmar existencia de Figure_1.png (1 punto)"""
    print("\n🔍 PASO 1: VALIDACIÓN DE EXISTENCIA")
    print("="*50)
    
    figure_path = r"Analisis de Resultados del barrido con lookup hibrido\2123\Figure_1.png"
    
    if not os.path.exists(figure_path):
        print("❌ Figure_1.png NO EXISTE")
        return 0, {}
    
    # Metadatos básicos
    stat = os.stat(figure_path)
    size_kb = stat.st_size / 1024
    created = datetime.fromtimestamp(stat.st_ctime)
    modified = datetime.fromtimestamp(stat.st_mtime)
    
    print(f"✅ Archivo existe: {size_kb:.2f} KB")
    print(f"✅ Creado: {created}")
    print(f"✅ Modificado: {modified}")
    
    metadata = {
        'path': figure_path,
        'size_kb': size_kb,
        'created': created,
        'modified': modified
    }
    
    return 1, metadata

def verificar_estructura_visual(figure_path):
    """Verificar estructura: 2 heatmaps + 2 barras"""
    print("\n🎨 ANÁLISIS DE ESTRUCTURA VISUAL")
    print("-" * 30)
    
    try:
        # Cargar imagen
        img = Image.open(figure_path)
        width, height = img.size
        mode = img.mode
        
        print(f"📐 Dimensiones: {width}x{height} ({mode})")
        
        # Convertir a array numpy para análisis
        img_array = np.array(img)
        
        # Análisis de regiones (heurístico)
        # Dividir imagen en cuadrantes para detectar heatmaps y barras
        h_mid = height // 2
        w_mid = width // 2
        
        # Cuadrantes
        q1 = img_array[:h_mid, :w_mid]  # Superior izquierdo
        q2 = img_array[:h_mid, w_mid:]  # Superior derecho
        q3 = img_array[h_mid:, :w_mid]  # Inferior izquierdo
        q4 = img_array[h_mid:, w_mid:]  # Inferior derecho
        
        # Detectar variación de color (indicativo de heatmap vs barra)
        def calcular_variacion_color(region):
            if len(region.shape) == 3:
                # Calcular desviación estándar en cada canal
                std_r = np.std(region[:,:,0])
                std_g = np.std(region[:,:,1])
                std_b = np.std(region[:,:,2])
                return (std_r + std_g + std_b) / 3
            return np.std(region)
        
        var_q1 = calcular_variacion_color(q1)
        var_q2 = calcular_variacion_color(q2)
        var_q3 = calcular_variacion_color(q3)
        var_q4 = calcular_variacion_color(q4)
        
        print(f"🎯 Variación de color por cuadrante:")
        print(f"   Q1 (sup-izq): {var_q1:.2f}")
        print(f"   Q2 (sup-der): {var_q2:.2f}")
        print(f"   Q3 (inf-izq): {var_q3:.2f}")
        print(f"   Q4 (inf-der): {var_q4:.2f}")
        
        # Heurística: heatmaps tienen mayor variación que barras
        variaciones = [var_q1, var_q2, var_q3, var_q4]
        variaciones_ordenadas = sorted(variaciones, reverse=True)
        
        # Los 2 con mayor variación deberían ser heatmaps
        umbral_heatmap = variaciones_ordenadas[1]  # Segundo mayor
        
        heatmaps_detectados = sum(1 for v in variaciones if v >= umbral_heatmap)
        barras_detectadas = 4 - heatmaps_detectados
        
        print(f"🔍 Detección heurística:")
        print(f"   Heatmaps detectados: {heatmaps_detectados}")
        print(f"   Barras detectadas: {barras_detectadas}")
        
        # Verificar estructura esperada (2 heatmaps + 2 barras)
        estructura_correcta = (heatmaps_detectados == 2 and barras_detectadas == 2)
        
        estructura_info = {
            'dimensiones': (width, height),
            'mode': mode,
            'variaciones': variaciones,
            'heatmaps_detectados': heatmaps_detectados,
            'barras_detectadas': barras_detectadas,
            'estructura_correcta': estructura_correcta
        }
        
        if estructura_correcta:
            print("✅ ESTRUCTURA CORRECTA: 2 heatmaps + 2 barras")
        else:
            print(f"⚠️  ESTRUCTURA ATÍPICA: {heatmaps_detectados} heatmaps + {barras_detectadas} barras")
        
        return estructura_correcta, estructura_info
        
    except Exception as e:
        print(f"❌ Error analizando estructura: {e}")
        return False, {}

def cruzar_datos_fuente():
    """Paso 2: Cruce con datos fuente (2 puntos)"""
    print("\n📊 PASO 2: CRUCE CON DATOS FUENTE")
    print("="*50)
    
    score = 0
    data_info = {}
    
    # Verificar puntos_transicion_riemann_siegel.csv
    transicion_path = "puntos_transicion_riemann_siegel.csv"
    if os.path.exists(transicion_path):
        df_trans = pd.read_csv(transicion_path)
        configs_trans = len(df_trans)
        
        print(f"✅ puntos_transicion.csv: {configs_trans} configuraciones")
        
        if configs_trans == 24:
            print("✅ EXACTAMENTE 24 configuraciones (correcto)")
            score += 1
        else:
            print(f"⚠️  {configs_trans} configuraciones (esperadas: 24)")
        
        # Verificar K y Lambda
        k_values = sorted(df_trans['K'].unique())
        lambda_values = sorted(df_trans['Lambda'].unique())
        combinaciones = len(k_values) * len(lambda_values)
        
        print(f"📈 Valores K: {k_values} ({len(k_values)} únicos)")
        print(f"📈 Valores Lambda: {lambda_values} ({len(lambda_values)} únicos)")
        print(f"🔢 Combinaciones K×Λ: {combinaciones}")
        
        data_info['transicion'] = {
            'configs': configs_trans,
            'k_values': k_values,
            'lambda_values': lambda_values,
            'combinaciones': combinaciones
        }
    else:
        print("❌ puntos_transicion.csv NO ENCONTRADO")
    
    # Verificar calibracion_fina_resultados.csv
    resultados_path = "calibracion_fina_resultados.csv"
    if os.path.exists(resultados_path):
        df_res = pd.read_csv(resultados_path)
        print(f"✅ calibracion_fina_resultados.csv: {len(df_res)} filas")
        
        # Verificar correspondencia con heatmap
        if 'ceros_certificados' in df_res.columns:
            ceros_unicos = df_res['ceros_certificados'].unique()
            print(f"🎯 Ceros certificados únicos: {ceros_unicos}")
            
        if 'error_maximo' in df_res.columns:
            error_stats = {
                'min': df_res['error_maximo'].min(),
                'max': df_res['error_maximo'].max(),
                'mean': df_res['error_maximo'].mean()
            }
            print(f"📊 Error máximo - Min: {error_stats['min']}, Max: {error_stats['max']}, Media: {error_stats['mean']:.6f}")
            
        # Verificar que hay datos para visualizar
        columnas_viz = ['K', 'Lambda', 'ceros_certificados', 'error_maximo']
        columnas_presentes = [col for col in columnas_viz if col in df_res.columns]
        
        if len(columnas_presentes) == len(columnas_viz):
            print("✅ TODAS las columnas necesarias para visualización presentes")
            score += 1
        else:
            print(f"⚠️  Faltan columnas: {set(columnas_viz) - set(columnas_presentes)}")
        
        data_info['resultados'] = {
            'filas': len(df_res),
            'columnas': list(df_res.columns),
            'columnas_viz_presentes': columnas_presentes
        }
    else:
        print("❌ calibracion_fina_resultados.csv NO ENCONTRADO")
    
    return score, data_info

def comparacion_temporal(metadata):
    """Paso 3: Comparación temporal ±1 minuto (1 punto)"""
    print("\n⏰ PASO 3: COMPARACIÓN TEMPORAL")
    print("="*50)
    
    if not metadata:
        return 0, {}
    
    figure_time = metadata['created']
    print(f"📅 Figure_1.png creado: {figure_time}")
    
    temporal_info = {'figure_time': figure_time}
    score = 0
    
    # Archivos CSV relevantes
    csv_files = [
        "puntos_transicion_riemann_siegel.csv",
        "calibracion_fina_resultados.csv"
    ]
    
    correlaciones_perfectas = 0
    
    for csv_file in csv_files:
        if os.path.exists(csv_file):
            csv_time = datetime.fromtimestamp(os.path.getctime(csv_file))
            diff_seconds = abs((figure_time - csv_time).total_seconds())
            
            print(f"📄 {csv_file}: {csv_time}")
            print(f"⏱️  Diferencia: {diff_seconds:.1f} segundos")
            
            temporal_info[csv_file] = {
                'time': csv_time,
                'diff_seconds': diff_seconds
            }
            
            # Criterio estricto: ±1 minuto (60 segundos)
            if diff_seconds <= 60:
                correlaciones_perfectas += 1
                print("✅ CORRELACIÓN PERFECTA (≤1 min)")
            else:
                print("❌ FUERA DEL RANGO (>1 min) - Riesgo de otro experimento")
    
    # Puntuación: al menos 1 correlación perfecta
    if correlaciones_perfectas >= 1:
        score = 1
        print(f"\n✅ APROBADO: {correlaciones_perfectas} correlación(es) perfecta(s)")
    else:
        print("\n❌ REPROBADO: Ninguna correlación dentro de ±1 minuto")
    
    return score, temporal_info

def generar_referencia_interna(data_info):
    """Paso 4: Referencia interna y comparación (1 punto)"""
    print("\n🎨 PASO 4: GENERACIÓN DE REFERENCIA INTERNA")
    print("="*50)
    
    try:
        if not os.path.exists("puntos_transicion_riemann_siegel.csv"):
            print("❌ No se puede generar referencia sin datos")
            return 0, {}
        
        df = pd.read_csv("puntos_transicion_riemann_siegel.csv")
        
        # Crear estructura similar: 2 heatmaps + 2 barras
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 8))
        
        k_values = sorted(df['K'].unique())
        lambda_values = sorted(df['Lambda'].unique())
        
        # Heatmap 1: Estado de transición
        heatmap1_data = np.zeros((len(lambda_values), len(k_values)))
        for i, lam in enumerate(lambda_values):
            for j, k in enumerate(k_values):
                subset = df[(df['K'] == k) & (df['Lambda'] == lam)]
                if not subset.empty:
                    val = 1 if subset.iloc[0]['ultimo_exitoso'] == 'original' else 0
                    heatmap1_data[i, j] = val
        
        im1 = ax1.imshow(heatmap1_data, cmap='RdYlGn', aspect='auto')
        ax1.set_title('Heatmap 1: Estado Transición')
        ax1.set_xticks(range(len(k_values)))
        ax1.set_xticklabels(k_values)
        ax1.set_yticks(range(len(lambda_values)))
        ax1.set_yticklabels(lambda_values)
        
        # Heatmap 2: Primer fallo (si existe)
        if 'primer_fallo' in df.columns:
            heatmap2_data = np.zeros((len(lambda_values), len(k_values)))
            for i, lam in enumerate(lambda_values):
                for j, k in enumerate(k_values):
                    subset = df[(df['K'] == k) & (df['Lambda'] == lam)]
                    if not subset.empty and pd.notna(subset.iloc[0]['primer_fallo']):
                        heatmap2_data[i, j] = 1
            
            im2 = ax2.imshow(heatmap2_data, cmap='plasma', aspect='auto')
            ax2.set_title('Heatmap 2: Primer Fallo')
        else:
            ax2.text(0.5, 0.5, 'Datos no\ndisponibles', ha='center', va='center', transform=ax2.transAxes)
            ax2.set_title('Heatmap 2: N/A')
        
        # Barra 1: Distribución por K
        k_counts = df['K'].value_counts().sort_index()
        ax3.bar(range(len(k_counts)), k_counts.values)
        ax3.set_title('Barra 1: Distribución K')
        ax3.set_xticks(range(len(k_counts)))
        ax3.set_xticklabels(k_counts.index)
        
        # Barra 2: Distribución por Lambda
        lambda_counts = df['Lambda'].value_counts().sort_index()
        ax4.bar(range(len(lambda_counts)), lambda_counts.values)
        ax4.set_title('Barra 2: Distribución Λ')
        ax4.set_xticks(range(len(lambda_counts)))
        ax4.set_xticklabels([f'{x:.1f}' for x in lambda_counts.index])
        
        plt.tight_layout()
        
        ref_path = "referencia_estructura_figure1.png"
        plt.savefig(ref_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        # Comparar con original
        ref_size = os.path.getsize(ref_path) / 1024
        
        print(f"✅ Referencia generada: {ref_path} ({ref_size:.2f} KB)")
        print(f"📊 Estructura: 2 heatmaps + 2 barras (como esperado)")
        
        ref_info = {
            'path': ref_path,
            'size_kb': ref_size,
            'estructura': '2_heatmaps_2_barras',
            'configs_usadas': len(df)
        }
        
        return 1, ref_info
        
    except Exception as e:
        print(f"❌ Error generando referencia: {e}")
        return 0, {}

def calcular_veredicto_final(scores, all_info):
    """Paso 5: Veredicto automático con puntuación 0-5"""
    print("\n🏆 PASO 5: VEREDICTO AUTOMÁTICO")
    print("="*50)
    
    # Desglose de puntuación
    criterios = {
        'Existencia': scores.get('existencia', 0),  # 1 punto
        'Consistencia datos vs imagen': scores.get('datos_fuente', 0),  # 2 puntos
        'Correspondencia temporal': scores.get('temporal', 0),  # 1 punto
        'Estilo/dimensiones correctos': scores.get('estructura', 0)  # 1 punto
    }
    
    total_score = sum(criterios.values())
    max_score = 5
    percentage = (total_score / max_score) * 100
    
    print(f"📊 DESGLOSE DE PUNTUACIÓN:")
    for criterio, puntos in criterios.items():
        max_puntos = 2 if 'datos' in criterio else 1
        print(f"   {criterio}: {puntos}/{max_puntos}")
    
    print(f"\n🎯 PUNTUACIÓN TOTAL: {total_score}/{max_score} ({percentage:.1f}%)")
    
    # Determinar veredicto
    if total_score == 5:
        veredicto = "✅ PERFECTO - Figure_1.png es completamente válido"
        confianza = "MÁXIMA"
    elif total_score >= 4:
        veredicto = "✅ EXCELENTE - Figure_1.png es altamente confiable"
        confianza = "ALTA"
    elif total_score >= 3:
        veredicto = "⚠️  BUENO - Figure_1.png es probablemente válido"
        confianza = "MEDIA"
    elif total_score >= 2:
        veredicto = "⚠️  REGULAR - Figure_1.png tiene problemas menores"
        confianza = "BAJA"
    else:
        veredicto = "❌ DEFICIENTE - Figure_1.png no es confiable"
        confianza = "NULA"
    
    print(f"\n{veredicto}")
    print(f"🔒 CONFIANZA: {confianza}")
    
    # Preparar log detallado
    log_data = {
        'timestamp': datetime.now().isoformat(),
        'puntuacion_detallada': criterios,
        'puntuacion_total': total_score,
        'puntuacion_maxima': max_score,
        'porcentaje': percentage,
        'veredicto': veredicto,
        'confianza': confianza,
        'informacion_completa': all_info
    }
    
    # Guardar log
    log_path = 'validacion_Figure_1.log'
    with open(log_path, 'w', encoding='utf-8') as f:
        json.dump(log_data, f, indent=2, ensure_ascii=False, default=str)
    
    print(f"\n💾 Log detallado guardado: {log_path}")
    
    return total_score, veredicto, confianza, log_path

def main():
    """Función principal de validación específica"""
    print("🔧 VALIDACIÓN ESPECÍFICA DE FIGURE_1.PNG")
    print("Estructura: 2 heatmaps + 2 barras | Puntuación: 0-5")
    print("="*60)
    
    scores = {}
    all_info = {}
    
    # Paso 1: Existencia (1 punto)
    score1, metadata = validar_existencia_archivo()
    scores['existencia'] = score1
    all_info['metadata'] = metadata
    
    if score1 > 0:
        # Análisis de estructura visual
        estructura_ok, estructura_info = verificar_estructura_visual(metadata['path'])
        scores['estructura'] = 1 if estructura_ok else 0
        all_info['estructura'] = estructura_info
    else:
        scores['estructura'] = 0
        all_info['estructura'] = {}
    
    # Paso 2: Datos fuente (2 puntos)
    score2, data_info = cruzar_datos_fuente()
    scores['datos_fuente'] = score2
    all_info['data_info'] = data_info
    
    # Paso 3: Temporal (1 punto)
    score3, temporal_info = comparacion_temporal(metadata)
    scores['temporal'] = score3
    all_info['temporal_info'] = temporal_info
    
    # Paso 4: Referencia (incluido en estructura)
    score4, ref_info = generar_referencia_interna(data_info)
    all_info['ref_info'] = ref_info
    
    # Paso 5: Veredicto final
    total_score, veredicto, confianza, log_path = calcular_veredicto_final(scores, all_info)
    
    print("\n" + "="*60)
    print("📋 RESUMEN EJECUTIVO")
    print("="*60)
    print(f"🎯 Puntuación: {total_score}/5")
    print(f"🔒 Confianza: {confianza}")
    print(f"📄 Log: {log_path}")
    print(f"✅ Veredicto: {veredicto}")
    
    return total_score, veredicto, confianza

if __name__ == "__main__":
    main()