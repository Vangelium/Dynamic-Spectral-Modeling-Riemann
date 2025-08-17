import json
import pandas as pd
import numpy as np
import os
from datetime import datetime
import hashlib

def cargar_config_operativa():
    """Carga la configuración operativa canónica"""
    with open('config_operativa.json', 'r') as f:
        return json.load(f)

def md5_file(filepath):
    """Calcula MD5 de un archivo"""
    hash_md5 = hashlib.md5()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hash_md5.update(chunk)
    return hash_md5.hexdigest()

def aplicar_criterios_rs_hibrido(config, datos_entrada):
    """Aplica criterios de decisión RS vs híbrido basados en Tc_ref"""
    tc_ref = config['tc_canonico']['Tc_ref']
    criterios = config['criterios_decision']['corte_rs_vs_hibrido']
    
    umbral_tc = criterios['umbral_tc_absoluto']
    
    print(f"📊 Aplicando criterios RS vs Híbrido:")
    print(f"  Tc_ref canónico: {tc_ref:.6f}")
    print(f"  Umbral de corte: {umbral_tc:.6f}")
    
    # Clasificar configuraciones
    decisiones = []
    
    for archivo in datos_entrada:
        if not os.path.exists(archivo):
            continue
            
        print(f"\n🔍 Procesando: {archivo}")
        
        try:
            df = pd.read_csv(archivo)
            
            # Buscar columna Tc
            tc_col = None
            for col in ['Tc_model', 'Tc_estimado', 'Tc', 'tc_estimate']:
                if col in df.columns:
                    tc_col = col
                    break
            
            if tc_col is None:
                print(f"  ⚠️  No se encontró columna Tc")
                continue
                
            print(f"  ✅ Columna Tc: {tc_col}")
            
            # Aplicar decisiones
            df_valid = df[pd.to_numeric(df[tc_col], errors='coerce').notna()].copy()
            df_valid[tc_col] = df_valid[tc_col].astype(float)
            
            # Clasificar cada configuración
            df_valid['metodo_recomendado'] = df_valid[tc_col].apply(
                lambda tc: 'riemann_siegel' if tc < umbral_tc else 'hibrido'
            )
            
            df_valid['diferencia_tc_ref'] = df_valid[tc_col] - tc_ref
            df_valid['factor_tc_ref'] = df_valid[tc_col] / tc_ref
            
            # Estadísticas por método
            rs_count = (df_valid['metodo_recomendado'] == 'riemann_siegel').sum()
            hibrido_count = (df_valid['metodo_recomendado'] == 'hibrido').sum()
            
            print(f"  📈 Riemann-Siegel: {rs_count} configuraciones")
            print(f"  📈 Híbrido: {hibrido_count} configuraciones")
            
            # Guardar decisiones
            decision_data = {
                'archivo': archivo,
                'tc_column': tc_col,
                'total_configuraciones': len(df_valid),
                'rs_recomendadas': int(rs_count),
                'hibrido_recomendadas': int(hibrido_count),
                'tc_promedio': float(df_valid[tc_col].mean()),
                'tc_std': float(df_valid[tc_col].std()),
                'configuraciones': df_valid[['K', 'Lambda', tc_col, 'metodo_recomendado', 
                                           'diferencia_tc_ref', 'factor_tc_ref']].to_dict('records')
            }
            
            decisiones.append(decision_data)
            
            # Guardar archivo con decisiones
            output_file = f"decisiones_canonicas_{os.path.splitext(os.path.basename(archivo))[0]}.csv"
            df_valid.to_csv(output_file, index=False)
            print(f"  💾 Guardado: {output_file}")
            
        except Exception as e:
            print(f"  ❌ Error procesando {archivo}: {e}")
            continue
    
    return decisiones

def generar_resumen_decisiones(config, decisiones):
    """Genera resumen consolidado de todas las decisiones"""
    tc_ref = config['tc_canonico']['Tc_ref']
    
    # Estadísticas globales
    total_configs = sum(d['total_configuraciones'] for d in decisiones)
    total_rs = sum(d['rs_recomendadas'] for d in decisiones)
    total_hibrido = sum(d['hibrido_recomendadas'] for d in decisiones)
    
    # Crear resumen
    resumen = {
        'timestamp_utc': datetime.utcnow().strftime('%Y-%m-%dT%H:%M:%SZ'),
        'tc_ref_canonico': tc_ref,
        'criterios_aplicados': config['criterios_decision']['corte_rs_vs_hibrido'],
        'estadisticas_globales': {
            'total_configuraciones_evaluadas': total_configs,
            'riemann_siegel_recomendadas': total_rs,
            'hibrido_recomendadas': total_hibrido,
            'porcentaje_rs': (total_rs / total_configs * 100) if total_configs > 0 else 0,
            'porcentaje_hibrido': (total_hibrido / total_configs * 100) if total_configs > 0 else 0
        },
        'decisiones_por_archivo': decisiones,
        'validacion': {
            'total_archivos_procesados': len(decisiones),
            'configuraciones_clasificadas': total_configs,
            'criterios_aplicados_correctamente': total_configs > 0
        }
    }
    
    return resumen

def preparar_parametros_kernel_fejer(config):
    """Prepara parámetros para el kernel de Fejér"""
    tc_ref = config['tc_canonico']['Tc_ref']
    kernel_config = config['criterios_decision']['kernel_fejer']
    
    # Parámetros del kernel
    parametros_kernel = {
        'tc_referencia': tc_ref,
        'factor_suavizado': kernel_config['factor_suavizado'],
        'ventana_espectral': {
            'tipo': 'fejer',
            'ancho_banda': tc_ref * 0.1,  # 10% del Tc_ref
            'factor_normalizacion': 1.0 / tc_ref
        },
        'parametros_psi': {
            'dominio_x': [0, tc_ref * 2],
            'resolucion': 1000,
            'metodo_interpolacion': 'cubic_spline'
        },
        'configuracion_numerica': {
            'precision': config['parametros_operativos']['precision_numerica']['decimales_tc'],
            'tolerancia': config['parametros_operativos']['precision_numerica']['tolerancia_error']
        }
    }
    
    return parametros_kernel

def main():
    print("=== CONSOLIDACIÓN DE DECISIONES CANÓNICAS ===")
    
    # Cargar configuración
    print("📋 Cargando configuración operativa...")
    config = cargar_config_operativa()
    tc_ref = config['tc_canonico']['Tc_ref']
    print(f"✅ Tc_ref canónico: {tc_ref:.8f}")
    
    # Archivos de entrada
    archivos_entrada = [
        'calibracion_fina_resultados.csv',
        'sweep_results.csv',
        'resultados_barrido_extendido_20250815_223454.csv'
    ]
    
    # Aplicar criterios de decisión
    print("\n🎯 Aplicando criterios de decisión...")
    decisiones = aplicar_criterios_rs_hibrido(config, archivos_entrada)
    
    # Generar resumen
    print("\n📊 Generando resumen consolidado...")
    resumen = generar_resumen_decisiones(config, decisiones)
    
    # Preparar parámetros del kernel
    print("\n🔧 Preparando parámetros del kernel de Fejér...")
    parametros_kernel = preparar_parametros_kernel_fejer(config)
    
    # Guardar resultados
    timestamp = datetime.utcnow().strftime('%Y%m%d_%H%M%S')
    
    # Resumen de decisiones
    resumen_file = f'resumen_decisiones_canonicas_{timestamp}.json'
    with open(resumen_file, 'w') as f:
        json.dump(resumen, f, indent=2)
    
    # Parámetros del kernel
    kernel_file = f'parametros_kernel_fejer_{timestamp}.json'
    with open(kernel_file, 'w') as f:
        json.dump(parametros_kernel, f, indent=2)
    
    # Provenance
    provenance = {
        'timestamp_utc': datetime.utcnow().strftime('%Y-%m-%dT%H:%M:%SZ'),
        'operation': 'consolidar_decisiones_canonicas',
        'tc_ref_usado': tc_ref,
        'archivos_procesados': len(decisiones),
        'configuraciones_clasificadas': resumen['estadisticas_globales']['total_configuraciones_evaluadas'],
        'outputs': {
            resumen_file: md5_file(resumen_file),
            kernel_file: md5_file(kernel_file)
        },
        'config_source_md5': md5_file('config_operativa.json')
    }
    
    provenance_file = f'provenance_decisiones_canonicas_{timestamp}.json'
    with open(provenance_file, 'w') as f:
        json.dump(provenance, f, indent=2)
    
    # Reporte final
    print(f"\n✅ CONSOLIDACIÓN COMPLETADA:")
    print(f"  📄 {resumen_file}")
    print(f"  📄 {kernel_file}")
    print(f"  📄 {provenance_file}")
    
    print(f"\n📈 ESTADÍSTICAS FINALES:")
    stats = resumen['estadisticas_globales']
    print(f"  Total configuraciones: {stats['total_configuraciones_evaluadas']}")
    print(f"  Riemann-Siegel: {stats['riemann_siegel_recomendadas']} ({stats['porcentaje_rs']:.1f}%)")
    print(f"  Híbrido: {stats['hibrido_recomendadas']} ({stats['porcentaje_hibrido']:.1f}%)")
    
    print(f"\n🔧 KERNEL DE FEJÉR:")
    print(f"  Tc referencia: {parametros_kernel['tc_referencia']:.6f}")
    print(f"  Ancho de banda: {parametros_kernel['ventana_espectral']['ancho_banda']:.6f}")
    print(f"  Resolución ψ(x): {parametros_kernel['parametros_psi']['resolucion']}")
    
    return resumen, parametros_kernel

if __name__ == '__main__':
    main()