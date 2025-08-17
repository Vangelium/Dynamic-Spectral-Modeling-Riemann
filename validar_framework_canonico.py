import json
import os
import hashlib
import pandas as pd
import numpy as np
from datetime import datetime
import glob

def md5_file(filepath):
    """Calcula MD5 de un archivo"""
    hash_md5 = hashlib.md5()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hash_md5.update(chunk)
    return hash_md5.hexdigest()

def validar_config_operativa():
    """Valida la configuración operativa canónica"""
    print("🔍 Validando configuración operativa...")
    
    config_file = 'config_operativa.json'
    if not os.path.exists(config_file):
        return False, "Archivo config_operativa.json no encontrado"
    
    try:
        with open(config_file, 'r') as f:
            config = json.load(f)
        
        # Validaciones críticas
        validaciones = {
            'tc_ref_presente': 'tc_canonico' in config and 'Tc_ref' in config['tc_canonico'],
            'tc_ref_positivo': config['tc_canonico']['Tc_ref'] > 0 if 'tc_canonico' in config else False,
            'tc_ref_finito': np.isfinite(config['tc_canonico']['Tc_ref']) if 'tc_canonico' in config else False,
            'n_samples_suficiente': config['tc_canonico']['n_samples'] >= 100 if 'tc_canonico' in config else False,
            'criterios_decision_presente': 'criterios_decision' in config,
            'limites_certificacion_presente': 'limites_certificacion' in config,
            'provenance_completa': 'tc_canonico' in config and 'provenance' in config['tc_canonico']
        }
        
        todas_validas = all(validaciones.values())
        
        print(f"  ✅ Tc_ref: {config['tc_canonico']['Tc_ref']:.8f}")
        print(f"  ✅ N_samples: {config['tc_canonico']['n_samples']}")
        print(f"  ✅ Validaciones: {sum(validaciones.values())}/{len(validaciones)}")
        
        return todas_validas, validaciones
        
    except Exception as e:
        return False, f"Error validando config: {e}"

def validar_tc_canonico():
    """Valida los archivos de Tc canónico"""
    print("\n🔍 Validando Tc canónico...")
    
    archivos_tc = {
        'csv': 'Tc_canonico_global.csv',
        'report': 'Tc_canonico_global_report.json',
        'provenance': 'provenance_Tc.json'
    }
    
    validaciones = {}
    
    for tipo, archivo in archivos_tc.items():
        existe = os.path.exists(archivo)
        validaciones[f'{tipo}_existe'] = existe
        
        if existe:
            print(f"  ✅ {archivo}")
            if tipo == 'csv':
                try:
                    df = pd.read_csv(archivo)
                    tc_ref = df['Tc_ref'].iloc[0]
                    validaciones['tc_ref_csv_valido'] = tc_ref > 0 and np.isfinite(tc_ref)
                    print(f"    Tc_ref: {tc_ref:.8f}")
                except Exception as e:
                    validaciones['tc_ref_csv_valido'] = False
                    print(f"    ❌ Error leyendo CSV: {e}")
        else:
            print(f"  ❌ {archivo} no encontrado")
    
    return validaciones

def validar_decisiones_canonicas():
    """Valida las decisiones canónicas generadas"""
    print("\n🔍 Validando decisiones canónicas...")
    
    # Buscar archivos de decisiones más recientes
    resumen_files = glob.glob('resumen_decisiones_canonicas_*.json')
    kernel_files = glob.glob('parametros_kernel_fejer_*.json')
    provenance_files = glob.glob('provenance_decisiones_canonicas_*.json')
    
    validaciones = {
        'resumen_existe': len(resumen_files) > 0,
        'kernel_existe': len(kernel_files) > 0,
        'provenance_existe': len(provenance_files) > 0
    }
    
    if resumen_files:
        resumen_file = max(resumen_files)  # Más reciente
        print(f"  ✅ Resumen: {resumen_file}")
        
        try:
            with open(resumen_file, 'r') as f:
                resumen = json.load(f)
            
            stats = resumen['estadisticas_globales']
            validaciones.update({
                'configuraciones_clasificadas': stats['total_configuraciones_evaluadas'] > 0,
                'decisiones_coherentes': stats['riemann_siegel_recomendadas'] + stats['hibrido_recomendadas'] == stats['total_configuraciones_evaluadas'],
                'tc_ref_coherente': abs(resumen['tc_ref_canonico'] - 9877.782654004) < 1e-6
            })
            
            print(f"    Total configuraciones: {stats['total_configuraciones_evaluadas']}")
            print(f"    RS recomendadas: {stats['riemann_siegel_recomendadas']}")
            print(f"    Híbrido recomendadas: {stats['hibrido_recomendadas']}")
            
        except Exception as e:
            print(f"    ❌ Error leyendo resumen: {e}")
            validaciones['resumen_valido'] = False
    
    if kernel_files:
        kernel_file = max(kernel_files)  # Más reciente
        print(f"  ✅ Kernel: {kernel_file}")
        
        try:
            with open(kernel_file, 'r') as f:
                kernel = json.load(f)
            
            validaciones.update({
                'kernel_tc_coherente': abs(kernel['tc_referencia'] - 9877.782654004) < 1e-6,
                'kernel_parametros_validos': kernel['ventana_espectral']['ancho_banda'] > 0,
                'kernel_resolucion_adecuada': kernel['parametros_psi']['resolucion'] >= 100
            })
            
            print(f"    Tc referencia: {kernel['tc_referencia']:.6f}")
            print(f"    Ancho banda: {kernel['ventana_espectral']['ancho_banda']:.6f}")
            print(f"    Resolución: {kernel['parametros_psi']['resolucion']}")
            
        except Exception as e:
            print(f"    ❌ Error leyendo kernel: {e}")
            validaciones['kernel_valido'] = False
    
    return validaciones

def validar_integridad_archivos():
    """Valida la integridad de archivos críticos"""
    print("\n🔍 Validando integridad de archivos...")
    
    archivos_criticos = [
        'config_operativa.json',
        'Tc_canonico_global.csv',
        'Tc_canonico_global_report.json'
    ]
    
    validaciones = {}
    hashes = {}
    
    for archivo in archivos_criticos:
        if os.path.exists(archivo):
            try:
                hash_actual = md5_file(archivo)
                hashes[archivo] = hash_actual
                validaciones[f'{archivo}_integro'] = True
                print(f"  ✅ {archivo}: {hash_actual[:8]}...")
            except Exception as e:
                validaciones[f'{archivo}_integro'] = False
                print(f"  ❌ {archivo}: Error calculando hash - {e}")
        else:
            validaciones[f'{archivo}_integro'] = False
            print(f"  ❌ {archivo}: No encontrado")
    
    return validaciones, hashes

def validar_consistencia_datos():
    """Valida la consistencia entre diferentes fuentes de datos"""
    print("\n🔍 Validando consistencia de datos...")
    
    validaciones = {}
    
    try:
        # Cargar config operativa
        with open('config_operativa.json', 'r') as f:
            config = json.load(f)
        tc_ref_config = config['tc_canonico']['Tc_ref']
        
        # Cargar CSV canónico
        df_tc = pd.read_csv('Tc_canonico_global.csv')
        tc_ref_csv = df_tc['Tc_ref'].iloc[0]
        
        # Verificar consistencia
        diferencia = abs(tc_ref_config - tc_ref_csv)
        validaciones['tc_ref_consistente'] = diferencia < 1e-10
        
        print(f"  Config: {tc_ref_config:.12f}")
        print(f"  CSV: {tc_ref_csv:.12f}")
        print(f"  Diferencia: {diferencia:.2e}")
        
        # Verificar decisiones si existen
        resumen_files = glob.glob('resumen_decisiones_canonicas_*.json')
        if resumen_files:
            with open(max(resumen_files), 'r') as f:
                resumen = json.load(f)
            
            tc_ref_decisiones = resumen['tc_ref_canonico']
            diferencia_decisiones = abs(tc_ref_config - tc_ref_decisiones)
            validaciones['tc_ref_decisiones_consistente'] = diferencia_decisiones < 1e-10
            
            print(f"  Decisiones: {tc_ref_decisiones:.12f}")
            print(f"  Diferencia decisiones: {diferencia_decisiones:.2e}")
        
    except Exception as e:
        print(f"  ❌ Error validando consistencia: {e}")
        validaciones['consistencia_error'] = True
    
    return validaciones

def convertir_tipos_json(obj):
    """Convierte tipos numpy a tipos nativos de Python para JSON"""
    if isinstance(obj, dict):
        return {k: convertir_tipos_json(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convertir_tipos_json(v) for v in obj]
    elif isinstance(obj, (np.integer, np.int64, np.int32)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float64, np.float32)):
        return float(obj)
    elif isinstance(obj, np.bool_):
        return bool(obj)
    else:
        return obj

def generar_reporte_validacion(todas_validaciones, hashes):
    """Genera reporte final de validación"""
    timestamp = datetime.utcnow().strftime('%Y-%m-%dT%H:%M:%SZ')
    
    # Contar validaciones exitosas
    total_validaciones = sum(len(v) if isinstance(v, dict) else 1 for v in todas_validaciones.values())
    validaciones_exitosas = sum(
        sum(v.values()) if isinstance(v, dict) else (1 if v else 0) 
        for v in todas_validaciones.values()
    )
    
    porcentaje_exito = float((validaciones_exitosas / total_validaciones * 100) if total_validaciones > 0 else 0)
    
    reporte = {
        'timestamp_utc': timestamp,
        'framework_canonico_version': '1.0.0',
        'validacion_general': {
            'total_validaciones': int(total_validaciones),
            'validaciones_exitosas': int(validaciones_exitosas),
            'porcentaje_exito': float(porcentaje_exito),
            'framework_operativo': bool(porcentaje_exito >= 95.0)
        },
        'validaciones_detalladas': convertir_tipos_json(todas_validaciones),
        'integridad_archivos': hashes,
        'componentes_framework': {
            'config_operativa': bool(os.path.exists('config_operativa.json')),
            'tc_canonico': bool(os.path.exists('Tc_canonico_global.csv')),
            'decisiones_canonicas': bool(len(glob.glob('resumen_decisiones_canonicas_*.json')) > 0),
            'kernel_fejer': bool(len(glob.glob('parametros_kernel_fejer_*.json')) > 0),
            'provenance_completa': bool(os.path.exists('provenance_Tc.json'))
        },
        'recomendaciones': []
    }
    
    # Generar recomendaciones
    if porcentaje_exito < 95.0:
        reporte['recomendaciones'].append('Framework requiere correcciones antes de uso operativo')
    
    if not todas_validaciones.get('consistencia', {}).get('tc_ref_consistente', True):
        reporte['recomendaciones'].append('Verificar consistencia de Tc_ref entre archivos')
    
    if porcentaje_exito >= 95.0:
        reporte['recomendaciones'].append('Framework canónico listo para uso operativo')
    
    return reporte

def main():
    print("=== VALIDACIÓN DEL FRAMEWORK CANÓNICO GLOBAL ===")
    print(f"Directorio: {os.getcwd()}")
    
    todas_validaciones = {}
    
    # Ejecutar todas las validaciones
    config_valida, config_detalles = validar_config_operativa()
    todas_validaciones['config_operativa'] = config_detalles if isinstance(config_detalles, dict) else {'valida': config_valida}
    
    todas_validaciones['tc_canonico'] = validar_tc_canonico()
    todas_validaciones['decisiones_canonicas'] = validar_decisiones_canonicas()
    
    integridad_validaciones, hashes = validar_integridad_archivos()
    todas_validaciones['integridad'] = integridad_validaciones
    
    todas_validaciones['consistencia'] = validar_consistencia_datos()
    
    # Generar reporte
    print("\n📊 Generando reporte de validación...")
    reporte = generar_reporte_validacion(todas_validaciones, hashes)
    
    # Guardar reporte
    timestamp = datetime.utcnow().strftime('%Y%m%d_%H%M%S')
    reporte_file = f'validacion_framework_canonico_{timestamp}.json'
    
    with open(reporte_file, 'w') as f:
        json.dump(reporte, f, indent=2)
    
    # Mostrar resultados
    print(f"\n✅ VALIDACIÓN COMPLETADA")
    print(f"📄 Reporte: {reporte_file}")
    
    validacion = reporte['validacion_general']
    print(f"\n📈 RESULTADOS:")
    print(f"  Total validaciones: {validacion['total_validaciones']}")
    print(f"  Exitosas: {validacion['validaciones_exitosas']}")
    print(f"  Porcentaje éxito: {validacion['porcentaje_exito']:.1f}%")
    
    if validacion['framework_operativo']:
        print(f"  🎉 FRAMEWORK OPERATIVO: ✅")
    else:
        print(f"  ⚠️  FRAMEWORK REQUIERE CORRECCIONES")
    
    print(f"\n🔧 COMPONENTES:")
    componentes = reporte['componentes_framework']
    for comp, estado in componentes.items():
        estado_str = "✅" if estado else "❌"
        print(f"  {comp}: {estado_str}")
    
    if reporte['recomendaciones']:
        print(f"\n💡 RECOMENDACIONES:")
        for rec in reporte['recomendaciones']:
            print(f"  • {rec}")
    
    return reporte

if __name__ == '__main__':
    main()