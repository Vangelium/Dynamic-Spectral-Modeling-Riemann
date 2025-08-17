#!/usr/bin/env python3
"""
Crear archivo provenance.json con hashes MD5 de todos los archivos relevantes
Este script genera un archivo de procedencia con información detallada
de integridad y trazabilidad de los archivos del análisis.
"""

import hashlib
import json
import os
from datetime import datetime

def calcular_md5(archivo):
    """Calcular hash MD5 de un archivo"""
    hash_md5 = hashlib.md5()
    try:
        with open(archivo, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_md5.update(chunk)
        return hash_md5.hexdigest()
    except Exception as e:
        print(f"Error calculando MD5 para {archivo}: {e}")
        return None

def obtener_info_archivo(archivo):
    """Obtener información detallada de un archivo"""
    if not os.path.exists(archivo):
        return None
    
    stat = os.stat(archivo)
    return {
        "existe": True,
        "tamaño_bytes": stat.st_size,
        "tamaño_kb": round(stat.st_size / 1024, 2),
        "fecha_modificacion": datetime.fromtimestamp(stat.st_mtime).isoformat(),
        "fecha_acceso": datetime.fromtimestamp(stat.st_atime).isoformat(),
        "timestamp_modificacion": stat.st_mtime,
        "md5_hash": calcular_md5(archivo)
    }

def crear_provenance():
    """Crear archivo provenance.json completo"""
    print("=== CREACIÓN DE ARCHIVO PROVENANCE.JSON ===")
    print(f"Iniciado: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Archivos a incluir en la procedencia
    archivos_principales = [
        'configuracion_ajuste_fino.csv',
        'puntos_transicion_riemann_siegel.csv', 
        'calibracion_fina_resultados.csv',
        'Figure_1.png'
    ]
    
    # Archivos de respaldo y referencia
    archivos_secundarios = [
        'referencia_figure1.png',
        'referencia_estructura_figure1.png',
        'validacion_Figure_1.log',
        'validacion_figure1_log.json'
    ]
    
    provenance_data = {
        "metadata": {
            "version": "1.0",
            "generado_en": datetime.now().isoformat(),
            "generado_por": "crear_provenance.py",
            "proposito": "Trazabilidad y verificación de integridad para análisis de transición Riemann-Siegel",
            "descripcion": "Archivo de procedencia con hashes MD5 para validación de integridad de datos"
        },
        "archivos_principales": {},
        "archivos_secundarios": {},
        "sincronizacion_temporal": {},
        "resumen_integridad": {}
    }
    
    print("\nProcesando archivos principales...")
    for archivo in archivos_principales:
        print(f"  Procesando: {archivo}")
        info = obtener_info_archivo(archivo)
        if info:
            provenance_data["archivos_principales"][archivo] = info
            print(f"    ✓ MD5: {info['md5_hash']}")
            print(f"    ✓ Tamaño: {info['tamaño_kb']} KB")
        else:
            provenance_data["archivos_principales"][archivo] = {"existe": False}
            print(f"    ⚠ Archivo no encontrado")
    
    print("\nProcesando archivos secundarios...")
    for archivo in archivos_secundarios:
        if os.path.exists(archivo):
            print(f"  Procesando: {archivo}")
            info = obtener_info_archivo(archivo)
            if info:
                provenance_data["archivos_secundarios"][archivo] = info
                print(f"    ✓ MD5: {info['md5_hash']}")
    
    # Análisis de sincronización temporal
    print("\nAnalizando sincronización temporal...")
    tiempos = []
    for archivo, info in provenance_data["archivos_principales"].items():
        if info.get("existe", False):
            tiempos.append(info["timestamp_modificacion"])
    
    if len(tiempos) >= 2:
        tiempo_min = min(tiempos)
        tiempo_max = max(tiempos)
        diferencia = tiempo_max - tiempo_min
        
        provenance_data["sincronizacion_temporal"] = {
            "diferencia_maxima_segundos": round(diferencia, 1),
            "dentro_rango_60s": diferencia <= 60,
            "tiempo_minimo": datetime.fromtimestamp(tiempo_min).isoformat(),
            "tiempo_maximo": datetime.fromtimestamp(tiempo_max).isoformat(),
            "estado": "SINCRONIZADO" if diferencia <= 60 else "DESINCRONIZADO"
        }
        
        print(f"  Diferencia temporal máxima: {diferencia:.1f} segundos")
        print(f"  Estado: {provenance_data['sincronizacion_temporal']['estado']}")
    
    # Resumen de integridad
    archivos_existentes = sum(1 for info in provenance_data["archivos_principales"].values() if info.get("existe", False))
    total_archivos = len(archivos_principales)
    
    provenance_data["resumen_integridad"] = {
        "archivos_principales_existentes": archivos_existentes,
        "total_archivos_principales": total_archivos,
        "porcentaje_completitud": round((archivos_existentes / total_archivos) * 100, 1),
        "archivos_secundarios_encontrados": len(provenance_data["archivos_secundarios"]),
        "estado_general": "COMPLETO" if archivos_existentes == total_archivos else "INCOMPLETO"
    }
    
    # Guardar archivo provenance.json
    with open('provenance.json', 'w', encoding='utf-8') as f:
        json.dump(provenance_data, f, indent=2, ensure_ascii=False)
    
    print(f"\n=== PROVENANCE.JSON CREADO EXITOSAMENTE ===")
    print(f"Archivos principales: {archivos_existentes}/{total_archivos}")
    print(f"Archivos secundarios: {len(provenance_data['archivos_secundarios'])}")
    print(f"Estado general: {provenance_data['resumen_integridad']['estado_general']}")
    print(f"Sincronización temporal: {provenance_data['sincronizacion_temporal'].get('estado', 'N/A')}")
    
    return provenance_data

def verificar_integridad(provenance_file='provenance.json'):
    """Verificar integridad usando el archivo de procedencia"""
    print("\n=== VERIFICACIÓN DE INTEGRIDAD ===")
    
    if not os.path.exists(provenance_file):
        print(f"⚠ Archivo {provenance_file} no encontrado")
        return False
    
    with open(provenance_file, 'r', encoding='utf-8') as f:
        provenance_data = json.load(f)
    
    verificaciones_exitosas = 0
    total_verificaciones = 0
    
    for archivo, info_guardada in provenance_data["archivos_principales"].items():
        if info_guardada.get("existe", False):
            total_verificaciones += 1
            hash_actual = calcular_md5(archivo)
            hash_guardado = info_guardada.get("md5_hash")
            
            if hash_actual == hash_guardado:
                print(f"✓ {archivo}: INTEGRIDAD VERIFICADA")
                verificaciones_exitosas += 1
            else:
                print(f"✗ {archivo}: INTEGRIDAD COMPROMETIDA")
                print(f"  Hash esperado: {hash_guardado}")
                print(f"  Hash actual:   {hash_actual}")
    
    porcentaje_exito = (verificaciones_exitosas / total_verificaciones * 100) if total_verificaciones > 0 else 0
    print(f"\nResultado: {verificaciones_exitosas}/{total_verificaciones} archivos verificados ({porcentaje_exito:.1f}%)")
    
    return verificaciones_exitosas == total_verificaciones

def main():
    """Función principal"""
    try:
        # Crear archivo de procedencia
        provenance_data = crear_provenance()
        
        # Verificar integridad inmediatamente
        integridad_ok = verificar_integridad()
        
        if integridad_ok:
            print("\n🎉 PROCEDENCIA Y VERIFICACIÓN COMPLETADAS EXITOSAMENTE")
        else:
            print("\n⚠ PROCEDENCIA CREADA CON ADVERTENCIAS DE INTEGRIDAD")
        
        return provenance_data
        
    except Exception as e:
        print(f"ERROR durante la creación de procedencia: {e}")
        return None

if __name__ == "__main__":
    main()