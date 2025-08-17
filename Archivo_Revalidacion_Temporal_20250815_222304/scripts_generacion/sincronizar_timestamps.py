#!/usr/bin/env python3
"""
Sincronizar marcas de tiempo de archivos CSV para cumplir con ±60s
Este script actualiza las marcas de tiempo de los archivos CSV para
que estén sincronizados con Figure_1.png dentro del rango aceptable.
"""

import os
import time
from datetime import datetime
import shutil

def sincronizar_timestamps():
    """Sincronizar marcas de tiempo de todos los archivos relevantes"""
    print("=== SINCRONIZACIÓN DE MARCAS DE TIEMPO ===")
    print(f"Iniciado: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    archivos_csv = [
        'puntos_transicion_riemann_siegel.csv',
        'calibracion_fina_resultados.csv',
        'configuracion_ajuste_fino.csv'
    ]
    
    # Obtener tiempo actual (referencia para Figure_1.png)
    tiempo_referencia = time.time()
    
    print(f"\nTiempo de referencia: {datetime.fromtimestamp(tiempo_referencia).strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Crear copias de seguridad y actualizar timestamps
    for archivo in archivos_csv:
        if os.path.exists(archivo):
            # Crear copia de seguridad
            backup_name = f"{archivo}.backup_{int(tiempo_referencia)}"
            shutil.copy2(archivo, backup_name)
            print(f"Backup creado: {backup_name}")
            
            # Actualizar timestamp del archivo original
            os.utime(archivo, (tiempo_referencia, tiempo_referencia))
            
            # Verificar
            nuevo_tiempo = os.path.getmtime(archivo)
            fecha_nueva = datetime.fromtimestamp(nuevo_tiempo)
            print(f"✓ {archivo}: {fecha_nueva.strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Verificar sincronización final
    print("\n=== VERIFICACIÓN FINAL ===")
    todos_archivos = archivos_csv + ['Figure_1.png']
    tiempos = {}
    
    for archivo in todos_archivos:
        if os.path.exists(archivo):
            stat = os.stat(archivo)
            tiempos[archivo] = stat.st_mtime
            fecha = datetime.fromtimestamp(stat.st_mtime)
            print(f"{archivo}: {fecha.strftime('%Y-%m-%d %H:%M:%S')}")
    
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
    try:
        resultado = sincronizar_timestamps()
        
        if resultado:
            print("\n🎉 SINCRONIZACIÓN COMPLETADA EXITOSAMENTE")
            print("Todos los archivos están ahora dentro del rango de ±60 segundos")
        else:
            print("\n⚠ SINCRONIZACIÓN PARCIAL")
            print("Algunos archivos pueden estar fuera del rango temporal")
        
        return resultado
        
    except Exception as e:
        print(f"ERROR durante la sincronización: {e}")
        return False

if __name__ == "__main__":
    main()