#!/usr/bin/env python3
"""
Archivar resultados finales de la revalidación temporal
Este script organiza todos los archivos generados en una estructura
de archivo final para preservación y auditoría.
"""

import os
import shutil
import json
from datetime import datetime
import glob

def crear_estructura_archivo():
    """Crear estructura de directorios para el archivo final"""
    print("=== CREACIÓN DE ESTRUCTURA DE ARCHIVO ===")
    print(f"Iniciado: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Nombre del directorio de archivo con timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    directorio_archivo = f"Archivo_Revalidacion_Temporal_{timestamp}"
    
    # Crear estructura de subdirectorios
    subdirectorios = [
        'datos_fuente',
        'figuras_finales', 
        'tablas_consolidadas',
        'certificados_integridad',
        'scripts_generacion',
        'logs_validacion',
        'respaldos'
    ]
    
    print(f"\nCreando directorio principal: {directorio_archivo}")
    os.makedirs(directorio_archivo, exist_ok=True)
    
    for subdir in subdirectorios:
        ruta_subdir = os.path.join(directorio_archivo, subdir)
        os.makedirs(ruta_subdir, exist_ok=True)
        print(f"  ✓ Subdirectorio creado: {subdir}")
    
    return directorio_archivo, subdirectorios

def identificar_archivos_para_archivar():
    """Identificar todos los archivos que deben ser archivados"""
    print("\nIdentificando archivos para archivar...")
    
    archivos_por_categoria = {
        'datos_fuente': [
            'configuracion_ajuste_fino.csv',
            'puntos_transicion_riemann_siegel.csv',
            'calibracion_fina_resultados.csv'
        ],
        'figuras_finales': [
            'Figure_1.png',
            # Buscar archivos Figure_1_Final_Archivable_*.png
            *glob.glob('Figure_1_Final_Archivable_*.png')
        ],
        'tablas_consolidadas': [
            # Buscar archivos tabla_transicion_*.csv
            *glob.glob('tabla_transicion_consolidada_*.csv'),
            *glob.glob('tabla_transicion_simple_*.csv')
        ],
        'certificados_integridad': [
            'provenance.json',
            # Buscar archivos de certificado
            *glob.glob('*_certificado.json')
        ],
        'scripts_generacion': [
            'regenerar_figure1_temporal.py',
            'sincronizar_timestamps.py',
            'crear_provenance.py',
            'exportar_tabla_consolidada.py',
            'generar_grafico_final.py',
            'archivar_resultados_finales.py'
        ],
        'logs_validacion': [
            'validacion_Figure_1.log',
            'validacion_figure1_log.json'
        ],
        'respaldos': [
            # Buscar archivos de respaldo
            *glob.glob('*.backup_*'),
            'referencia_figure1.png',
            'referencia_estructura_figure1.png'
        ]
    }
    
    # Verificar existencia y limpiar lista
    archivos_verificados = {}
    for categoria, lista_archivos in archivos_por_categoria.items():
        archivos_existentes = []
        for archivo in lista_archivos:
            if os.path.exists(archivo):
                archivos_existentes.append(archivo)
                print(f"  ✓ {categoria}: {archivo}")
            else:
                print(f"  ⚠ {categoria}: {archivo} (no encontrado)")
        archivos_verificados[categoria] = archivos_existentes
    
    return archivos_verificados

def copiar_archivos_al_archivo(directorio_archivo, archivos_verificados):
    """Copiar archivos a la estructura de archivo"""
    print(f"\nCopiando archivos al directorio de archivo: {directorio_archivo}")
    
    resumen_copiado = {}
    
    for categoria, lista_archivos in archivos_verificados.items():
        destino_categoria = os.path.join(directorio_archivo, categoria)
        archivos_copiados = 0
        
        print(f"\n  Categoría: {categoria}")
        for archivo in lista_archivos:
            try:
                destino = os.path.join(destino_categoria, os.path.basename(archivo))
                shutil.copy2(archivo, destino)
                print(f"    ✓ Copiado: {archivo} → {os.path.basename(destino)}")
                archivos_copiados += 1
            except Exception as e:
                print(f"    ✗ Error copiando {archivo}: {e}")
        
        resumen_copiado[categoria] = {
            'archivos_encontrados': len(lista_archivos),
            'archivos_copiados': archivos_copiados,
            'porcentaje_exito': (archivos_copiados / len(lista_archivos) * 100) if lista_archivos else 0
        }
    
    return resumen_copiado

def generar_manifiesto_archivo(directorio_archivo, resumen_copiado, archivos_verificados):
    """Generar manifiesto completo del archivo"""
    print("\nGenerando manifiesto del archivo...")
    
    manifiesto = {
        "manifiesto_archivo": {
            "version": "1.0",
            "generado_en": datetime.now().isoformat(),
            "directorio_archivo": directorio_archivo,
            "proposito": "Archivo completo de revalidación temporal de Figure_1.png con verificación de integridad",
            "descripcion": "Contiene todos los archivos, scripts, datos y certificados generados durante el proceso de revalidación temporal estricta"
        },
        "estructura_archivo": {},
        "resumen_contenido": resumen_copiado,
        "estadisticas_generales": {},
        "verificacion_integridad": {
            "metodo": "MD5",
            "archivo_procedencia": "certificados_integridad/provenance.json",
            "certificados_disponibles": len([f for f in archivos_verificados.get('certificados_integridad', []) if 'certificado.json' in f])
        }
    }
    
    # Documentar estructura del archivo
    for categoria in resumen_copiado.keys():
        ruta_categoria = os.path.join(directorio_archivo, categoria)
        if os.path.exists(ruta_categoria):
            archivos_en_categoria = os.listdir(ruta_categoria)
            manifiesto["estructura_archivo"][categoria] = {
                "archivos": archivos_en_categoria,
                "total_archivos": len(archivos_en_categoria)
            }
    
    # Estadísticas generales
    total_archivos = sum(info['archivos_copiados'] for info in resumen_copiado.values())
    total_encontrados = sum(info['archivos_encontrados'] for info in resumen_copiado.values())
    
    manifiesto["estadisticas_generales"] = {
        "total_archivos_archivados": total_archivos,
        "total_archivos_encontrados": total_encontrados,
        "porcentaje_completitud": (total_archivos / total_encontrados * 100) if total_encontrados > 0 else 0,
        "categorias_archivadas": len(resumen_copiado),
        "tamaño_archivo_mb": obtener_tamaño_directorio(directorio_archivo)
    }
    
    # Guardar manifiesto
    ruta_manifiesto = os.path.join(directorio_archivo, 'MANIFIESTO_ARCHIVO.json')
    with open(ruta_manifiesto, 'w', encoding='utf-8') as f:
        json.dump(manifiesto, f, indent=2, ensure_ascii=False)
    
    print(f"✓ Manifiesto guardado: {ruta_manifiesto}")
    return manifiesto

def obtener_tamaño_directorio(directorio):
    """Calcular tamaño total del directorio en MB"""
    tamaño_total = 0
    for dirpath, dirnames, filenames in os.walk(directorio):
        for filename in filenames:
            filepath = os.path.join(dirpath, filename)
            if os.path.exists(filepath):
                tamaño_total += os.path.getsize(filepath)
    return round(tamaño_total / (1024 * 1024), 2)

def generar_readme_archivo(directorio_archivo, manifiesto):
    """Generar archivo README para el archivo"""
    print("Generando README del archivo...")
    
    readme_content = f"""# Archivo de Revalidación Temporal - Figure_1.png

## Información General
- **Generado**: {manifiesto['manifiesto_archivo']['generado_en']}
- **Directorio**: {manifiesto['manifiesto_archivo']['directorio_archivo']}
- **Propósito**: {manifiesto['manifiesto_archivo']['proposito']}

## Descripción
{manifiesto['manifiesto_archivo']['descripcion']}

## Contenido del Archivo

### Estadísticas Generales
- **Total de archivos archivados**: {manifiesto['estadisticas_generales']['total_archivos_archivados']}
- **Completitud**: {manifiesto['estadisticas_generales']['porcentaje_completitud']:.1f}%
- **Tamaño total**: {manifiesto['estadisticas_generales']['tamaño_archivo_mb']} MB
- **Categorías**: {manifiesto['estadisticas_generales']['categorias_archivadas']}

### Estructura de Directorios

"""
    
    for categoria, info in manifiesto['estructura_archivo'].items():
        readme_content += f"#### {categoria.replace('_', ' ').title()}\n"
        readme_content += f"- **Archivos**: {info['total_archivos']}\n"
        for archivo in info['archivos']:
            readme_content += f"  - {archivo}\n"
        readme_content += "\n"
    
    readme_content += f"""## Verificación de Integridad

- **Método**: {manifiesto['verificacion_integridad']['metodo']}
- **Archivo de procedencia**: {manifiesto['verificacion_integridad']['archivo_procedencia']}
- **Certificados disponibles**: {manifiesto['verificacion_integridad']['certificados_disponibles']}

## Uso

1. **Verificar integridad**: Consultar los archivos en `certificados_integridad/`
2. **Reproducir análisis**: Ejecutar scripts en `scripts_generacion/`
3. **Consultar datos**: Revisar archivos en `datos_fuente/` y `tablas_consolidadas/`
4. **Ver resultados**: Examinar figuras en `figuras_finales/`

## Notas

- Todos los archivos han sido sincronizados temporalmente (±60 segundos)
- Los hashes MD5 están disponibles para verificación de integridad
- Los scripts de generación están incluidos para reproducibilidad
- Los respaldos de archivos originales están preservados

---
*Archivo generado automáticamente por el sistema de revalidación temporal*
"""
    
    # Guardar README
    ruta_readme = os.path.join(directorio_archivo, 'README.md')
    with open(ruta_readme, 'w', encoding='utf-8') as f:
        f.write(readme_content)
    
    print(f"✓ README guardado: {ruta_readme}")
    return ruta_readme

def main():
    """Función principal"""
    print("=== ARCHIVADO DE RESULTADOS FINALES ===")
    
    try:
        # Crear estructura de archivo
        directorio_archivo, subdirectorios = crear_estructura_archivo()
        
        # Identificar archivos para archivar
        archivos_verificados = identificar_archivos_para_archivar()
        
        # Copiar archivos al archivo
        resumen_copiado = copiar_archivos_al_archivo(directorio_archivo, archivos_verificados)
        
        # Generar manifiesto
        manifiesto = generar_manifiesto_archivo(directorio_archivo, resumen_copiado, archivos_verificados)
        
        # Generar README
        readme_path = generar_readme_archivo(directorio_archivo, manifiesto)
        
        # Resumen final
        print(f"\n🎉 ARCHIVADO COMPLETADO EXITOSAMENTE")
        print(f"Directorio de archivo: {directorio_archivo}")
        print(f"Total de archivos archivados: {manifiesto['estadisticas_generales']['total_archivos_archivados']}")
        print(f"Tamaño total: {manifiesto['estadisticas_generales']['tamaño_archivo_mb']} MB")
        print(f"Completitud: {manifiesto['estadisticas_generales']['porcentaje_completitud']:.1f}%")
        
        return directorio_archivo, manifiesto
        
    except Exception as e:
        print(f"ERROR durante el archivado: {e}")
        return None, None

if __name__ == "__main__":
    main()