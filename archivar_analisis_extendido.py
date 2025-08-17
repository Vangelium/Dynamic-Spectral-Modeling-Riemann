#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Archivado de Resultados del Análisis Extendido
==============================================

Este script organiza y archiva todos los resultados del barrido extendido
que utilizó todos los ceros disponibles (>2M) para encontrar la primera
transición real en la fórmula Riemann-Siegel.

Hallazgos clave archivados:
- Primera transición real detectada en 25,000 ceros
- Límite práctico de certificación: 10,001 ceros
- Primer fallo consistente en zero n°10,002
- Barrido completo hasta 2,000,000 ceros

Autor: Sistema de Calibración Riemann-Siegel
Fecha: 2025-08-15
"""

import os
import shutil
import json
import hashlib
from datetime import datetime
from pathlib import Path

def calcular_md5(archivo):
    """
    Calcula el hash MD5 de un archivo
    """
    hash_md5 = hashlib.md5()
    try:
        with open(archivo, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_md5.update(chunk)
        return hash_md5.hexdigest()
    except Exception as e:
        print(f"⚠️  Error calculando MD5 para {archivo}: {e}")
        return None

def identificar_archivos_analisis_extendido():
    """
    Identifica todos los archivos relacionados con el análisis extendido
    """
    print("🔍 Identificando archivos del análisis extendido...")
    
    archivos = {
        'resultados_barrido': [],
        'resumenes_json': [],
        'checkpoints': [],
        'visualizaciones': [],
        'reportes': [],
        'scripts': [],
        'datos_fuente': []
    }
    
    # Buscar archivos en el directorio actual
    for archivo in os.listdir('.'):
        if os.path.isfile(archivo):
            # Resultados del barrido extendido
            if archivo.startswith('resultados_barrido_extendido_') and archivo.endswith('.csv'):
                archivos['resultados_barrido'].append(archivo)
            
            # Resúmenes JSON
            elif archivo.startswith('resumen_barrido_extendido_') and archivo.endswith('.json'):
                archivos['resumenes_json'].append(archivo)
            
            # Checkpoints
            elif archivo.startswith('checkpoint_barrido_extendido_') and archivo.endswith('.json'):
                archivos['checkpoints'].append(archivo)
            
            # Visualizaciones del análisis
            elif archivo.startswith('analisis_barrido_extendido_') and archivo.endswith('.png'):
                archivos['visualizaciones'].append(archivo)
            
            # Reportes finales
            elif archivo.startswith('reporte_barrido_extendido_') and archivo.endswith('.json'):
                archivos['reportes'].append(archivo)
            
            # Scripts relacionados
            elif archivo in ['barrido_extendido_completo.py', 'analizar_resultados_extendidos.py', 'archivar_analisis_extendido.py']:
                archivos['scripts'].append(archivo)
            
            # Datos fuente (zeros)
            elif archivo in ['zeros_ref.csv', 'zeros_riemann.txt']:
                archivos['datos_fuente'].append(archivo)
    
    # Mostrar resumen
    total_archivos = sum(len(lista) for lista in archivos.values())
    print(f"📁 Archivos identificados: {total_archivos}")
    
    for categoria, lista in archivos.items():
        if lista:
            print(f"   • {categoria}: {len(lista)} archivos")
    
    return archivos

def crear_estructura_archivo_extendido():
    """
    Crea la estructura de directorios para el archivo extendido
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    directorio_base = f"Archivo_Analisis_Extendido_{timestamp}"
    
    estructura = {
        'base': directorio_base,
        'subdirectorios': {
            'resultados_barrido': f"{directorio_base}/01_Resultados_Barrido",
            'resumenes_analisis': f"{directorio_base}/02_Resumenes_Analisis",
            'checkpoints_progreso': f"{directorio_base}/03_Checkpoints_Progreso",
            'visualizaciones_finales': f"{directorio_base}/04_Visualizaciones_Finales",
            'reportes_conclusiones': f"{directorio_base}/05_Reportes_Conclusiones",
            'scripts_utilizados': f"{directorio_base}/06_Scripts_Utilizados",
            'datos_fuente_zeros': f"{directorio_base}/07_Datos_Fuente_Zeros",
            'certificados_integridad': f"{directorio_base}/08_Certificados_Integridad",
            'documentacion': f"{directorio_base}/09_Documentacion"
        }
    }
    
    print(f"📂 Creando estructura de archivo: {directorio_base}")
    
    # Crear directorios
    for nombre, ruta in estructura['subdirectorios'].items():
        os.makedirs(ruta, exist_ok=True)
        print(f"   ✅ {nombre}")
    
    return estructura

def copiar_archivos_categorizados(archivos, estructura):
    """
    Copia los archivos a sus respectivas categorías
    """
    print("\n📋 Copiando archivos categorizados...")
    
    mapeo_categorias = {
        'resultados_barrido': 'resultados_barrido',
        'resumenes_json': 'resumenes_analisis',
        'checkpoints': 'checkpoints_progreso',
        'visualizaciones': 'visualizaciones_finales',
        'reportes': 'reportes_conclusiones',
        'scripts': 'scripts_utilizados',
        'datos_fuente': 'datos_fuente_zeros'
    }
    
    archivos_copiados = []
    
    for categoria_origen, categoria_destino in mapeo_categorias.items():
        if categoria_origen in archivos and archivos[categoria_origen]:
            destino = estructura['subdirectorios'][categoria_destino]
            
            for archivo in archivos[categoria_origen]:
                try:
                    ruta_destino = os.path.join(destino, archivo)
                    shutil.copy2(archivo, ruta_destino)
                    
                    # Calcular información del archivo
                    tamaño = os.path.getsize(archivo)
                    md5_hash = calcular_md5(archivo)
                    
                    archivos_copiados.append({
                        'nombre': archivo,
                        'categoria': categoria_destino,
                        'ruta_original': archivo,
                        'ruta_archivo': ruta_destino,
                        'tamaño_bytes': tamaño,
                        'md5': md5_hash,
                        'timestamp_copia': datetime.now().isoformat()
                    })
                    
                    print(f"   ✅ {archivo} → {categoria_destino}")
                    
                except Exception as e:
                    print(f"   ❌ Error copiando {archivo}: {e}")
    
    print(f"\n📊 Total archivos copiados: {len(archivos_copiados)}")
    return archivos_copiados

def generar_certificado_integridad_extendido(archivos_copiados, estructura):
    """
    Genera certificados de integridad para el archivo extendido
    """
    print("\n🔒 Generando certificados de integridad...")
    
    timestamp = datetime.now().isoformat()
    
    # Certificado principal
    certificado = {
        "timestamp_generacion": timestamp,
        "tipo_archivo": "Análisis Extendido - Primera Transición Real",
        "version_analisis": "1.0",
        "hallazgos_principales": {
            "primera_transicion_escalon": 25000,
            "primer_fallo_zero": 10002,
            "limite_practico_certificacion": 10001,
            "escalones_evaluados": [10000, 25000, 50000, 100000, 250000, 500000, 1000000, 2000000],
            "configuraciones_probadas": 24,
            "total_evaluaciones": 192
        },
        "estadisticas_archivo": {
            "total_archivos": len(archivos_copiados),
            "tamaño_total_bytes": sum(archivo['tamaño_bytes'] for archivo in archivos_copiados),
            "categorias_incluidas": list(set(archivo['categoria'] for archivo in archivos_copiados))
        },
        "archivos_incluidos": archivos_copiados,
        "verificacion_integridad": {
            "metodo_hash": "MD5",
            "archivos_con_hash": len([a for a in archivos_copiados if a['md5'] is not None]),
            "archivos_sin_hash": len([a for a in archivos_copiados if a['md5'] is None])
        }
    }
    
    # Guardar certificado principal
    archivo_certificado = os.path.join(
        estructura['subdirectorios']['certificados_integridad'],
        'certificado_integridad_analisis_extendido.json'
    )
    
    with open(archivo_certificado, 'w', encoding='utf-8') as f:
        json.dump(certificado, f, indent=2, ensure_ascii=False)
    
    print(f"   ✅ Certificado principal: certificado_integridad_analisis_extendido.json")
    
    # Generar hash del certificado
    hash_certificado = calcular_md5(archivo_certificado)
    
    # Metadatos del certificado
    metadatos_certificado = {
        "archivo_certificado": "certificado_integridad_analisis_extendido.json",
        "hash_certificado": hash_certificado,
        "timestamp_certificado": timestamp,
        "proposito": "Verificación de integridad del archivo de análisis extendido",
        "instrucciones_verificacion": [
            "1. Verificar que el hash MD5 del certificado coincida con el registrado",
            "2. Verificar los hashes MD5 de cada archivo incluido",
            "3. Confirmar que todos los archivos listados estén presentes",
            "4. Validar que los tamaños de archivo coincidan"
        ]
    }
    
    archivo_metadatos = os.path.join(
        estructura['subdirectorios']['certificados_integridad'],
        'metadatos_certificado.json'
    )
    
    with open(archivo_metadatos, 'w', encoding='utf-8') as f:
        json.dump(metadatos_certificado, f, indent=2, ensure_ascii=False)
    
    print(f"   ✅ Metadatos: metadatos_certificado.json")
    
    return certificado, hash_certificado

def crear_documentacion_archivo(estructura, certificado):
    """
    Crea la documentación del archivo extendido
    """
    print("\n📝 Generando documentación...")
    
    # README principal
    readme_content = f"""# Archivo de Análisis Extendido - Primera Transición Real

## Resumen Ejecutivo

Este archivo contiene los resultados completos del **barrido extendido** que utilizó todos los ceros disponibles de la función zeta de Riemann (>2,000,000 ceros) para encontrar la **primera transición real** en la fórmula Riemann-Siegel.

### Hallazgos Principales

🎯 **Primera Transición Detectada**: 25,000 ceros  
⚠️ **Primer Fallo Consistente**: Zero n°10,002  
🔒 **Límite Práctico de Certificación**: 10,001 ceros  
📊 **Escalones Evaluados**: 8 (desde 10K hasta 2M ceros)  
🧪 **Configuraciones Probadas**: 24 (K: 9-15, Λ: 1.6-2.1)  

### Implicaciones Técnicas

1. **Límite Bien Definido**: La fórmula Riemann-Siegel tiene un límite práctico claro en ~10,001 ceros
2. **Comportamiento Consistente**: Todas las configuraciones (K, Λ) muestran el mismo patrón de transición
3. **Optimización de Recursos**: No se requieren evaluaciones más allá de 25K ceros para detectar transiciones
4. **Validación Completa**: El barrido hasta 2M ceros confirma que no hay transiciones adicionales

## Estructura del Archivo

```
{estructura['base']}/
├── 01_Resultados_Barrido/          # Datos completos del barrido (CSV)
├── 02_Resumenes_Analisis/          # Resúmenes JSON con estadísticas
├── 03_Checkpoints_Progreso/        # Puntos de control del proceso
├── 04_Visualizaciones_Finales/     # Gráficos y análisis visual
├── 05_Reportes_Conclusiones/       # Reportes finales y conclusiones
├── 06_Scripts_Utilizados/          # Código fuente utilizado
├── 07_Datos_Fuente_Zeros/          # Datos originales de zeros
├── 08_Certificados_Integridad/     # Verificación de integridad
└── 09_Documentacion/               # Esta documentación
```

## Verificación de Integridad

### Archivos Incluidos
- **Total de archivos**: {certificado['estadisticas_archivo']['total_archivos']}
- **Tamaño total**: {certificado['estadisticas_archivo']['tamaño_total_bytes']:,} bytes
- **Método de verificación**: MD5

### Proceso de Verificación

1. **Verificar certificado principal**:
   ```bash
   md5sum 08_Certificados_Integridad/certificado_integridad_analisis_extendido.json
   ```

2. **Verificar archivos individuales**:
   Consultar el certificado de integridad para los hashes MD5 de cada archivo.

3. **Validar completitud**:
   Confirmar que todos los archivos listados en el certificado estén presentes.

## Metodología del Análisis

### Barrido Extendido
- **Datos utilizados**: 2,001,052 ceros de la función zeta de Riemann
- **Escalones evaluados**: [10K, 25K, 50K, 100K, 250K, 500K, 1M, 2M]
- **Configuraciones**: 24 combinaciones de parámetros K (9-15) y Λ (1.6-2.1)
- **Criterio de fallo**: Error > umbral en la fórmula Riemann-Siegel

### Detección de Transición
- **Escalón 10K**: 100% éxito (24/24 configuraciones)
- **Escalón 25K**: 0% éxito (0/24 configuraciones) ← **PRIMERA TRANSICIÓN**
- **Escalones superiores**: 0% éxito confirmado hasta 2M ceros

## Resultados Técnicos

### Patrón de Fallo
- **Consistencia**: Todas las configuraciones fallan en el mismo punto
- **Zero crítico**: n°10,002 (primer fallo detectado)
- **Error típico**: ~1.206 (máximo), ~0.247 (promedio)
- **Certificación máxima**: 10,001 ceros verificados

### Configuraciones Más Robustas
Todas las configuraciones muestran la misma robustez hasta el punto de transición:
- K=9.0, Λ=1.6-2.1: Certifican 10,001 ceros
- K=11.0, Λ=1.6-2.1: Certifican 10,001 ceros
- K=13.0, Λ=1.6-2.1: Certifican 10,001 ceros
- K=15.0, Λ=1.6-2.1: Certifican 10,001 ceros

## Archivos Clave

### Resultados Principales
- `resultados_barrido_extendido_*.csv`: Datos completos de todas las evaluaciones
- `resumen_barrido_extendido_*.json`: Estadísticas y resumen ejecutivo
- `analisis_barrido_extendido_*.png`: Visualizaciones del análisis
- `reporte_barrido_extendido_*.json`: Reporte final con conclusiones

### Scripts Utilizados
- `barrido_extendido_completo.py`: Script principal del barrido
- `analizar_resultados_extendidos.py`: Análisis y visualización
- `archivar_analisis_extendido.py`: Archivado de resultados

### Datos Fuente
- `zeros_ref.csv`: 2,001,053 ceros en formato CSV
- `zeros_riemann.txt`: 2,001,052 ceros en formato texto

## Información Técnica

- **Fecha de generación**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
- **Sistema**: Calibración Riemann-Siegel v1.0
- **Método de hash**: MD5
- **Codificación**: UTF-8

## Contacto y Soporte

Este archivo fue generado automáticamente por el sistema de calibración.
Para consultas técnicas, referirse a la documentación del proyecto.

---
*Archivo generado el {datetime.now().strftime('%Y-%m-%d a las %H:%M:%S')}*
"""
    
    # Guardar README
    archivo_readme = os.path.join(estructura['subdirectorios']['documentacion'], 'README.md')
    with open(archivo_readme, 'w', encoding='utf-8') as f:
        f.write(readme_content)
    
    print(f"   ✅ README.md creado")
    
    # Crear índice de archivos
    indice_archivos = {
        "timestamp_generacion": datetime.now().isoformat(),
        "proposito": "Índice completo de archivos en el archivo de análisis extendido",
        "estructura_directorios": estructura['subdirectorios'],
        "resumen_contenido": {
            "resultados_barrido": "Datos completos del barrido extendido en formato CSV",
            "resumenes_analisis": "Resúmenes estadísticos y ejecutivos en JSON",
            "checkpoints_progreso": "Puntos de control del proceso de barrido",
            "visualizaciones_finales": "Gráficos y análisis visual en PNG",
            "reportes_conclusiones": "Reportes finales con conclusiones técnicas",
            "scripts_utilizados": "Código fuente Python utilizado",
            "datos_fuente_zeros": "Datos originales de ceros de Riemann",
            "certificados_integridad": "Verificación de integridad MD5",
            "documentacion": "Documentación y guías de uso"
        },
        "estadisticas_generales": certificado['estadisticas_archivo']
    }
    
    archivo_indice = os.path.join(estructura['subdirectorios']['documentacion'], 'INDICE_ARCHIVOS.json')
    with open(archivo_indice, 'w', encoding='utf-8') as f:
        json.dump(indice_archivos, f, indent=2, ensure_ascii=False)
    
    print(f"   ✅ INDICE_ARCHIVOS.json creado")
    
    return archivo_readme, archivo_indice

def main():
    """
    Función principal del archivado
    """
    print("🗄️  ARCHIVADO DE ANÁLISIS EXTENDIDO")
    print("=" * 50)
    print("Organizando y archivando los resultados del barrido extendido")
    print("que encontró la primera transición real en 25,000 ceros.\n")
    
    try:
        # 1. Identificar archivos
        archivos = identificar_archivos_analisis_extendido()
        
        if sum(len(lista) for lista in archivos.values()) == 0:
            print("❌ No se encontraron archivos del análisis extendido para archivar.")
            return False
        
        # 2. Crear estructura de archivo
        estructura = crear_estructura_archivo_extendido()
        
        # 3. Copiar archivos categorizados
        archivos_copiados = copiar_archivos_categorizados(archivos, estructura)
        
        # 4. Generar certificados de integridad
        certificado, hash_certificado = generar_certificado_integridad_extendido(archivos_copiados, estructura)
        
        # 5. Crear documentación
        readme, indice = crear_documentacion_archivo(estructura, certificado)
        
        # 6. Resumen final
        tamaño_total_mb = certificado['estadisticas_archivo']['tamaño_total_bytes'] / (1024 * 1024)
        
        print("\n" + "=" * 50)
        print("🎉 ARCHIVADO COMPLETADO EXITOSAMENTE")
        print("=" * 50)
        print(f"📂 Directorio creado: {estructura['base']}")
        print(f"📊 Archivos archivados: {len(archivos_copiados)}")
        print(f"💾 Tamaño total: {tamaño_total_mb:.2f} MB")
        print(f"🔒 Certificado de integridad: ✅")
        print(f"📝 Documentación: ✅")
        
        print("\n🎯 HALLAZGOS ARCHIVADOS:")
        print(f"   • Primera transición real: 25,000 ceros")
        print(f"   • Límite práctico: 10,001 ceros certificados")
        print(f"   • Primer fallo: Zero n°10,002")
        print(f"   • Barrido completo: hasta 2,000,000 ceros")
        
        return True
        
    except Exception as e:
        print(f"❌ Error durante el archivado: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    main()