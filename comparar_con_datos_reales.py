#!/usr/bin/env python3
"""
Comparación del sistema ψ(x) operativo con datos reales de referencia
Implementa la Opción 1: validación externa con π(x)/ψ(x) de referencia

Requerimientos:
- pi_reference.csv: columnas x, pi_x
- psi_reference.csv: columnas x, psi_x  
- bounds_reference.csv (opcional): columnas x, lower, upper

Rango operativo: x ∈ [200, 2·Tc_ref] = [200, 19755.56]
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import json
import hashlib
import os
from datetime import datetime
from scipy.interpolate import interp1d
from scipy.stats import linregress
import warnings
warnings.filterwarnings('ignore')

class ComparadorDatosReales:
    def __init__(self):
        self.tc_ref = 9877.782654004
        self.cutoff_x = 200
        self.x_max = 2 * self.tc_ref  # 19755.56
        self.timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # Cargar ψ(x) operativo
        self.psi_operativo = None
        self.referencias = {}
        self.resultados = {}
        
    def cargar_psi_operativo(self, archivo='psi_fejer_operativo.csv'):
        """Cargar el ψ(x) operativo generado"""
        try:
            df = pd.read_csv(archivo)
            # Filtrar rango operativo
            mask = (df['x'] >= self.cutoff_x) & (df['x'] <= self.x_max)
            self.psi_operativo = df[mask].copy()
            print(f"✓ ψ(x) operativo cargado: {len(self.psi_operativo)} puntos en [{self.cutoff_x}, {self.x_max:.1f}]")
            return True
        except Exception as e:
            print(f"✗ Error cargando ψ(x) operativo: {e}")
            return False
    
    def cargar_referencias(self, archivos_ref):
        """Cargar archivos de referencia disponibles"""
        referencias_cargadas = []
        
        for tipo, archivo in archivos_ref.items():
            if os.path.exists(archivo):
                try:
                    df = pd.read_csv(archivo)
                    # Validar columnas esperadas
                    if tipo == 'pi' and set(['x', 'pi_x']).issubset(df.columns):
                        self.referencias['pi'] = df
                        referencias_cargadas.append(f"π(x): {len(df)} puntos")
                    elif tipo == 'psi' and set(['x', 'psi_x']).issubset(df.columns):
                        self.referencias['psi'] = df
                        referencias_cargadas.append(f"ψ(x): {len(df)} puntos")
                    elif tipo == 'bounds' and set(['x', 'lower', 'upper']).issubset(df.columns):
                        self.referencias['bounds'] = df
                        referencias_cargadas.append(f"cotas: {len(df)} puntos")
                except Exception as e:
                    print(f"⚠ Error cargando {archivo}: {e}")
            else:
                print(f"⚠ Archivo no encontrado: {archivo}")
        
        if referencias_cargadas:
            print(f"✓ Referencias cargadas: {', '.join(referencias_cargadas)}")
            return True
        else:
            print("✗ No se cargaron referencias válidas")
            return False
    
    def emparejar_mallas(self, ref_data, ref_col):
        """Emparejar mallas mediante interpolación"""
        # Filtrar referencia al rango operativo
        mask_ref = (ref_data['x'] >= self.cutoff_x) & (ref_data['x'] <= self.x_max)
        ref_filtrada = ref_data[mask_ref].copy()
        
        if len(ref_filtrada) < 2:
            raise ValueError(f"Referencia insuficiente en rango [{self.cutoff_x}, {self.x_max:.1f}]")
        
        # Encontrar intersección de rangos
        x_min_comun = max(self.psi_operativo['x'].min(), ref_filtrada['x'].min())
        x_max_comun = min(self.psi_operativo['x'].max(), ref_filtrada['x'].max())
        
        # Usar malla del ψ operativo como base
        mask_operativo = (self.psi_operativo['x'] >= x_min_comun) & (self.psi_operativo['x'] <= x_max_comun)
        x_base = self.psi_operativo[mask_operativo]['x'].values
        psi_spec = self.psi_operativo[mask_operativo]['psi_fejer'].values
        
        # Interpolar referencia a la malla base
        interp_func = interp1d(ref_filtrada['x'], ref_filtrada[ref_col], 
                              kind='linear', bounds_error=False, fill_value='extrapolate')
        ref_interp = interp_func(x_base)
        
        return pd.DataFrame({
            'x': x_base,
            'spec_value': psi_spec,
            f'{ref_col}_ref': ref_interp
        })
    
    def calcular_metricas(self, datos_emparejados, col_ref):
        """Calcular métricas de comparación"""
        x = datos_emparejados['x'].values
        spec = datos_emparejados['spec_value'].values
        ref = datos_emparejados[col_ref].values
        
        # Residuales
        residual_abs = np.abs(spec - ref)
        residual_rel = residual_abs / np.maximum(1.0, np.abs(ref))
        residual_signed = spec - ref
        
        # Estadísticos básicos
        metricas = {
            'n_puntos': len(x),
            'rango_x': [float(x.min()), float(x.max())],
            'residual_abs': {
                'media': float(np.mean(residual_abs)),
                'mediana': float(np.median(residual_abs)),
                'iqr': float(np.percentile(residual_abs, 75) - np.percentile(residual_abs, 25)),
                'p95': float(np.percentile(residual_abs, 95)),
                'maximo': float(np.max(residual_abs))
            },
            'residual_rel': {
                'media': float(np.mean(residual_rel)),
                'mediana': float(np.median(residual_rel)),
                'iqr': float(np.percentile(residual_rel, 75) - np.percentile(residual_rel, 25)),
                'p95': float(np.percentile(residual_rel, 95)),
                'maximo': float(np.max(residual_rel))
            },
            'sesgo': float(np.mean(np.sign(residual_signed))),
            'sesgo_abs': float(np.abs(np.mean(np.sign(residual_signed))))
        }
        
        # Análisis de convergencia (log-log)
        try:
            log_x = np.log10(x[x > 0])
            log_r = np.log10(residual_abs[x > 0])
            mask_finite = np.isfinite(log_r)
            if np.sum(mask_finite) > 10:
                slope, intercept, r_value, p_value, std_err = linregress(log_x[mask_finite], log_r[mask_finite])
                metricas['convergencia'] = {
                    'pendiente': float(slope),
                    'r_squared': float(r_value**2),
                    'p_value': float(p_value)
                }
            else:
                metricas['convergencia'] = None
        except:
            metricas['convergencia'] = None
        
        return metricas
    
    def aplicar_criterios_aceptacion(self, metricas):
        """Aplicar criterios de aceptación GO externo"""
        criterios = {
            'mediana_rel_ok': metricas['residual_rel']['mediana'] <= 0.002,  # ≤ 0.2%
            'p95_rel_ok': metricas['residual_rel']['p95'] <= 0.006,  # ≤ 0.6%
            'sesgo_ok': metricas['sesgo_abs'] <= 0.15,  # |sesgo| ≤ 0.15
            'convergencia_ok': False
        }
        
        if metricas['convergencia'] is not None:
            criterios['convergencia_ok'] = metricas['convergencia']['pendiente'] <= -0.3
        
        # Decisión global
        todos_ok = all([criterios['mediana_rel_ok'], criterios['p95_rel_ok'], 
                       criterios['sesgo_ok'], criterios['convergencia_ok']])
        
        return {
            'criterios': criterios,
            'decision_global': 'PASS' if todos_ok else 'FAIL',
            'umbrales': {
                'mediana_rel_max': 0.002,
                'p95_rel_max': 0.006,
                'sesgo_abs_max': 0.15,
                'convergencia_min': -0.3
            }
        }
    
    def generar_graficas(self, datos_emparejados, col_ref, tipo_ref, metricas):
        """Generar gráficas de comparación"""
        x = datos_emparejados['x'].values
        spec = datos_emparejados['spec_value'].values
        ref = datos_emparejados[col_ref].values
        residual_abs = np.abs(spec - ref)
        residual_rel = residual_abs / np.maximum(1.0, np.abs(ref))
        
        # 1. Overlay de funciones
        plt.figure(figsize=(12, 8))
        plt.subplot(2, 2, 1)
        plt.plot(x, spec, 'b-', label=f'{tipo_ref}_spec (operativo)', alpha=0.8)
        plt.plot(x, ref, 'r--', label=f'{tipo_ref}_ref', alpha=0.8)
        plt.xlabel('x')
        plt.ylabel(f'{tipo_ref}(x)')
        plt.title(f'Comparación {tipo_ref}(x): Operativo vs Referencia')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 2. Residual absoluto
        plt.subplot(2, 2, 2)
        plt.semilogy(x, residual_abs, 'g-', alpha=0.7)
        plt.xlabel('x')
        plt.ylabel('|Residual|')
        plt.title(f'Residual Absoluto\nMediana: {metricas["residual_abs"]["mediana"]:.2e}')
        plt.grid(True, alpha=0.3)
        
        # 3. Residual relativo
        plt.subplot(2, 2, 3)
        plt.semilogy(x, residual_rel * 100, 'm-', alpha=0.7)
        plt.axhline(y=0.2, color='orange', linestyle='--', alpha=0.8, label='Umbral 0.2%')
        plt.axhline(y=0.6, color='red', linestyle='--', alpha=0.8, label='Umbral p95 0.6%')
        plt.xlabel('x')
        plt.ylabel('Residual Relativo (%)')
        plt.title(f'Residual Relativo\nMediana: {metricas["residual_rel"]["mediana"]*100:.3f}%')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 4. Análisis de convergencia
        plt.subplot(2, 2, 4)
        if metricas.get('convergencia'):
            log_x = np.log10(x)
            log_r = np.log10(residual_abs)
            mask = np.isfinite(log_r)
            plt.scatter(log_x[mask], log_r[mask], alpha=0.6, s=1)
            
            # Línea de tendencia
            slope = metricas['convergencia']['pendiente']
            intercept = np.mean(log_r[mask]) - slope * np.mean(log_x[mask])
            x_fit = np.linspace(log_x[mask].min(), log_x[mask].max(), 100)
            y_fit = slope * x_fit + intercept
            plt.plot(x_fit, y_fit, 'r--', alpha=0.8, 
                    label=f'Pendiente: {slope:.3f}')
            
            plt.xlabel('log₁₀(x)')
            plt.ylabel('log₁₀(|residual|)')
            plt.title('Análisis de Convergencia')
            plt.legend()
        else:
            plt.text(0.5, 0.5, 'Convergencia\nno calculable', 
                    ha='center', va='center', transform=plt.gca().transAxes)
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        archivo_grafica = f'{tipo_ref}_comparison_{self.timestamp}.png'
        plt.savefig(archivo_grafica, dpi=300, bbox_inches='tight')
        plt.close()
        
        return archivo_grafica
    
    def calcular_md5(self, archivo):
        """Calcular MD5 de un archivo"""
        if not os.path.exists(archivo):
            return None
        hash_md5 = hashlib.md5()
        with open(archivo, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_md5.update(chunk)
        return hash_md5.hexdigest()
    
    def generar_provenance(self, archivos_ref, resultados_comparacion):
        """Generar archivo de trazabilidad"""
        provenance = {
            'timestamp': self.timestamp,
            'operacion': 'comparacion_datos_reales',
            'parametros': {
                'tc_ref': self.tc_ref,
                'cutoff_x': self.cutoff_x,
                'x_max': self.x_max,
                'rango_operativo': [self.cutoff_x, self.x_max]
            },
            'archivos_entrada': {},
            'archivos_salida': {},
            'resultados_globales': resultados_comparacion
        }
        
        # MD5 de archivos de entrada
        provenance['archivos_entrada']['psi_operativo'] = {
            'archivo': 'psi_fejer_operativo.csv',
            'md5': self.calcular_md5('psi_fejer_operativo.csv')
        }
        
        for tipo, archivo in archivos_ref.items():
            if os.path.exists(archivo):
                provenance['archivos_entrada'][f'{tipo}_reference'] = {
                    'archivo': archivo,
                    'md5': self.calcular_md5(archivo)
                }
        
        # Guardar provenance
        archivo_prov = f'provenance_compare_{self.timestamp}.json'
        with open(archivo_prov, 'w', encoding='utf-8') as f:
            json.dump(provenance, f, indent=2, ensure_ascii=False)
        
        return archivo_prov
    
    def ejecutar_comparacion(self, archivos_ref):
        """Ejecutar comparación completa"""
        print(f"\n=== COMPARACIÓN CON DATOS REALES - {self.timestamp} ===")
        print(f"Rango operativo: x ∈ [{self.cutoff_x}, {self.x_max:.1f}]")
        
        # 1. Cargar datos
        if not self.cargar_psi_operativo():
            return False
        
        if not self.cargar_referencias(archivos_ref):
            return False
        
        resultados_globales = {
            'timestamp': self.timestamp,
            'comparaciones': {},
            'archivos_generados': []
        }
        
        # 2. Procesar cada tipo de referencia
        for tipo_ref in ['psi', 'pi']:
            if tipo_ref not in self.referencias:
                continue
                
            print(f"\n--- Procesando {tipo_ref.upper()}(x) ---")
            
            try:
                # Emparejar mallas
                col_ref = f'{tipo_ref}_x'
                datos_emparejados = self.emparejar_mallas(self.referencias[tipo_ref], col_ref)
                print(f"✓ Mallas emparejadas: {len(datos_emparejados)} puntos comunes")
                
                # Calcular métricas
                metricas = self.calcular_metricas(datos_emparejados, f'{col_ref}_ref')
                print(f"✓ Métricas calculadas")
                
                # Aplicar criterios
                evaluacion = self.aplicar_criterios_aceptacion(metricas)
                print(f"✓ Evaluación: {evaluacion['decision_global']}")
                
                # Generar gráficas
                archivo_grafica = self.generar_graficas(datos_emparejados, f'{col_ref}_ref', tipo_ref, metricas)
                print(f"✓ Gráfica generada: {archivo_grafica}")
                
                # Guardar tabla de comparación
                archivo_tabla = f'compare_{tipo_ref}_table_{self.timestamp}.csv'
                datos_emparejados['residual_abs'] = np.abs(datos_emparejados['spec_value'] - datos_emparejados[f'{col_ref}_ref'])
                datos_emparejados['residual_rel'] = datos_emparejados['residual_abs'] / np.maximum(1.0, np.abs(datos_emparejados[f'{col_ref}_ref']))
                datos_emparejados.to_csv(archivo_tabla, index=False)
                print(f"✓ Tabla guardada: {archivo_tabla}")
                
                # Consolidar resultados
                resultado_tipo = {
                    'metricas': metricas,
                    'evaluacion': evaluacion,
                    'archivos': {
                        'grafica': archivo_grafica,
                        'tabla': archivo_tabla
                    }
                }
                
                resultados_globales['comparaciones'][tipo_ref] = resultado_tipo
                resultados_globales['archivos_generados'].extend([archivo_grafica, archivo_tabla])
                
            except Exception as e:
                print(f"✗ Error procesando {tipo_ref}: {e}")
                continue
        
        # 3. Generar resumen global
        archivo_resumen = f'compare_summary_{self.timestamp}.json'
        with open(archivo_resumen, 'w', encoding='utf-8') as f:
            json.dump(resultados_globales, f, indent=2, ensure_ascii=False)
        
        resultados_globales['archivos_generados'].append(archivo_resumen)
        print(f"\n✓ Resumen global: {archivo_resumen}")
        
        # 4. Generar provenance
        archivo_prov = self.generar_provenance(archivos_ref, resultados_globales)
        resultados_globales['archivos_generados'].append(archivo_prov)
        print(f"✓ Trazabilidad: {archivo_prov}")
        
        # 5. Reporte final
        print(f"\n=== REPORTE FINAL ===")
        for tipo, resultado in resultados_globales['comparaciones'].items():
            decision = resultado['evaluacion']['decision_global']
            mediana_rel = resultado['metricas']['residual_rel']['mediana'] * 100
            p95_rel = resultado['metricas']['residual_rel']['p95'] * 100
            print(f"{tipo.upper()}(x): {decision} (mediana: {mediana_rel:.3f}%, p95: {p95_rel:.3f}%)")
        
        print(f"\nArchivos generados: {len(resultados_globales['archivos_generados'])}")
        for archivo in resultados_globales['archivos_generados']:
            print(f"  - {archivo}")
        
        return True

def main():
    """Función principal"""
    # Configurar archivos de referencia disponibles
    archivos_referencia = {
        'pi': 'pi_reference.csv',
        'psi': 'psi_reference.csv', 
        'bounds': 'bounds_reference.csv'
    }
    
    print("COMPARADOR CON DATOS REALES - Sistema ψ(x) Operativo")
    print("=====================================================")
    print("\nArchivos de referencia esperados:")
    for tipo, archivo in archivos_referencia.items():
        existe = "✓" if os.path.exists(archivo) else "✗"
        print(f"  {existe} {archivo} ({tipo})")
    
    # Verificar que existe al menos una referencia
    referencias_disponibles = [k for k, v in archivos_referencia.items() if os.path.exists(v)]
    if not referencias_disponibles:
        print("\n⚠ No se encontraron archivos de referencia válidos.")
        print("\nPor favor, proporciona al menos uno de estos archivos:")
        print("- pi_reference.csv (columnas: x, pi_x)")
        print("- psi_reference.csv (columnas: x, psi_x)")
        print("- bounds_reference.csv (columnas: x, lower, upper)")
        return False
    
    print(f"\n✓ Referencias disponibles: {', '.join(referencias_disponibles)}")
    
    # Ejecutar comparación
    comparador = ComparadorDatosReales()
    exito = comparador.ejecutar_comparacion(archivos_referencia)
    
    if exito:
        print("\n🎯 Comparación completada exitosamente")
        return True
    else:
        print("\n❌ Error en la comparación")
        return False

if __name__ == "__main__":
    main()