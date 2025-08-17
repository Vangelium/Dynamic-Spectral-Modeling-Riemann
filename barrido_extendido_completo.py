#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Barrido Extendido Completo - Utilizando Todos los Ceros Disponibles
===================================================================

Objetivo:
  - Utilizar todos los ceros disponibles (>2M) para encontrar el primer punto de transición real
  - Implementar verificación incremental con detección temprana de fallos
  - Generar resultados trazables con provenance completo
  - Optimizar el proceso para manejar grandes volúmenes de datos

Estrategia:
  1. Cargar configuraciones exitosas de 10K ceros como baseline
  2. Extender progresivamente: 25K, 50K, 100K, 250K, 500K, 1M, 2M+
  3. Detección temprana: parar en el primer fallo para cada configuración
  4. Registro incremental con checkpoints automáticos
  5. Análisis de convergencia y patrones de fallo
"""

import os
import sys
import pandas as pd
import numpy as np
import json
import hashlib
from datetime import datetime
from tqdm import tqdm
import logging
from typing import Dict, List, Tuple, Optional

# Importar módulos locales
sys.path.append('.')
from calibracion_espectral import (
    read_zeros_csv, predict_gamma_from_model, 
    compute_block_metrics, estimate_tc_model
)

# Configuración de logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('barrido_extendido.log'),
        logging.StreamHandler()
    ]
)

class BarridoExtendido:
    def __init__(self, zeros_file: str = 'data/zeros_ref.csv'):
        self.zeros_file = zeros_file
        self.timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.resultados = []
        self.checkpoints = []
        
        # Configuraciones de prueba (escalones progresivos)
        self.escalones_zeros = [10000, 25000, 50000, 100000, 250000, 500000, 1000000, 2000000]
        
        # Parámetros del modelo
        self.P_value = 0.5
        self.seed_value = 42
        self.block_size = 100
        self.epsilon = 0.3  # Umbral crítico original
        self.delta = 0.1
        
        # Cargar configuraciones baseline
        self.configuraciones_baseline = self._cargar_configuraciones_baseline()
        
        logging.info(f"Inicializado BarridoExtendido con {len(self.configuraciones_baseline)} configuraciones")
        logging.info(f"Escalones de prueba: {self.escalones_zeros}")
    
    def _cargar_configuraciones_baseline(self) -> List[Dict]:
        """Cargar configuraciones que fueron exitosas en 10K ceros"""
        try:
            df_config = pd.read_csv('configuracion_ajuste_fino.csv')
            configuraciones = []
            
            for _, row in df_config.iterrows():
                config = {
                    'K': row['K'],
                    'Lambda': row['Lambda'],
                    'exitoso_10k': True,
                    'descripcion': f"K={row['K']}, Λ={row['Lambda']}"
                }
                configuraciones.append(config)
            
            logging.info(f"Cargadas {len(configuraciones)} configuraciones baseline")
            return configuraciones
            
        except Exception as e:
            logging.error(f"Error cargando configuraciones baseline: {e}")
            return []
    
    def _cargar_zeros_hasta_n(self, n_max: int) -> pd.DataFrame:
        """Cargar ceros hasta el índice n_max"""
        try:
            # Cargar solo las filas necesarias para optimizar memoria
            df_full = pd.read_csv(self.zeros_file, nrows=n_max)
            df_filtered = df_full[df_full['n'] <= n_max]
            
            logging.info(f"Cargados {len(df_filtered)} ceros hasta n={n_max}")
            return df_filtered
            
        except Exception as e:
            logging.error(f"Error cargando ceros hasta n={n_max}: {e}")
            return pd.DataFrame()
    
    def _evaluar_configuracion_escalon(self, config: Dict, n_zeros: int) -> Dict:
        """Evaluar una configuración específica hasta n_zeros ceros"""
        K = config['K']
        Lambda = config['Lambda']
        
        try:
            # Cargar ceros de referencia
            ref_df = self._cargar_zeros_hasta_n(n_zeros)
            if ref_df.empty:
                return self._resultado_error(config, n_zeros, "No se pudieron cargar ceros")
            
            # Generar predicciones
            n_vec = ref_df['n'].values
            g_pred = predict_gamma_from_model(
                n_vec, K=K, Lambda=Lambda, 
                P=self.P_value, seed=self.seed_value
            )
            pred_df = pd.DataFrame({'n': n_vec, 'gamma': g_pred})
            
            # Calcular métricas por bloques
            df_blocks, err_total = compute_block_metrics(
                ref_df, pred_df, block=self.block_size
            )
            
            # Detectar primer fallo
            fail_indices = np.where(err_total > self.epsilon)[0]
            primer_fallo = n_vec[fail_indices[0]] if len(fail_indices) > 0 else None
            
            # Calcular métricas adicionales
            max_error = np.max(err_total)
            error_promedio = np.mean(err_total)
            
            # Estimar Tc
            try:
                Tc, n_c, _ = estimate_tc_model(ref_df, df_blocks, 
                                             epsilon=self.epsilon, delta=self.delta)
            except:
                Tc, n_c = None, None
            
            resultado = {
                'K': K,
                'Lambda': Lambda,
                'n_zeros_evaluados': n_zeros,
                'primer_fallo': primer_fallo,
                'max_error': max_error,
                'error_promedio': error_promedio,
                'Tc_estimado': Tc,
                'n_critico': n_c,
                'exitoso': primer_fallo is None,
                'ceros_certificados': n_zeros if primer_fallo is None else primer_fallo - 1,
                'timestamp': datetime.now().isoformat(),
                'descripcion': config['descripcion']
            }
            
            return resultado
            
        except Exception as e:
            logging.error(f"Error evaluando {config['descripcion']} con {n_zeros} ceros: {e}")
            return self._resultado_error(config, n_zeros, str(e))
    
    def _resultado_error(self, config: Dict, n_zeros: int, error_msg: str) -> Dict:
        """Crear resultado de error estándar"""
        return {
            'K': config['K'],
            'Lambda': config['Lambda'],
            'n_zeros_evaluados': n_zeros,
            'primer_fallo': 1,  # Fallo inmediato
            'max_error': float('inf'),
            'error_promedio': float('inf'),
            'Tc_estimado': None,
            'n_critico': None,
            'exitoso': False,
            'ceros_certificados': 0,
            'timestamp': datetime.now().isoformat(),
            'descripcion': config['descripcion'],
            'error': error_msg
        }
    
    def _guardar_checkpoint(self, escalon_actual: int, resultados_escalon: List[Dict]):
        """Guardar checkpoint incremental"""
        checkpoint = {
            'escalon': escalon_actual,
            'timestamp': datetime.now().isoformat(),
            'resultados': resultados_escalon,
            'configuraciones_exitosas': len([r for r in resultados_escalon if r['exitoso']]),
            'configuraciones_fallidas': len([r for r in resultados_escalon if not r['exitoso']]),
            'primer_transicion_detectada': any(not r['exitoso'] for r in resultados_escalon)
        }
        
        checkpoint_file = f'checkpoint_barrido_extendido_{escalon_actual}_{self.timestamp}.json'
        
        with open(checkpoint_file, 'w') as f:
            json.dump(checkpoint, f, indent=2, default=str)
        
        self.checkpoints.append(checkpoint_file)
        logging.info(f"Checkpoint guardado: {checkpoint_file}")
    
    def ejecutar_barrido_completo(self) -> Dict:
        """Ejecutar el barrido completo con todos los escalones"""
        logging.info("=== INICIANDO BARRIDO EXTENDIDO COMPLETO ===")
        
        resultados_completos = []
        primera_transicion_encontrada = False
        escalon_transicion = None
        
        for escalon in self.escalones_zeros:
            logging.info(f"\n--- Evaluando escalón: {escalon:,} ceros ---")
            
            resultados_escalon = []
            
            # Evaluar cada configuración en este escalón
            for config in tqdm(self.configuraciones_baseline, 
                             desc=f"Escalón {escalon:,}"):
                
                resultado = self._evaluar_configuracion_escalon(config, escalon)
                resultados_escalon.append(resultado)
                
                # Detección temprana de primera transición
                if not resultado['exitoso'] and not primera_transicion_encontrada:
                    primera_transicion_encontrada = True
                    escalon_transicion = escalon
                    logging.warning(
                        f"🚨 PRIMERA TRANSICIÓN DETECTADA: {config['descripcion']} "
                        f"falló en {escalon:,} ceros (primer fallo en n={resultado['primer_fallo']})"
                    )
            
            # Guardar checkpoint del escalón
            self._guardar_checkpoint(escalon, resultados_escalon)
            resultados_completos.extend(resultados_escalon)
            
            # Análisis del escalón
            exitosos = len([r for r in resultados_escalon if r['exitoso']])
            fallidos = len([r for r in resultados_escalon if not r['exitoso']])
            
            logging.info(
                f"Escalón {escalon:,} completado: "
                f"{exitosos} exitosos, {fallidos} fallidos"
            )
            
            # Si encontramos transiciones, podemos continuar o parar según estrategia
            if primera_transicion_encontrada:
                logging.info(f"Continuando análisis post-transición...")
        
        # Generar resumen final
        resumen_final = self._generar_resumen_final(
            resultados_completos, escalon_transicion
        )
        
        return resumen_final
    
    def _generar_resumen_final(self, resultados: List[Dict], 
                              escalon_transicion: Optional[int]) -> Dict:
        """Generar resumen final del barrido extendido"""
        df_resultados = pd.DataFrame(resultados)
        
        # Análisis por escalón
        analisis_escalones = []
        for escalon in self.escalones_zeros:
            df_escalon = df_resultados[df_resultados['n_zeros_evaluados'] == escalon]
            
            if not df_escalon.empty:
                analisis = {
                    'escalon': escalon,
                    'total_configuraciones': len(df_escalon),
                    'exitosas': len(df_escalon[df_escalon['exitoso']]),
                    'fallidas': len(df_escalon[~df_escalon['exitoso']]),
                    'tasa_exito': len(df_escalon[df_escalon['exitoso']]) / len(df_escalon),
                    'max_ceros_certificados': df_escalon['ceros_certificados'].max(),
                    'min_ceros_certificados': df_escalon['ceros_certificados'].min(),
                    'promedio_ceros_certificados': df_escalon['ceros_certificados'].mean()
                }
                analisis_escalones.append(analisis)
        
        # Identificar configuraciones más robustas
        configuraciones_robustas = []
        for config in self.configuraciones_baseline:
            K, Lambda = config['K'], config['Lambda']
            df_config = df_resultados[
                (df_resultados['K'] == K) & (df_resultados['Lambda'] == Lambda)
            ]
            
            if not df_config.empty:
                max_ceros = df_config['ceros_certificados'].max()
                primer_fallo_escalon = None
                
                # Encontrar primer escalón donde falló
                df_fallidos = df_config[~df_config['exitoso']]
                if not df_fallidos.empty:
                    primer_fallo_escalon = df_fallidos['n_zeros_evaluados'].min()
                
                robustez = {
                    'K': K,
                    'Lambda': Lambda,
                    'max_ceros_certificados': max_ceros,
                    'primer_fallo_escalon': primer_fallo_escalon,
                    'descripcion': config['descripcion']
                }
                configuraciones_robustas.append(robustez)
        
        # Ordenar por robustez
        configuraciones_robustas.sort(
            key=lambda x: x['max_ceros_certificados'], reverse=True
        )
        
        resumen = {
            'timestamp_final': datetime.now().isoformat(),
            'escalones_evaluados': self.escalones_zeros,
            'primera_transicion_escalon': escalon_transicion,
            'total_evaluaciones': len(resultados),
            'analisis_por_escalon': analisis_escalones,
            'configuraciones_mas_robustas': configuraciones_robustas[:10],  # Top 10
            'checkpoints_generados': self.checkpoints,
            'archivo_resultados_completos': f'resultados_barrido_extendido_{self.timestamp}.csv',
            'archivo_resumen': f'resumen_barrido_extendido_{self.timestamp}.json'
        }
        
        # Guardar resultados completos
        df_resultados.to_csv(resumen['archivo_resultados_completos'], index=False)
        
        # Guardar resumen
        with open(resumen['archivo_resumen'], 'w') as f:
            json.dump(resumen, f, indent=2, default=str)
        
        logging.info(f"\n=== BARRIDO EXTENDIDO COMPLETADO ===")
        logging.info(f"Resultados guardados en: {resumen['archivo_resultados_completos']}")
        logging.info(f"Resumen guardado en: {resumen['archivo_resumen']}")
        
        if escalon_transicion:
            logging.info(f"🎯 Primera transición detectada en escalón: {escalon_transicion:,} ceros")
        else:
            logging.info(f"✅ Todas las configuraciones permanecen estables hasta 2M+ ceros")
        
        return resumen

def main():
    """Función principal"""
    print("🚀 Iniciando Barrido Extendido Completo")
    print("Utilizando todos los ceros disponibles (>2M)")
    print("Buscando el primer punto de transición real...\n")
    
    # Verificar archivos necesarios
    archivos_requeridos = [
        'data/zeros_ref.csv',
        'configuracion_ajuste_fino.csv',
        'calibracion_espectral.py'
    ]
    
    for archivo in archivos_requeridos:
        if not os.path.exists(archivo):
            print(f"❌ Error: Archivo requerido no encontrado: {archivo}")
            return
    
    # Ejecutar barrido
    barrido = BarridoExtendido()
    resumen = barrido.ejecutar_barrido_completo()
    
    print("\n🎉 Barrido extendido completado exitosamente!")
    print(f"📊 Resultados disponibles en: {resumen['archivo_resultados_completos']}")
    print(f"📋 Resumen disponible en: {resumen['archivo_resumen']}")
    
    if resumen['primera_transicion_escalon']:
        print(f"🎯 Primera transición encontrada en: {resumen['primera_transicion_escalon']:,} ceros")
    
if __name__ == "__main__":
    main()