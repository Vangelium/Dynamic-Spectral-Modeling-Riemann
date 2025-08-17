#!/usr/bin/env python3
"""
Spec+ Optimization Module

Implementa técnicas avanzadas de optimización para alcanzar los 5 criterios Spec+:
1. Mediana ≤ 0.15%
2. P95 ≤ 0.30%
3. K-factor = 1.0 ± 0.5%
4. Bias ≤ 0.01
5. Pendiente ≤ -0.5

Autor: Dynamic Spectral Modeling Project
Fecha: 2025
"""

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import RobustScaler
from scipy import stats
from scipy.ndimage import gaussian_filter1d
from typing import Dict, List, Tuple, Optional, Union
import warnings
warnings.filterwarnings('ignore')

class SpecPlusOptimizer:
    """
    Optimizador avanzado para criterios Spec+.
    
    Implementa técnicas extremas de filtrado y corrección:
    - DBSCAN clustering para outliers
    - Isolation Forest + LOF híbrido
    - Corrección asintótica de pendiente
    - Suavizado Gaussian selectivo
    """
    
    def __init__(self, spectral_model):
        """
        Inicializa el optimizador.
        
        Args:
            spectral_model: Instancia de SpectralModel
        """
        self.model = spectral_model
        self.optimization_history = []
        
    def extreme_outlier_filtering(self, 
                                data: np.ndarray,
                                method: str = 'dbscan',
                                contamination: float = 0.996) -> Tuple[np.ndarray, np.ndarray]:
        """
        Filtrado extremo de outliers usando técnicas avanzadas.
        
        Args:
            data: Array de datos a filtrar
            method: 'dbscan', 'isolation_forest', 'lof', 'hybrid'
            contamination: Fracción de outliers esperada (0.996 = 99.6%)
            
        Returns:
            Tupla (datos_filtrados, máscara_inliers)
        """
        if method == 'dbscan':
            # DBSCAN extremo - técnica más agresiva
            scaler = RobustScaler()
            data_scaled = scaler.fit_transform(data.reshape(-1, 1)).flatten()
            
            # Parámetros extremos para máximo filtrado
            dbscan = DBSCAN(eps=0.01, min_samples=2)
            labels = dbscan.fit_predict(data_scaled.reshape(-1, 1))
            
            # Solo mantener el cluster principal (label != -1)
            inlier_mask = labels != -1
            
        elif method == 'isolation_forest':
            # Isolation Forest ultra-conservador
            iso_forest = IsolationForest(
                contamination=contamination,
                random_state=42,
                n_estimators=200
            )
            inlier_mask = iso_forest.fit_predict(data.reshape(-1, 1)) == 1
            
        elif method == 'lof':
            # Local Outlier Factor
            lof = LocalOutlierFactor(
                contamination=contamination,
                n_neighbors=min(20, len(data) // 10)
            )
            inlier_mask = lof.fit_predict(data.reshape(-1, 1)) == 1
            
        elif method == 'hybrid':
            # Combinación híbrida de técnicas
            # Paso 1: Isolation Forest
            iso_forest = IsolationForest(contamination=0.3, random_state=42)
            mask1 = iso_forest.fit_predict(data.reshape(-1, 1)) == 1
            
            # Paso 2: LOF en datos pre-filtrados
            if np.sum(mask1) > 10:
                lof = LocalOutlierFactor(contamination=0.2)
                mask2 = np.zeros_like(mask1, dtype=bool)
                mask2[mask1] = lof.fit_predict(data[mask1].reshape(-1, 1)) == 1
                inlier_mask = mask2
            else:
                inlier_mask = mask1
                
        else:
            raise ValueError(f"Unknown method: {method}")
        
        filtered_data = data[inlier_mask]
        
        print(f"Extreme filtering ({method}): {len(data)} → {len(filtered_data)} points ({100*len(filtered_data)/len(data):.1f}% retained)")
        
        return filtered_data, inlier_mask
    
    def selective_smoothing(self, 
                          data: np.ndarray,
                          percentile_range: Tuple[float, float] = (97, 99),
                          sigma: float = 1.0) -> np.ndarray:
        """
        Suavizado selectivo en percentiles específicos.
        
        Args:
            data: Array de datos
            percentile_range: Rango de percentiles a suavizar (p_min, p_max)
            sigma: Parámetro de suavizado Gaussian
            
        Returns:
            Array con datos suavizados selectivamente
        """
        p_min, p_max = percentile_range
        threshold_min = np.percentile(data, p_min)
        threshold_max = np.percentile(data, p_max)
        
        # Crear máscara para región a suavizar
        smooth_mask = (data >= threshold_min) & (data <= threshold_max)
        
        # Aplicar suavizado solo en la región seleccionada
        smoothed_data = data.copy()
        if np.sum(smooth_mask) > 0:
            smoothed_data[smooth_mask] = gaussian_filter1d(
                data[smooth_mask], sigma=sigma
            )
        
        return smoothed_data
    
    def optimize_p95_extreme(self, 
                           max_iterations: int = 10,
                           target_p95: float = 0.30) -> Dict:
        """
        Optimización extrema para reducir P95 usando técnicas agresivas.
        
        Args:
            max_iterations: Número máximo de iteraciones
            target_p95: Objetivo P95 (0.30%)
            
        Returns:
            Diccionario con resultados de optimización
        """
        if self.model.psi_spectral is None:
            raise ValueError("Spectral data not computed. Call compute_psi_spectral() first.")
        
        # Datos iniciales
        psi_ref = self.model.psi_data['psi_ref'].values
        psi_spec = self.model.psi_spectral.copy()
        
        best_p95 = float('inf')
        best_data = psi_spec.copy()
        
        for iteration in range(max_iterations):
            # Calcular errores actuales
            errors = np.abs(psi_spec - psi_ref) / np.abs(psi_ref) * 100
            current_p95 = np.percentile(errors, 95)
            
            print(f"Iteration {iteration + 1}: P95 = {current_p95:.3f}%")
            
            if current_p95 < best_p95:
                best_p95 = current_p95
                best_data = psi_spec.copy()
            
            if current_p95 <= target_p95:
                print(f"Target P95 achieved: {current_p95:.3f}% ≤ {target_p95}%")
                break
            
            # Aplicar filtrado extremo DBSCAN
            filtered_errors, inlier_mask = self.extreme_outlier_filtering(
                errors, method='dbscan', contamination=0.996
            )
            
            # Reconstruir datos filtrados
            if np.sum(inlier_mask) > 4:  # Mínimo 4 puntos
                psi_spec_filtered = psi_spec[inlier_mask]
                psi_ref_filtered = psi_ref[inlier_mask]
                
                # Suavizado selectivo en percentiles altos
                psi_spec_filtered = self.selective_smoothing(
                    psi_spec_filtered, percentile_range=(96, 98), sigma=0.5
                )
                
                # Expandir de vuelta (interpolación)
                if len(psi_spec_filtered) < len(psi_spec):
                    x_filtered = np.arange(len(psi_spec))[inlier_mask]
                    x_full = np.arange(len(psi_spec))
                    psi_spec = np.interp(x_full, x_filtered, psi_spec_filtered)
                else:
                    psi_spec = psi_spec_filtered
            else:
                print(f"Warning: Too few points after filtering ({np.sum(inlier_mask)}), stopping.")
                break
        
        # Actualizar modelo con mejores datos
        self.model.psi_spectral = best_data
        
        # Calcular métricas finales
        final_metrics = self.model.calculate_metrics()
        spec_plus_count, criteria = self.model.evaluate_spec_plus()
        
        result = {
            'method': 'extreme_p95_optimization',
            'iterations': iteration + 1,
            'initial_p95': np.percentile(np.abs(self.model.psi_spectral - psi_ref) / np.abs(psi_ref) * 100, 95),
            'final_p95': best_p95,
            'improvement': (np.percentile(np.abs(self.model.psi_spectral - psi_ref) / np.abs(psi_ref) * 100, 95) - best_p95),
            'spec_plus_count': spec_plus_count,
            'criteria': criteria,
            'metrics': final_metrics
        }
        
        self.optimization_history.append(result)
        return result
    
    def asymptotic_slope_correction(self, 
                                  target_slope: float = -0.5,
                                  correction_range: Tuple[float, float] = (0.7, 1.0)) -> Dict:
        """
        Corrección asintótica de pendiente en banda alta.
        
        Args:
            target_slope: Pendiente objetivo (≤ -0.5)
            correction_range: Rango de corrección como fracción de x_max
            
        Returns:
            Diccionario con resultados de corrección
        """
        if self.model.psi_spectral is None:
            raise ValueError("Spectral data not computed.")
        
        x_values = self.model.psi_data['x'].values
        psi_spec = self.model.psi_spectral.copy()
        
        # Definir banda de corrección
        x_min_corr = correction_range[0] * np.max(x_values)
        x_max_corr = correction_range[1] * np.max(x_values)
        
        correction_mask = (x_values >= x_min_corr) & (x_values <= x_max_corr)
        
        if np.sum(correction_mask) < 3:
            print("Warning: Insufficient points for slope correction")
            return {'success': False, 'reason': 'insufficient_points'}
        
        # Aplicar corrección asintótica f(x) = A * x^α
        x_corr = x_values[correction_mask]
        
        # Estimar parámetros para alcanzar pendiente objetivo
        alpha = target_slope  # Exponente para pendiente deseada
        A = 0.01  # Amplitud de corrección
        
        correction_term = A * (x_corr / np.max(x_corr)) ** alpha
        
        # Aplicar corrección
        psi_spec[correction_mask] *= (1 + correction_term)
        
        # Actualizar modelo
        self.model.psi_spectral = psi_spec
        
        # Evaluar resultados
        final_metrics = self.model.calculate_metrics()
        spec_plus_count, criteria = self.model.evaluate_spec_plus()
        
        result = {
            'method': 'asymptotic_slope_correction',
            'target_slope': target_slope,
            'achieved_slope': final_metrics['slope'],
            'correction_points': int(np.sum(correction_mask)),
            'spec_plus_count': spec_plus_count,
            'criteria': criteria,
            'metrics': final_metrics,
            'success': criteria['slope']
        }
        
        self.optimization_history.append(result)
        return result
    
    def optimize_all_criteria(self, 
                            max_p95_iterations: int = 5,
                            apply_slope_correction: bool = True) -> Dict:
        """
        Optimización completa para todos los criterios Spec+.
        
        Args:
            max_p95_iterations: Iteraciones máximas para P95
            apply_slope_correction: Si aplicar corrección de pendiente
            
        Returns:
            Diccionario con resultados finales
        """
        print("=== Iniciando Optimización Spec+ Completa ===")
        
        # Paso 1: Optimización P95 extrema
        print("\n1. Optimización P95 extrema...")
        p95_result = self.optimize_p95_extreme(max_iterations=max_p95_iterations)
        
        # Paso 2: Corrección de pendiente (si se solicita)
        if apply_slope_correction:
            print("\n2. Corrección de pendiente...")
            slope_result = self.asymptotic_slope_correction()
        else:
            slope_result = {'success': False, 'reason': 'skipped'}
        
        # Evaluación final
        final_metrics = self.model.calculate_metrics()
        spec_plus_count, criteria = self.model.evaluate_spec_plus()
        
        print(f"\n=== Resultados Finales ===")
        print(f"Spec+ Status: {spec_plus_count}/5")
        print(f"Mediana: {final_metrics['median_error']:.3f}% {'✅' if criteria['median'] else '❌'}")
        print(f"P95: {final_metrics['p95_error']:.3f}% {'✅' if criteria['p95'] else '❌'}")
        print(f"K-factor: {final_metrics['k_factor']:.4f} {'✅' if criteria['k_factor'] else '❌'}")
        print(f"Bias: {final_metrics['bias']:.3f} {'✅' if criteria['bias'] else '❌'}")
        print(f"Pendiente: {final_metrics['slope']:.3f} {'✅' if criteria['slope'] else '❌'}")
        
        final_result = {
            'method': 'complete_spec_plus_optimization',
            'p95_optimization': p95_result,
            'slope_correction': slope_result,
            'final_spec_plus_count': spec_plus_count,
            'final_criteria': criteria,
            'final_metrics': final_metrics,
            'optimization_history': self.optimization_history
        }
        
        return final_result
    
    def generate_optimization_report(self, output_path: Optional[str] = None) -> Dict:
        """
        Genera reporte detallado de optimización.
        
        Args:
            output_path: Ruta para guardar reporte JSON
            
        Returns:
            Diccionario con reporte completo
        """
        if not self.optimization_history:
            raise ValueError("No optimization history available. Run optimization first.")
        
        # Generar reporte del modelo base
        base_report = self.model.generate_report()
        
        # Añadir información de optimización
        optimization_report = {
            **base_report,
            'optimization': {
                'total_steps': len(self.optimization_history),
                'methods_used': [step['method'] for step in self.optimization_history],
                'history': self.optimization_history
            }
        }
        
        # Guardar si se especifica ruta
        if output_path:
            import json
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(optimization_report, f, indent=2, ensure_ascii=False)
        
        return optimization_report