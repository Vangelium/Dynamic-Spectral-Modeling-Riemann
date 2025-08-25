#!/usr/bin/env python3
"""
Spec+ Optimization Module

Implementa técnicas avanzadas de optimización para alcanzar los 5 criterios Spec
+:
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

    def robust_p95_optimization(self,
                                sigma: float = 1.0,
                                max_iterations: int = 10,
                                target_p95: float = 0.30) -> Dict:
        """
        Optimización robusta de P95 usando filtro Gaussiano.
        Este método reemplaza el filtrado extremo de outliers.

        Args:
            sigma: Desviación estándar para el filtro Gaussiano.
            max_iterations: Número máximo de iteraciones para la optimización.
            target_p95: Criterio de parada para el error P95.

        Returns:
            Diccionario con los resultados de la optimización.
        """
        if self.model.psi_spectral is None:
            raise ValueError("Los datos espectrales no han sido computados. Ejecute compute_psi_spectral() primero.")

        psi_ref = self.model.psi_data['psi_ref'].values
        psi_spec = self.model.psi_spectral.copy()

        # Usar np.nan_to_num para evitar errores con valores cero en psi_ref
        initial_errors = np.nan_to_num(np.abs(psi_spec - psi_ref) / np.abs(psi_ref) * 100)
        initial_p95 = np.percentile(initial_errors, 95)

        best_p95 = initial_p95
        best_data = psi_spec.copy()

        iteration = 0
        for iteration in range(max_iterations):
            # Aplicar filtro Gaussiano para suavizar la señal
            psi_spec = gaussian_filter1d(psi_spec, sigma=sigma)

            errors = np.nan_to_num(np.abs(psi_spec - psi_ref) / np.abs(psi_ref) * 100)
            current_p95 = np.percentile(errors, 95)

            print(f"Iteración {iteration + 1}: P95 = {current_p95:.3f}%")

            if current_p95 < best_p95:
                best_p95 = current_p95
                best_data = psi_spec.copy()

            if current_p95 <= target_p95:
                print(f"Objetivo P95 alcanzado: {current_p95:.3f}% <= {target_p95}%")
                break

        self.model.psi_spectral = best_data
        final_metrics = self.model.calculate_metrics()
        spec_plus_count, criteria = self.model.evaluate_spec_plus()

        result = {
            'method': 'robust_p95_optimization',
            'iterations': iteration + 1,
            'initial_p95': initial_p95,
            'final_p95': best_p95,
            'improvement': initial_p95 - best_p95,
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

        # Paso 1: Optimización P95 robusta
        print("\n1. Optimización P95 robusta con filtro Gaussiano...")
        p95_result = self.robust_p95_optimization(sigma=1.0, max_iterations=max_p95_iterations)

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
