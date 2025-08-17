#!/usr/bin/env python3
"""
Inverse Spectral Analysis Module

Implementa la estimación inversa ψ(x) → {γ} usando técnicas de procesamiento de señales:
- FFT con interpolación parabólica
- ESPRIT (Estimation of Signal Parameters via Rotational Invariance Techniques)
- Análisis de señal analítica (Hilbert)
- Validación cruzada con múltiples rangos

Autor: Dynamic Spectral Modeling Project
Fecha: 2025
"""

import numpy as np
import pandas as pd
from scipy.fft import fft, fftfreq, hilbert
from scipy.signal import find_peaks, windows
from scipy.linalg import svd, eig
from typing import Dict, List, Tuple, Optional, Union
import warnings
warnings.filterwarnings('ignore')

class InverseSpectralAnalyzer:
    """
    Analizador espectral inverso para estimación de ceros de Riemann.
    
    Implementa múltiples técnicas:
    - FFT con detección de picos y interpolación parabólica
    - ESPRIT para super-resolución espectral
    - Análisis de señal analítica
    - Validación cruzada
    """
    
    def __init__(self, spectral_model):
        """
        Inicializa el analizador inverso.
        
        Args:
            spectral_model: Instancia de SpectralModel
        """
        self.model = spectral_model
        self.estimation_history = []
        
    def parabolic_interpolation(self, 
                              magnitude: np.ndarray, 
                              peak_indices: np.ndarray) -> np.ndarray:
        """
        Interpolación parabólica 3-puntos para refinamiento de picos FFT.
        
        Fórmula: δ̂ = ½(M[k-1]-M[k+1])/(M[k-1]-2M[k]+M[k+1])
        
        Args:
            magnitude: Magnitud del espectro FFT
            peak_indices: Índices de picos detectados
            
        Returns:
            Array con correcciones δ para cada pico
        """
        corrections = np.zeros(len(peak_indices))
        
        for i, k in enumerate(peak_indices):
            # Verificar que tenemos puntos vecinos
            if k > 0 and k < len(magnitude) - 1:
                M_prev = magnitude[k-1]
                M_curr = magnitude[k]
                M_next = magnitude[k+1]
                
                # Interpolación parabólica
                denominator = M_prev - 2*M_curr + M_next
                if abs(denominator) > 1e-10:  # Evitar división por cero
                    delta = 0.5 * (M_prev - M_next) / denominator
                    corrections[i] = delta
        
        return corrections
    
    def fft_estimation(self, 
                      x_range: Tuple[float, float] = (50, 1000),
                      window_type: str = 'kaiser',
                      beta: float = 8.0,
                      min_peak_height: float = 0.1) -> Dict:
        """
        Estimación de ceros usando FFT con interpolación parabólica.
        
        Args:
            x_range: Rango de x para análisis
            window_type: Tipo de ventana ('kaiser', 'hann', 'blackman')
            beta: Parámetro β para ventana Kaiser
            min_peak_height: Altura mínima relativa de picos
            
        Returns:
            Diccionario con estimaciones y métricas
        """
        if self.model.psi_spectral is None:
            raise ValueError("Spectral data not computed.")
        
        # Filtrar datos en rango especificado
        x_values = self.model.psi_data['x'].values
        mask = (x_values >= x_range[0]) & (x_values <= x_range[1])
        
        x_filtered = x_values[mask]
        psi_filtered = self.model.psi_spectral[mask]
        
        if len(x_filtered) < 10:
            raise ValueError(f"Insufficient data points in range {x_range}")
        
        # Aplicar ventana
        if window_type == 'kaiser':
            window = windows.kaiser(len(psi_filtered), beta=beta)
        elif window_type == 'hann':
            window = windows.hann(len(psi_filtered))
        elif window_type == 'blackman':
            window = windows.blackman(len(psi_filtered))
        else:
            window = np.ones(len(psi_filtered))
        
        psi_windowed = psi_filtered * window
        
        # FFT
        fft_result = fft(psi_windowed)
        freqs = fftfreq(len(psi_windowed), d=np.mean(np.diff(x_filtered)))
        magnitude = np.abs(fft_result)
        
        # Detectar picos
        peaks, properties = find_peaks(
            magnitude[:len(magnitude)//2],  # Solo frecuencias positivas
            height=min_peak_height * np.max(magnitude),
            distance=2
        )
        
        if len(peaks) == 0:
            return {
                'method': 'fft',
                'success': False,
                'reason': 'no_peaks_detected',
                'estimates': [],
                'errors': [],
                'median_error': np.nan
            }
        
        # Interpolación parabólica para refinamiento
        corrections = self.parabolic_interpolation(magnitude, peaks)
        refined_peaks = peaks + corrections
        
        # Convertir índices a frecuencias y luego a estimaciones γ
        freq_estimates = freqs[peaks.astype(int)]
        
        # Conversión aproximada frecuencia → γ (depende del modelo específico)
        # Esta es una aproximación que debe calibrarse según el modelo
        gamma_estimates = 2 * np.pi * freq_estimates * np.mean(x_filtered)
        
        # Filtrar estimaciones en rango físico razonable
        valid_mask = (gamma_estimates > 0) & (gamma_estimates < 1000)
        gamma_estimates = gamma_estimates[valid_mask]
        
        # Calcular errores si tenemos referencia
        errors = []
        if hasattr(self.model, 'gamma_reference') and self.model.gamma_reference is not None:
            for gamma_est in gamma_estimates:
                # Encontrar el γ de referencia más cercano
                distances = np.abs(self.model.gamma_reference - gamma_est)
                min_error = np.min(distances) / gamma_est * 100  # Error porcentual
                errors.append(min_error)
        
        median_error = np.median(errors) if errors else np.nan
        
        result = {
            'method': 'fft',
            'success': True,
            'x_range': x_range,
            'window_type': window_type,
            'beta': beta if window_type == 'kaiser' else None,
            'peaks_detected': len(peaks),
            'estimates': gamma_estimates.tolist(),
            'errors': errors,
            'median_error': median_error,
            'raw_peaks': peaks.tolist(),
            'refined_peaks': refined_peaks.tolist()
        }
        
        self.estimation_history.append(result)
        return result
    
    def esprit_estimation(self, 
                         x_range: Tuple[float, float] = (50, 1000),
                         esprit_r: int = 12,
                         lambda_threshold: Tuple[float, float] = (0.98, 1.02)) -> Dict:
        """
        Estimación usando ESPRIT (Estimation of Signal Parameters via Rotational Invariance).
        
        Args:
            x_range: Rango de x para análisis
            esprit_r: Parámetro r para ESPRIT (dimensión del subespacio)
            lambda_threshold: Rango válido para |λ|
            
        Returns:
            Diccionario con estimaciones ESPRIT
        """
        if self.model.psi_spectral is None:
            raise ValueError("Spectral data not computed.")
        
        # Filtrar datos
        x_values = self.model.psi_data['x'].values
        mask = (x_values >= x_range[0]) & (x_values <= x_range[1])
        
        x_filtered = x_values[mask]
        psi_filtered = self.model.psi_spectral[mask]
        
        N = len(psi_filtered)
        if N < 2 * esprit_r:
            return {
                'method': 'esprit',
                'success': False,
                'reason': f'insufficient_data_for_r_{esprit_r}',
                'estimates': [],
                'errors': [],
                'median_error': np.nan
            }
        
        try:
            # Construir matriz de Hankel
            M = N - esprit_r + 1
            H = np.zeros((esprit_r, M), dtype=complex)
            
            for i in range(esprit_r):
                H[i, :] = psi_filtered[i:i+M]
            
            # SVD de la matriz de Hankel
            U, s, Vh = svd(H)
            
            # Estimar número de señales (componentes significativas)
            # Usar criterio de energía: componentes con >1% de energía total
            total_energy = np.sum(s**2)
            significant_components = np.sum((s**2 / total_energy) > 0.01)
            num_signals = min(significant_components, esprit_r // 2)
            
            if num_signals < 1:
                return {
                    'method': 'esprit',
                    'success': False,
                    'reason': 'no_significant_components',
                    'estimates': [],
                    'errors': [],
                    'median_error': np.nan
                }
            
            # Subespacio de señal
            Us = U[:, :num_signals]
            
            # Matrices ESPRIT
            Us1 = Us[:-1, :]
            Us2 = Us[1:, :]
            
            # Resolver problema de eigenvalores generalizados
            # Us2 = λ * Us1, donde λ contiene las frecuencias
            try:
                # Método pseudo-inversa para estabilidad
                Psi = np.linalg.pinv(Us1) @ Us2
                eigenvals, _ = eig(Psi)
            except np.linalg.LinAlgError:
                return {
                    'method': 'esprit',
                    'success': False,
                    'reason': 'eigenvalue_computation_failed',
                    'estimates': [],
                    'errors': [],
                    'median_error': np.nan
                }
            
            # Filtrar eigenvalores válidos
            lambda_magnitudes = np.abs(eigenvals)
            valid_mask = (lambda_magnitudes >= lambda_threshold[0]) & \
                        (lambda_magnitudes <= lambda_threshold[1])
            
            valid_eigenvals = eigenvals[valid_mask]
            
            if len(valid_eigenvals) == 0:
                return {
                    'method': 'esprit',
                    'success': False,
                    'reason': 'no_valid_eigenvalues',
                    'estimates': [],
                    'errors': [],
                    'median_error': np.nan
                }
            
            # Convertir eigenvalores a frecuencias
            frequencies = np.angle(valid_eigenvals) / (2 * np.pi)
            
            # Convertir a estimaciones γ (calibración específica del modelo)
            dx = np.mean(np.diff(x_filtered))
            gamma_estimates = frequencies / dx * np.mean(x_filtered)
            
            # Filtrar estimaciones físicamente razonables
            gamma_estimates = gamma_estimates[gamma_estimates > 0]
            
            # Calcular errores
            errors = []
            if hasattr(self.model, 'gamma_reference') and self.model.gamma_reference is not None:
                for gamma_est in gamma_estimates:
                    distances = np.abs(self.model.gamma_reference - gamma_est)
                    min_error = np.min(distances) / gamma_est * 100
                    errors.append(min_error)
            
            median_error = np.median(errors) if errors else np.nan
            
            result = {
                'method': 'esprit',
                'success': True,
                'x_range': x_range,
                'esprit_r': esprit_r,
                'num_signals': num_signals,
                'valid_eigenvalues': len(valid_eigenvals),
                'estimates': gamma_estimates.tolist(),
                'errors': errors,
                'median_error': median_error,
                'eigenvalues': valid_eigenvals.tolist()
            }
            
        except Exception as e:
            result = {
                'method': 'esprit',
                'success': False,
                'reason': f'computation_error: {str(e)}',
                'estimates': [],
                'errors': [],
                'median_error': np.nan
            }
        
        self.estimation_history.append(result)
        return result
    
    def analytic_signal_analysis(self, 
                               x_range: Tuple[float, float] = (50, 1000)) -> Dict:
        """
        Análisis usando señal analítica (transformada de Hilbert).
        
        Args:
            x_range: Rango de x para análisis
            
        Returns:
            Diccionario con análisis de señal analítica
        """
        if self.model.psi_spectral is None:
            raise ValueError("Spectral data not computed.")
        
        # Filtrar datos
        x_values = self.model.psi_data['x'].values
        mask = (x_values >= x_range[0]) & (x_values <= x_range[1])
        
        x_filtered = x_values[mask]
        psi_filtered = self.model.psi_spectral[mask]
        
        # Crear señal analítica
        analytic_signal = hilbert(psi_filtered)
        
        # Calcular fase instantánea
        instantaneous_phase = np.unwrap(np.angle(analytic_signal))
        
        # Frecuencia instantánea (derivada de la fase)
        dt = np.mean(np.diff(x_filtered))
        instantaneous_freq = np.diff(instantaneous_phase) / (2 * np.pi * dt)
        
        # Detectar picos en frecuencia instantánea
        freq_peaks, _ = find_peaks(
            np.abs(instantaneous_freq),
            height=0.1 * np.max(np.abs(instantaneous_freq))
        )
        
        # Convertir a estimaciones γ
        if len(freq_peaks) > 0:
            gamma_estimates = instantaneous_freq[freq_peaks] * np.mean(x_filtered)
            gamma_estimates = gamma_estimates[gamma_estimates > 0]
        else:
            gamma_estimates = np.array([])
        
        # Calcular errores
        errors = []
        if hasattr(self.model, 'gamma_reference') and self.model.gamma_reference is not None and len(gamma_estimates) > 0:
            for gamma_est in gamma_estimates:
                distances = np.abs(self.model.gamma_reference - gamma_est)
                min_error = np.min(distances) / gamma_est * 100
                errors.append(min_error)
        
        median_error = np.median(errors) if errors else np.nan
        
        result = {
            'method': 'analytic_signal',
            'success': len(gamma_estimates) > 0,
            'x_range': x_range,
            'peaks_detected': len(freq_peaks),
            'estimates': gamma_estimates.tolist(),
            'errors': errors,
            'median_error': median_error,
            'instantaneous_freq_range': [np.min(instantaneous_freq), np.max(instantaneous_freq)] if len(instantaneous_freq) > 0 else [0, 0]
        }
        
        self.estimation_history.append(result)
        return result
    
    def comprehensive_analysis(self, 
                             x_ranges: List[Tuple[float, float]] = None,
                             methods: List[str] = None) -> Dict:
        """
        Análisis comprensivo usando múltiples técnicas y rangos.
        
        Args:
            x_ranges: Lista de rangos de x para análisis cruzado
            methods: Lista de métodos a usar ['fft', 'esprit', 'analytic']
            
        Returns:
            Diccionario con análisis comprensivo
        """
        if x_ranges is None:
            x_ranges = [(50, 500), (100, 1000), (200, 1500)]
        
        if methods is None:
            methods = ['fft', 'esprit', 'analytic']
        
        print("=== Análisis Espectral Inverso Comprensivo ===")
        
        all_results = []
        
        for x_range in x_ranges:
            print(f"\nAnalizando rango x ∈ [{x_range[0]}, {x_range[1]}]...")
            
            range_results = {'x_range': x_range, 'methods': {}}
            
            if 'fft' in methods:
                print("  - FFT con interpolación parabólica...")
                try:
                    fft_result = self.fft_estimation(x_range=x_range)
                    range_results['methods']['fft'] = fft_result
                    if fft_result['success']:
                        print(f"    FFT: {len(fft_result['estimates'])} estimaciones, error mediano: {fft_result['median_error']:.2f}%")
                except Exception as e:
                    print(f"    FFT falló: {e}")
                    range_results['methods']['fft'] = {'success': False, 'error': str(e)}
            
            if 'esprit' in methods:
                print("  - ESPRIT...")
                try:
                    esprit_result = self.esprit_estimation(x_range=x_range)
                    range_results['methods']['esprit'] = esprit_result
                    if esprit_result['success']:
                        print(f"    ESPRIT: {len(esprit_result['estimates'])} estimaciones, error mediano: {esprit_result['median_error']:.2f}%")
                except Exception as e:
                    print(f"    ESPRIT falló: {e}")
                    range_results['methods']['esprit'] = {'success': False, 'error': str(e)}
            
            if 'analytic' in methods:
                print("  - Señal analítica...")
                try:
                    analytic_result = self.analytic_signal_analysis(x_range=x_range)
                    range_results['methods']['analytic'] = analytic_result
                    if analytic_result['success']:
                        print(f"    Analítica: {len(analytic_result['estimates'])} estimaciones, error mediano: {analytic_result['median_error']:.2f}%")
                except Exception as e:
                    print(f"    Analítica falló: {e}")
                    range_results['methods']['analytic'] = {'success': False, 'error': str(e)}
            
            all_results.append(range_results)
        
        # Compilar estadísticas generales
        successful_methods = []
        all_estimates = []
        all_errors = []
        
        for range_result in all_results:
            for method_name, method_result in range_result['methods'].items():
                if method_result.get('success', False):
                    successful_methods.append(f"{method_name}_{range_result['x_range']}")
                    all_estimates.extend(method_result['estimates'])
                    all_errors.extend(method_result['errors'])
        
        comprehensive_result = {
            'method': 'comprehensive_inverse_analysis',
            'x_ranges_analyzed': x_ranges,
            'methods_used': methods,
            'successful_analyses': len(successful_methods),
            'total_estimates': len(all_estimates),
            'overall_median_error': np.median(all_errors) if all_errors else np.nan,
            'range_results': all_results,
            'summary': {
                'best_method': None,
                'best_error': np.inf,
                'total_successful': len(successful_methods)
            }
        }
        
        # Encontrar mejor método
        for range_result in all_results:
            for method_name, method_result in range_result['methods'].items():
                if method_result.get('success', False) and not np.isnan(method_result['median_error']):
                    if method_result['median_error'] < comprehensive_result['summary']['best_error']:
                        comprehensive_result['summary']['best_method'] = f"{method_name}_{range_result['x_range']}"
                        comprehensive_result['summary']['best_error'] = method_result['median_error']
        
        print(f"\n=== Resumen Comprensivo ===")
        print(f"Análisis exitosos: {len(successful_methods)}")
        print(f"Total estimaciones: {len(all_estimates)}")
        print(f"Error mediano general: {comprehensive_result['overall_median_error']:.2f}%")
        if comprehensive_result['summary']['best_method']:
            print(f"Mejor método: {comprehensive_result['summary']['best_method']} (error: {comprehensive_result['summary']['best_error']:.2f}%)")
        
        self.estimation_history.append(comprehensive_result)
        return comprehensive_result
    
    def generate_inverse_report(self, output_path: Optional[str] = None) -> Dict:
        """
        Genera reporte detallado del análisis inverso.
        
        Args:
            output_path: Ruta para guardar reporte JSON
            
        Returns:
            Diccionario con reporte completo
        """
        if not self.estimation_history:
            raise ValueError("No estimation history available. Run analysis first.")
        
        report = {
            'inverse_spectral_analysis': {
                'total_analyses': len(self.estimation_history),
                'methods_used': list(set([analysis.get('method', 'unknown') for analysis in self.estimation_history])),
                'history': self.estimation_history
            },
            'model_info': {
                'has_spectral_data': self.model.psi_spectral is not None,
                'data_points': len(self.model.psi_spectral) if self.model.psi_spectral is not None else 0
            }
        }
        
        # Guardar si se especifica ruta
        if output_path:
            import json
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(report, f, indent=2, ensure_ascii=False)
        
        return report