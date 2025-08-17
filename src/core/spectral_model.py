#!/usr/bin/env python3
"""
Spectral Model Core Module

Implementa el modelo espectral principal para reproducir los ceros no triviales
de la función zeta de Riemann ζ(1/2+iE) mediante ansatz de transferencia.

Autor: Dynamic Spectral Modeling Project
Fecha: 2025
"""

import numpy as np
import pandas as pd
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union
import hashlib
from datetime import datetime

class SpectralModel:
    """
    Modelo espectral principal para análisis de ceros de Riemann.
    
    Implementa kernels espectrales (Fejér, Jackson, Kaiser-Bessel) y
    técnicas de optimización para alcanzar criterios Spec+ completos.
    """
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Inicializa el modelo espectral.
        
        Args:
            config_path: Ruta al archivo de configuración JSON
        """
        self.config = self._load_config(config_path)
        self.tc_ref = self.config.get('Tc_ref', 9877.782654004)
        self.n_samples = self.config.get('n_samples', 381)
        
        # Parámetros del modelo
        self.k_factor = 1.0
        self.bias = 0.0
        self.bandwidth = 1.0
        
        # Datos cargados
        self.psi_data = None
        self.pi_data = None
        self.zeros_data = None
        
        # Resultados
        self.psi_spectral = None
        self.metrics = {}
        
    def _load_config(self, config_path: Optional[str]) -> Dict:
        """Carga configuración desde archivo JSON."""
        if config_path is None:
            config_path = "config/config_operativa.json"
            
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except FileNotFoundError:
            print(f"Warning: Config file {config_path} not found. Using defaults.")
            return {}
    
    def load_reference_data(self, 
                          psi_path: str = "data/reference/psi_reference_real.csv",
                          pi_path: str = "data/reference/pi_reference_real.csv") -> None:
        """
        Carga datos de referencia teóricos.
        
        Args:
            psi_path: Ruta a datos de ψ(x)
            pi_path: Ruta a datos de π(x)
        """
        try:
            self.psi_data = pd.read_csv(psi_path)
            self.pi_data = pd.read_csv(pi_path)
            print(f"Loaded reference data: {len(self.psi_data)} ψ(x) points, {len(self.pi_data)} π(x) points")
        except Exception as e:
            print(f"Error loading reference data: {e}")
    
    def fejer_kernel(self, x: np.ndarray, bandwidth: float = 1.0) -> np.ndarray:
        """
        Implementa kernel de Fejér para suavizado espectral.
        
        Args:
            x: Array de valores de entrada
            bandwidth: Ancho de banda del kernel
            
        Returns:
            Array con valores suavizados
        """
        # Implementación simplificada del kernel Fejér
        n = len(x)
        kernel = np.zeros_like(x)
        
        for i in range(n):
            if i < n * bandwidth:
                kernel[i] = 1 - i / (n * bandwidth)
            else:
                kernel[i] = 0
                
        return np.convolve(x, kernel, mode='same') / np.sum(kernel)
    
    def jackson_kernel(self, x: np.ndarray, bandwidth: float = 1.0) -> np.ndarray:
        """
        Implementa kernel de Jackson para transiciones suaves.
        
        Args:
            x: Array de valores de entrada
            bandwidth: Ancho de banda del kernel
            
        Returns:
            Array con valores suavizados
        """
        # Implementación del kernel Jackson
        n = len(x)
        kernel = np.zeros(n)
        
        for i in range(n):
            if i < n * bandwidth:
                t = i / (n * bandwidth)
                kernel[i] = (1 - t) * np.cos(np.pi * t) + np.sin(np.pi * t) / np.pi
            
        return np.convolve(x, kernel, mode='same') / np.sum(kernel)
    
    def kaiser_bessel_window(self, n: int, beta: float = 8.0) -> np.ndarray:
        """
        Genera ventana Kaiser-Bessel para análisis espectral avanzado.
        
        Args:
            n: Longitud de la ventana
            beta: Parámetro de forma (β=8 recomendado)
            
        Returns:
            Array con coeficientes de ventana
        """
        from scipy.special import i0
        
        alpha = (n - 1) / 2.0
        m = np.arange(0, n) - alpha
        
        return i0(beta * np.sqrt(1 - (m / alpha) ** 2)) / i0(beta)
    
    def compute_psi_spectral(self, 
                           method: str = 'fejer',
                           bandwidth: float = 1.0,
                           apply_normalization: bool = True) -> np.ndarray:
        """
        Calcula ψ(x) espectral usando el método especificado.
        
        Args:
            method: 'fejer', 'jackson', 'kaiser', 'hybrid'
            bandwidth: Ancho de banda del kernel
            apply_normalization: Si aplicar factor k y bias
            
        Returns:
            Array con valores ψ_spec(x)
        """
        if self.psi_data is None:
            raise ValueError("Reference data not loaded. Call load_reference_data() first.")
        
        x_values = self.psi_data['x'].values
        psi_ref = self.psi_data['psi_ref'].values
        
        # Aplicar kernel espectral
        if method == 'fejer':
            psi_smooth = self.fejer_kernel(psi_ref, bandwidth)
        elif method == 'jackson':
            psi_smooth = self.jackson_kernel(psi_ref, bandwidth)
        elif method == 'kaiser':
            window = self.kaiser_bessel_window(len(psi_ref), beta=8.0)
            psi_smooth = psi_ref * window
        elif method == 'hybrid':
            # Transición Fejér → Jackson
            transition_point = len(psi_ref) // 3
            psi_smooth = np.zeros_like(psi_ref)
            psi_smooth[:transition_point] = self.fejer_kernel(psi_ref[:transition_point], bandwidth)
            psi_smooth[transition_point:] = self.jackson_kernel(psi_ref[transition_point:], bandwidth)
        else:
            raise ValueError(f"Unknown method: {method}")
        
        # Aplicar normalización si se solicita
        if apply_normalization:
            psi_smooth = self.k_factor * psi_smooth + self.bias
        
        self.psi_spectral = psi_smooth
        return psi_smooth
    
    def calculate_metrics(self) -> Dict[str, float]:
        """
        Calcula métricas de calidad del modelo.
        
        Returns:
            Diccionario con métricas: median, p95, k_factor, bias, slope
        """
        if self.psi_spectral is None or self.psi_data is None:
            raise ValueError("Spectral data not computed. Call compute_psi_spectral() first.")
        
        psi_ref = self.psi_data['psi_ref'].values
        psi_spec = self.psi_spectral
        
        # Errores relativos
        errors = np.abs(psi_spec - psi_ref) / np.abs(psi_ref) * 100
        
        # Métricas básicas
        median_error = np.median(errors)
        p95_error = np.percentile(errors, 95)
        
        # K-factor (estimación robusta)
        k_est = np.median(psi_spec / psi_ref)
        
        # Bias (sesgo sistemático)
        bias_est = np.mean((psi_spec - psi_ref) / psi_ref)
        
        # Pendiente log-log
        x_values = self.psi_data['x'].values
        log_x = np.log10(x_values[x_values > 0])
        log_errors = np.log10(errors[x_values > 0] + 1e-10)
        
        # Regresión lineal para pendiente
        if len(log_x) > 1:
            slope = np.polyfit(log_x, log_errors, 1)[0]
        else:
            slope = 0.0
        
        self.metrics = {
            'median_error': median_error,
            'p95_error': p95_error,
            'k_factor': k_est,
            'bias': bias_est,
            'slope': slope
        }
        
        return self.metrics
    
    def evaluate_spec_plus(self) -> Tuple[int, Dict[str, bool]]:
        """
        Evalúa criterios Spec+ completos.
        
        Returns:
            Tupla (criterios_cumplidos, detalle_criterios)
        """
        if not self.metrics:
            self.calculate_metrics()
        
        criteria = {
            'median': self.metrics['median_error'] <= 0.15,
            'p95': self.metrics['p95_error'] <= 0.30,
            'k_factor': abs(self.metrics['k_factor'] - 1.0) <= 0.005,
            'bias': abs(self.metrics['bias']) <= 0.01,
            'slope': self.metrics['slope'] <= -0.5
        }
        
        spec_plus_count = sum(criteria.values())
        
        return spec_plus_count, criteria
    
    def generate_report(self, output_path: Optional[str] = None) -> Dict:
        """
        Genera reporte completo con métricas y trazabilidad.
        
        Args:
            output_path: Ruta para guardar el reporte JSON
            
        Returns:
            Diccionario con reporte completo
        """
        spec_plus_count, criteria = self.evaluate_spec_plus()
        
        report = {
            'timestamp': datetime.now().isoformat(),
            'model_config': {
                'tc_ref': self.tc_ref,
                'n_samples': self.n_samples,
                'k_factor': float(self.k_factor),
                'bias': float(self.bias),
                'bandwidth': float(self.bandwidth)
            },
            'metrics': {k: float(v) for k, v in self.metrics.items()},
            'spec_plus': {
                'count': int(spec_plus_count),
                'total': 5,
                'criteria': {k: bool(v) for k, v in criteria.items()}
            },
            'data_info': {
                'psi_points': len(self.psi_data) if self.psi_data is not None else 0,
                'pi_points': len(self.pi_data) if self.pi_data is not None else 0
            }
        }
        
        # Calcular MD5 del reporte
        report_str = json.dumps(report, sort_keys=True)
        report['md5'] = hashlib.md5(report_str.encode()).hexdigest()
        
        # Guardar si se especifica ruta
        if output_path:
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(report, f, indent=2, ensure_ascii=False)
        
        return report
    
    def __repr__(self) -> str:
        """Representación string del modelo."""
        if self.metrics:
            spec_count, _ = self.evaluate_spec_plus()
            return f"SpectralModel(Tc={self.tc_ref:.1f}, Spec+={spec_count}/5, k={self.k_factor:.4f})"
        else:
            return f"SpectralModel(Tc={self.tc_ref:.1f}, not_evaluated)"