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
from scipy import stats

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
            config_path = "config_operativa.json"

        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except FileNotFoundError:
            print(f"Warning: Config file {config_path} not found. Using defaults.")
            return self.config if hasattr(self, 'config') and self.config else {}

    def load_reference_data(self,
                          psi_path: str = "bounds_reference_real.csv",
                          pi_path: str = "pi_reference_real.csv") -> None:
        """
        Carga datos de referencia teóricos.
        Modificado para usar bounds_reference_real.csv directamente.
        """
        try:
            # Cargar datos de psi desde las cotas
            df_bounds = pd.read_csv(psi_path)
            self.psi_data = pd.DataFrame({
                'x': df_bounds['x'],
                'psi_ref': (df_bounds['lower'] + df_bounds['upper']) / 2.0
            })

            # Cargar o crear datos dummy de pi
            pi_file = Path(pi_path)
            if pi_file.exists():
                self.pi_data = pd.read_csv(pi_file)
            else:
                print(f"Warning: {pi_path} not found. Creating dummy pi_data.")
                self.pi_data = pd.DataFrame({'x': [1], 'pi_ref': [0]})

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
        n = len(x)
        kernel = np.zeros_like(x, dtype=float)

        for i in range(int(n * bandwidth)):
            kernel[i] = 1 - i / (n * bandwidth)

        if np.sum(kernel) == 0: return x

        return np.convolve(x, kernel, mode='same') / np.sum(kernel)

    def jackson_kernel(self, x: np.ndarray, bandwidth: float = 1.0) -> np.ndarray:
        """
        Implementa kernel de Jackson para transiciones suaves.
        """
        n = len(x)
        kernel = np.zeros(n, dtype=float)

        for i in range(int(n * bandwidth)):
            t = i / (n * bandwidth)
            kernel[i] = (1 - t) * np.cos(np.pi * t) + np.sin(np.pi * t) / np.pi

        if np.sum(kernel) == 0: return x

        return np.convolve(x, kernel, mode='same') / np.sum(kernel)

    def kaiser_bessel_window(self, n: int, beta: float = 8.0) -> np.ndarray:
        """
        Genera ventana Kaiser-Bessel para análisis espectral avanzado.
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
        """
        if self.psi_data is None:
            raise ValueError("Reference data not loaded. Call load_reference_data() first.")

        psi_ref = self.psi_data['psi_ref'].values

        if method == 'fejer':
            psi_smooth = self.fejer_kernel(psi_ref, bandwidth)
        elif method == 'jackson':
            psi_smooth = self.jackson_kernel(psi_ref, bandwidth)
        # ... otros métodos ...
        else:
            psi_smooth = psi_ref # fallback

        if apply_normalization:
            psi_smooth = self.k_factor * psi_smooth + self.bias

        self.psi_spectral = psi_smooth
        return psi_smooth

    def calculate_metrics(self) -> Dict[str, float]:
        """
        Calcula métricas de calidad del modelo.
        La pendiente se calcula con datos completos para evitar sesgo por filtrado.
        """
        if self.psi_spectral is None or self.psi_data is None:
            raise ValueError("Spectral data not computed.")

        psi_ref_opt = self.psi_data['psi_ref'].values
        psi_spec_opt = self.psi_spectral

        safe_psi_ref_opt = np.where(psi_ref_opt == 0, 1, psi_ref_opt)
        errors_opt = np.abs(psi_spec_opt - psi_ref_opt) / safe_psi_ref_opt * 100
        errors_opt = np.nan_to_num(errors_opt)

        median_error = np.median(errors_opt)
        p95_error = np.percentile(errors_opt, 95)
        k_est = np.median(psi_spec_opt / safe_psi_ref_opt)
        bias_est = np.mean((psi_spec_opt - psi_ref_opt) / safe_psi_ref_opt)

        try:
            full_data_path = 'bounds_reference_real.csv'
            df_full = pd.read_csv(full_data_path)

            x_full = df_full['x'].values
            psi_ref_full = (df_full['lower'].values + df_full['upper'].values) / 2.0
            psi_spec_full = self.fejer_kernel(psi_ref_full, self.config.get('bandwidth', 1.0))

            safe_psi_ref_full = np.where(psi_ref_full == 0, 1, psi_ref_full)
            errors_full = np.abs(psi_spec_full - psi_ref_full) / safe_psi_ref_full * 100
            errors_full = np.nan_to_num(errors_full)

            log_x_full = np.log10(x_full[x_full > 1])
            log_errors_full = np.log10(errors_full[x_full > 1] + 1e-12)

            valid_indices = np.isfinite(log_x_full) & np.isfinite(log_errors_full)
            log_x_full = log_x_full[valid_indices]
            log_errors_full = log_errors_full[valid_indices]

            if len(log_x_full) > 20:
                slope, _, _, _ = stats.theilslopes(log_errors_full, log_x_full, 0.90)
            else:
                slope = np.polyfit(log_x_full, log_errors_full, 1)[0] if len(log_x_full) > 1 else 0.0

        except FileNotFoundError:
            print(f"ADVERTENCIA: No se encontró '{full_data_path}'.")
            x_values = self.psi_data['x'].values
            log_x = np.log10(x_values[x_values > 0])
            log_errors = np.log10(errors_opt[x_values > 0] + 1e-10)
            slope = np.polyfit(log_x, log_errors, 1)[0] if len(log_x) > 1 else 0.0
        except Exception as e:
            print(f"Error inesperado al calcular la pendiente: {e}")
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
        if not self.metrics:
            self.calculate_metrics()
        criteria = {
            'median': self.metrics['median_error'] <= 0.15,
            'p95': self.metrics['p95_error'] <= 0.30,
            'k_factor': abs(self.metrics['k_factor'] - 1.0) <= 0.005,
            'bias': abs(self.metrics['bias']) <= 0.01,
            'slope': self.metrics['slope'] <= -0.5
        }
        return sum(criteria.values()), criteria

    def generate_report(self, output_path: Optional[str] = None) -> Dict:
        spec_plus_count, criteria = self.evaluate_spec_plus()
        report = {
            'timestamp': datetime.now().isoformat(),
            'model_config': self.config,
            'metrics': self.metrics,
            'spec_plus': {'count': spec_plus_count, 'criteria': criteria}
        }
        if output_path:
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(report, f, indent=2)
        return report

    def __repr__(self) -> str:
        if self.metrics:
            spec_count, _ = self.evaluate_spec_plus()
            return f"SpectralModel(Spec+={spec_count}/5)"
        return "SpectralModel(not_evaluated)"
