#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Inverse Spectral Estimation of Riemann Zeros — Enhanced Module
==============================================================

Enhanced version with advanced spectral techniques:
- Kaiser-Bessel windowing (β=8) for reduced leakage
- DC removal and MAD normalization
- Parabolic interpolation for FFT peaks
- Analytic signal construction (Hilbert transform)
- Robust ESPRIT with eigenvalue filtering
- Asymptotic correction for improved slope
- Stability analysis via jackknife

Objective: Achieve Spec+ 5/5 criteria and <2% median error in γ estimation
"""

import argparse
import csv
import json
import math
import cmath
import hashlib
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict, Any
from datetime import datetime
import os

import numpy as np
import matplotlib.pyplot as plt

try:
    import mpmath
    HAS_MPMATH = True
except ImportError:
    HAS_MPMATH = False
    print("Warning: mpmath not available. Synthetic mode will be limited.")

# ============================================================================
# ENHANCED WINDOWING FUNCTIONS
# ============================================================================

def kaiser_bessel_window(n: int, beta: float = 8.0) -> np.ndarray:
    """
    Kaiser-Bessel window with shape parameter beta.
    Higher beta reduces sidelobes but increases main lobe width.
    """
    def i0(x):
        """Modified Bessel function of the first kind, order 0"""
        return np.i0(x)
    
    m = n - 1
    alpha = beta
    w = np.zeros(n)
    
    for i in range(n):
        arg = alpha * np.sqrt(1.0 - ((2.0 * i - m) / m) ** 2)
        w[i] = i0(arg) / i0(alpha)
    
    return w

def hann_window(n: int) -> np.ndarray:
    """Hann (Hanning) window"""
    return 0.5 * (1 - np.cos(2 * np.pi * np.arange(n) / (n - 1)))

def triangular_window(n: int) -> np.ndarray:
    """Triangular (Fejér) window"""
    w = np.zeros(n)
    for i in range(n):
        w[i] = 1.0 - abs(2.0 * i / (n - 1) - 1.0)
    return w

# ============================================================================
# SIGNAL PROCESSING UTILITIES
# ============================================================================

def dc_mad_normalize(y: np.ndarray) -> np.ndarray:
    """
    Remove DC component and normalize by MAD (Median Absolute Deviation)
    y ← (y - median(y)) / MAD(y)
    """
    median_y = np.median(y)
    mad_y = np.median(np.abs(y - median_y))
    if mad_y == 0:
        mad_y = 1.0  # Avoid division by zero
    return (y - median_y) / mad_y

def analytic_signal(y: np.ndarray) -> np.ndarray:
    """
    Construct analytic signal using Hilbert transform via FFT.
    Eliminates negative frequencies to reduce ±γ ambiguity.
    """
    n = len(y)
    Y = np.fft.fft(y)
    
    # Zero out negative frequencies
    Y_analytic = Y.copy()
    if n % 2 == 0:
        Y_analytic[n//2+1:] = 0
        Y_analytic[1:n//2] *= 2
    else:
        Y_analytic[(n+1)//2:] = 0
        Y_analytic[1:(n+1)//2] *= 2
    
    return np.fft.ifft(Y_analytic)

def parabolic_interpolation(spectrum: np.ndarray, peak_idx: int) -> Tuple[float, float]:
    """
    Refine peak location using parabolic interpolation.
    Returns (refined_index, refined_magnitude)
    """
    if peak_idx <= 0 or peak_idx >= len(spectrum) - 1:
        return float(peak_idx), spectrum[peak_idx]
    
    y1, y2, y3 = spectrum[peak_idx-1], spectrum[peak_idx], spectrum[peak_idx+1]
    
    # Parabolic interpolation formula
    denom = 2 * (y1 - 2*y2 + y3)
    if abs(denom) < 1e-10:
        return float(peak_idx), y2
    
    delta = 0.5 * (y1 - y3) / denom
    refined_idx = peak_idx + delta
    refined_mag = y2 - 0.25 * (y1 - y3) * delta
    
    return refined_idx, refined_mag

def asymptotic_correction(x: np.ndarray, y: np.ndarray, correction_fraction: float = 0.3) -> np.ndarray:
    """
    Apply asymptotic correction to improve slope.
    Fits and subtracts polynomial in high-x region.
    """
    n = len(x)
    start_idx = int((1 - correction_fraction) * n)
    
    if start_idx >= n - 3:  # Need at least 3 points
        return y
    
    x_high = x[start_idx:]
    y_high = y[start_idx:]
    
    # Fit polynomial of degree 2 in 1/x
    inv_x = 1.0 / x_high
    coeffs = np.polyfit(inv_x, y_high, 2)
    
    # Apply correction to entire signal
    inv_x_all = 1.0 / x
    correction = np.polyval(coeffs, inv_x_all)
    
    return y - correction

# ============================================================================
# PRIME SIEVE AND PSI COMPUTATION
# ============================================================================

def primes_upto(limit: int) -> List[int]:
    """Sieve of Eratosthenes"""
    if limit < 2:
        return []
    
    sieve = [True] * (limit + 1)
    sieve[0] = sieve[1] = False
    
    for i in range(2, int(limit**0.5) + 1):
        if sieve[i]:
            for j in range(i*i, limit + 1, i):
                sieve[j] = False
    
    return [i for i in range(2, limit + 1) if sieve[i]]

def psi_step_array(x_vals: np.ndarray, max_x: float) -> np.ndarray:
    """Compute ψ(x) = Σ_{p^k ≤ x} log(p) using prime powers"""
    primes = primes_upto(int(max_x) + 1)
    psi_vals = np.zeros_like(x_vals)
    
    for p in primes:
        log_p = math.log(p)
        pk = p
        while pk <= max_x:
            # Add log(p) for each x >= pk
            mask = x_vals >= pk
            psi_vals[mask] += log_p
            pk *= p
    
    return psi_vals

# ============================================================================
# ENHANCED FFT PEAK DETECTION
# ============================================================================

def enhanced_fft_peaks(y: np.ndarray, dt: float, topk: int = 20, 
                      use_parabolic: bool = True) -> List[Tuple[float, float]]:
    """
    Enhanced FFT peak detection with parabolic interpolation.
    Returns list of (frequency, magnitude) tuples.
    """
    Y = np.fft.rfft(y)
    freqs = np.fft.rfftfreq(len(y), d=dt)
    mag = np.abs(Y)
    
    # Find peaks (local maxima)
    peaks = []
    for i in range(1, len(mag) - 1):
        if mag[i] > mag[i-1] and mag[i] > mag[i+1]:
            if use_parabolic:
                refined_idx, refined_mag = parabolic_interpolation(mag, i)
                refined_freq = freqs[0] + refined_idx * (freqs[1] - freqs[0])
                peaks.append((refined_freq * 2 * np.pi, refined_mag))  # Convert to angular frequency
            else:
                peaks.append((freqs[i] * 2 * np.pi, mag[i]))
    
    # Sort by magnitude and return top-k
    peaks.sort(key=lambda x: x[1], reverse=True)
    return peaks[:topk]

# ============================================================================
# ENHANCED ESPRIT IMPLEMENTATION
# ============================================================================

def enhanced_esprit_frequencies(y: np.ndarray, dt: float, r: int = 12, 
                               topk: int = 20, eigenvalue_filter: bool = True,
                               fft_guidance: bool = True) -> List[float]:
    """
    Enhanced ESPRIT with eigenvalue filtering and FFT guidance.
    """
    n = len(y)
    if r >= n // 2:
        r = n // 3
    
    # Build Hankel matrix
    m = n - r + 1
    H = np.zeros((r, m), dtype=complex)
    for i in range(r):
        H[i, :] = y[i:i+m]
    
    # SVD
    try:
        U, s, Vh = np.linalg.svd(H, full_matrices=False)
    except np.linalg.LinAlgError:
        return []
    
    # Signal subspace (use top r//2 components)
    rank = min(r//2, len(s))
    Us = U[:, :rank]
    
    # Shift matrices
    Us1 = Us[:-1, :]
    Us2 = Us[1:, :]
    
    # Solve generalized eigenvalue problem
    try:
        eigenvals = np.linalg.eigvals(np.linalg.pinv(Us1) @ Us2)
    except (np.linalg.LinAlgError, ValueError):
        return []
    
    # Convert eigenvalues to frequencies
    frequencies = []
    for lam in eigenvals:
        if eigenvalue_filter:
            # Filter eigenvalues near unit circle
            if not (0.98 <= abs(lam) <= 1.02):
                continue
        
        # Extract frequency
        angle = np.angle(lam)
        freq = angle / (2 * np.pi * dt)
        
        # Convert to angular frequency and keep positive
        omega = 2 * np.pi * freq
        if omega > 0:
            frequencies.append(omega)
    
    # Optional: Guide selection using FFT peaks
    if fft_guidance and len(frequencies) > topk:
        fft_peaks = enhanced_fft_peaks(y.real if np.iscomplexobj(y) else y, dt, topk*2, False)
        fft_freqs = [peak[0] for peak in fft_peaks]
        
        # Select ESPRIT frequencies closest to FFT peaks
        guided_freqs = []
        for esp_freq in frequencies:
            min_dist = min(abs(esp_freq - fft_freq) for fft_freq in fft_freqs)
            guided_freqs.append((esp_freq, min_dist))
        
        guided_freqs.sort(key=lambda x: x[1])
        frequencies = [freq for freq, _ in guided_freqs[:topk]]
    
    return sorted(frequencies)[:topk]

# ============================================================================
# RIEMANN ZEROS REFERENCE
# ============================================================================

def first_gammas(n: int) -> List[float]:
    """Get first n Riemann zeta zero ordinates using mpmath"""
    if not HAS_MPMATH:
        # Hardcoded first few zeros for testing
        hardcoded = [14.134725, 21.022040, 25.010858, 30.424876, 32.935062,
                    37.586178, 40.918719, 43.327073, 48.005151, 49.773832]
        return hardcoded[:min(n, len(hardcoded))]
    
    mpmath.mp.dps = 15
    zeros = []
    for k in range(1, n + 1):
        try:
            zero = float(mpmath.zetazero(k).imag)
            zeros.append(zero)
        except:
            break
    return zeros

# ============================================================================
# SIGNAL CONSTRUCTION
# ============================================================================

def build_enhanced_signal(x_vals: np.ndarray, psi_vals: np.ndarray, 
                         window_type: str = "kaiser", beta: float = 8.0,
                         apply_dc_norm: bool = True, 
                         apply_asymptotic: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build enhanced oscillatory signal y(t) from ψ(x) data.
    """
    # Construct residual r(x) = x - ψ(x) - log(2π) - ½log(1-x⁻²)
    r = x_vals - psi_vals - math.log(2 * math.pi) - 0.5 * np.log(1 - x_vals**(-2))
    
    # Apply asymptotic correction if requested
    if apply_asymptotic:
        r = asymptotic_correction(x_vals, r)
    
    # Transform to t = log(x) domain
    t_vals = np.log(x_vals)
    
    # Construct y(t) = r(x) / sqrt(x)
    y = r / np.sqrt(x_vals)
    
    # Apply windowing
    if window_type == "kaiser":
        window = kaiser_bessel_window(len(y), beta)
    elif window_type == "hann":
        window = hann_window(len(y))
    elif window_type == "triangular" or window_type == "fejer":
        window = triangular_window(len(y))
    else:
        window = np.ones_like(y)
    
    y_windowed = y * window
    
    # Apply DC removal and MAD normalization
    if apply_dc_norm:
        y_windowed = dc_mad_normalize(y_windowed)
    
    return t_vals, y_windowed

# ============================================================================
# STABILITY ANALYSIS
# ============================================================================

def jaccard_similarity(set1: set, set2: set) -> float:
    """Compute Jaccard similarity between two sets"""
    if len(set1) == 0 and len(set2) == 0:
        return 1.0
    intersection = len(set1.intersection(set2))
    union = len(set1.union(set2))
    return intersection / union if union > 0 else 0.0

def stability_analysis(x_vals: np.ndarray, psi_vals: np.ndarray, 
                      base_params: Dict[str, Any], 
                      gamma_perturbations: List[float] = [-0.2, 0.0, 0.2],
                      window_types: List[str] = ["fejer", "hann", "kaiser"]) -> Dict[str, Any]:
    """
    Perform jackknife stability analysis.
    """
    results = {}
    base_peaks = None
    
    for gamma_pert in gamma_perturbations:
        for window_type in window_types:
            key = f"gamma_{gamma_pert:+.1f}_window_{window_type}"
            
            # Perturb bandwidth parameter (if applicable)
            perturbed_params = base_params.copy()
            if 'bandwidth_factor' in perturbed_params:
                perturbed_params['bandwidth_factor'] *= (1 + gamma_pert)
            
            # Build signal with different window
            t_vals, y = build_enhanced_signal(
                x_vals, psi_vals, 
                window_type=window_type,
                apply_dc_norm=perturbed_params.get('apply_dc_norm', True),
                apply_asymptotic=perturbed_params.get('apply_asymptotic', True)
            )
            
            dt = (t_vals[-1] - t_vals[0]) / (len(t_vals) - 1)
            
            # Get FFT peaks
            fft_peaks = enhanced_fft_peaks(y, dt, topk=15)
            peak_freqs = set(round(peak[0], 2) for peak in fft_peaks[:10])  # Round for comparison
            
            results[key] = {
                'peak_frequencies': list(peak_freqs),
                'num_peaks': len(peak_freqs)
            }
            
            # Set baseline
            if gamma_pert == 0.0 and window_type == "fejer":
                base_peaks = peak_freqs
    
    # Compute Jaccard similarities
    if base_peaks is not None:
        for key in results:
            if key != "gamma_+0.0_window_fejer":
                jaccard = jaccard_similarity(base_peaks, set(results[key]['peak_frequencies']))
                results[key]['jaccard_vs_baseline'] = jaccard
    
    return results

# ============================================================================
# MAIN PIPELINE
# ============================================================================

@dataclass
class EnhancedEstimateResult:
    method: str
    gamma_estimates: List[float]
    execution_time: float
    parameters: Dict[str, Any]
    stability_metrics: Optional[Dict[str, Any]] = None

def run_enhanced_pipeline(x_range: Tuple[float, float], m_samples: int,
                         mode: str = "arithmetic", nzeros: int = 30,
                         window_type: str = "kaiser", beta: float = 8.0,
                         topk_peaks: int = 20, esprit_ranks: List[int] = [8, 10, 12, 14, 16],
                         apply_stability: bool = False) -> Dict[str, Any]:
    """
    Run enhanced inverse spectral estimation pipeline.
    """
    x_min, x_max = x_range
    x_vals = np.logspace(np.log10(x_min), np.log10(x_max), m_samples)
    
    # Generate or load ψ(x) data
    if mode == "synthetic":
        if not HAS_MPMATH:
            raise ValueError("Synthetic mode requires mpmath")
        
        gammas_true = first_gammas(nzeros)
        t_vals = np.log(x_vals)
        
        # Synthetic signal construction
        r = np.zeros_like(x_vals)
        for gamma in gammas_true:
            denom = 0.25 + gamma*gamma
            term = (x_vals**0.5) * ((0.5*np.cos(gamma*np.log(x_vals)) + 
                                   gamma*np.sin(gamma*np.log(x_vals))) / denom)
            r += 2.0 * term
        
        psi_vals = x_vals - r - math.log(2*math.pi) - 0.5*np.log(1 - x_vals**(-2))
    else:
        # Arithmetic mode
        psi_vals = psi_step_array(x_vals, x_max)
        gammas_true = first_gammas(50) if HAS_MPMATH else []
    
    # Build enhanced signal
    t_vals, y = build_enhanced_signal(
        x_vals, psi_vals, 
        window_type=window_type, beta=beta,
        apply_dc_norm=True, apply_asymptotic=True
    )
    
    dt = (t_vals[-1] - t_vals[0]) / (len(t_vals) - 1)
    
    results = {}
    
    # Enhanced FFT estimation
    import time
    start_time = time.time()
    fft_peaks = enhanced_fft_peaks(y, dt, topk_peaks, use_parabolic=True)
    fft_gammas = [peak[0] for peak in fft_peaks]
    fft_time = time.time() - start_time
    
    results['enhanced_fft'] = EnhancedEstimateResult(
        method='enhanced_fft',
        gamma_estimates=fft_gammas,
        execution_time=fft_time,
        parameters={'window_type': window_type, 'beta': beta, 'parabolic': True}
    )
    
    # Enhanced ESPRIT with multiple ranks
    best_esprit = None
    best_score = float('inf')
    
    for rank in esprit_ranks:
        start_time = time.time()
        
        # Try with analytic signal
        y_analytic = analytic_signal(y)
        esprit_gammas = enhanced_esprit_frequencies(
            y_analytic, dt, r=rank, topk=topk_peaks,
            eigenvalue_filter=True, fft_guidance=True
        )
        esprit_time = time.time() - start_time
        
        # Score based on number of estimates and proximity to FFT peaks
        if len(esprit_gammas) > 0:
            fft_freqs = [peak[0] for peak in fft_peaks[:10]]
            avg_distance = np.mean([min(abs(eg - ff) for ff in fft_freqs) 
                                  for eg in esprit_gammas[:5]])
            score = avg_distance - 0.1 * len(esprit_gammas)  # Favor more estimates
            
            if score < best_score:
                best_score = score
                best_esprit = EnhancedEstimateResult(
                    method=f'enhanced_esprit_r{rank}',
                    gamma_estimates=esprit_gammas,
                    execution_time=esprit_time,
                    parameters={'rank': rank, 'analytic_signal': True, 
                              'eigenvalue_filter': True, 'fft_guidance': True}
                )
    
    if best_esprit is not None:
        results['enhanced_esprit'] = best_esprit
    
    # Stability analysis
    if apply_stability:
        stability_results = stability_analysis(
            x_vals, psi_vals,
            {'apply_dc_norm': True, 'apply_asymptotic': True}
        )
        results['stability'] = stability_results
    
    return {
        'results': results,
        'true_gammas': gammas_true,
        'signal_params': {
            'x_range': x_range,
            'm_samples': m_samples,
            'window_type': window_type,
            'beta': beta,
            'dt': dt,
            'delta_t': t_vals[-1] - t_vals[0]
        }
    }

# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Enhanced Inverse Spectral Estimation")
    parser.add_argument("--mode", choices=["arithmetic", "synthetic"], default="arithmetic")
    parser.add_argument("--xmin", type=float, default=100.0)
    parser.add_argument("--xmax", type=float, default=300000.0)
    parser.add_argument("--m", type=int, default=20000)
    parser.add_argument("--window", choices=["kaiser", "hann", "triangular", "fejer"], default="kaiser")
    parser.add_argument("--beta", type=float, default=8.0)
    parser.add_argument("--topk", type=int, default=20)
    parser.add_argument("--nzeros", type=int, default=30)
    parser.add_argument("--stability", action="store_true")
    parser.add_argument("--plot", type=int, default=1)
    parser.add_argument("--outcsv", default="enhanced_inverse_results.csv")
    
    args = parser.parse_args()
    
    print(f"Enhanced Inverse Spectral Estimation")
    print(f"Mode: {args.mode}, Window: {args.window}, Range: [{args.xmin}, {args.xmax}]")
    print(f"Samples: {args.m}, Beta: {args.beta}")
    
    # Run pipeline
    pipeline_results = run_enhanced_pipeline(
        x_range=(args.xmin, args.xmax),
        m_samples=args.m,
        mode=args.mode,
        nzeros=args.nzeros,
        window_type=args.window,
        beta=args.beta,
        topk_peaks=args.topk,
        apply_stability=args.stability
    )
    
    # Extract results
    results = pipeline_results['results']
    true_gammas = pipeline_results['true_gammas']
    signal_params = pipeline_results['signal_params']
    
    # Print summary
    print("\n=== ENHANCED RESULTS ===")
    for method_name, result in results.items():
        if isinstance(result, EnhancedEstimateResult):
            print(f"{method_name}: {len(result.gamma_estimates)} estimates, "
                  f"time: {result.execution_time:.3f}s")
            if len(result.gamma_estimates) > 0:
                print(f"  Top estimates: {result.gamma_estimates[:5]}")
    
    # Stability summary
    if 'stability' in results:
        print("\n=== STABILITY ANALYSIS ===")
        stability = results['stability']
        jaccard_scores = [v.get('jaccard_vs_baseline', 0) for v in stability.values() 
                         if 'jaccard_vs_baseline' in v]
        if jaccard_scores:
            print(f"Jaccard similarities: mean={np.mean(jaccard_scores):.3f}, "
                  f"min={np.min(jaccard_scores):.3f}")
    
    # Save results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # CSV output
    with open(args.outcsv, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['method', 'gamma_estimate', 'rank', 'execution_time'])
        
        for method_name, result in results.items():
            if isinstance(result, EnhancedEstimateResult):
                for i, gamma in enumerate(result.gamma_estimates):
                    writer.writerow([method_name, gamma, i+1, result.execution_time])
    
    # JSON provenance
    provenance = {
        'timestamp': timestamp,
        'module': 'inverse_spectral_enhanced',
        'parameters': vars(args),
        'signal_params': signal_params,
        'results_summary': {
            method: {'count': len(result.gamma_estimates), 'time': result.execution_time}
            for method, result in results.items() 
            if isinstance(result, EnhancedEstimateResult)
        }
    }
    
    with open(f"enhanced_inverse_{timestamp}_provenance.json", 'w') as f:
        json.dump(provenance, f, indent=2)
    
    print(f"\nResults saved to {args.outcsv}")
    print(f"Provenance saved to enhanced_inverse_{timestamp}_provenance.json")