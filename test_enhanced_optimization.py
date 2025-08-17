#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Test Enhanced Optimization Pipeline
===================================

Script de prueba para evaluar las optimizaciones propuestas:
1. Ventanas Kaiser-Bessel vs Hann vs Fejér
2. Corrección asintótica y normalización DC/MAD
3. Interpolación parabólica FFT
4. Señal analítica para ESPRIT
5. Análisis de estabilidad jackknife

Objetivo: Cerrar criterios Spec+ 5/5 y mejorar estimación γ̂
"""

import sys
import os
import json
import time
import hashlib
from datetime import datetime
from typing import Dict, List, Tuple, Any

import numpy as np
import matplotlib.pyplot as plt

# Import enhanced module
try:
    from inverse_spectral_enhanced import (
        run_enhanced_pipeline, first_gammas, 
        EnhancedEstimateResult, jaccard_similarity
    )
except ImportError as e:
    print(f"Error importing enhanced module: {e}")
    sys.exit(1)

# Import existing evaluation utilities
try:
    from test_inverse_spectral import (
        load_existing_artifacts, nearest_match_metrics,
        compute_spec_plus_metrics
    )
    HAS_EVALUATION = True
except ImportError:
    print("Warning: test_inverse_spectral not available. Limited evaluation.")
    HAS_EVALUATION = False

def evaluate_enhanced_results(results: Dict[str, Any], 
                            true_gammas: List[float]) -> Dict[str, Any]:
    """
    Evaluate enhanced estimation results against true gamma values.
    """
    evaluation = {}
    
    for method_name, result in results.items():
        if not isinstance(result, EnhancedEstimateResult):
            continue
            
        gamma_estimates = result.gamma_estimates
        if len(gamma_estimates) == 0:
            continue
            
        # Match estimates to true values
        if len(true_gammas) > 0:
            matched_pairs = []
            used_true = set()
            
            for gamma_est in gamma_estimates:
                best_match = None
                best_error = float('inf')
                
                for i, gamma_true in enumerate(true_gammas):
                    if i in used_true:
                        continue
                    
                    error = abs(gamma_est - gamma_true)
                    if error < best_error:
                        best_error = error
                        best_match = (gamma_true, gamma_est, error)
                
                if best_match and best_error < 5.0:  # Reasonable matching threshold
                    matched_pairs.append(best_match)
                    used_true.add(true_gammas.index(best_match[0]))
            
            if matched_pairs:
                errors = [pair[2] for pair in matched_pairs]
                rel_errors = [pair[2] / pair[0] * 100 for pair in matched_pairs]
                
                metrics = {
                    'matched_pairs': len(matched_pairs),
                    'total_estimates': len(gamma_estimates),
                    'hit_rate': len(matched_pairs) / len(gamma_estimates),
                    'absolute_error': {
                        'mean': np.mean(errors),
                        'median': np.median(errors),
                        'std': np.std(errors),
                        'max': np.max(errors)
                    },
                    'relative_error': {
                        'mean': np.mean(rel_errors),
                        'median': np.median(rel_errors),
                        'std': np.std(rel_errors),
                        'max': np.max(rel_errors)
                    }
                }
            else:
                metrics = {
                    'matched_pairs': 0,
                    'total_estimates': len(gamma_estimates),
                    'hit_rate': 0.0
                }
        else:
            # No true gammas available
            metrics = {
                'total_estimates': len(gamma_estimates),
                'estimates': gamma_estimates[:10]  # First 10 for inspection
            }
        
        evaluation[method_name] = {
            'method': method_name,
            'parameters': result.parameters,
            'execution_time': result.execution_time,
            'metrics': metrics
        }
    
    return evaluation

def run_window_comparison(x_range: Tuple[float, float], m_samples: int) -> Dict[str, Any]:
    """
    Compare different window functions for Spec+ optimization.
    """
    print("\n=== WINDOW COMPARISON FOR SPEC+ OPTIMIZATION ===")
    
    windows_to_test = [
        ('fejer', {'window_type': 'triangular', 'beta': None}),
        ('hann', {'window_type': 'hann', 'beta': None}),
        ('kaiser_6', {'window_type': 'kaiser', 'beta': 6.0}),
        ('kaiser_8', {'window_type': 'kaiser', 'beta': 8.0}),
        ('kaiser_10', {'window_type': 'kaiser', 'beta': 10.0})
    ]
    
    comparison_results = {}
    
    for window_name, window_params in windows_to_test:
        print(f"\nTesting window: {window_name}")
        
        try:
            # Run pipeline with specific window
            pipeline_result = run_enhanced_pipeline(
                x_range=x_range,
                m_samples=m_samples,
                mode="arithmetic",
                window_type=window_params['window_type'],
                beta=window_params['beta'] or 8.0,
                topk_peaks=15,
                esprit_ranks=[10, 12, 14],
                apply_stability=False  # Skip for speed in comparison
            )
            
            # Evaluate results
            results = pipeline_result['results']
            true_gammas = pipeline_result['true_gammas']
            
            evaluation = evaluate_enhanced_results(results, true_gammas)
            
            # Extract key metrics
            summary = {
                'window_params': window_params,
                'signal_params': pipeline_result['signal_params'],
                'methods': {}
            }
            
            for method, eval_data in evaluation.items():
                if 'metrics' in eval_data and 'relative_error' in eval_data['metrics']:
                    summary['methods'][method] = {
                        'estimates': eval_data['metrics']['total_estimates'],
                        'matched': eval_data['metrics']['matched_pairs'],
                        'hit_rate': eval_data['metrics']['hit_rate'],
                        'median_rel_error': eval_data['metrics']['relative_error']['median'],
                        'execution_time': eval_data['execution_time']
                    }
                elif 'metrics' in eval_data:
                    summary['methods'][method] = {
                        'estimates': eval_data['metrics']['total_estimates'],
                        'execution_time': eval_data['execution_time']
                    }
            
            comparison_results[window_name] = summary
            
            # Print summary
            for method, metrics in summary['methods'].items():
                if 'median_rel_error' in metrics:
                    print(f"  {method}: {metrics['estimates']} est, "
                          f"{metrics['median_rel_error']:.2f}% median error, "
                          f"{metrics['hit_rate']:.2f} hit rate")
                else:
                    print(f"  {method}: {metrics['estimates']} estimates")
                    
        except Exception as e:
            print(f"  Error with {window_name}: {e}")
            comparison_results[window_name] = {'error': str(e)}
    
    return comparison_results

def run_stability_jackknife(x_range: Tuple[float, float], m_samples: int) -> Dict[str, Any]:
    """
    Run stability analysis with jackknife perturbations.
    """
    print("\n=== STABILITY JACKKNIFE ANALYSIS ===")
    
    try:
        # Run with stability analysis enabled
        pipeline_result = run_enhanced_pipeline(
            x_range=x_range,
            m_samples=m_samples,
            mode="arithmetic",
            window_type="kaiser",
            beta=8.0,
            topk_peaks=15,
            apply_stability=True
        )
        
        stability_results = pipeline_result['results'].get('stability', {})
        
        # Analyze stability metrics
        jaccard_scores = []
        peak_count_variation = []
        
        baseline_key = "gamma_+0.0_window_fejer"
        baseline_peaks = None
        
        if baseline_key in stability_results:
            baseline_peaks = set(stability_results[baseline_key]['peak_frequencies'])
        
        for key, data in stability_results.items():
            if 'jaccard_vs_baseline' in data:
                jaccard_scores.append(data['jaccard_vs_baseline'])
            
            if baseline_peaks is not None:
                current_peaks = set(data['peak_frequencies'])
                peak_count_variation.append(abs(len(current_peaks) - len(baseline_peaks)))
        
        stability_summary = {
            'jaccard_scores': jaccard_scores,
            'jaccard_mean': np.mean(jaccard_scores) if jaccard_scores else 0,
            'jaccard_min': np.min(jaccard_scores) if jaccard_scores else 0,
            'peak_count_variation': peak_count_variation,
            'peak_variation_mean': np.mean(peak_count_variation) if peak_count_variation else 0,
            'stability_passed': (np.mean(jaccard_scores) >= 0.8 and 
                               np.mean(peak_count_variation) <= 2) if jaccard_scores else False
        }
        
        print(f"Jaccard similarity: mean={stability_summary['jaccard_mean']:.3f}, "
              f"min={stability_summary['jaccard_min']:.3f}")
        print(f"Peak count variation: mean={stability_summary['peak_variation_mean']:.1f}")
        print(f"Stability criterion: {'PASSED' if stability_summary['stability_passed'] else 'FAILED'}")
        
        return {
            'stability_summary': stability_summary,
            'detailed_results': stability_results
        }
        
    except Exception as e:
        print(f"Error in stability analysis: {e}")
        return {'error': str(e)}

def json_serializable(obj):
    """
    Convert numpy types and other non-serializable objects to JSON-compatible types.
    """
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, np.bool_):
        return bool(obj)
    elif isinstance(obj, dict):
        return {k: json_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [json_serializable(item) for item in obj]
    else:
        return obj

def generate_optimization_report(window_comparison: Dict[str, Any],
                               stability_analysis: Dict[str, Any]) -> Dict[str, Any]:
    """
    Generate comprehensive optimization report.
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Find best window configuration
    best_window = None
    best_score = float('inf')
    
    for window_name, results in window_comparison.items():
        if 'error' in results:
            continue
            
        # Score based on median relative error and hit rate
        for method, metrics in results.get('methods', {}).items():
            if 'median_rel_error' in metrics and 'hit_rate' in metrics:
                # Lower error and higher hit rate is better
                score = metrics['median_rel_error'] - 10 * metrics['hit_rate']
                if score < best_score:
                    best_score = score
                    best_window = {
                        'window_name': window_name,
                        'method': method,
                        'metrics': metrics,
                        'window_params': results['window_params']
                    }
    
    # Compile report
    report = {
        'timestamp': timestamp,
        'objective': 'Enhanced Inverse Spectral Optimization',
        'best_configuration': best_window,
        'window_comparison': window_comparison,
        'stability_analysis': stability_analysis,
        'recommendations': []
    }
    
    # Generate recommendations
    if best_window:
        report['recommendations'].append(
            f"Best window: {best_window['window_name']} with {best_window['method']}"
        )
        report['recommendations'].append(
            f"Achieved {best_window['metrics']['median_rel_error']:.2f}% median error"
        )
    
    if 'stability_summary' in stability_analysis:
        stability = stability_analysis['stability_summary']
        if stability.get('stability_passed', False):
            report['recommendations'].append("Stability criterion PASSED")
        else:
            report['recommendations'].append(
                f"Stability needs improvement: Jaccard={stability.get('jaccard_mean', 0):.3f}"
            )
    
    # Make everything JSON serializable
    report = json_serializable(report)
    
    return report

def main():
    """
    Main execution function.
    """
    print("Enhanced Inverse Spectral Optimization Test")
    print("===========================================")
    
    # Configuration
    x_range = (100.0, 300000.0)  # Extended range for better resolution
    m_samples = 16384  # Power of 2 for efficient FFT
    
    print(f"Configuration:")
    print(f"  X range: [{x_range[0]}, {x_range[1]}]")
    print(f"  Samples: {m_samples}")
    print(f"  Delta_t ≈ {np.log(x_range[1]) - np.log(x_range[0]):.2f}")
    print(f"  Rayleigh limit ≈ {2*np.pi/(np.log(x_range[1]) - np.log(x_range[0])):.3f}")
    
    # Run tests
    start_time = time.time()
    
    # 1. Window comparison
    window_comparison = run_window_comparison(x_range, m_samples)
    
    # 2. Stability analysis
    stability_analysis = run_stability_jackknife(x_range, m_samples)
    
    total_time = time.time() - start_time
    
    # 3. Generate report
    report = generate_optimization_report(window_comparison, stability_analysis)
    report['total_execution_time'] = total_time
    
    # Save results
    timestamp = report['timestamp']
    
    # JSON report
    report_file = f"enhanced_optimization_{timestamp}_report.json"
    with open(report_file, 'w') as f:
        json.dump(report, f, indent=2, default=str)
    
    # Provenance
    provenance = {
        'timestamp': timestamp,
        'module': 'test_enhanced_optimization',
        'objective': 'Spec+ criteria optimization and inverse estimation improvement',
        'configuration': {
            'x_range': x_range,
            'm_samples': m_samples
        },
        'files_generated': [report_file],
        'md5_checksums': {}
    }
    
    # Calculate MD5 for generated files
    if os.path.exists(report_file):
        with open(report_file, 'rb') as f:
            provenance['md5_checksums'][report_file] = hashlib.md5(f.read()).hexdigest()
    
    provenance_file = f"enhanced_optimization_{timestamp}_provenance.json"
    with open(provenance_file, 'w') as f:
        json.dump(provenance, f, indent=2)
    
    # Print executive summary
    print("\n" + "="*60)
    print("EXECUTIVE SUMMARY")
    print("="*60)
    
    if report['best_configuration']:
        best = report['best_configuration']
        print(f"\n🎯 BEST CONFIGURATION:")
        print(f"   Window: {best['window_name']}")
        print(f"   Method: {best['method']}")
        print(f"   Median Error: {best['metrics']['median_rel_error']:.2f}%")
        print(f"   Hit Rate: {best['metrics']['hit_rate']:.2f}")
        print(f"   Estimates: {best['metrics']['estimates']}")
    
    if 'stability_summary' in stability_analysis:
        stability = stability_analysis['stability_summary']
        print(f"\n📊 STABILITY METRICS:")
        print(f"   Jaccard Similarity: {stability['jaccard_mean']:.3f} (target ≥0.8)")
        print(f"   Peak Variation: {stability['peak_variation_mean']:.1f} (target ≤2)")
        print(f"   Status: {'✅ PASSED' if stability['stability_passed'] else '❌ FAILED'}")
    
    print(f"\n📁 ARTIFACTS GENERATED:")
    print(f"   Report: {report_file}")
    print(f"   Provenance: {provenance_file}")
    
    print(f"\n⏱️  Total execution time: {total_time:.1f}s")
    
    # Recommendations
    if report['recommendations']:
        print(f"\n💡 RECOMMENDATIONS:")
        for i, rec in enumerate(report['recommendations'], 1):
            print(f"   {i}. {rec}")
    
    print("\n" + "="*60)
    
if __name__ == "__main__":
    main()