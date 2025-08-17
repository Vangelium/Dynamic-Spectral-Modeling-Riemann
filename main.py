#!/usr/bin/env python3
"""
Dynamic Spectral Modeling - Main Execution Script

Script principal para el proyecto de modelado espectral dinámico.
Reproducción de ceros no triviales de ζ(1/2+iE) mediante ansatz de transferencia.

Uso:
    python main.py [--mode MODE] [--config CONFIG_PATH] [--output OUTPUT_DIR]

Modos disponibles:
    - baseline: Análisis baseline con datos teóricos
    - optimization: Optimización Spec+ completa
    - inverse: Análisis espectral inverso ψ(x) → {γ}
    - comprehensive: Análisis completo (baseline + optimization + inverse)

Autor: Dynamic Spectral Modeling Project
Fecha: 2025
"""

import os
import sys
import argparse
import json
import hashlib
from datetime import datetime
from pathlib import Path

# Añadir src al path para imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from core.spectral_model import SpectralModel
from optimization.spec_plus import SpecPlusOptimizer
from inverse.spectral_analysis import InverseSpectralAnalyzer

def setup_directories():
    """
    Configura directorios necesarios para el proyecto.
    """
    directories = [
        'artifacts',
        'data/reference',
        'data/zeros',
        'config',
        'logs'
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)

def load_configuration(config_path: str = None) -> dict:
    """
    Carga configuración del proyecto.
    
    Args:
        config_path: Ruta al archivo de configuración
        
    Returns:
        Diccionario con configuración
    """
    if config_path is None:
        config_path = 'config/config_operativa.json'
    
    if os.path.exists(config_path):
        with open(config_path, 'r', encoding='utf-8') as f:
            config = json.load(f)
        print(f"Configuración cargada desde: {config_path}")
    else:
        # Configuración por defecto
        config = {
            'Tc_ref': 9877.782654004,
            'kernel_type': 'fejer',
            'bandwidth': 1.0,
            'x_range': [50, 1500],
            'spec_plus_targets': {
                'median': 0.15,
                'p95': 0.30,
                'k_factor_range': [0.995, 1.005],
                'bias': 0.01,
                'slope': -0.5
            }
        }
        print("Usando configuración por defecto")
    
    return config

def generate_session_id() -> str:
    """
    Genera ID único para la sesión.
    
    Returns:
        String con timestamp + hash corto
    """
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    hash_input = f"{timestamp}_{os.getpid()}"
    hash_short = hashlib.md5(hash_input.encode()).hexdigest()[:8]
    return f"{timestamp}_{hash_short}"

def run_baseline_analysis(model: SpectralModel, config: dict, session_id: str) -> dict:
    """
    Ejecuta análisis baseline.
    
    Args:
        model: Instancia de SpectralModel
        config: Configuración del proyecto
        session_id: ID de sesión
        
    Returns:
        Diccionario con resultados baseline
    """
    print("\n" + "="*60)
    print("ANÁLISIS BASELINE")
    print("="*60)
    
    # Cargar datos de referencia
    print("1. Cargando datos de referencia...")
    model.load_reference_data()
    
    # Computar ψ espectral
    print("2. Computando ψ espectral...")
    model.compute_psi_spectral(
        kernel_type=config.get('kernel_type', 'fejer'),
        bandwidth=config.get('bandwidth', 1.0)
    )
    
    # Calcular métricas
    print("3. Calculando métricas...")
    metrics = model.calculate_metrics()
    spec_plus_count, criteria = model.evaluate_spec_plus()
    
    # Generar reporte
    print("4. Generando reporte baseline...")
    report_path = f"artifacts/baseline_report_{session_id}.json"
    report = model.generate_report(output_path=report_path)
    
    print(f"\n📊 RESULTADOS BASELINE:")
    print(f"   Spec+ Status: {spec_plus_count}/5")
    print(f"   Mediana: {metrics['median_error']:.3f}% {'✅' if criteria['median'] else '❌'}")
    print(f"   P95: {metrics['p95_error']:.3f}% {'✅' if criteria['p95'] else '❌'}")
    print(f"   K-factor: {metrics['k_factor']:.4f} {'✅' if criteria['k_factor'] else '❌'}")
    print(f"   Bias: {metrics['bias']:.3f} {'✅' if criteria['bias'] else '❌'}")
    print(f"   Pendiente: {metrics['slope']:.3f} {'✅' if criteria['slope'] else '❌'}")
    print(f"   Reporte: {report_path}")
    
    return {
        'metrics': metrics,
        'spec_plus_count': spec_plus_count,
        'criteria': criteria,
        'report_path': report_path
    }

def run_optimization(model: SpectralModel, config: dict, session_id: str) -> dict:
    """
    Ejecuta optimización Spec+.
    
    Args:
        model: Instancia de SpectralModel
        config: Configuración del proyecto
        session_id: ID de sesión
        
    Returns:
        Diccionario con resultados de optimización
    """
    print("\n" + "="*60)
    print("OPTIMIZACIÓN SPEC+")
    print("="*60)
    
    # Crear optimizador
    optimizer = SpecPlusOptimizer(model)
    
    # Ejecutar optimización completa
    print("Ejecutando optimización Spec+ completa...")
    optimization_result = optimizer.optimize_all_criteria(
        max_p95_iterations=5,
        apply_slope_correction=True
    )
    
    # Generar reporte de optimización
    print("Generando reporte de optimización...")
    opt_report_path = f"artifacts/optimization_report_{session_id}.json"
    opt_report = optimizer.generate_optimization_report(output_path=opt_report_path)
    
    print(f"\n🎯 RESULTADOS OPTIMIZACIÓN:")
    final_metrics = optimization_result['final_metrics']
    final_criteria = optimization_result['final_criteria']
    print(f"   Spec+ Status: {optimization_result['final_spec_plus_count']}/5")
    print(f"   Mediana: {final_metrics['median_error']:.3f}% {'✅' if final_criteria['median'] else '❌'}")
    print(f"   P95: {final_metrics['p95_error']:.3f}% {'✅' if final_criteria['p95'] else '❌'}")
    print(f"   K-factor: {final_metrics['k_factor']:.4f} {'✅' if final_criteria['k_factor'] else '❌'}")
    print(f"   Bias: {final_metrics['bias']:.3f} {'✅' if final_criteria['bias'] else '❌'}")
    print(f"   Pendiente: {final_metrics['slope']:.3f} {'✅' if final_criteria['slope'] else '❌'}")
    print(f"   Reporte: {opt_report_path}")
    
    return {
        'optimization_result': optimization_result,
        'report_path': opt_report_path
    }

def run_inverse_analysis(model: SpectralModel, config: dict, session_id: str) -> dict:
    """
    Ejecuta análisis espectral inverso.
    
    Args:
        model: Instancia de SpectralModel
        config: Configuración del proyecto
        session_id: ID de sesión
        
    Returns:
        Diccionario con resultados de análisis inverso
    """
    print("\n" + "="*60)
    print("ANÁLISIS ESPECTRAL INVERSO")
    print("="*60)
    
    # Crear analizador inverso
    analyzer = InverseSpectralAnalyzer(model)
    
    # Ejecutar análisis comprensivo
    print("Ejecutando análisis espectral inverso comprensivo...")
    inverse_result = analyzer.comprehensive_analysis(
        x_ranges=[(50, 500), (100, 1000), (200, 1500)],
        methods=['fft', 'esprit', 'analytic']
    )
    
    # Generar reporte inverso
    print("Generando reporte de análisis inverso...")
    inv_report_path = f"artifacts/inverse_report_{session_id}.json"
    inv_report = analyzer.generate_inverse_report(output_path=inv_report_path)
    
    print(f"\n🔍 RESULTADOS ANÁLISIS INVERSO:")
    print(f"   Análisis exitosos: {inverse_result['successful_analyses']}")
    print(f"   Total estimaciones: {inverse_result['total_estimates']}")
    print(f"   Error mediano general: {inverse_result['overall_median_error']:.2f}%")
    if inverse_result['summary']['best_method']:
        print(f"   Mejor método: {inverse_result['summary']['best_method']}")
        print(f"   Mejor error: {inverse_result['summary']['best_error']:.2f}%")
    print(f"   Reporte: {inv_report_path}")
    
    return {
        'inverse_result': inverse_result,
        'report_path': inv_report_path
    }

def run_comprehensive_analysis(config: dict, session_id: str) -> dict:
    """
    Ejecuta análisis comprensivo completo.
    
    Args:
        config: Configuración del proyecto
        session_id: ID de sesión
        
    Returns:
        Diccionario con todos los resultados
    """
    print("\n" + "="*80)
    print("ANÁLISIS COMPRENSIVO COMPLETO - DYNAMIC SPECTRAL MODELING")
    print("="*80)
    print(f"Sesión: {session_id}")
    print(f"Configuración: {config.get('kernel_type', 'fejer')} kernel, BW={config.get('bandwidth', 1.0)}")
    
    # Crear modelo espectral
    model = SpectralModel(config_path='config/config_operativa.json')
    
    # 1. Análisis baseline
    baseline_results = run_baseline_analysis(model, config, session_id)
    
    # 2. Optimización Spec+
    optimization_results = run_optimization(model, config, session_id)
    
    # 3. Análisis inverso
    inverse_results = run_inverse_analysis(model, config, session_id)
    
    # Compilar resultados finales
    comprehensive_results = {
        'session_id': session_id,
        'timestamp': datetime.now().isoformat(),
        'config': config,
        'baseline': baseline_results,
        'optimization': optimization_results,
        'inverse': inverse_results,
        'summary': {
            'final_spec_plus_count': optimization_results['optimization_result']['final_spec_plus_count'],
            'baseline_spec_plus_count': baseline_results['spec_plus_count'],
            'optimization_improvement': optimization_results['optimization_result']['final_spec_plus_count'] - baseline_results['spec_plus_count'],
            'inverse_estimations': inverse_results['inverse_result']['total_estimates'],
            'best_inverse_error': inverse_results['inverse_result']['summary']['best_error']
        }
    }
    
    # Guardar resultados comprensivos
    comprehensive_path = f"artifacts/comprehensive_results_{session_id}.json"
    with open(comprehensive_path, 'w', encoding='utf-8') as f:
        json.dump(comprehensive_results, f, indent=2, ensure_ascii=False)
    
    print("\n" + "="*80)
    print("RESUMEN FINAL")
    print("="*80)
    print(f"📈 Progreso Spec+: {baseline_results['spec_plus_count']}/5 → {optimization_results['optimization_result']['final_spec_plus_count']}/5")
    print(f"🎯 Mejora: +{comprehensive_results['summary']['optimization_improvement']} criterios")
    print(f"🔍 Estimaciones inversas: {inverse_results['inverse_result']['total_estimates']}")
    print(f"📊 Resultados completos: {comprehensive_path}")
    print("\n🎉 Análisis comprensivo completado exitosamente!")
    
    return comprehensive_results

def main():
    """
    Función principal.
    """
    parser = argparse.ArgumentParser(
        description='Dynamic Spectral Modeling - Riemann Zeta Zeros',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos de uso:
  python main.py --mode baseline
  python main.py --mode optimization
  python main.py --mode inverse
  python main.py --mode comprehensive
  python main.py --mode comprehensive --config custom_config.json
        """
    )
    
    parser.add_argument(
        '--mode', 
        choices=['baseline', 'optimization', 'inverse', 'comprehensive'],
        default='comprehensive',
        help='Modo de ejecución (default: comprehensive)'
    )
    
    parser.add_argument(
        '--config',
        type=str,
        help='Ruta al archivo de configuración (default: config/config_operativa.json)'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        default='artifacts',
        help='Directorio de salida para artefactos (default: artifacts)'
    )
    
    args = parser.parse_args()
    
    # Configurar directorios
    setup_directories()
    
    # Generar ID de sesión
    session_id = generate_session_id()
    
    # Cargar configuración
    config = load_configuration(args.config)
    
    try:
        if args.mode == 'baseline':
            model = SpectralModel(config_path=args.config)
            results = run_baseline_analysis(model, config, session_id)
            
        elif args.mode == 'optimization':
            model = SpectralModel(config_path=args.config)
            # Ejecutar baseline primero
            run_baseline_analysis(model, config, session_id)
            results = run_optimization(model, config, session_id)
            
        elif args.mode == 'inverse':
            model = SpectralModel(config_path=args.config)
            # Ejecutar baseline primero
            run_baseline_analysis(model, config, session_id)
            results = run_inverse_analysis(model, config, session_id)
            
        elif args.mode == 'comprehensive':
            results = run_comprehensive_analysis(config, session_id)
        
        print(f"\n✅ Ejecución completada exitosamente!")
        print(f"📁 Artefactos generados en: {args.output}/")
        
    except Exception as e:
        print(f"\n❌ Error durante la ejecución: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == '__main__':
    main()