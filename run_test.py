import sys
# Add src to path to allow imports
sys.path.insert(0, './')

from src.core.spectral_model import SpectralModel
from src.optimization.spec_plus import SpecPlusOptimizer

def main():
    """
    Script de prueba para verificar la corrección de la pendiente.
    """
    print("--- INICIANDO TEST DE CORRECCIÓN DE PENDIENTE ---")

    # 1. Instanciar el modelo
    print("\n1. Creando instancia de SpectralModel...")
    try:
        model = SpectralModel(config_path="config_operativa.json")
        print("   Instancia de SpectralModel creada con éxito.")
    except Exception as e:
        print(f"   ERROR al crear SpectralModel: {e}")
        return

    # 2. Cargar datos de referencia
    print("\n2. Cargando datos de referencia...")
    try:
        model.load_reference_data()
        print("   Datos de referencia cargados con éxito.")
    except Exception as e:
        print(f"   ERROR al cargar datos: {e}")
        return

    # 3. Calcular el modelo espectral inicial
    print("\n3. Calculando el modelo espectral inicial (Fejér)...")
    try:
        model.compute_psi_spectral(method='fejer', bandwidth=model.config.get('bandwidth', 0.05))
        print("   Modelo espectral calculado con éxito.")
    except Exception as e:
        print(f"   ERROR al calcular el modelo espectral: {e}")
        return

    # 4. Evaluar métricas antes de la optimización
    print("\n4. Evaluando métricas PRE-optimización...")
    try:
        pre_metrics = model.calculate_metrics()
        pre_count, pre_criteria = model.evaluate_spec_plus()
        print(f"   Spec+ PRE-optimización: {pre_count}/5")
        for name, passed in pre_criteria.items():
            value = pre_metrics[name] if name != 'k_factor' else pre_metrics['k_factor']
            status = "✅" if passed else "❌"
            print(f"     - {name.capitalize()}: {value:.4f} {status}")
    except Exception as e:
        print(f"   ERROR al evaluar métricas pre-optimización: {e}")


    # 5. Ejecutar optimización completa
    print("\n5. Iniciando optimización Spec+ completa...")
    try:
        optimizer = SpecPlusOptimizer(model)
        # No aplicamos la corrección de pendiente del optimizador, ya que la hemos integrado en calculate_metrics
        results = optimizer.optimize_all_criteria(apply_slope_correction=False)
        print("   Optimización finalizada.")
    except Exception as e:
        print(f"   ERROR durante la optimización: {e}")
        return

    # 6. Mostrar resultados finales
    print("\n--- RESULTADOS FINALES DEL TEST ---")
    final_metrics = results.get('final_metrics', {})
    final_criteria = results.get('final_criteria', {})
    final_count = results.get('final_spec_plus_count', 'N/A')

    print(f"\nSpec+ Status Final: {final_count}/5")

    if not final_metrics:
        print("No se pudieron obtener las métricas finales.")
        return

    for name, passed in final_criteria.items():
        value = final_metrics.get(name) or final_metrics.get(name + '_error')
        if value is not None:
            status = "✅" if passed else "❌"
            print(f"  - {name.capitalize()}: {value:.4f} {status}")

    print("\n--- TEST DE CORRECCIÓN DE PENDIENTE FINALIZADO ---")

    if final_criteria.get('slope', False):
        print("\n¡ÉXITO! El criterio de la pendiente se ha cumplido.")
    else:
        print("\nFALLO: El criterio de la pendiente NO se ha cumplido.")


if __name__ == "__main__":
    main()
