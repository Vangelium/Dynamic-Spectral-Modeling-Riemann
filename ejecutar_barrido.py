#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import pandas as pd
import numpy as np
import os
import logging # Added for logging

# Importar funciones del script principal
from calibracion_espectral import read_zeros_csv, predict_gamma_from_model, compute_block_metrics, estimate_tc_model

# Configure logging
logging.basicConfig(filename='sweep_log.txt', level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s')

def run_sweep():
    """Función para encapsular y ejecutar el barrido de parámetros."""
    # --- CONFIGURACIÓN DEL BARRIDO ---
    # Rangos de parámetros mencionados
    K_values = [9, 11, 13]
    Lambda_values = np.arange(1.8, 2.41, 0.1) # Rango fino para Lambda
    P_value = 350
    seed_value = 1234

    # Parámetros de criterio
    epsilon = 1e-2
    delta = 5e-3
    block_size = 10000
    # ---------------------------------

    ref_zeros_file = os.path.join('data', 'zeros_ref.csv')

    if not os.path.exists(ref_zeros_file):
        logging.error(f"ERROR: El archivo de referencia '{ref_zeros_file}' no se encuentra.")
        return

    ref_df = read_zeros_csv(ref_zeros_file)
    logging.info(f"Cargados {len(ref_df)} ceros de referencia. Empezando barrido...")

    results = []
    param_combinations = [(K, L) for K in K_values for L in Lambda_values]

    for K, Lambda in param_combinations:
        logging.info(f"Probando K={K}, Lambda={Lambda:.2f}...")
        n_vec = ref_df['n'].values
        g_pred = predict_gamma_from_model(n_vec, K=K, Lambda=Lambda, P=P_value, seed=seed_value)
        pred_df = pd.DataFrame({'n': n_vec, 'gamma': g_pred})
        
        df_blocks, err_total = compute_block_metrics(ref_df, pred_df, block=block_size)
        Tc, n_c, _ = estimate_tc_model(ref_df, df_blocks, epsilon=epsilon, delta=delta)
        
        # --- Cálculo de Métricas Adicionales ---
        max_total_error = np.max(err_total)
        
        fail_indices = np.where(err_total > epsilon)[0]
        n_first_fail = n_vec[fail_indices[0]] if len(fail_indices) > 0 else -1
        
        cumulative_error = np.cumsum(err_total)
        slope, _ = np.polyfit(n_vec, cumulative_error, 1)
        error_growth_rate = slope
        
        results.append({
            'K': K, 'Lambda': round(Lambda, 2), 'Tc_model': Tc, 'n_c': n_c, 
            'max_total_error': max_total_error,
            'n_first_fail': n_first_fail,
            'error_growth_rate': error_growth_rate
        })

    df_sweep_results = pd.DataFrame(results)
    
    logging.info("\n--- Resultados del Barrido Multi-Métrica ---")
    # Save results to CSV
    df_sweep_results.to_csv('sweep_results.csv', index=False)
    logging.info("Resultados guardados en 'sweep_results.csv'")
    logging.info("Barrido completado.")

if __name__ == '__main__':
    try:
        run_sweep()
    except Exception as e:
        logging.exception("Ocurrió un error durante la ejecución del barrido.")