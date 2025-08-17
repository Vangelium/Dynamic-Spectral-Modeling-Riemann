import sys
import os
import numpy as np

# Add the parent directory to the sys.path to import calibracion_espectral
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__))))

from calibracion_espectral import predict_gamma_from_model, read_zeros_csv, _LOOKUP_ZEROS_COUNT, _LOOKUP_ZEROS_PATH

print("--- Test de predict_gamma_from_model con Lookup Híbrido ---")

# Cargar los ceros de referencia reales para comparación
try:
    full_ref_df = read_zeros_csv(_LOOKUP_ZEROS_PATH)
    print(f"Cargados {len(full_ref_df)} ceros reales desde {_LOOKUP_ZEROS_PATH} para comparación.")
except Exception as e:
    print(f"ERROR: No se pudieron cargar los ceros reales para comparación desde {_LOOKUP_ZEROS_PATH}: {e}")
    sys.exit(1)

# Valores de n para probar
n_values_to_test = np.array([
    1, 2, 10, # Primeros ceros
    _LOOKUP_ZEROS_COUNT - 1, # Justo antes del límite
    _LOOKUP_ZEROS_COUNT,     # En el límite
    _LOOKUP_ZEROS_COUNT + 1, # Justo después del límite
    _LOOKUP_ZEROS_COUNT + 100 # Más allá del límite
])

print("\nPredicciones:")
for n_val in n_values_to_test:
    predicted_gamma = predict_gamma_from_model(np.array([n_val]))[0]
    real_gamma = full_ref_df[full_ref_df['n'] == n_val]['gamma'].iloc[0] if n_val in full_ref_df['n'].values else np.nan
    
    print(f"n={n_val}: Predicho={predicted_gamma:.8f}, Real={real_gamma:.8f}, Diferencia={abs(predicted_gamma - real_gamma):.8f}")

print("\n--- Fin del Test ---")
