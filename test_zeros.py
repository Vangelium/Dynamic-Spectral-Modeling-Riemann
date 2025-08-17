#!/usr/bin/env python3
import pandas as pd
import numpy as np

# Verificar datos de ceros
zeros_df = pd.read_csv('data/zeros_ref.csv')
print(f'Ceros cargados: {len(zeros_df)}')
print(f'Primeros 5 ceros:')
print(zeros_df.head())
print(f'Tipo de datos gamma: {zeros_df["gamma"].dtype}')
print(f'Rango gamma: {zeros_df["gamma"].min():.3f} - {zeros_df["gamma"].max():.3f}')

# Verificar si hay valores NaN o inválidos
print(f'Valores NaN en gamma: {zeros_df["gamma"].isna().sum()}')
print(f'Valores únicos en gamma: {zeros_df["gamma"].nunique()}')

# Verificar primeros 10 valores específicos
print(f'\nPrimeros 10 valores gamma:')
for i in range(min(10, len(zeros_df))):
    print(f'  γ_{i+1} = {zeros_df.iloc[i]["gamma"]:.9f}')