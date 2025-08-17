#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Plantilla de lectura para datos de Odlyzko/Gourdon
---------------------------------------------------

Objetivo:
  - Leer un archivo de texto con ceros de la función Zeta (formato típico
    de Andrew Odlyzko, un cero por línea).
  - Asignar el índice `n` correspondiente, empezando desde un `n_start` dado.
  - Guardar los datos en un archivo CSV con las columnas `n,gamma`, listo
    para ser usado por el script `calibracion_espectral.py`.

Formato de entrada esperado (ej. `zeros.txt`):
  14.1347251417
  21.0220396388
  25.0108575801
  ...

Formato de salida (`zeros_ref.csv`):
  n,gamma
  1,14.1347251417
  2,21.0220396388
  3,25.0108575801
  ...

Uso:
  python preparar_datos_odlyzko.py \
      --input-file /ruta/a/zeros.txt \
      --output-file data/zeros_ref.csv \
      --n-start 1
"""

import argparse
import pandas as pd
import os

def convert_text_to_csv(input_file: str, output_file: str, n_start: int):
    """
    Lee ceros de un archivo de texto y los guarda en formato CSV.

    Args:
        input_file (str): Ruta al archivo de texto de entrada.
        output_file (str): Ruta al archivo CSV de salida.
        n_start (int): Índice inicial para el primer cero en el archivo.
    """
    print(f"Leyendo ceros desde: {input_file}")
    
    try:
        # Leer todas las líneas y convertirlas a float
        with open(input_file, 'r') as f:
            gammas = [float(line.strip()) for line in f if line.strip()]
    except FileNotFoundError:
        print(f"Error: El archivo de entrada no fue encontrado en '{input_file}'")
        return
    except ValueError as e:
        print(f"Error: No se pudo convertir una línea a número. Revisa el formato del archivo. ({e})")
        return

    if not gammas:
        print("Advertencia: El archivo de entrada está vacío o no contiene datos válidos.")
        return

    print(f"Se leyeron {len(gammas)} ceros.")

    # Crear un DataFrame de pandas
    n_end = n_start + len(gammas) - 1
    df = pd.DataFrame({
        'n': range(n_start, n_end + 1),
        'gamma': gammas
    })

    # Asegurarse de que el directorio de salida exista
    output_dir = os.path.dirname(output_file)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    # Guardar en formato CSV
    df.to_csv(output_file, index=False)
    print(f"Archivo CSV guardado exitosamente en: {output_file}")
    print(f"Rango de índices (n): de {n_start} a {n_end}")

def main():
    parser = argparse.ArgumentParser(
        description="Convierte archivos de ceros de formato texto a CSV (n,gamma)."
    )
    parser.add_argument(
        '--input-file',
        required=True,
        help="Ruta al archivo de texto de entrada (un cero por línea)."
    )
    parser.add_argument(
        '--output-file',
        required=True,
        help="Ruta para el archivo CSV de salida."
    )
    parser.add_argument(
        '--n-start',
        type=int,
        default=1,
        help="Índice 'n' del primer cero en el archivo de entrada. Por defecto es 1."
    )
    
    args = parser.parse_args()
    
    convert_text_to_csv(args.input_file, args.output_file, args.n_start)

if __name__ == '__main__':
    main()
