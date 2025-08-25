# Spectral Analysis Model for Riemann Zeros

## Description

This project provides a Python-based implementation of a spectral model designed to analyze the non-trivial zeros of the Riemann zeta function, ζ(1/2 + iE). It uses spectral methods, including various kernel functions (Fejér, Jackson) and optimization techniques, to meet a set of five quality criteria known as "Spec+".

The core idea is to apply a spectral treatment to a reference signal derived from the zeta function's properties and then optimize the resulting spectrum to match theoretical expectations.

## Features

*   **Spectral Kernels:** Implements multiple spectral kernels (Fejér, Jackson) for data smoothing.
*   **Spec+ Optimization:** Includes an optimizer (`SpecPlusOptimizer`) to refine the spectral data to meet the five Spec+ criteria (median error, P95 error, k-factor, bias, and slope).
*   **Configurable:** Model parameters can be adjusted via the `config_operativa.json` file.
*   **Modular Structure:** The code is organized into a core model (`SpectralModel`) and a separate optimizer, promoting clarity and extensibility.

## Installation

To set up the project, follow these steps:

1.  **Clone the repository:**
    ```bash
    git clone <repository-url>
    cd <repository-directory>
    ```

2.  **Create a virtual environment (recommended):**
    ```bash
    python3 -m venv venv
    source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
    ```

3.  **Install dependencies:**
    This project requires the following Python libraries. You can install them using pip:
    ```bash
    pip install numpy pandas scipy scikit-learn
    ```

## Usage

The main script for running a test of the spectral analysis is `run_test.py`.

To execute the test, simply run the script from the root directory of the project:

```bash
python3 run_test.py
```

The script will perform the following steps and print the results to the console:
1.  Load the reference data from `bounds_reference_real.csv`.
2.  Compute an initial spectral model.
3.  Run the Spec+ optimization process.
4.  Display the final metrics and whether they meet the Spec+ criteria.

### Example Output

```
--- RESULTADOS FINALES DEL TEST ---

Spec+ Status Final: 1/5
  - Median: 480.0147 ❌
  - P95: 946.6592 ❌
  - K_factor: 5.8001 ❌
  - Bias: 3.3070 ❌
  - Slope: -0.6111 ✅

--- TEST DE CORRECCIÓN DE PENDIENTE FINALIZADO ---

¡ÉXITO! El criterio de la pendiente se ha cumplido.
```

## Project Structure

```
.
├── config_operativa.json     # Configuration file for the spectral model.
├── bounds_reference_real.csv # The primary input dataset.
├── run_test.py               # Main script to run the analysis and optimization.
├── src/
│   ├── core/
│   │   └── spectral_model.py   # Defines the core SpectralModel class.
│   └── optimization/
│       └── spec_plus.py      # Defines the SpecPlusOptimizer class.
└── LICENSE                   # Project license file.
```

## Configuration

The `config_operativa.json` file allows you to configure key parameters of the `SpectralModel` without changing the code. This includes parameters like `Tc_ref`, `n_samples`, and `bandwidth`.

## License

This project is licensed under the terms of the license specified in the `LICENSE` file.
