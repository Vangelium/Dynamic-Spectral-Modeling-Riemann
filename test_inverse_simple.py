#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Test Simple - Diagnóstico de Import
===================================

Script simplificado para diagnosticar problemas de importación
con el módulo inverse_spectral_riemann_zeros.py
"""

import sys
import traceback

print("=== Diagnóstico de Importación ===")
print(f"Python version: {sys.version}")
print(f"Working directory: {sys.path[0]}")

try:
    print("\n1. Intentando importar numpy...")
    import numpy as np
    print("   ✓ numpy importado correctamente")
    
    print("\n2. Verificando archivo inverse_spectral_riemann_zeros.py...")
    import os
    if os.path.exists('inverse_spectral_riemann_zeros.py'):
        print("   ✓ Archivo existe")
        with open('inverse_spectral_riemann_zeros.py', 'r', encoding='utf-8') as f:
            content = f.read()
            print(f"   ✓ Archivo leído: {len(content)} caracteres")
    else:
        print("   ✗ Archivo no encontrado")
        sys.exit(1)
    
    print("\n3. Intentando compilar el módulo...")
    import py_compile
    py_compile.compile('inverse_spectral_riemann_zeros.py', doraise=True)
    print("   ✓ Compilación exitosa")
    
    print("\n4. Intentando importar el módulo completo...")
    import inverse_spectral_riemann_zeros
    print("   ✓ Módulo importado correctamente")
    
    print("\n5. Verificando funciones específicas...")
    funcs_to_check = [
        'triangular_window',
        'psi_step_array', 
        'build_signal_from_psi',
        'fft_peaks',
        'esprit_frequencies',
        'nearest_match_metrics',
        'EstimateResult'
    ]
    
    for func_name in funcs_to_check:
        if hasattr(inverse_spectral_riemann_zeros, func_name):
            print(f"   ✓ {func_name} disponible")
        else:
            print(f"   ✗ {func_name} NO disponible")
    
    print("\n6. Test básico de funcionalidad...")
    # Test triangular window
    w = inverse_spectral_riemann_zeros.triangular_window(10)
    print(f"   ✓ triangular_window(10) = {w[:3]}... (shape: {w.shape})")
    
    # Test psi_step_array
    psi = inverse_spectral_riemann_zeros.psi_step_array(100)
    print(f"   ✓ psi_step_array(100) = {psi[:5]}... (shape: {psi.shape})")
    
    print("\n=== DIAGNÓSTICO EXITOSO ===")
    print("El módulo inverse_spectral_riemann_zeros.py está funcionando correctamente.")
    
except Exception as e:
    print(f"\n✗ ERROR: {type(e).__name__}: {e}")
    print("\nTraceback completo:")
    traceback.print_exc()
    sys.exit(1)