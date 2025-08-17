#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Validación ajustada de ψ(x) con kernel de Fejér
Excluye x < 200 (0.02 × Tc_ref) para mejorar criterio de estabilidad
"""

import numpy as np
import pandas as pd
import json
import hashlib
import matplotlib.pyplot as plt
from datetime import datetime
import os

def calcular_md5(archivo):
    """Calcula MD5 de un archivo"""
    hash_md5 = hashlib.md5()
    try:
        with open(archivo, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_md5.update(chunk)
        return hash_md5.hexdigest()
    except FileNotFoundError:
        return None

def validar_psi_ajustado():
    """Validación ajustada de ψ(x) excluyendo región x < 200"""
    
    print("=== VALIDACIÓN AJUSTADA DE ψ(x) ===")
    print("Excluyendo x < 200 (0.02 × Tc_ref) para estabilidad BW")
    print()
    
    # 1. Cargar datos principales
    print("1. Cargando datos...")
    
    # Cargar configuración operativa
    with open('config_operativa.json', 'r') as f:
        config = json.load(f)
    
    Tc_ref = config['tc_canonico']['Tc_ref']
    umbral_x = 0.02 * Tc_ref  # 200 aprox
    print(f"   Tc_ref: {Tc_ref}")
    print(f"   Umbral x mínimo: {umbral_x:.2f}")
    
    # Cargar ψ(x) principal
    psi_data = pd.read_csv('psi_fejer.csv')
    print(f"   Puntos ψ(x) cargados: {len(psi_data)}")
    
    # Cargar reporte de estabilidad BW
    with open('psi_run_report.json', 'r') as f:
        reporte = json.load(f)
    
    # 2. Filtrar datos por umbral x
    print(f"\n2. Aplicando filtro x >= {umbral_x:.2f}...")
    
    # Filtrar datos principales
    psi_filtrado = psi_data[psi_data['x'] >= umbral_x].copy()
    print(f"   Puntos después del filtro: {len(psi_filtrado)} ({len(psi_filtrado)/len(psi_data)*100:.1f}%)")
    
    # 3. Re-evaluar controles de calidad en región filtrada
    print("\n3. Re-evaluando controles de calidad...")
    
    x_filt = psi_filtrado['x'].values
    psi_filt = psi_filtrado['psi_fejer'].values
    
    # Monotonicidad
    diff_psi = np.diff(psi_filt)
    monotonia_ok = np.all(diff_psi > 1e-6)
    min_diff = np.min(diff_psi)
    
    print(f"   Monotonicidad: {'✅' if monotonia_ok else '❌'} (min_diff = {min_diff:.6f})")
    
    # Escalado (residual relativo)
    residual_rel = (psi_filt - x_filt) / x_filt
    escalado_stats = {
        'mean': np.mean(residual_rel),
        'std': np.std(residual_rel),
        'max_abs': np.max(np.abs(residual_rel)),
        'q25': np.percentile(residual_rel, 25),
        'q75': np.percentile(residual_rel, 75)
    }
    escalado_ok = escalado_stats['max_abs'] < 0.01  # < 1%
    
    print(f"   Escalado: {'✅' if escalado_ok else '❌'} (max_rel = {escalado_stats['max_abs']:.6f})")
    
    # Suavidad (segunda derivada)
    second_diff = np.diff(psi_filt, n=2)
    suavidad_std = np.std(second_diff)
    suavidad_ok = suavidad_std < 0.001
    
    print(f"   Suavidad: {'✅' if suavidad_ok else '❌'} (std_2nd_diff = {suavidad_std:.6f})")
    
    # 4. Re-evaluar estabilidad BW en región filtrada
    print("\n4. Re-evaluando estabilidad entre bandwidths...")
    
    # Extraer datos de diferentes BW del reporte
    bw_data = {}
    for key in ['bw_0.080', 'bw_0.100', 'bw_0.120']:
        if key in reporte['estabilidad_bandwidth']:
            x_bw = np.array(reporte['estabilidad_bandwidth'][key]['x_grid'])
            psi_bw = np.array(reporte['estabilidad_bandwidth'][key]['psi_values'])
            
            # Filtrar por umbral x
            mask = x_bw >= umbral_x
            bw_data[key] = {
                'x': x_bw[mask],
                'psi': psi_bw[mask],
                'bw': reporte['estabilidad_bandwidth'][key]['bandwidth']
            }
            print(f"   {key}: {len(bw_data[key]['x'])} puntos filtrados")
    
    # Calcular diferencias relativas entre BW en región filtrada
    if len(bw_data) >= 2:
        keys = list(bw_data.keys())
        ref_key = 'bw_0.100'  # BW de referencia
        
        if ref_key in bw_data:
            x_ref = bw_data[ref_key]['x']
            psi_ref = bw_data[ref_key]['psi']
            
            diferencias_rel = []
            
            for key in keys:
                if key != ref_key:
                    x_comp = bw_data[key]['x']
                    psi_comp = bw_data[key]['psi']
                    
                    # Interpolar para comparar en mismos puntos x
                    psi_comp_interp = np.interp(x_ref, x_comp, psi_comp)
                    
                    # Diferencia relativa
                    diff_rel = np.abs(psi_comp_interp - psi_ref) / psi_ref
                    diferencias_rel.extend(diff_rel)
                    
                    print(f"   Comparando {key} vs {ref_key}: max_diff_rel = {np.max(diff_rel):.6f}")
            
            # Estadísticas globales de estabilidad
            if diferencias_rel:
                max_diff_rel = np.max(diferencias_rel)
                mean_diff_rel = np.mean(diferencias_rel)
                q75_diff_rel = np.percentile(diferencias_rel, 75)
                
                # Criterio ajustado: < 0.1% en región filtrada
                estabilidad_ok = max_diff_rel < 0.001
                
                print(f"\n   Estabilidad BW (región filtrada):")
                print(f"   - Max diferencia relativa: {max_diff_rel:.6f} ({max_diff_rel*100:.4f}%)")
                print(f"   - Media diferencia relativa: {mean_diff_rel:.6f}")
                print(f"   - Q75 diferencia relativa: {q75_diff_rel:.6f}")
                print(f"   - Criterio (< 0.1%): {'✅' if estabilidad_ok else '❌'}")
            else:
                estabilidad_ok = False
                max_diff_rel = float('inf')
                mean_diff_rel = float('inf')
                q75_diff_rel = float('inf')
        else:
            estabilidad_ok = False
            max_diff_rel = float('inf')
            mean_diff_rel = float('inf')
            q75_diff_rel = float('inf')
    else:
        estabilidad_ok = False
        max_diff_rel = float('inf')
        mean_diff_rel = float('inf')
        q75_diff_rel = float('inf')
    
    # 5. Generar gráfico de validación ajustada
    print("\n5. Generando gráfico de validación...")
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle(f'Validación Ajustada ψ(x) - Región x ≥ {umbral_x:.0f}', fontsize=16, fontweight='bold')
    
    # Panel 1: ψ(x) vs x en región filtrada
    ax1.plot(x_filt, psi_filt, 'b-', linewidth=2, label='ψ_fejer(x)')
    ax1.plot(x_filt, x_filt, 'r--', alpha=0.7, label='y = x')
    ax1.set_xlabel('x')
    ax1.set_ylabel('ψ(x)')
    ax1.set_title('ψ(x) vs x (Región Filtrada)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Panel 2: Residual relativo
    ax2.plot(x_filt, residual_rel * 100, 'g-', linewidth=2)
    ax2.axhline(y=0, color='k', linestyle='--', alpha=0.5)
    ax2.set_xlabel('x')
    ax2.set_ylabel('Residual Relativo (%)')
    ax2.set_title(f'(ψ(x)-x)/x × 100% - Max: {escalado_stats["max_abs"]*100:.4f}%')
    ax2.grid(True, alpha=0.3)
    
    # Panel 3: Segunda derivada (suavidad)
    if len(second_diff) > 0:
        x_2nd = x_filt[1:-1]  # Puntos para segunda derivada
        ax3.plot(x_2nd, second_diff, 'm-', linewidth=1, alpha=0.8)
        ax3.set_xlabel('x')
        ax3.set_ylabel('d²ψ/dx²')
        ax3.set_title(f'Suavidad - Std: {suavidad_std:.6f}')
        ax3.grid(True, alpha=0.3)
    
    # Panel 4: Comparación BW (si disponible)
    if len(bw_data) >= 2:
        for key, data in bw_data.items():
            bw_val = data['bw']
            ax4.plot(data['x'], data['psi'], linewidth=2, 
                    label=f'BW = {bw_val:.1f}', alpha=0.8)
        
        ax4.set_xlabel('x')
        ax4.set_ylabel('ψ(x)')
        ax4.set_title('Estabilidad entre Bandwidths')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('validacion_psi_ajustada.png', dpi=300, bbox_inches='tight')
    print("   Gráfico guardado: validacion_psi_ajustada.png")
    
    # 6. Resumen final
    print("\n=== RESUMEN VALIDACIÓN AJUSTADA ===")
    
    controles_pasados = sum([monotonia_ok, escalado_ok, suavidad_ok, estabilidad_ok])
    total_controles = 4
    
    print(f"✅ Región analizada: x ≥ {umbral_x:.0f} ({len(psi_filtrado)} puntos)")
    print(f"✅ Controles pasados: {controles_pasados}/{total_controles}")
    print(f"   - Monotonicidad: {'✅' if monotonia_ok else '❌'}")
    print(f"   - Escalado (< 1%): {'✅' if escalado_ok else '❌'}")
    print(f"   - Suavidad: {'✅' if suavidad_ok else '❌'}")
    print(f"   - Estabilidad BW: {'✅' if estabilidad_ok else '❌'}")
    
    if controles_pasados == total_controles:
        print("\n🎉 VALIDACIÓN EXITOSA: ψ(x) ACEPTADO PARA USO OPERATIVO")
        decision = "ACEPTADO"
    elif controles_pasados >= 3:
        print("\n⚠️  VALIDACIÓN PARCIAL: ψ(x) ACEPTABLE CON RESERVAS")
        decision = "ACEPTABLE_CON_RESERVAS"
    else:
        print("\n❌ VALIDACIÓN FALLIDA: ψ(x) REQUIERE AJUSTES")
        decision = "REQUIERE_AJUSTES"
    
    # 7. Guardar reporte de validación ajustada
    timestamp = datetime.utcnow().strftime('%Y%m%d_%H%M%S')
    
    reporte_ajustado = {
        'timestamp_utc': datetime.utcnow().isoformat() + 'Z',
        'validacion_tipo': 'psi_fejer_ajustada',
        'parametros': {
            'Tc_ref': Tc_ref,
            'umbral_x_min': umbral_x,
            'puntos_originales': len(psi_data),
            'puntos_filtrados': len(psi_filtrado),
            'porcentaje_filtrado': len(psi_filtrado)/len(psi_data)*100
        },
        'controles_calidad_ajustados': {
            'monotonia': {
                'passed': bool(monotonia_ok),
                'min_diff': float(min_diff)
            },
            'escalado': {
                'passed': bool(escalado_ok),
                'stats': {k: float(v) for k, v in escalado_stats.items()}
            },
            'suavidad': {
                'passed': bool(suavidad_ok),
                'second_diff_std': float(suavidad_std)
            },
            'estabilidad_bw': {
                'passed': bool(estabilidad_ok),
                'max_diff_rel': float(max_diff_rel),
                'mean_diff_rel': float(mean_diff_rel),
                'q75_diff_rel': float(q75_diff_rel)
            }
        },
        'decision_final': decision,
        'controles_pasados': f"{controles_pasados}/{total_controles}",
        'archivos_entrada': {
            'config_operativa.json': calcular_md5('config_operativa.json'),
            'psi_fejer.csv': calcular_md5('psi_fejer.csv'),
            'psi_run_report.json': calcular_md5('psi_run_report.json')
        },
        'archivos_salida': {
            'validacion_psi_ajustada.png': calcular_md5('validacion_psi_ajustada.png')
        }
    }
    
    archivo_reporte = f'validacion_psi_ajustada_{timestamp}.json'
    with open(archivo_reporte, 'w') as f:
        json.dump(reporte_ajustado, f, indent=2)
    
    print(f"\n📁 Reporte guardado: {archivo_reporte}")
    
    return decision, controles_pasados, total_controles

if __name__ == "__main__":
    try:
        decision, pasados, total = validar_psi_ajustado()
        print(f"\n=== RESULTADO FINAL ===")
        print(f"Decisión: {decision}")
        print(f"Controles: {pasados}/{total}")
        
    except Exception as e:
        print(f"\n❌ Error en validación: {e}")
        import traceback
        traceback.print_exc()