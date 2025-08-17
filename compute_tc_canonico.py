import hashlib
import json
import os
import time
import pandas as pd

# Archivos de entrada (adaptados a rutas Windows)
IN_FILES = [
    "calibracion_fina_resultados.csv",
    "sweep_results.csv",
    "puntos_transicion_riemann_siegel.csv",
    "resultados_barrido_extendido_20250815_223454.csv"
]

def md5(path):
    """Calcula hash MD5 de un archivo"""
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1<<20), b""):
            h.update(chunk)
    return h.hexdigest()

def first_existing(paths):
    """Retorna solo los archivos que existen"""
    return [p for p in paths if os.path.exists(p)]

def pick_tc_column(df):
    """Busca columnas Tc en orden de prioridad"""
    for c in ["Tc_model", "Tc", "Tc_ref_sugerido", "tc_estimate", "Tc_estimado"]:
        if c in df.columns:
            return c
    return None

def main():
    print("=== CÁLCULO DE Tc CANÓNICO GLOBAL ===")
    print(f"Directorio de trabajo: {os.getcwd()}")
    
    # Buscar archivos existentes
    sources = first_existing(IN_FILES)
    print(f"\nArchivos encontrados: {len(sources)}")
    for s in sources:
        print(f"  ✅ {s}")
    
    if not sources:
        print("❌ No se encontraron archivos de entrada")
        return
    
    frames = []
    tc_cols = []
    
    # Procesar cada archivo
    for p in sources:
        print(f"\n📊 Procesando: {p}")
        try:
            # Intentar diferentes separadores
            df = None
            for sep in [",", ";", "\t"]:
                try:
                    df = pd.read_csv(p, sep=sep)
                    if len(df.columns) > 1:  # Verificar que se separó correctamente
                        break
                except Exception:
                    continue
            
            if df is None or df.empty:
                print(f"  ❌ No se pudo leer {p}")
                continue
                
            print(f"  📋 Columnas disponibles: {list(df.columns)[:10]}...")
            
            # Buscar columna Tc
            tc_col = pick_tc_column(df)
            if tc_col is None:
                print(f"  ⚠️  No se encontró columna Tc en {p}")
                continue
                
            print(f"  ✅ Columna Tc encontrada: {tc_col}")
            
            # Extraer datos válidos
            sub = df[[tc_col]].copy()
            sub = sub.rename(columns={tc_col: "Tc_used"})
            sub["source"] = os.path.basename(p)
            
            # Filtrar valores válidos
            initial_count = len(sub)
            sub = sub[pd.to_numeric(sub["Tc_used"], errors="coerce").notna()]
            sub["Tc_used"] = sub["Tc_used"].astype(float)
            sub = sub[(sub["Tc_used"] > 0) & sub["Tc_used"].replace([float("inf")], pd.NA).notna()]
            
            print(f"  📈 Valores válidos: {len(sub)}/{initial_count}")
            
            if not sub.empty:
                frames.append(sub)
                tc_cols.append((os.path.basename(p), tc_col))
                
        except Exception as e:
            print(f"  ❌ Error procesando {p}: {e}")
            continue
    
    if not frames:
        print("\n❌ No se encontraron columnas Tc válidas en ninguna fuente")
        return
    
    # Combinar todos los datos
    print(f"\n🔄 Combinando datos de {len(frames)} fuentes...")
    all_tc = pd.concat(frames, ignore_index=True)
    
    print(f"📊 Total de valores Tc: {len(all_tc)}")
    print(f"📊 Rango: {all_tc['Tc_used'].min():.6f} - {all_tc['Tc_used'].max():.6f}")
    
    # Calcular estadísticas
    Tc_ref = float(all_tc["Tc_used"].median())
    stats = {
        "n_samples": int(all_tc.shape[0]),
        "mean": float(all_tc["Tc_used"].mean()),
        "std": float(all_tc["Tc_used"].std(ddof=1)) if all_tc.shape[0] > 1 else 0.0,
        "q1": float(all_tc["Tc_used"].quantile(0.25)),
        "q3": float(all_tc["Tc_used"].quantile(0.75)),
        "min": float(all_tc["Tc_used"].min()),
        "max": float(all_tc["Tc_used"].max())
    }
    stats["iqr"] = stats["q3"] - stats["q1"]
    
    print(f"\n📈 ESTADÍSTICAS:")
    print(f"  Tc_ref (mediana): {Tc_ref:.8f}")
    print(f"  Media: {stats['mean']:.8f}")
    print(f"  Std: {stats['std']:.8f}")
    print(f"  IQR: {stats['iqr']:.8f}")
    print(f"  Muestras: {stats['n_samples']}")
    
    # Generar timestamp
    ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    
    # Crear CSV de salida
    out_csv = "Tc_canonico_global.csv"
    pd.DataFrame([{
        "Tc_ref": Tc_ref,
        "n_samples": stats["n_samples"],
        "tc_column_used": ",".join(sorted(set(c for _, c in tc_cols))),
        "timestamp_utc": ts,
    }]).to_csv(out_csv, index=False)
    
    # Crear reporte JSON
    report = {
        "timestamp_utc": ts,
        "inputs": [
            {
                "path": p,
                "exists": os.path.exists(p),
                "md5": md5(p) if os.path.exists(p) else None
            }
            for p in IN_FILES
        ],
        "tc_columns_detected": [{"file": f, "tc_column": c} for f, c in tc_cols],
        "stats": {"Tc_ref_median": Tc_ref, **stats},
        "records_example": all_tc.head(5).to_dict(orient="records"),
        "output_csv": os.path.basename(out_csv),
        "validation": {
            "n_samples_positive": stats["n_samples"] > 0,
            "tc_ref_finite_positive": Tc_ref > 0 and not pd.isna(Tc_ref),
            "iqr_reasonable": stats["iqr"] >= 0
        }
    }
    
    out_json = "Tc_canonico_global_report.json"
    with open(out_json, "w") as f:
        json.dump(report, f, indent=2)
    
    # Crear provenance
    provenance = {
        "timestamp_utc": ts,
        "operation": "compute_tc_canonico",
        "inputs_md5": {p: md5(p) for p in sources},
        "outputs_md5": {
            out_csv: md5(out_csv),
            out_json: md5(out_json)
        },
        "tc_ref_computed": Tc_ref,
        "validation_passed": all(report["validation"].values())
    }
    
    with open("provenance_Tc.json", "w") as f:
        json.dump(provenance, f, indent=2)
    
    print(f"\n✅ COMPLETADO:")
    print(f"  📄 {out_csv}")
    print(f"  📄 {out_json}")
    print(f"  📄 provenance_Tc.json")
    
    # Validación final
    validation = report["validation"]
    if all(validation.values()):
        print(f"\n✅ VALIDACIÓN: Todos los criterios cumplidos")
    else:
        print(f"\n⚠️  VALIDACIÓN: Algunos criterios fallaron: {validation}")
    
    return Tc_ref, stats

if __name__ == "__main__":
    main()