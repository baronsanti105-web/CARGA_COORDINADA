# -*- coding: utf-8 -*-
"""
SCRIPT AUTOMATIZADO DE ANÁLISIS DE SENSIBILIDAD (5 ESCENARIOS DE SOC)
Compara:
  1. Caso Base Imprudente (sin optimizar)
  2. Modelo Exacto MILP (GAMSPy + HiGHS)
  3. Metaheurística Variable Neighborhood Search (VNS puro en Python)
"""

import time
import csv
from pathlib import Path

from carga_ev_gamspy import VEHICLES, ETA, simular_imprudente, resolver_gamspy
from carga_ev_vns import resolver_vns

NUM_CHARGERS = 1
P_NORMAL = 485.0
P_STRICT = 450.0
T_LIM = 105.0

ESCENARIOS = [
    ("E1: Demanda Baja", [65.0, 58.0, 75.0, 60.0, 80.0, 72.0, 55.0, 50.0]),
    ("E2: Caso Base", [34.0, 23.0, 56.0, 34.0, 67.0, 54.0, 32.0, 12.0]),
    ("E3: Demanda Media-Alta", [25.0, 20.0, 35.0, 22.0, 45.0, 38.0, 25.0, 20.0]),
    ("E4: Demanda Alta", [15.0, 10.0, 20.0, 12.0, 25.0, 18.0, 12.0, 10.0]),
    ("E5: Estrés Extremo (5%)", [5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0]),
]


def ejecutar_sensibilidad():
    resultados = []

    print("=" * 95)
    print("ANÁLISIS DE SENSIBILIDAD: IMPRUDENTE vs GAMSPy (MILP) vs VNS (1 CARGADOR)")
    print("=" * 95)

    for nombre, socs in ESCENARIOS:
        e_req_total = sum(max(0.0, (100.0 - s) / 100.0 * v[1]) for v, s in zip(VEHICLES, socs))
        print(f"\n>>> Ejecutando {nombre} | Energía requerida: {e_req_total:.2f} kWh | SOCs: {socs}")

        # 1. Imprudente rápida
        imp = simular_imprudente(socs, "rapida", P_NORMAL, P_STRICT)

        # 2. Exacto GAMSPy + HiGHS
        t0_milp = time.perf_counter()
        res_milp = resolver_gamspy(socs, NUM_CHARGERS, P_NORMAL, P_STRICT, T_LIM)
        t_milp = time.perf_counter() - t0_milp

        # 3. Metaheurística VNS
        res_vns = resolver_vns(socs, NUM_CHARGERS, P_NORMAL, P_STRICT, T_LIM, max_iter=180)
        t_vns = res_vns["solve_time"]

        gap_pct = ((res_vns["obj_opt"] - res_milp["obj_opt"]) / res_milp["obj_opt"]) * 100.0

        fila = {
            "escenario": nombre,
            "energia_kwh": round(e_req_total, 2),
            "imp_pico_kw": round(imp["pico"], 1),
            "imp_exceso_kw": round(imp["exceso"], 1),
            "imp_tmax_c": round(imp["tmax"], 2),
            "imp_obj": round(imp["obj"], 2),
            "milp_costo_cop": round(res_milp["cost_ev"], 0),
            "milp_pico_kw": round(res_milp["peak_opt"], 1),
            "milp_tmax_c": round(res_milp["tmax_opt"], 2),
            "milp_obj": round(res_milp["obj_opt"], 2),
            "milp_tiempo_s": round(t_milp, 3),
            "vns_costo_cop": round(res_vns["cost_ev"], 0),
            "vns_pico_kw": round(res_vns["peak_opt"], 1),
            "vns_tmax_c": round(res_vns["tmax_opt"], 2),
            "vns_obj": round(res_vns["obj_opt"], 2),
            "vns_tiempo_s": round(t_vns, 3),
            "gap_vns_vs_milp_pct": round(gap_pct, 2),
        }
        resultados.append(fila)

        print(
            f"    Imprudente -> Pico: {fila['imp_pico_kw']} kW (Exceso {fila['imp_exceso_kw']} kW) | "
            f"Tmax: {fila['imp_tmax_c']} °C | Z: {fila['imp_obj']:,.2f}"
        )
        print(
            f"    GAMSPy     -> Costo: {fila['milp_costo_cop']:,.0f} COP | Pico: {fila['milp_pico_kw']} kW | "
            f"Tmax: {fila['milp_tmax_c']} °C | Z: {fila['milp_obj']:,.2f} ({fila['milp_tiempo_s']} s)"
        )
        print(
            f"    VNS        -> Costo: {fila['vns_costo_cop']:,.0f} COP | Pico: {fila['vns_pico_kw']} kW | "
            f"Tmax: {fila['vns_tmax_c']} °C | Z: {fila['vns_obj']:,.2f} ({fila['vns_tiempo_s']} s) | "
            f"Gap: {fila['gap_vns_vs_milp_pct']:.2f} %"
        )

    # Exportar CSV consolidado
    out_csv = Path(__file__).resolve().parent / "resultados_sensibilidad.csv"
    with out_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(resultados[0].keys()))
        writer.writeheader()
        writer.writerows(resultados)

    print(f"\n[OK] Tabla guardada en: {out_csv}")

    # Imprimir filas listas para copiar en LaTeX Beamer
    print("\n--- FILAS LISTAS PARA TABLA LATEX BEAMER ---")
    for r in resultados:
        print(
            f"{r['escenario']} & {r['energia_kwh']:.1f} & "
            f"{r['imp_pico_kw']:.1f} & "
            f"{r['milp_obj']:,.1f} ({r['milp_tiempo_s']:.2f}s) & "
            f"{r['vns_obj']:,.1f} ({r['vns_tiempo_s']:.2f}s) & "
            f"{r['gap_vns_vs_milp_pct']:.2f}\\% \\\\"
        )


if __name__ == "__main__":
    ejecutar_sensibilidad()