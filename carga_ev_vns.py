# -*- coding: utf-8 -*-
"""
INTERFAZ GRÁFICA TKINTER + MATPLOTLIB CON METAHEURÍSTICA VNS (SIN GAMS)
===============================================================================
Mismo modelo matemático, restricciones de Williams y dinámica térmica:
- 1 solo cargador secuencial (un vehículo a la vez, sin preempción)
- 156 franjas de 5 minutos (08:00 a 21:00)
- Tesla Model 3: 60.5 kWh | Lenta: 11 kW | Rápida: 170 kW
- BYD Qin Plus EV: 57.6 kWh | Lenta: 7 kW | Rápida: 70 kW
- Transformador 500 kVA en Tunja (factor altitud 0.97 -> 485 kW normal / 450 kW rápida)
- Dinámica térmica del transformador con linealización por secantes y Tlím = 105 °C
- Resuelto con Variable Neighborhood Search (VNS) puro en Python (sin GAMS/GAMSPy)
"""

import math
import csv
import time
import random
import threading
from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox

try:
    import matplotlib
    matplotlib.use("TkAgg")
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    HAS_MPL = True
except Exception:
    HAS_MPL = False


# ==============================================================================
# PARÁMETROS DEL MODELO FÍSICO Y ECONÓMICO (IDÉNTICOS AL MODELO MILP)
# ==============================================================================
SLOT_MIN = 5
START_MIN = 8 * 60
END_MIN = 21 * 60
NSLOTS = (END_MIN - START_MIN) // SLOT_MIN  # 156 franjas de 5 min
DT = SLOT_MIN / 60.0
ALPHA = math.exp(-DT / 2.5)
G = 75.0 / 485.0**2
AMBIENTE = 14.0
T0 = 45.0
TLIM = 105.0
LAMBDA = 20.0
P_NORMAL = 485.0  # 500 kVA * 0.97 (factor de corrección por altitud en Tunja)
P_STRICT = 450.0  # Límite estricto activo cuando hay carga rápida DC
ETA = 0.90

BASE = [
    150, 140, 135, 130, 130, 135,
    160, 200, 250, 280, 300, 320,
    340, 350, 330, 310, 300, 320,
    360, 380, 350, 280, 220, 180,
]

TARIFA = (
    [550] * 8
    + [750] * 10
    + [1000] * 4
    + [650] * 2
)

VEHICLES = [
    # id, cap_kwh, default_soc, arrival_min, departure_min, p_slow, p_fast
    ("Tesla 1", 60.5, 34.0, 8 * 60, 18 * 60, 11.0, 170.0),
    ("Tesla 2", 60.5, 23.0, 8 * 60 + 30, 19 * 60, 11.0, 170.0),
    ("Tesla 3", 60.5, 56.0, 9 * 60, 20 * 60, 11.0, 170.0),
    ("Tesla 4", 60.5, 34.0, 10 * 60, 21 * 60, 11.0, 170.0),
    ("BYD 1", 57.6, 67.0, 8 * 60, 17 * 60, 7.0, 70.0),
    ("BYD 2", 57.6, 54.0, 9 * 60, 18 * 60, 7.0, 70.0),
    ("BYD 3", 57.6, 32.0, 10 * 60, 20 * 60, 7.0, 70.0),
    ("BYD 4", 57.6, 12.0, 11 * 60, 21 * 60, 7.0, 70.0),
]

KNOTS = list(range(125, 601, 25))
NSEG = len(KNOTS) - 1

BASE_SLOT = [BASE[(START_MIN + k * SLOT_MIN) // 60] for k in range(NSLOTS)]
TARIFA_SLOT = [TARIFA[(START_MIN + k * SLOT_MIN) // 60] for k in range(NSLOTS)]


def fmt_min(total_min):
    h = int(total_min) // 60
    m = int(total_min) % 60
    return f"{h:02d}:{m:02d}"


def slot_label(idx):
    return fmt_min(START_MIN + idx * SLOT_MIN)


def tramos(p):
    idx_seg = min(max(int((p - KNOTS[0]) / 25.0), 0), NSEG - 1)
    a = float(KNOTS[idx_seg])
    b = float(KNOTS[idx_seg + 1])
    return (a + b) * p - a * b


# ==============================================================================
# SIMULACIÓN DE ESCENARIOS IMPRUDENTES (SIN OPTIMIZACIÓN) PARA COMPARAR
# ==============================================================================
def simular_imprudente(socs, modo, p_normal, p_strict):
    """Simula carga inmediata al llegar sin respetar el cargador único ni la red."""
    pev = [0.0] * NSLOTS
    fast_flag = [False] * NSLOTS

    for v, soc in zip(VEHICLES, socs):
        e_req = max(0.0, (100.0 - soc) / 100.0 * v[1])
        if e_req <= 1e-9:
            continue
        p_nom = v[6] if modo == "rapida" else v[5]
        cap_slot = p_nom * DT * ETA
        k_lo = max(0, math.ceil((v[3] - START_MIN) / SLOT_MIN))
        k_hi = min(NSLOTS - 1, int((v[4] - START_MIN) // SLOT_MIN) - 1)
        e_rem = e_req
        for k in range(k_lo, k_hi + 1):
            if e_rem <= 1e-9:
                break
            e_ent = min(cap_slot, e_rem)
            pev[k] += e_ent / (DT * ETA)
            e_rem -= e_ent
            if modo == "rapida":
                fast_flag[k] = True

    p_total = [BASE_SLOT[k] + pev[k] for k in range(NSLOTS)]
    limites = [p_strict if fast_flag[k] else p_normal for k in range(NSLOTS)]
    exceso = max(0.0, max(p_total[k] - limites[k] for k in range(NSLOTS)))

    t = [T0]
    for k in range(NSLOTS):
        q_k = tramos(p_total[k])
        t.append(ALPHA * t[-1] + (1 - ALPHA) * (AMBIENTE + G * q_k))

    costo = sum(TARIFA_SLOT[k] * pev[k] * DT for k in range(NSLOTS))
    integral = DT * sum(t[1:NSLOTS]) + DT / 2.0 * (t[0] + t[NSLOTS])
    obj = costo + LAMBDA * integral + exceso * 150.0

    return {
        "pev": pev,
        "p_total": p_total,
        "t": t[:-1],
        "costo": costo,
        "pico": max(p_total),
        "exceso": exceso,
        "tmax": max(t),
        "obj": obj,
    }


# ==============================================================================
# EVALUACIÓN EXACTA DEL MODELO Y METAHEURÍSTICA VNS (VARIABLE NEIGHBORHOOD SEARCH)
# ==============================================================================
def duracion_slots(idx, modo, ene_vals):
    e_req = ene_vals[idx]
    if e_req <= 1e-9:
        return 0
    v = VEHICLES[idx]
    p_nom = v[5] if modo == "lenta" else v[6]
    cap_slot = p_nom * DT * ETA
    return math.ceil((e_req - 1e-9) / cap_slot)


def evaluar_plan(plan, ene_vals, num_chargers, p_normal, p_strict, t_lim):
    """
    Evalúa un plan = {idx: (modo, k0)} verificando todas las restricciones:
    - Ventanas horarias de llegada/salida [k_lo, k_hi]
    - Capacidad del cargador (sum w_{i,k,d} <= num_chargers)
    - Límite dinámico de potencia por implicación de Williams (485 / 450 kW)
    - Temperatura máxima del transformador T_k <= t_lim (105 °C)
    Devuelve (fitness_penalizado, factible, metricas_dict).
    """
    ocupados = [0] * NSLOTS
    pev = [0.0] * NSLOTS
    fast_slot = [False] * NSLOTS
    penalizacion = 0.0

    for idx, e_req in enumerate(ene_vals):
        if e_req <= 1e-9:
            continue
        if idx not in plan:
            penalizacion += 1e7
            continue

        modo, k0 = plan[idx]
        v = VEHICLES[idx]
        k_lo = max(0, math.ceil((v[3] - START_MIN) / SLOT_MIN))
        k_hi = min(NSLOTS - 1, int((v[4] - START_MIN) // SLOT_MIN) - 1)
        p_nom = v[5] if modo == "lenta" else v[6]
        cap_slot = p_nom * DT * ETA
        L = math.ceil((e_req - 1e-9) / cap_slot)

        if k0 < k_lo or k0 + L - 1 > k_hi:
            fuera = max(0, k_lo - k0) + max(0, (k0 + L - 1) - k_hi)
            penalizacion += 5e6 * (1 + fuera)
            continue

        parcial = abs(L * cap_slot - e_req) > 1e-9
        for j in range(L):
            k = k0 + j
            e_slot = (e_req - (L - 1) * cap_slot) if (j == L - 1 and parcial) else cap_slot
            pev[k] += e_slot / (DT * ETA)
            ocupados[k] += 1
            if modo == "rapida":
                fast_slot[k] = True

    exceso_cargador = sum(max(0, ocupados[k] - num_chargers) for k in range(NSLOTS))
    if exceso_cargador > 0:
        penalizacion += 2e6 * exceso_cargador

    p_total = [BASE_SLOT[k] + pev[k] for k in range(NSLOTS)]
    limite = [p_strict if fast_slot[k] else p_normal for k in range(NSLOTS)]

    exceso_pot_sum = 0.0
    exceso_pot_max = 0.0
    for k in range(NSLOTS):
        diff = p_total[k] - limite[k]
        if diff > 1e-6:
            exceso_pot_sum += diff
            if diff > exceso_pot_max:
                exceso_pot_max = diff

    if exceso_pot_sum > 0.0:
        penalizacion += 5e4 * exceso_pot_sum

    t = [T0]
    for k in range(NSLOTS):
        q_k = tramos(p_total[k])
        t.append(ALPHA * t[-1] + (1 - ALPHA) * (AMBIENTE + G * q_k))

    tmax = max(t)
    if tmax > t_lim + 1e-6:
        penalizacion += 1e6 * (tmax - t_lim)

    costo = sum(TARIFA_SLOT[k] * pev[k] * DT for k in range(NSLOTS))
    integral = DT * sum(t[1:NSLOTS]) + DT / 2.0 * (t[0] + t[NSLOTS])
    obj_real = costo + LAMBDA * integral
    factible = (penalizacion == 0.0)

    return obj_real + penalizacion, factible, {
        "pev": pev,
        "p_total": p_total,
        "limite": limite,
        "t": t,
        "costo": costo,
        "pico": max(p_total),
        "exceso": exceso_pot_max,
        "tmax": tmax,
        "obj_real": obj_real,
    }


def construir_solucion_voraz(orden, modos_pref, ene_vals, num_chargers, p_normal, p_strict, t_lim):
    """Decodificador constructivo que asigna vehículos respetando el cargador y la red."""
    ocupados = [0] * NSLOTS
    pot_ev = [0.0] * NSLOTS
    fast_cnt = [0] * NSLOTS
    plan = {}

    for idx in orden:
        e_req = ene_vals[idx]
        if e_req <= 1e-9:
            continue
        v = VEHICLES[idx]
        k_lo = max(0, math.ceil((v[3] - START_MIN) / SLOT_MIN))
        k_hi = min(NSLOTS - 1, int((v[4] - START_MIN) // SLOT_MIN) - 1)
        m_pref = modos_pref[idx]
        modos_intento = [m_pref, "lenta" if m_pref == "rapida" else "rapida"]
        asignado = False

        for modo in modos_intento:
            p_nom = v[5] if modo == "lenta" else v[6]
            cap_slot = p_nom * DT * ETA
            L = math.ceil((e_req - 1e-9) / cap_slot)
            if L <= 0 or k_lo + L - 1 > k_hi:
                continue

            candidatos = sorted(
                range(k_lo, k_hi - L + 2),
                key=lambda k0: (
                    sum(TARIFA_SLOT[k] for k in range(k0, k0 + L)),
                    sum(BASE_SLOT[k] for k in range(k0, k0 + L)),
                )
            )
            for k0 in candidatos:
                if any(ocupados[k] >= num_chargers for k in range(k0, k0 + L)):
                    continue
                valido = True
                for k in range(k0, k0 + L):
                    hay_rapida = (modo == "rapida") or (fast_cnt[k] > 0)
                    p_lim = p_strict if hay_rapida else p_normal
                    if BASE_SLOT[k] + pot_ev[k] + p_nom > p_lim + 1e-6:
                        valido = False
                        break
                if not valido:
                    continue

                for k in range(k0, k0 + L):
                    ocupados[k] += 1
                    pot_ev[k] += p_nom
                    if modo == "rapida":
                        fast_cnt[k] += 1
                plan[idx] = (modo, k0)
                asignado = True
                break
            if asignado:
                break

        # Respaldo si el vehículo quedó sin asignar para que VNS pueda repararlo
        if not asignado:
            modo = modos_pref[idx]
            L = duracion_slots(idx, modo, ene_vals)
            k0 = max(k_lo, min(k_hi - L + 1, k_lo))
            plan[idx] = (modo, k0)

    return plan


def busqueda_local_vns(plan, fit_actual, activos, ene_vals, num_chargers, p_normal, p_strict, t_lim):
    """
    Búsqueda Local (VND / First-Improvement) sobre dos estructuras de vecindario:
    1) Desplazamiento de franja de inicio k0 dentro de la ventana [k_lo, k_hi - L + 1]
    2) Cambio de modo de carga (lenta <-> rapida) con ajuste óptimo de k0
    """
    mejor_plan = dict(plan)
    mejor_fit = fit_actual
    mejoro = True

    while mejoro:
        mejoro = False
        orden_local = list(activos)
        random.shuffle(orden_local)

        for idx in orden_local:
            v = VEHICLES[idx]
            k_lo = max(0, math.ceil((v[3] - START_MIN) / SLOT_MIN))
            k_hi = min(NSLOTS - 1, int((v[4] - START_MIN) // SLOT_MIN) - 1)
            modo_cur, k0_cur = mejor_plan[idx]

            # Vecindario local A: probar otras franjas de inicio en el mismo modo
            L_cur = duracion_slots(idx, modo_cur, ene_vals)
            max_k0 = k_hi - L_cur + 1
            if max_k0 >= k_lo:
                candidatos_k0 = list(range(k_lo, max_k0 + 1))
                # Evaluar primero los más cercanos y los de menor tarifa
                candidatos_k0.sort(key=lambda k0: (abs(k0 - k0_cur) > 6, TARIFA_SLOT[k0]))
                for k0_new in candidatos_k0[:35]:
                    if k0_new == k0_cur:
                        continue
                    cand = dict(mejor_plan)
                    cand[idx] = (modo_cur, k0_new)
                    fit_c, _, _ = evaluar_plan(cand, ene_vals, num_chargers, p_normal, p_strict, t_lim)
                    if fit_c < mejor_fit - 1e-6:
                        mejor_plan = cand
                        mejor_fit = fit_c
                        mejoro = True
                        break
            if mejoro:
                break

            # Vecindario local B: cambiar modo (lenta <-> rapida) y buscar mejor k0
            modo_alt = "lenta" if modo_cur == "rapida" else "rapida"
            L_alt = duracion_slots(idx, modo_alt, ene_vals)
            max_k0_alt = k_hi - L_alt + 1
            if max_k0_alt >= k_lo:
                candidatos_alt = sorted(
                    range(k_lo, max_k0_alt + 1),
                    key=lambda k0: sum(TARIFA_SLOT[k] for k in range(k0, k0 + L_alt))
                )
                for k0_new in candidatos_alt[:25]:
                    cand = dict(mejor_plan)
                    cand[idx] = (modo_alt, k0_new)
                    fit_c, _, _ = evaluar_plan(cand, ene_vals, num_chargers, p_normal, p_strict, t_lim)
                    if fit_c < mejor_fit - 1e-6:
                        mejor_plan = cand
                        mejor_fit = fit_c
                        mejoro = True
                        break
            if mejoro:
                break

    return mejor_plan, mejor_fit


def agitar_vecindario(plan, k_vec, activos, ene_vals, num_chargers, p_normal, p_strict, t_lim):
    """
    Operador Shaking para k = 1..4 en Variable Neighborhood Search (VNS):
    - k = 1: Perturbación de inicio k0 de 1 vehículo activo
    - k = 2: Cambio de modo (lenta <-> rapida) de 1 vehículo y reubicación aleatoria válida
    - k = 3: Intercambio de turnos (Swap) entre 2 vehículos activos en la línea de tiempo
    - k = 4: Reconstrucción parcial aleatoria de orden y modos de la flota
    """
    cand = dict(plan)
    if not activos:
        return cand

    if k_vec == 1:
        idx = random.choice(activos)
        v = VEHICLES[idx]
        modo, k0 = cand[idx]
        L = duracion_slots(idx, modo, ene_vals)
        k_lo = max(0, math.ceil((v[3] - START_MIN) / SLOT_MIN))
        k_hi = min(NSLOTS - 1, int((v[4] - START_MIN) // SLOT_MIN) - 1)
        if k_hi - L + 1 >= k_lo:
            cand[idx] = (modo, random.randint(k_lo, k_hi - L + 1))

    elif k_vec == 2:
        idx = random.choice(activos)
        v = VEHICLES[idx]
        modo_cur, _ = cand[idx]
        modo_new = "lenta" if modo_cur == "rapida" else "rapida"
        L = duracion_slots(idx, modo_new, ene_vals)
        k_lo = max(0, math.ceil((v[3] - START_MIN) / SLOT_MIN))
        k_hi = min(NSLOTS - 1, int((v[4] - START_MIN) // SLOT_MIN) - 1)
        if k_hi - L + 1 >= k_lo:
            cand[idx] = (modo_new, random.randint(k_lo, k_hi - L + 1))

    elif k_vec == 3 and len(activos) >= 2:
        i1, i2 = random.sample(activos, 2)
        m1, k1 = cand[i1]
        m2, k2 = cand[i2]
        L1 = duracion_slots(i1, m1, ene_vals)
        L2 = duracion_slots(i2, m2, ene_vals)
        v1, v2 = VEHICLES[i1], VEHICLES[i2]
        lo1, hi1 = max(0, math.ceil((v1[3] - START_MIN) / SLOT_MIN)), min(NSLOTS - 1, int((v1[4] - START_MIN) // SLOT_MIN) - 1)
        lo2, hi2 = max(0, math.ceil((v2[3] - START_MIN) / SLOT_MIN)), min(NSLOTS - 1, int((v2[4] - START_MIN) // SLOT_MIN) - 1)
        new_k1 = min(max(k2, lo1), max(lo1, hi1 - L1 + 1))
        new_k2 = min(max(k1, lo2), max(lo2, hi2 - L2 + 1))
        cand[i1] = (m1, new_k1)
        cand[i2] = (m2, new_k2)

    else:
        orden = list(activos)
        random.shuffle(orden)
        modos_pref = {
            idx: (cand[idx][0] if random.random() < 0.7 else ("lenta" if cand[idx][0] == "rapida" else "rapida"))
            for idx in activos
        }
        cand = construir_solucion_voraz(orden, modos_pref, ene_vals, num_chargers, p_normal, p_strict, t_lim)

    return cand


def resolver_vns(socs, num_chargers=1, p_normal=485.0, p_strict=450.0, t_lim=105.0, max_iter=140):
    """Resuelve el problema de optimización de carga mediante VNS puro (sin GAMS)."""
    t_inicio_cpu = time.perf_counter()
    random.seed(42)

    ene_vals = [
        max(0.0, (100.0 - socs[idx]) / 100.0 * v[1])
        for idx, v in enumerate(VEHICLES)
    ]
    activos = [idx for idx, e in enumerate(ene_vals) if e > 1e-9]

    # Solución inicial constructiva (priorizando ventanas más estrechas y modo rápido)
    orden_ini = sorted(
        activos,
        key=lambda idx: (VEHICLES[idx][4] - VEHICLES[idx][3], VEHICLES[idx][4], -ene_vals[idx])
    )
    modos_ini = {idx: "rapida" for idx in activos}
    x_best = construir_solucion_voraz(orden_ini, modos_ini, ene_vals, num_chargers, p_normal, p_strict, t_lim)
    f_best, fact_best, met_best = evaluar_plan(x_best, ene_vals, num_chargers, p_normal, p_strict, t_lim)
    x_best, f_best = busqueda_local_vns(x_best, f_best, activos, ene_vals, num_chargers, p_normal, p_strict, t_lim)
    f_best, fact_best, met_best = evaluar_plan(x_best, ene_vals, num_chargers, p_normal, p_strict, t_lim)

    # Bucle principal Variable Neighborhood Search (k = 1 .. k_max)
    k_max = 4
    it = 0
    while it < max_iter and activos:
        k = 1
        while k <= k_max and it < max_iter:
            it += 1
            x_shake = agitar_vecindario(x_best, k, activos, ene_vals, num_chargers, p_normal, p_strict, t_lim)
            f_shake, _, _ = evaluar_plan(x_shake, ene_vals, num_chargers, p_normal, p_strict, t_lim)
            x_loc, f_loc = busqueda_local_vns(x_shake, f_shake, activos, ene_vals, num_chargers, p_normal, p_strict, t_lim)

            if f_loc < f_best - 1e-6:
                x_best = x_loc
                f_best = f_loc
                k = 1  # Reinicia al vecindario más cercano al mejorar
            else:
                k += 1

    f_best, fact_best, met_best = evaluar_plan(x_best, ene_vals, num_chargers, p_normal, p_strict, t_lim)
    tiempo_seg = time.perf_counter() - t_inicio_cpu

    if not fact_best:
        raise RuntimeError(
            "VNS no encontró una solución 100 % factible dentro de los límites actuales.\n"
            "Verifica que la potencia rápida (170 kW Tesla / 70 kW BYD) + carga base "
            "no supere el límite de nodo rápida o aumenta los cargadores."
        )

    # Construir reportes y series temporales para la interfaz y los CSV
    activos_por_slot = [0] * NSLOTS
    veh_por_slot = [[] for _ in range(NSLOTS)]
    sesiones = []
    schedule_lines = []

    for idx, (v, soc) in enumerate(zip(VEHICLES, socs)):
        vid = v[0]
        e_i = ene_vals[idx]
        if e_i <= 1e-9 or idx not in x_best:
            sesiones.append({
                "vehiculo": vid, "modo": "-", "inicio": "-", "fin": "-",
                "duracion_min": 0.0, "energia_kwh": 0.0, "soc_final": soc,
                "estado": "No requiere carga",
            })
            schedule_lines.append((vid, soc, "—", "No requiere carga"))
            continue

        modo, k0 = x_best[idx]
        p_nom = v[5] if modo == "lenta" else v[6]
        cap_slot = p_nom * DT * ETA
        L = math.ceil((e_i - 1e-9) / cap_slot)
        parcial = abs(L * cap_slot - e_i) > 1e-9
        e_entregada = 0.0

        for j in range(L):
            k = k0 + j
            e_slot = (e_i - (L - 1) * cap_slot) if (j == L - 1 and parcial) else cap_slot
            activos_por_slot[k] += 1
            veh_por_slot[k].append(vid)
            e_entregada += e_slot

        t_ini = fmt_min(START_MIN + k0 * SLOT_MIN)
        t_fin = fmt_min(START_MIN + (k0 + L) * SLOT_MIN)
        soc_final = soc + 100.0 * e_entregada / v[1]

        sesiones.append({
            "vehiculo": vid, "modo": modo, "inicio": t_ini, "fin": t_fin,
            "duracion_min": L * SLOT_MIN, "energia_kwh": e_entregada,
            "soc_final": soc_final, "estado": "OK (VNS)",
        })
        schedule_lines.append((vid, soc, modo, f"{t_ini} → {t_fin} ({L * SLOT_MIN} min)"))

    imp_fast = simular_imprudente(socs, "rapida", p_normal, p_strict)
    imp_slow = simular_imprudente(socs, "lenta", p_normal, p_strict)

    # Exportar CSV automáticamente
    carpeta = Path(__file__).resolve().parent / "resultados_vns"
    carpeta.mkdir(exist_ok=True)
    with (carpeta / "sesiones_vns.csv").open("w", newline="", encoding="utf-8-sig") as fcsv:
        wr = csv.DictWriter(fcsv, fieldnames=list(sesiones[0]))
        wr.writeheader()
        wr.writerows(sesiones)
    with (carpeta / "perfil_potencia_vns.csv").open("w", newline="", encoding="utf-8-sig") as fcsv:
        wr = csv.writer(fcsv)
        wr.writerow(["franja", "hora", "base_kW", "p_ev_kW", "p_total_kW", "limite_kW"])
        for k in range(NSLOTS):
            wr.writerow([k, slot_label(k), BASE_SLOT[k], met_best["pev"][k], met_best["p_total"][k], met_best["limite"][k]])
    with (carpeta / "perfil_temperatura_vns.csv").open("w", newline="", encoding="utf-8-sig") as fcsv:
        wr = csv.writer(fcsv)
        wr.writerow(["franja", "hora", "temperatura_C"])
        for kk in range(NSLOTS + 1):
            wr.writerow([kk, slot_label(kk) if kk < NSLOTS else "21:00", met_best["t"][kk]])

    return {
        "feasible": True,
        "solve_time": tiempo_seg,
        "opt_power": met_best["p_total"],
        "opt_pev": met_best["pev"],
        "opt_temp": met_best["t"][:-1],
        "opt_active": activos_por_slot,
        "veh_por_slot": veh_por_slot,
        "limite": met_best["limite"],
        "cost_ev": met_best["costo"],
        "peak_opt": met_best["pico"],
        "excess_opt": met_best["exceso"],
        "tmax_opt": met_best["tmax"],
        "obj_opt": met_best["obj_real"],
        "imp_fast": imp_fast,
        "imp_slow": imp_slow,
        "schedule_lines": schedule_lines,
        "node_cap_kw": p_normal,
        "fast_cap_kw": p_strict,
        "temp_limit_c": t_lim,
    }


# ==============================================================================
# INTERFAZ GRÁFICA MODERNA EN TKINTER + MATPLOTLIB
# ==============================================================================
class EVOptimizerVNSApp(tk.Tk):
    BG_DARK = "#0f172a"
    BG_CARD = "#1e293b"
    BG_INPUT = "#334155"
    FG_TEXT = "#f8fafc"
    FG_MUTED = "#94a3b8"
    ACCENT_BLUE = "#38bdf8"
    ACCENT_GREEN = "#22c55e"
    ACCENT_RED = "#ef4444"
    ACCENT_AMBER = "#f59e0b"

    def __init__(self):
        super().__init__()
        self.title("SIMPIA-EV | Optimización Secuencial de Carga con VNS (Sin GAMS)")
        self.geometry("1380x860")
        self.minsize(1180, 760)
        self.configure(bg=self.BG_DARK)

        self.soc_vars = []
        self.chargers_var = tk.IntVar(value=1)
        self.node_cap_var = tk.DoubleVar(value=485.0)
        self.fast_cap_var = tk.DoubleVar(value=450.0)
        self.temp_lim_var = tk.DoubleVar(value=105.0)
        self.slot_slider_var = tk.IntVar(value=0)
        self.playing = False
        self.solving = False
        self.sim_data = None

        self._setup_styles()
        self._build_layout()
        self.after(200, self.run_simulation)

    def _setup_styles(self):
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("TFrame", background=self.BG_DARK)
        style.configure("Card.TFrame", background=self.BG_CARD, relief="flat")
        style.configure("Header.TLabel", background=self.BG_DARK, foreground=self.FG_TEXT, font=("Segoe UI", 14, "bold"))
        style.configure("SubHeader.TLabel", background=self.BG_DARK, foreground=self.FG_MUTED, font=("Segoe UI", 10))
        style.configure("CardTitle.TLabel", background=self.BG_CARD, foreground=self.ACCENT_BLUE, font=("Segoe UI", 11, "bold"))
        style.configure("Body.TLabel", background=self.BG_CARD, foreground=self.FG_TEXT, font=("Segoe UI", 10))
        style.configure("Muted.TLabel", background=self.BG_CARD, foreground=self.FG_MUTED, font=("Segoe UI", 9))

        style.configure(
            "Accent.TButton",
            background=self.ACCENT_BLUE,
            foreground="#0f172a",
            font=("Segoe UI", 10, "bold"),
            padding=(12, 7),
            borderwidth=0,
        )
        style.map("Accent.TButton", background=[("active", "#7dd3fc")])

        style.configure(
            "Secondary.TButton",
            background=self.BG_INPUT,
            foreground=self.FG_TEXT,
            font=("Segoe UI", 9, "bold"),
            padding=(10, 6),
            borderwidth=0,
        )
        style.map("Secondary.TButton", background=[("active", "#475569")])

        style.configure(
            "Treeview",
            background=self.BG_CARD,
            foreground=self.FG_TEXT,
            fieldbackground=self.BG_CARD,
            rowheight=24,
            font=("Segoe UI", 9),
            borderwidth=0,
        )
        style.configure(
            "Treeview.Heading",
            background=self.BG_INPUT,
            foreground=self.ACCENT_BLUE,
            font=("Segoe UI", 9, "bold"),
            relief="flat",
        )
        style.map("Treeview", background=[("selected", "#0284c7")])

    def _build_layout(self):
        top_bar = ttk.Frame(self, padding=(18, 12, 18, 6))
        top_bar.pack(fill="x")
        ttk.Label(
            top_bar,
            text="Metaheurística VNS (1 Cargador Secuencial) — Tesla 60.5 kWh (170 kW) | BYD 57.6 kWh (70 kW)",
            style="Header.TLabel",
        ).pack(side="left")

        self.status_badge = tk.Label(
            top_bar,
            text="ESTADO: LISTO",
            bg="#1e3a8a",
            fg="#93c5fd",
            font=("Segoe UI", 10, "bold"),
            padx=12,
            pady=4,
        )
        self.status_badge.pack(side="right")

        main_pane = ttk.Frame(self, padding=(18, 4, 18, 14))
        main_pane.pack(fill="both", expand=True)

        left_col = ttk.Frame(main_pane, width=335)
        left_col.pack(side="left", fill="y", padx=(0, 14))
        left_col.pack_propagate(False)

        right_col = ttk.Frame(main_pane)
        right_col.pack(side="left", fill="both", expand=True)

        self._build_left_controls(left_col)
        self._build_right_dashboard(right_col)

    def _build_left_controls(self, parent):
        card = tk.Frame(parent, bg=self.BG_CARD, padx=14, pady=14)
        card.pack(fill="both", expand=True)

        tk.Label(card, text="1. SOC Inicial de la Flota (%)", bg=self.BG_CARD, fg=self.ACCENT_BLUE, font=("Segoe UI", 11, "bold")).pack(anchor="w")
        tk.Label(card, text="Edita o usa los porcentajes por defecto:", bg=self.BG_CARD, fg=self.FG_MUTED, font=("Segoe UI", 9)).pack(anchor="w", pady=(0, 8))

        grid_frame = tk.Frame(card, bg=self.BG_CARD)
        grid_frame.pack(fill="x")

        for idx, v in enumerate(VEHICLES):
            row = idx // 2
            col = (idx % 2) * 2
            tk.Label(grid_frame, text=f"{v[0]}:", bg=self.BG_CARD, fg=self.FG_TEXT, font=("Segoe UI", 9)).grid(row=row, column=col, sticky="w", pady=3, padx=(0, 4))
            var = tk.DoubleVar(value=v[2])
            self.soc_vars.append(var)
            entry = tk.Entry(
                grid_frame,
                textvariable=var,
                width=7,
                bg=self.BG_INPUT,
                fg=self.FG_TEXT,
                insertbackground=self.FG_TEXT,
                relief="flat",
                font=("Segoe UI", 9, "bold"),
            )
            entry.grid(row=row, column=col + 1, sticky="w", pady=3, padx=(0, 10))

        tk.Frame(card, bg=self.BG_INPUT, height=1).pack(fill="x", pady=12)

        tk.Label(card, text="2. Parámetros de Red y Cargador", bg=self.BG_CARD, fg=self.ACCENT_BLUE, font=("Segoe UI", 11, "bold")).pack(anchor="w", pady=(0, 6))

        params = [
            ("Cargadores disponibles:", self.chargers_var),
            ("Límite nodo normal (kW):", self.node_cap_var),
            ("Límite nodo rápida (kW):", self.fast_cap_var),
            ("Límite térmico (°C):", self.temp_lim_var),
        ]
        for label_txt, var_obj in params:
            row_f = tk.Frame(card, bg=self.BG_CARD)
            row_f.pack(fill="x", pady=3)
            tk.Label(row_f, text=label_txt, bg=self.BG_CARD, fg=self.FG_TEXT, font=("Segoe UI", 9)).pack(side="left")
            tk.Entry(
                row_f,
                textvariable=var_obj,
                width=9,
                bg=self.BG_INPUT,
                fg=self.FG_TEXT,
                insertbackground=self.FG_TEXT,
                relief="flat",
                font=("Segoe UI", 9, "bold"),
            ).pack(side="right")

        btn_row = tk.Frame(card, bg=self.BG_CARD)
        btn_row.pack(fill="x", pady=(14, 6))
        self.sim_btn = ttk.Button(btn_row, text="Optimizar con VNS", style="Accent.TButton", command=self.run_simulation)
        self.sim_btn.pack(side="left", fill="x", expand=True, padx=(0, 6))
        ttk.Button(btn_row, text="Por defecto", style="Secondary.TButton", command=self.reset_defaults).pack(side="right")

        tk.Frame(card, bg=self.BG_INPUT, height=1).pack(fill="x", pady=10)
        tk.Label(card, text="3. Línea de Tiempo (08:00 - 21:00)", bg=self.BG_CARD, fg=self.ACCENT_BLUE, font=("Segoe UI", 11, "bold")).pack(anchor="w")
        self.time_lbl = tk.Label(card, text="Hora: 08:00 | Conectado: Ninguno", bg=self.BG_CARD, fg=self.FG_TEXT, font=("Segoe UI", 9, "bold"))
        self.time_lbl.pack(anchor="w", pady=(4, 2))
        self.power_slot_lbl = tk.Label(card, text="Potencia Nodo: 0.0 kW | Temp: 45.00 °C", bg=self.BG_CARD, fg=self.FG_MUTED, font=("Segoe UI", 9))
        self.power_slot_lbl.pack(anchor="w", pady=(0, 4))

        slider = tk.Scale(
            card,
            from_=0,
            to=NSLOTS - 1,
            orient="horizontal",
            variable=self.slot_slider_var,
            showvalue=0,
            bg=self.BG_CARD,
            fg=self.FG_TEXT,
            troughcolor=self.BG_INPUT,
            activebackground=self.ACCENT_BLUE,
            highlightthickness=0,
            command=self._on_slider_change,
        )
        slider.pack(fill="x", pady=4)

        play_row = tk.Frame(card, bg=self.BG_CARD)
        play_row.pack(fill="x", pady=(4, 0))
        self.play_btn = ttk.Button(play_row, text="▶ Reproducir", style="Secondary.TButton", command=self.toggle_play)
        self.play_btn.pack(side="left", fill="x", expand=True)

    def _build_right_dashboard(self, parent):
        kpi_frame = ttk.Frame(parent)
        kpi_frame.pack(fill="x", pady=(0, 10))
        self.kpi_cards = {}
        kpi_defs = [
            ("obj", "Objetivo Optimizado (VNS)", "—", self.ACCENT_BLUE),
            ("cost", "Costo Energía EV", "—", self.FG_TEXT),
            ("peak", "Pico Nodo (VNS vs Imp)", "—", self.ACCENT_GREEN),
            ("temp", "Temp. Máx Transformador", "—", self.ACCENT_AMBER),
        ]
        for key, title, init_val, color in kpi_defs:
            c = tk.Frame(kpi_frame, bg=self.BG_CARD, padx=12, pady=8)
            c.pack(side="left", fill="both", expand=True, padx=4)
            tk.Label(c, text=title, bg=self.BG_CARD, fg=self.FG_MUTED, font=("Segoe UI", 9)).pack(anchor="w")
            val_lbl = tk.Label(c, text=init_val, bg=self.BG_CARD, fg=color, font=("Segoe UI", 13, "bold"))
            val_lbl.pack(anchor="w", pady=(2, 0))
            self.kpi_cards[key] = val_lbl

        chart_card = tk.Frame(parent, bg=self.BG_CARD, padx=10, pady=8)
        chart_card.pack(fill="both", expand=True, pady=(0, 10))

        if HAS_MPL:
            self.fig = Figure(figsize=(8.8, 3.6), dpi=100, facecolor=self.BG_CARD)
            self.ax_pwr = self.fig.add_subplot(121)
            self.ax_tmp = self.fig.add_subplot(122)
            self.canvas_mpl = FigureCanvasTkAgg(self.fig, master=chart_card)
            self.canvas_mpl.get_tk_widget().pack(fill="both", expand=True)
        else:
            tk.Label(chart_card, text="Instala matplotlib (pip install matplotlib) para ver las gráficas.", bg=self.BG_CARD, fg=self.ACCENT_AMBER).pack(pady=40)

        bottom_split = ttk.Frame(parent)
        bottom_split.pack(fill="both", expand=False)

        left_tbl = tk.Frame(bottom_split, bg=self.BG_CARD, padx=10, pady=8)
        left_tbl.pack(side="left", fill="both", expand=True, padx=(0, 6))
        tk.Label(left_tbl, text="Comparación: Imprudente vs VNS", bg=self.BG_CARD, fg=self.ACCENT_BLUE, font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(0, 4))

        cols_cmp = ("Escenario", "Costo EV", "Pico kW", "Exceso", "Tmax °C", "Objetivo")
        self.tree_cmp = ttk.Treeview(left_tbl, columns=cols_cmp, show="headings", height=5)
        for c in cols_cmp:
            self.tree_cmp.heading(c, text=c)
            self.tree_cmp.column(c, width=88, anchor="center")
        self.tree_cmp.column("Escenario", width=165, anchor="w")
        self.tree_cmp.pack(fill="both", expand=True)

        right_tbl = tk.Frame(bottom_split, bg=self.BG_CARD, padx=10, pady=8)
        right_tbl.pack(side="left", fill="both", expand=True, padx=(6, 0))
        tk.Label(right_tbl, text="Programa Optimizado por Vehículo (8 EV - VNS)", bg=self.BG_CARD, fg=self.ACCENT_BLUE, font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(0, 4))

        cols_sch = ("Vehículo", "SOC Ini", "Modo", "Ventanas Asignadas")
        self.tree_sch = ttk.Treeview(right_tbl, columns=cols_sch, show="headings", height=8)
        self.tree_sch.heading("Vehículo", text="Vehículo")
        self.tree_sch.heading("SOC Ini", text="SOC Ini")
        self.tree_sch.heading("Modo", text="Modo")
        self.tree_sch.heading("Ventanas Asignadas", text="Ventanas Asignadas")
        self.tree_sch.column("Vehículo", width=78, anchor="w")
        self.tree_sch.column("SOC Ini", width=65, anchor="center")
        self.tree_sch.column("Modo", width=65, anchor="center")
        self.tree_sch.column("Ventanas Asignadas", width=230, anchor="w")
        self.tree_sch.pack(fill="both", expand=True)

    def reset_defaults(self):
        for var, v in zip(self.soc_vars, VEHICLES):
            var.set(v[2])
        self.chargers_var.set(1)
        self.node_cap_var.set(485.0)
        self.fast_cap_var.set(450.0)
        self.temp_lim_var.set(105.0)
        self.slot_slider_var.set(0)
        self.run_simulation()

    def run_simulation(self):
        if self.solving:
            return
        try:
            socs = [float(var.get()) for var in self.soc_vars]
            if any(x < 0 or x > 100 for x in socs):
                raise ValueError("SOC fuera de rango")
            chargers = int(self.chargers_var.get())
            if chargers < 1:
                raise ValueError("Cargadores debe ser >= 1")
            node_cap = float(self.node_cap_var.get())
            fast_cap = float(self.fast_cap_var.get())
            temp_lim = float(self.temp_lim_var.get())
        except ValueError:
            messagebox.showerror("Entrada inválida", "Revisa que todos los SOC (0-100) y parámetros sean numéricos válidos.")
            return

        ene_total = sum(max(0.0, (100.0 - s) / 100.0 * v[1]) for v, s in zip(VEHICLES, socs))
        horas_min = sum(
            max(0.0, (100.0 - s) / 100.0 * v[1]) / (v[6] * ETA)
            for v, s in zip(VEHICLES, socs)
        )
        capacidad_horas = chargers * ((END_MIN - START_MIN) / 60.0)
        if horas_min > capacidad_horas + 1e-6:
            self.status_badge.config(text="ESTADO: INFACTIBLE FÍSICAMENTE", bg="#7f1d1d", fg="#fca5a5")
            messagebox.showwarning(
                "Demanda superior a la capacidad del día",
                f"Con esos SOC iniciales se requieren {ene_total:.1f} kWh "
                f"(mínimo {horas_min:.2f} h en modo rápido), pero solo hay "
                f"{capacidad_horas:.2f} h disponibles entre 08:00 y 21:00 con {chargers} cargador(es)."
            )
            return

        self.solving = True
        self.sim_btn.state(["disabled"])
        self.status_badge.config(text="EJECUTANDO METAHEURÍSTICA VNS...", bg="#78350f", fg="#fde68a")

        def worker():
            try:
                data = resolver_vns(socs, chargers, node_cap, fast_cap, temp_lim)
                self.after(0, self._on_solve_success, data)
            except Exception as err:
                err_msg = str(err)
                self.after(0, self._on_solve_error, err_msg)

        threading.Thread(target=worker, daemon=True).start()

    def _on_solve_success(self, data):
        self.solving = False
        self.sim_btn.state(["!disabled"])
        self.sim_data = data
        self._update_ui()

    def _on_solve_error(self, msg):
        self.solving = False
        self.sim_btn.state(["!disabled"])
        self.status_badge.config(text="ESTADO: INFACTIBLE / ALERTA", bg="#7f1d1d", fg="#fca5a5")
        messagebox.showwarning("Sin solución factible", msg)

    def _update_ui(self):
        d = self.sim_data
        if not d:
            return

        self.status_badge.config(
            text=f"ESTADO: FACTIBLE VNS ({d['solve_time']:.2f} s)",
            bg="#14532d",
            fg="#86efac",
        )
        self.kpi_cards["obj"].config(text=f"{d['obj_opt']:,.2f}")
        self.kpi_cards["cost"].config(text=f"{d['cost_ev']:,.0f} COP")
        self.kpi_cards["peak"].config(text=f"{d['peak_opt']:.1f} vs {d['imp_fast']['pico']:.1f} kW")
        self.kpi_cards["temp"].config(text=f"{d['tmax_opt']:.2f} °C")

        for row in self.tree_cmp.get_children():
            self.tree_cmp.delete(row)
        f_imp = d["imp_fast"]
        s_imp = d["imp_slow"]
        self.tree_cmp.insert("", "end", values=("Imprudente rápida", f"{f_imp['costo']:,.0f}", f"{f_imp['pico']:.1f}", f"{f_imp['exceso']:.1f}", f"{f_imp['tmax']:.2f}", f"{f_imp['obj']:,.1f}"))
        self.tree_cmp.insert("", "end", values=("Imprudente lenta", f"{s_imp['costo']:,.0f}", f"{s_imp['pico']:.1f}", f"{s_imp['exceso']:.1f}", f"{s_imp['tmax']:.2f}", f"{s_imp['obj']:,.1f}"))
        self.tree_cmp.insert("", "end", values=("Optimizada (VNS)", f"{d['cost_ev']:,.0f}", f"{d['peak_opt']:.1f}", f"{d['excess_opt']:.1f}", f"{d['tmax_opt']:.2f}", f"{d['obj_opt']:,.1f}"))

        for row in self.tree_sch.get_children():
            self.tree_sch.delete(row)
        for vid, soc_v, mode, win in d["schedule_lines"]:
            self.tree_sch.insert("", "end", values=(vid, f"{soc_v:.1f}%", mode, win))

        self._draw_charts()
        self._on_slider_change(self.slot_slider_var.get())

    def _draw_charts(self):
        if not HAS_MPL or not self.sim_data:
            return
        d = self.sim_data
        x = list(range(NSLOTS))
        tick_pos = [i for i in x if i % 12 == 0]
        tick_lbl = [slot_label(i) for i in tick_pos]
        cur_slot = self.slot_slider_var.get()

        self.ax_pwr.clear()
        self.ax_tmp.clear()

        for ax in (self.ax_pwr, self.ax_tmp):
            ax.set_facecolor(self.BG_CARD)
            ax.tick_params(colors=self.FG_MUTED, labelsize=8)
            for spine in ax.spines.values():
                spine.set_color("#334155")

        self.ax_pwr.set_title("Potencia del Nodo (kW)", color=self.FG_TEXT, fontsize=10, fontweight="bold")
        self.ax_pwr.plot(x, d["imp_fast"]["p_total"], label="Imprudente rápida", color=self.ACCENT_RED, linestyle="--", linewidth=1.4)
        self.ax_pwr.plot(x, d["opt_power"], label="Optimizada (VNS)", color=self.ACCENT_GREEN, linewidth=2.2)
        self.ax_pwr.step(x, d["limite"], where="post", color=self.ACCENT_AMBER, linestyle=":", linewidth=1.3, label="Límite nodo")
        self.ax_pwr.axvline(cur_slot, color=self.ACCENT_BLUE, alpha=0.8, linewidth=1.4)
        self.ax_pwr.set_xticks(tick_pos)
        self.ax_pwr.set_xticklabels(tick_lbl)
        self.ax_pwr.legend(facecolor=self.BG_INPUT, edgecolor="none", labelcolor=self.FG_TEXT, fontsize=7.5, loc="upper right")
        self.ax_pwr.grid(True, color="#293548", linestyle="--", linewidth=0.5)

        self.ax_tmp.set_title("Temperatura Transformador (°C)", color=self.FG_TEXT, fontsize=10, fontweight="bold")
        self.ax_tmp.plot(x, d["imp_fast"]["t"], label="Imprudente rápida", color=self.ACCENT_RED, linestyle="--", linewidth=1.4)
        self.ax_tmp.plot(x, d["opt_temp"], label="Optimizada (VNS)", color=self.ACCENT_BLUE, linewidth=2.2)
        self.ax_tmp.axhline(d["temp_limit_c"], color=self.ACCENT_AMBER, linestyle=":", linewidth=1.3, label=f"Tlím {d['temp_limit_c']:.0f} °C")
        self.ax_tmp.axvline(cur_slot, color=self.ACCENT_BLUE, alpha=0.8, linewidth=1.4)
        self.ax_tmp.set_xticks(tick_pos)
        self.ax_tmp.set_xticklabels(tick_lbl)
        self.ax_tmp.legend(facecolor=self.BG_INPUT, edgecolor="none", labelcolor=self.FG_TEXT, fontsize=7.5, loc="upper right")
        self.ax_tmp.grid(True, color="#293548", linestyle="--", linewidth=0.5)

        self.fig.tight_layout()
        self.canvas_mpl.draw()

    def _on_slider_change(self, _val):
        if not self.sim_data:
            return
        idx = int(self.slot_slider_var.get())
        d = self.sim_data
        t_str = slot_label(idx)
        vehs = ", ".join(d["veh_por_slot"][idx]) if d["veh_por_slot"][idx] else "Ninguno"
        p_val = d["opt_power"][idx]
        tmp_val = d["opt_temp"][idx]
        self.time_lbl.config(text=f"Hora: {t_str} | Conectado: {vehs}")
        self.power_slot_lbl.config(text=f"Potencia Nodo: {p_val:.1f} kW | Temp: {tmp_val:.2f} °C")
        self._draw_charts()

    def toggle_play(self):
        self.playing = not self.playing
        self.play_btn.config(text="⏸ Pausar" if self.playing else "▶ Reproducir")
        if self.playing:
            self._tick_play()

    def _tick_play(self):
        if not self.playing:
            return
        nxt = (self.slot_slider_var.get() + 1) % NSLOTS
        self.slot_slider_var.set(nxt)
        self._on_slider_change(nxt)
        self.after(140, self._tick_play)


if __name__ == "__main__":
    app = EVOptimizerVNSApp()
    app.mainloop()