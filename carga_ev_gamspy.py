# -*- coding: utf-8 -*-
"""
INTERFAZ GRÁFICA TKINTER + MATPLOTLIB CONECTADA AL MODELO MILP EN GAMSPy / HiGHS
===============================================================================
Alineado 100 % con la presentación Beamer (Lógica de Williams):
- 1 solo cargador secuencial (un vehículo a la vez)
- 156 franjas de 5 minutos (08:00 a 21:00)
- Tesla Model 3: 60.5 kWh | Lenta: 11 kW | Rápida: 170 kW
- BYD Qin Plus EV: 57.6 kWh | Lenta: 7 kW | Rápida: 70 kW
- Transformador 500 kVA en Tunja (factor altitud 0.97 -> 485 kW normal / 450 kW rápida)
- Dinámica térmica del transformador con linealización por secantes y Tlím = 105 °C
"""

import math
import csv
import threading
from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox
import pandas as pd

from gamspy import (
    Container, Set, Alias, Parameter, Variable, Equation, Model, Sum, Options
)

try:
    import matplotlib
    matplotlib.use("TkAgg")
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    HAS_MPL = True
except Exception:
    HAS_MPL = False


# ==============================================================================
# PARÁMETROS DEL MODELO FÍSICO Y ECONÓMICO (COHERENTES CON PRESENTACIÓN BEAMER)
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

# Especificaciones exactas de las diapositivas de la presentación Beamer:
# Tesla Model 3: 60.5 kWh, 11 kW lenta, 170 kW rápida
# BYD Qin Plus EV: 57.6 kWh, 7 kW lenta, 70 kW rápida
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

# Rango ampliado hasta 600 kW para cubrir P_base + 170 kW sin saturación
KNOTS = list(range(125, 601, 25))
NSEG = len(KNOTS) - 1
Q_SCALE = 1000.0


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

    for idx, (v, soc) in enumerate(zip(VEHICLES, socs)):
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

    p_total = [BASE[(START_MIN + k * SLOT_MIN) // 60] + pev[k] for k in range(NSLOTS)]
    limites = [p_strict if fast_flag[k] else p_normal for k in range(NSLOTS)]
    exceso = max(0.0, max(p_total[k] - limites[k] for k in range(NSLOTS)))

    t = [T0]
    for k in range(NSLOTS):
        q_k = tramos(p_total[k])
        t.append(ALPHA * t[-1] + (1 - ALPHA) * (AMBIENTE + G * q_k))

    costo = sum(TARIFA[(START_MIN + k * SLOT_MIN) // 60] * pev[k] * DT for k in range(NSLOTS))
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
# HEURÍSTICA MIP START + SOLVER GAMSPy / HiGHS
# ==============================================================================
def heuristica_inicial(ene_vals, num_chargers, p_normal, p_strict):
    """Genera una solución inicial factible rápida para acelerar a HiGHS."""
    ocupados = [0] * NSLOTS
    pot_ev = [0.0] * NSLOTS
    fast_cnt = [0] * NSLOTS

    orden = sorted(
        range(len(VEHICLES)),
        key=lambda idx: (VEHICLES[idx][4] - VEHICLES[idx][3], VEHICLES[idx][4], -ene_vals[idx])
    )
    plan = {}

    for idx in orden:
        e_req = ene_vals[idx]
        if e_req <= 1e-9:
            continue
        v = VEHICLES[idx]
        k_lo = max(0, math.ceil((v[3] - START_MIN) / SLOT_MIN))
        k_hi = min(NSLOTS - 1, int((v[4] - START_MIN) // SLOT_MIN) - 1)
        asignado = False

        for modo, p_nom in [("rapida", v[6]), ("lenta", v[5])]:
            cap_slot = p_nom * DT * ETA
            L = math.ceil((e_req - 1e-9) / cap_slot)
            if L <= 0 or k_lo + L - 1 > k_hi:
                continue
            candidatos = sorted(
                range(k_lo, k_hi - L + 2),
                key=lambda k0: sum(TARIFA[(START_MIN + k * SLOT_MIN) // 60] for k in range(k0, k0 + L))
            )
            for k0 in candidatos:
                if any(ocupados[k] >= num_chargers for k in range(k0, k0 + L)):
                    continue
                valido = True
                for k in range(k0, k0 + L):
                    hay_rapida = (modo == "rapida") or (fast_cnt[k] > 0)
                    p_lim = p_strict if hay_rapida else p_normal
                    if BASE[(START_MIN + k * SLOT_MIN) // 60] + pot_ev[k] + p_nom > p_lim + 1e-6:
                        valido = False
                        break
                if not valido:
                    continue
                for k in range(k0, k0 + L):
                    ocupados[k] += 1
                    pot_ev[k] += p_nom
                    if modo == "rapida":
                        fast_cnt[k] += 1
                plan[idx] = (modo, k0, L)
                asignado = True
                break
            if asignado:
                break
    return plan


def resolver_gamspy(socs, num_chargers=1, p_normal=485.0, p_strict=450.0, t_lim=105.0):
    m = Container()

    I = Set(m, name="i", records=[v[0] for v in VEHICLES])
    KT = Set(m, name="kt", records=[str(j) for j in range(NSLOTS + 1)])
    KT2 = Alias(m, name="kt2", alias_with=KT)
    K = Set(m, name="k", domain=[KT], records=[str(j) for j in range(NSLOTS)])
    K2 = Alias(m, name="k2", alias_with=K)
    K1 = Set(m, name="k1", domain=[KT], records=[str(j) for j in range(1, NSLOTS)])
    D = Set(m, name="d", records=["lenta", "rapida"])
    SEG = Set(m, name="seg", records=[str(j) for j in range(NSEG)])

    NEXT_K = Set(
        m, name="next_k", domain=[K, K2],
        records=[(str(j), str(j + 1)) for j in range(NSLOTS - 1)]
    )
    NEXT_KT = Set(
        m, name="next_kt", domain=[K, KT2],
        records=[(str(j), str(j + 1)) for j in range(NSLOTS)]
    )

    ene_vals = [
        max(0.0, (100.0 - socs[idx]) / 100.0 * v[1])
        for idx, v in enumerate(VEHICLES)
    ]

    ene = Parameter(m, name="ene", domain=[I],
                    records=[(VEHICLES[idx][0], ene_vals[idx]) for idx in range(len(VEHICLES))])
    cap_e = Parameter(m, name="cap_e", domain=[I, D], records=(
        [(v[0], "lenta", v[5] * DT * ETA) for v in VEHICLES] +
        [(v[0], "rapida", v[6] * DT * ETA) for v in VEHICLES]
    ))
    base = Parameter(m, name="base", domain=[K], records=[
        (str(k), BASE[(START_MIN + k * SLOT_MIN) // 60]) for k in range(NSLOTS)
    ])
    tarifa = Parameter(m, name="tarifa", domain=[K], records=[
        (str(k), TARIFA[(START_MIN + k * SLOT_MIN) // 60]) for k in range(NSLOTS)
    ])
    sec_slope = Parameter(
        m, name="sec_slope", domain=[SEG],
        records=[(str(s_idx), (KNOTS[s_idx] + KNOTS[s_idx + 1]) / Q_SCALE) for s_idx in range(NSEG)]
    )
    sec_inter = Parameter(
        m, name="sec_inter", domain=[SEG],
        records=[(str(s_idx), (KNOTS[s_idx] * KNOTS[s_idx + 1]) / Q_SCALE) for s_idx in range(NSEG)]
    )
    needs = Parameter(m, name="needs", domain=[I], records=[
        (VEHICLES[idx][0], 1 if ene_vals[idx] > 1e-9 else 0) for idx in range(len(VEHICLES))
    ])

    window_records = []
    for idx, v in enumerate(VEHICLES):
        if ene_vals[idx] <= 1e-9:
            continue
        k_lo = math.ceil((v[3] - START_MIN) / SLOT_MIN)
        k_hi = int((v[4] - START_MIN) // SLOT_MIN) - 1
        for k in range(max(0, k_lo), min(NSLOTS, k_hi + 1)):
            window_records.append((v[0], str(k), "lenta", 1.0))
            window_records.append((v[0], str(k), "rapida", 1.0))
    window = Parameter(m, name="window", domain=[I, K, D], records=window_records)

    w = Variable(m, name="w", domain=[I, K, D], type="binary")
    s = Variable(m, name="s", domain=[I, K, D], type="binary")
    endb = Variable(m, name="endb", domain=[I, K, D], type="binary")
    f = Variable(m, name="f", domain=[I, K, D], type="binary")
    mode = Variable(m, name="mode", domain=[I, D], type="binary")
    fastany = Variable(m, name="fastany", domain=[K], type="binary")
    en = Variable(m, name="en", domain=[I, K, D], type="positive")
    Pev = Variable(m, name="Pev", domain=[K], type="positive")
    P = Variable(m, name="P", domain=[K], type="positive")
    Q_sc = Variable(m, name="Q_sc", domain=[K], type="positive")
    T = Variable(m, name="T", domain=[KT], type="positive")

    # Arranque caliente (MIP Start)
    plan_init = heuristica_inicial(ene_vals, num_chargers, p_normal, p_strict)
    if len(plan_init) == sum(1 for e in ene_vals if e > 1e-9):
        w_rec, s_rec, end_rec, f_rec, mode_rec, en_rec = [], [], [], [], [], []
        pev_init = [0.0] * NSLOTS
        fast_init = [0.0] * NSLOTS

        for idx, (modo, k0, L) in plan_init.items():
            v = VEHICLES[idx]
            vid = v[0]
            p_nom = v[5] if modo == "lenta" else v[6]
            cap_slot = p_nom * DT * ETA
            e_i = ene_vals[idx]
            parcial = abs(L * cap_slot - e_i) > 1e-9

            mode_rec.append((vid, modo, 1.0))
            s_rec.append((vid, str(k0), modo, 1.0))
            end_rec.append((vid, str(k0 + L - 1), modo, 1.0))
            if parcial:
                f_rec.append((vid, str(k0 + L - 1), modo, 1.0))

            for j, k in enumerate(range(k0, k0 + L)):
                e_slot = (e_i - (L - 1) * cap_slot) if (j == L - 1 and parcial) else cap_slot
                w_rec.append((vid, str(k), modo, 1.0))
                en_rec.append((vid, str(k), modo, e_slot))
                pev_init[k] += e_slot / (DT * ETA)
                if modo == "rapida":
                    fast_init[k] = 1.0

        p_init = [BASE[(START_MIN + k * SLOT_MIN) // 60] + pev_init[k] for k in range(NSLOTS)]
        q_init = [tramos(p) / Q_SCALE for p in p_init]
        t_init = [T0]
        for k in range(NSLOTS):
            t_init.append(ALPHA * t_init[-1] + (1 - ALPHA) * (AMBIENTE + (G * Q_SCALE) * q_init[k]))

        if max(t_init) <= t_lim - 1e-6:
            w.setRecords(pd.DataFrame(w_rec, columns=["i", "k", "d", "level"]))
            s.setRecords(pd.DataFrame(s_rec, columns=["i", "k", "d", "level"]))
            endb.setRecords(pd.DataFrame(end_rec, columns=["i", "k", "d", "level"]))
            if f_rec:
                f.setRecords(pd.DataFrame(f_rec, columns=["i", "k", "d", "level"]))
            mode.setRecords(pd.DataFrame(mode_rec, columns=["i", "d", "level"]))
            en.setRecords(pd.DataFrame(en_rec, columns=["i", "k", "d", "level"]))
            fastany.setRecords(pd.DataFrame([(str(k), fast_init[k]) for k in range(NSLOTS) if fast_init[k] > 0], columns=["k", "level"]))
            Pev.setRecords(pd.DataFrame([(str(k), pev_init[k]) for k in range(NSLOTS) if pev_init[k] > 0], columns=["k", "level"]))
            P.setRecords(pd.DataFrame([(str(k), p_init[k]) for k in range(NSLOTS)], columns=["k", "level"]))
            Q_sc.setRecords(pd.DataFrame([(str(k), q_init[k]) for k in range(NSLOTS)], columns=["k", "level"]))
            T.setRecords(pd.DataFrame([(str(kk), t_init[kk]) for kk in range(NSLOTS + 1)], columns=["kt", "level"]))

    eq_mode = Equation(m, name="eq_mode", domain=[I])
    eq_mode[I] = Sum(D, mode[I, D]) == needs[I]

    eq_wmode = Equation(m, name="eq_wmode", domain=[I, K, D])
    eq_wmode[I, K, D] = w[I, K, D] <= mode[I, D]

    eq_window = Equation(m, name="eq_window", domain=[I, K, D])
    eq_window[I, K, D] = w[I, K, D] <= window[I, K, D]

    eq_flow = Equation(m, name="eq_flow", domain=[I, K, K2, D])
    eq_flow[I, NEXT_K[K, K2], D] = (
        w[I, K2, D] - w[I, K, D] == s[I, K2, D] - endb[I, K, D]
    )

    eq_init = Equation(m, name="eq_init", domain=[I, D])
    eq_init[I, D] = w[I, "0", D] == s[I, "0", D]

    eq_last = Equation(m, name="eq_last", domain=[I, D])
    eq_last[I, D] = endb[I, str(NSLOTS - 1), D] == w[I, str(NSLOTS - 1), D]

    eq_scount = Equation(m, name="eq_scount", domain=[I])
    eq_scount[I] = Sum([K, D], s[I, K, D]) == needs[I]

    eq_ecount = Equation(m, name="eq_ecount", domain=[I])
    eq_ecount[I] = Sum([K, D], endb[I, K, D]) == needs[I]

    eq_charger = Equation(m, name="eq_charger", domain=[K])
    eq_charger[K] = Sum([I, D], w[I, K, D]) <= num_chargers

    eq_energy = Equation(m, name="eq_energy", domain=[I])
    eq_energy[I] = Sum([K, D], en[I, K, D]) == ene[I]

    eq_eub = Equation(m, name="eq_eub", domain=[I, K, D])
    eq_eub[I, K, D] = en[I, K, D] <= w[I, K, D] * cap_e[I, D]

    eq_elb = Equation(m, name="eq_elb", domain=[I, K, D])
    eq_elb[I, K, D] = en[I, K, D] >= (w[I, K, D] - f[I, K, D]) * cap_e[I, D]

    eq_f1 = Equation(m, name="eq_f1", domain=[I, K, D])
    eq_f1[I, K, D] = f[I, K, D] <= w[I, K, D]

    eq_f2 = Equation(m, name="eq_f2", domain=[I, K, D])
    eq_f2[I, K, D] = f[I, K, D] <= endb[I, K, D]

    eq_fcount = Equation(m, name="eq_fcount", domain=[I, D])
    eq_fcount[I, D] = Sum(K, f[I, K, D]) <= 1

    eq_pev = Equation(m, name="eq_pev", domain=[K])
    eq_pev[K] = Pev[K] == Sum([I, D], en[I, K, D] / (DT * ETA))

    eq_p = Equation(m, name="eq_p", domain=[K])
    eq_p[K] = P[K] == base[K] + Pev[K]

    eq_fast1 = Equation(m, name="eq_fast1", domain=[K, I])
    eq_fast1[K, I] = fastany[K] >= w[I, K, "rapida"]

    eq_fast2 = Equation(m, name="eq_fast2", domain=[K])
    eq_fast2[K] = fastany[K] <= Sum(I, w[I, K, "rapida"])

    eq_plim = Equation(m, name="eq_plim", domain=[K])
    eq_plim[K] = P[K] <= p_normal - (p_normal - p_strict) * fastany[K]

    eq_qsec = Equation(m, name="eq_qsec", domain=[K, SEG])
    eq_qsec[K, SEG] = Q_sc[K] >= sec_slope[SEG] * P[K] - sec_inter[SEG]

    eq_t0 = Equation(m, name="eq_t0")
    eq_t0[...] = T["0"] == T0

    eq_temp = Equation(m, name="eq_temp", domain=[K, KT2])
    eq_temp[NEXT_KT[K, KT2]] = (
        T[KT2] == ALPHA * T[K] + (1 - ALPHA) * (AMBIENTE + (G * Q_SCALE) * Q_sc[K])
    )

    eq_tlim = Equation(m, name="eq_tlim", domain=[KT])
    eq_tlim[KT] = T[KT] <= t_lim

    obj = (
        Sum(K, tarifa[K] * Pev[K] * DT)
        + LAMBDA * (
            DT * Sum(K1, T[K1])
            + DT / 2.0 * (T["0"] + T[str(NSLOTS)])
        )
    )

    model = Model(
        m,
        name="carga_ev",
        equations=[
            eq_mode, eq_wmode, eq_window, eq_flow, eq_init, eq_last,
            eq_scount, eq_ecount, eq_charger, eq_energy,
            eq_eub, eq_elb, eq_f1, eq_f2, eq_fcount,
            eq_pev, eq_p, eq_fast1, eq_fast2, eq_plim,
            eq_qsec, eq_t0, eq_temp, eq_tlim,
        ],
        problem="MIP",
        sense="MIN",
        objective=obj,
    )

    opts = Options(relative_optimality_gap=0.01, time_limit=60)
    model.solve(solver="highs", options=opts)

    df_w = w.records
    if df_w is None or "level" not in df_w.columns or df_w.empty:
        raise RuntimeError(
            "El solver no encontró solución factible con los SOC y límites ingresados.\n"
            "Verifica que la potencia rápida (170 kW Tesla / 70 kW BYD) + carga base "
            "no supere el límite de nodo rápida."
        )

    activos = df_w[df_w["level"] > 0.5]
    por_veh = {}
    for _, r in activos.iterrows():
        por_veh.setdefault(r["i"], []).append((int(r["k"]), r["d"]))

    pev = [0.0] * NSLOTS
    activos_por_slot = [0] * NSLOTS
    veh_por_slot = [[] for _ in range(NSLOTS)]
    sesiones = []
    schedule_lines = []

    for idx, (v, soc) in enumerate(zip(VEHICLES, socs)):
        vid = v[0]
        pares = sorted(por_veh.get(vid, []))
        if not pares:
            sesiones.append({
                "vehiculo": vid, "modo": "-", "inicio": "-", "fin": "-",
                "duracion_min": 0.0, "energia_kwh": 0.0, "soc_final": soc,
                "estado": "No requiere carga",
            })
            schedule_lines.append((vid, soc, "—", "No requiere carga"))
            continue

        ks = [p[0] for p in pares]
        modo = pares[0][1]
        p_nom = v[5] if modo == "lenta" else v[6]
        cap_slot = p_nom * DT * ETA
        e_i = ene_vals[idx]
        L = len(ks)
        e_entregada = 0.0

        for j, k in enumerate(ks):
            if j == L - 1 and abs(L * cap_slot - e_i) > 1e-9:
                p_ev = (e_i - (L - 1) * cap_slot) / (DT * ETA)
            else:
                p_ev = p_nom
            pev[k] += p_ev
            activos_por_slot[k] += 1
            veh_por_slot[k].append(vid)
            e_entregada += p_ev * DT * ETA

        t_ini = fmt_min(START_MIN + ks[0] * SLOT_MIN)
        t_fin = fmt_min(START_MIN + (ks[-1] + 1) * SLOT_MIN)
        soc_final = soc + 100.0 * e_entregada / v[1]

        sesiones.append({
            "vehiculo": vid, "modo": modo, "inicio": t_ini, "fin": t_fin,
            "duracion_min": L * SLOT_MIN, "energia_kwh": e_entregada,
            "soc_final": soc_final, "estado": "OK",
        })
        schedule_lines.append((vid, soc, modo, f"{t_ini} → {t_fin} ({L * SLOT_MIN} min)"))

    p_total = [BASE[(START_MIN + k * SLOT_MIN) // 60] + pev[k] for k in range(NSLOTS)]
    fast = [any(p[1] == "rapida" for p in por_veh.get(v[0], [])) for v in VEHICLES]
    fast_slot = [False] * NSLOTS
    for idx, v in enumerate(VEHICLES):
        if fast[idx]:
            for k, _ in por_veh.get(v[0], []):
                fast_slot[k] = True
    limite = [p_strict if fast_slot[k] else p_normal for k in range(NSLOTS)]

    q = [tramos(p) for p in p_total]
    t = [T0]
    for k in range(NSLOTS):
        t.append(ALPHA * t[-1] + (1 - ALPHA) * (AMBIENTE + G * q[k]))

    costo = sum(TARIFA[(START_MIN + k * SLOT_MIN) // 60] * pev[k] * DT for k in range(NSLOTS))
    integral = DT * sum(t[1:NSLOTS]) + DT / 2.0 * (t[0] + t[NSLOTS])
    obj_val = costo + LAMBDA * integral

    imp_fast = simular_imprudente(socs, "rapida", p_normal, p_strict)
    imp_slow = simular_imprudente(socs, "lenta", p_normal, p_strict)

    # Exportar CSV automáticamente
    carpeta = Path(__file__).resolve().parent / "resultados_gamspy"
    carpeta.mkdir(exist_ok=True)
    with (carpeta / "sesiones_gamspy.csv").open("w", newline="", encoding="utf-8-sig") as fcsv:
        wr = csv.DictWriter(fcsv, fieldnames=list(sesiones[0]))
        wr.writeheader()
        wr.writerows(sesiones)
    with (carpeta / "perfil_potencia.csv").open("w", newline="", encoding="utf-8-sig") as fcsv:
        wr = csv.writer(fcsv)
        wr.writerow(["franja", "hora", "base_kW", "p_ev_kW", "p_total_kW", "limite_kW"])
        for k in range(NSLOTS):
            wr.writerow([k, slot_label(k), BASE[(START_MIN + k * SLOT_MIN) // 60], pev[k], p_total[k], limite[k]])
    with (carpeta / "perfil_temperatura.csv").open("w", newline="", encoding="utf-8-sig") as fcsv:
        wr = csv.writer(fcsv)
        wr.writerow(["franja", "hora", "temperatura_C"])
        for kk in range(NSLOTS + 1):
            wr.writerow([kk, slot_label(kk) if kk < NSLOTS else "21:00", t[kk]])

    return {
        "feasible": True,
        "opt_power": p_total,
        "opt_pev": pev,
        "opt_temp": t[:-1],
        "opt_active": activos_por_slot,
        "veh_por_slot": veh_por_slot,
        "limite": limite,
        "cost_ev": costo,
        "peak_opt": max(p_total),
        "excess_opt": max(0.0, max(p_total[k] - limite[k] for k in range(NSLOTS))),
        "tmax_opt": max(t),
        "obj_opt": obj_val,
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
class EVOptimizerApp(tk.Tk):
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
        self.title("SIMPIA-EV | Optimización Secuencial de Carga de Flota (1 Cargador - GAMSPy / HiGHS)")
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
            text="Estación Secuencial (1 Cargador) — Tesla 60.5 kWh (170 kW) | BYD 57.6 kWh (70 kW) | Nodo 485/450 kW",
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
        self.sim_btn = ttk.Button(btn_row, text="Simular y Optimizar", style="Accent.TButton", command=self.run_simulation)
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
            ("obj", "Objetivo Optimizado (GAMSPy)", "—", self.ACCENT_BLUE),
            ("cost", "Costo Energía EV", "—", self.FG_TEXT),
            ("peak", "Pico Nodo (Opt vs Imp)", "—", self.ACCENT_GREEN),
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
        tk.Label(left_tbl, text="Comparación: Imprudente vs Optimizada (GAMSPy)", bg=self.BG_CARD, fg=self.ACCENT_BLUE, font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(0, 4))

        cols_cmp = ("Escenario", "Costo EV", "Pico kW", "Exceso", "Tmax °C", "Objetivo")
        self.tree_cmp = ttk.Treeview(left_tbl, columns=cols_cmp, show="headings", height=5)
        for c in cols_cmp:
            self.tree_cmp.heading(c, text=c)
            self.tree_cmp.column(c, width=88, anchor="center")
        self.tree_cmp.column("Escenario", width=165, anchor="w")
        self.tree_cmp.pack(fill="both", expand=True)

        right_tbl = tk.Frame(bottom_split, bg=self.BG_CARD, padx=10, pady=8)
        right_tbl.pack(side="left", fill="both", expand=True, padx=(6, 0))
        tk.Label(right_tbl, text="Programa Optimizado por Vehículo (8 EV)", bg=self.BG_CARD, fg=self.ACCENT_BLUE, font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(0, 4))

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

        # Verificación física rápida antes de lanzar HiGHS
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
        self.status_badge.config(text="RESOLVIENDO MILP EN HiGHS...", bg="#78350f", fg="#fde68a")

        def worker():
            try:
                data = resolver_gamspy(socs, chargers, node_cap, fast_cap, temp_lim)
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

        self.status_badge.config(text="ESTADO: ÓPTIMO FACTIBLE (1 CARGADOR)", bg="#14532d", fg="#86efac")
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
        self.tree_cmp.insert("", "end", values=("Optimizada (GAMSPy)", f"{d['cost_ev']:,.0f}", f"{d['peak_opt']:.1f}", f"{d['excess_opt']:.1f}", f"{d['tmax_opt']:.2f}", f"{d['obj_opt']:,.1f}"))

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
        self.ax_pwr.plot(x, d["opt_power"], label="Optimizada (GAMSPy)", color=self.ACCENT_GREEN, linewidth=2.2)
        self.ax_pwr.step(x, d["limite"], where="post", color=self.ACCENT_AMBER, linestyle=":", linewidth=1.3, label="Límite nodo")
        self.ax_pwr.axvline(cur_slot, color=self.ACCENT_BLUE, alpha=0.8, linewidth=1.4)
        self.ax_pwr.set_xticks(tick_pos)
        self.ax_pwr.set_xticklabels(tick_lbl)
        self.ax_pwr.legend(facecolor=self.BG_INPUT, edgecolor="none", labelcolor=self.FG_TEXT, fontsize=7.5, loc="upper right")
        self.ax_pwr.grid(True, color="#293548", linestyle="--", linewidth=0.5)

        self.ax_tmp.set_title("Temperatura Transformador (°C)", color=self.FG_TEXT, fontsize=10, fontweight="bold")
        self.ax_tmp.plot(x, d["imp_fast"]["t"], label="Imprudente rápida", color=self.ACCENT_RED, linestyle="--", linewidth=1.4)
        self.ax_tmp.plot(x, d["opt_temp"], label="Optimizada (GAMSPy)", color=self.ACCENT_BLUE, linewidth=2.2)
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
    app = EVOptimizerApp()
    app.mainloop()