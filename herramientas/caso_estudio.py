"""Caso de estudio: suspensión del Mercedes-AMG SLC 43 (roadster R172, 2017-2020).

Todos los cálculos usan las clases del simulador (sin abrir la ventana).
Genera figuras PNG y un archivo JSON con los resultados que cita el informe.

Origen de los datos del vehículo (ver informe, tabla del caso de estudio):
    Ebrahimi-Nejad et al. (2020), Mechanics & Industry 21, 412, tablas 2 y 3:
        masa suspendida por rueda      395 kg
        masa no suspendida por rueda    38 kg
        rigidez de la suspensión     29 300 N/m
        amortiguamiento suspensión    3 000 N·s/m
        rigidez del neumático       290 000 N/m
        amortiguamiento neumático     3 100 N·s/m
        peso en vacío 1 580 kg y peso bruto vehicular 1 890 kg
    Mercedes-Benz USA (2017): peso en vacío del SLC 43 = 3 541 lb (comprobación).
Escenarios de la vía (no son datos del vehículo): reductor tipo cojín de
h = 7,5 cm y L = 3 m (ENTerritorio, 2020) y ondulación de Y = 1 cm y lambda = 10 m.

Uso:
    python herramientas/caso_estudio.py carpeta_salida
"""

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from simulador import (SistemaVibratorio, Sistema2GDL, PerfilCarretera, Solucionador,  # noqa: E402
                       transmisibilidad)

SALIDA = Path(sys.argv[1] if len(sys.argv) > 1 else "resultados")
SALIDA.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.35})
G = 9.80665
KMH = 1 / 3.6

# ---------------------------------------------------------------------------
# 1. Parámetros por rueda (Ebrahimi-Nejad et al., 2020, tabla 3)
# ---------------------------------------------------------------------------
M_S = 395.0                            # kg     masa suspendida por rueda
M_NS = 38.0                            # kg     masa no suspendida por rueda
K_S = 29300.0                          # N/m    rigidez de la suspensión
C_S = 3000.0                           # N·s/m  amortiguamiento de la suspensión
K_NEUM = 290000.0                      # N/m    rigidez del neumático
C_NEUM = 3100.0                        # N·s/m  amortiguamiento del neumático
PESO_VACIO = 1580.0                    # kg     (tabla 2 del artículo)
PESO_BRUTO = 1890.0                    # kg     (tabla 2 del artículo)
PESO_VACIO_MB = 3541 * 0.45359237      # kg     (Mercedes-Benz USA, 2017)

# Escenarios de la vía
H_RED, L_RED = 0.075, 3.0              # reductor tipo cojín (ENTerritorio, 2020)
Y_OND, LAMBDA = 0.01, 10.0             # carretera ondulada

VEL_REDUCTOR = (10, 20, 30, 40)        # km/h
VEL_ONDULADA = (20, 45, 80)            # km/h

COLORES = ["#1f4e79", "#c0392b", "#2e8b57", "#8e44ad", "#d68910"]


def cuarto(k2=K_S, c2=C_S, ms=M_S):
    """Modelo de cuarto de vehículo: masa 1 = rueda, masa 2 = carrocería."""
    return Sistema2GDL(M_NS, ms, K_NEUM, k2, C_NEUM, c2)


def metricas(sistema, perfil, t_final, sol):
    """Respuesta y métricas de confort/seguridad de una simulación."""
    r = sol.resolver_2gdl(sistema, t_final, perfil)
    x1, x2 = r["x"]
    a2 = r["a"][1]
    recorrido = x2 - x1
    # Fuerza del neumático = carga estática + k1 (y - x1) + c1 (dy - v1); despegue si < 0
    carga = (sistema.m1 + sistema.m2) * G
    f_neum = carga + sistema.k1 * (r["y_via"] - x1) + sistema.c1 * (perfil.dy(r["t"]) - r["v"][0])
    return r, {
        "x2_max_m": float(np.max(x2)), "x2_min_m": float(np.min(x2)),
        "a2_pico_m_s2": float(np.max(np.abs(a2))),
        "a2_rms_m_s2": float(np.sqrt(np.mean(a2 ** 2))),
        "recorrido_max_m": float(np.max(np.abs(recorrido))),
        "fuerza_neum_min_N": float(np.min(f_neum)),
        "carga_estatica_N": float(carga),
    }


def rms_estacionaria(sistema, perfil, sol, n_ciclos=20):
    """Aceleración RMS de la carrocería en régimen estacionario (ondulada)."""
    T = 2 * np.pi / perfil.w
    r = sol.resolver_2gdl(sistema, (n_ciclos + 10) * T, perfil)
    mask = r["t"] > 10 * T
    a2 = r["a"][1][mask]
    return float(np.sqrt(np.mean(a2 ** 2))), float(np.max(np.abs(r["x"][1][mask])))


def main():
    """Ejecuta todo el caso de estudio y guarda figuras y caso_estudio.json."""
    res = {}
    sol = Solucionador(n_puntos=6000)

    # ---------------- 1 GDL ----------------
    s1 = SistemaVibratorio(M_S, K_S, C_S)
    res["parametros"] = {
        "peso_vacio_kg": PESO_VACIO, "peso_bruto_kg": PESO_BRUTO,
        "peso_vacio_mb_kg": PESO_VACIO_MB, "masa_cuatro_ruedas_kg": 4 * (M_S + M_NS),
        "m_no_suspendida_kg": M_NS, "m_suspendida_kg": M_S, "k_rueda_N_m": K_S,
        "c_rueda_N_s_m": C_S, "k_neumatico_N_m": K_NEUM, "c_neumatico_N_s_m": C_NEUM,
        "deflexion_estatica_m": M_S * G / K_S,
    }
    res["1gdl"] = {"wn": s1.wn, "fn": s1.fn, "Tn": s1.Tn, "cc": s1.cc, "zeta": s1.zeta,
                   "wd": s1.wd, "tipo": s1.tipo_amortiguamiento()}
    # Sensibilidad a la carga: vehículo en vacío y con el peso bruto vehicular
    ms_cargado = M_S + (PESO_BRUTO - PESO_VACIO) / 4
    sens = []
    for nombre, ms in (("vacio", M_S), ("cargado", ms_cargado)):
        si = SistemaVibratorio(ms, K_S, C_S)
        sens.append({"caso": nombre, "ms": ms, "fn": si.fn, "zeta": si.zeta,
                     "deflexion_m": ms * G / K_S})
    res["sensibilidad"] = sens

    # ---------------- 2 GDL: modos ----------------
    q = cuarto()
    w, phi = q.modos_normalizados()
    res["2gdl"] = {"w": w.tolist(), "f": (w / 2 / np.pi).tolist(), "phi": phi.tolist(),
                   "amortiguados": [list(map(float, f)) for f in q.modos_amortiguados()]}

    # ---------------- Reductor de velocidad ----------------
    fig, ejes = plt.subplots(1, 2, figsize=(11, 3.6))
    res["reductor"] = []
    for i, v in enumerate(VEL_REDUCTOR):
        perfil = PerfilCarretera("reductor", V=v * KMH, h=H_RED, L=L_RED, t0=0.2)
        r, m = metricas(q, perfil, 3.5, sol)
        m["V_kmh"] = v
        res["reductor"].append(m)
        ejes[0].plot(r["t"], 100 * r["x"][1], color=COLORES[i], lw=1.5, label=f"{v} km/h")
        ejes[0].plot(r["t"], 100 * r["y_via"], color=COLORES[i], lw=0.8, ls=":")
        ejes[1].plot(r["t"], r["a"][1] / G, color=COLORES[i], lw=1.2, label=f"{v} km/h")
    ejes[0].set(xlabel="Tiempo t [s]", ylabel="$x_2$ carrocería [cm]",
                title=f"Desplazamiento de la carrocería (punteado: reductor h={100*H_RED:g} cm)",
                xlim=(0, 3.5))
    ejes[1].set(xlabel="Tiempo t [s]", ylabel="$\\ddot{x}_2$ [g]",
                title="Aceleración vertical de la carrocería", xlim=(0, 3.5))
    ejes[0].legend(fontsize=8)
    ejes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(SALIDA / "fig_reductor.png", dpi=200)
    plt.close(fig)

    # ---------------- Carretera ondulada ----------------
    V = np.linspace(2, 140, 1400) * KMH           # m/s
    wexc = 2 * np.pi * V / LAMBDA
    _, H2 = Solucionador.transmisibilidad_2gdl(q, wexc)
    TR1 = transmisibilidad(wexc / s1.wn, s1.zeta)
    i_max = int(np.argmax(H2))
    res["ondulada"] = {
        "lambda_m": LAMBDA, "Y_m": Y_OND,
        "V_critica_1gdl_kmh": s1.fn * LAMBDA * 3.6,
        "V_critica_2gdl_modo1_kmh": w[0] / (2 * np.pi) * LAMBDA * 3.6,
        "V_pico_X2Y_kmh": float(V[i_max] * 3.6), "X2Y_max": float(H2[i_max]),
        "V_pico_TR1gdl_kmh": float(V[np.argmax(TR1)] * 3.6), "TR1_max": float(TR1.max()),
        "V_critica_modo2_kmh": w[1] / (2 * np.pi) * LAMBDA * 3.6,
        "simulaciones": [],
    }
    fig, ejes = plt.subplots(1, 2, figsize=(11, 3.6))
    ejes[0].plot(V * 3.6, H2, color="#1f4e79", lw=1.8, label="2 GDL: $|X_2/Y|$")
    ejes[0].plot(V * 3.6, TR1, "--", color="#e07a1f", lw=1.4, label="1 GDL: $X/Y$ (TR)")
    ejes[0].axvline(res["ondulada"]["V_pico_X2Y_kmh"], color="#c0392b", ls=":", lw=1.2,
                    label=f"$V_{{crit}}$ ≈ {res['ondulada']['V_pico_X2Y_kmh']:.0f} km/h")
    ejes[0].axhline(1, color="#555555", lw=0.8)
    ejes[0].set(xlabel="Velocidad V [km/h]", ylabel="Amplitud relativa [–]",
                title=f"Respuesta en régimen estacionario (λ = {LAMBDA:g} m)", xlim=(0, 140))
    ejes[0].legend(fontsize=8)
    sol_l = Solucionador(n_puntos=8000)
    for i, v in enumerate(VEL_ONDULADA):
        perfil = PerfilCarretera("ondulada", V=v * KMH, Y=Y_OND, longitud_onda=LAMBDA)
        r = sol_l.resolver_2gdl(q, 6.0, perfil)
        a_rms, x_max = rms_estacionaria(q, perfil, sol_l)
        res["ondulada"]["simulaciones"].append({"V_kmh": v, "a2_rms_m_s2": a_rms, "x2_max_m": x_max})
        ejes[1].plot(r["t"], 100 * r["x"][1], color=COLORES[i], lw=1.3, label=f"{v} km/h")
    ejes[1].plot(r["t"], 100 * r["y_via"], color="#7f8c8d", lw=0.8, label="Vía (80 km/h)")
    ejes[1].set(xlabel="Tiempo t [s]", ylabel="$x_2$ carrocería [cm]",
                title=f"Simulación en el tiempo (Y = {100*Y_OND:g} cm)", xlim=(0, 6))
    ejes[1].legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(SALIDA / "fig_ondulada.png", dpi=200)
    plt.close(fig)

    # ---------------- Propuesta de modificación ----------------
    v_crit = res["ondulada"]["V_pico_X2Y_kmh"]
    variantes = {
        "Original": cuarto(),
        "c −20 %": cuarto(c2=0.80 * C_S),
        "k −20 % y c −15 %": cuarto(k2=0.80 * K_S, c2=0.85 * C_S),
        "k −20 %": cuarto(k2=0.80 * K_S),
    }
    res["propuesta"] = []
    fig, ejes = plt.subplots(1, 3, figsize=(12, 3.5))
    f = np.linspace(0.1, 20, 3000)
    for i, (nombre, qi) in enumerate(variantes.items()):
        si = SistemaVibratorio(M_S, qi.k2, qi.c2)
        _, H2 = Solucionador.transmisibilidad_2gdl(qi, 2 * np.pi * f)
        perf_red = PerfilCarretera("reductor", V=20 * KMH, h=H_RED, L=L_RED, t0=0.2)
        r, m = metricas(qi, perf_red, 3.5, sol)
        perf_ond = PerfilCarretera("ondulada", V=v_crit * KMH, Y=Y_OND, longitud_onda=LAMBDA)
        a_rms, x_ond = rms_estacionaria(qi, perf_ond, sol_l)
        # Valor medio de |X2/Y| en 4-8 Hz (banda de mayor sensibilidad vertical humana)
        banda = (f >= 4) & (f <= 8)
        fila = {"variante": nombre, "k2": qi.k2, "c2": qi.c2, "fn": si.fn, "zeta": si.zeta,
                "f1": qi.modos()[0][0] / 2 / np.pi, "X2Y_max": float(H2.max()),
                "X2Y_4_8Hz": float(H2[banda].mean()),
                "red_a2_pico": m["a2_pico_m_s2"], "red_recorrido": m["recorrido_max_m"],
                "red_x2_max": m["x2_max_m"], "ond_a2_rms": a_rms, "ond_x2_max": x_ond}
        res["propuesta"].append(fila)
        ejes[0].semilogy(f, H2, color=COLORES[i], lw=1.5, label=nombre)
        ejes[1].plot(r["t"], r["a"][1] / G, color=COLORES[i], lw=1.2, label=nombre)
        ejes[2].plot(r["t"], 100 * (r["x"][1] - r["x"][0]), color=COLORES[i], lw=1.2, label=nombre)
    ejes[0].set(xlabel="Frecuencia f [Hz]", ylabel="$|X_2/Y|$ [–]",
                title="Transmisibilidad vía → carrocería", xlim=(0, 20))
    ejes[0].axvspan(4, 8, color="#f5b7b1", alpha=0.35)
    ejes[1].set(xlabel="Tiempo t [s]", ylabel="$\\ddot{x}_2$ [g]",
                title="Reductor a 20 km/h: aceleración", xlim=(0, 3.5))
    ejes[2].set(xlabel="Tiempo t [s]", ylabel="$x_2-x_1$ [cm]",
                title="Reductor a 20 km/h: recorrido", xlim=(0, 3.5))
    for e in ejes:
        e.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(SALIDA / "fig_propuesta.png", dpi=200)
    plt.close(fig)

    with open(SALIDA / "caso_estudio.json", "w", encoding="utf-8") as fjson:
        json.dump(res, fjson, indent=2, ensure_ascii=False)
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
