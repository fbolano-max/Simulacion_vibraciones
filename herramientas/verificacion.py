"""Verificación numérica: RMSE entre solve_ivp / RK4 propio y la solución analítica.

Genera la tabla de RMSE del informe y la figura de los regímenes de
amortiguamiento con su energía.

Uso:
    python herramientas/verificacion.py carpeta_salida
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from simulador import SistemaVibratorio, Excitacion, Sistema2GDL, Solucionador  # noqa: E402

SALIDA = Path(sys.argv[1] if len(sys.argv) > 1 else "resultados")
SALIDA.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.35})

M, K, X0, V0, T = 1.0, 400.0, 0.02, 0.0, 5.0      # sistema de prueba (wn = 20 rad/s)
ZETAS = {"Sin amortiguamiento": 0.0, "Subamortiguado": 0.1,
         "Críticamente amortiguado": 1.0, "Sobreamortiguado": 2.0}
METODOS = ("RK45", "RK23", "DOP853", "LSODA", "RK4 propio")


def tabla_libre():
    """RMSE de x(t) para cada régimen y método, con 2 000 puntos."""
    filas = []
    for nombre, z in ZETAS.items():
        s = SistemaVibratorio.desde_zeta(M, K, z, X0, V0)
        fila = {"caso": nombre, "zeta": z, "tipo": s.tipo_amortiguamiento()}
        for met in METODOS:
            sol = Solucionador(metodo=met, n_puntos=2000)
            t0 = time.perf_counter()
            r = sol.resolver_1gdl(s, T)
            fila[f"t_{met}"] = time.perf_counter() - t0
            xa, _ = sol.libre_analitica(s, r["t"])
            fila[met] = sol.rmse(r["x"], xa)
            if met == "RK45":
                fila["var_E"] = float((r["E"].max() - r["E"].min()) / r["E"][0])
        filas.append(fila)
    return filas


def tabla_forzada():
    """RMSE de la vibración forzada (RK45) para los tres tipos de excitación."""
    s = SistemaVibratorio(10.0, 4000.0, 40.0, 0.0, 0.0)
    sol = Solucionador(n_puntos=4000)
    filas = []
    for tipo in Excitacion.TIPOS:
        for r_op in (0.5, 1.0, 2.0):
            exc = Excitacion(tipo, r_op * s.wn, F0=50.0, m0=0.5, e=0.01, Y=0.01)
            r = sol.resolver_1gdl(s, 10.0, exc)
            an = sol.forzada_analitica(s, exc, r["t"])
            X, _ = sol.amplitud_estacionaria(s, exc)
            filas.append({"tipo": tipo, "r": r_op, "X": X, "rmse": sol.rmse(r["x"], an["x"])})
    s0 = SistemaVibratorio(10.0, 4000.0, 0.0)
    exc = Excitacion("armonica", s0.wn, F0=50.0)
    r = sol.resolver_1gdl(s0, 10.0, exc)
    filas.append({"tipo": "armonica (zeta=0, r=1)", "r": 1.0, "X": float("nan"),
                  "rmse": sol.rmse(r["x"], sol.forzada_analitica(s0, exc, r["t"])["x"])})
    return filas


def tabla_paso_rk4():
    """Convergencia del RK4 propio: el RMSE debe caer ~16 veces al dividir h entre 2."""
    s = SistemaVibratorio.desde_zeta(M, K, 0.1, X0, V0)
    filas = []
    for n in (250, 500, 1000, 2000, 4000):
        sol = Solucionador(metodo="RK4 propio", n_puntos=n)
        r = sol.resolver_1gdl(s, T)
        xa, _ = sol.libre_analitica(s, r["t"])
        filas.append({"n": n, "h": T / (n - 1), "rmse": sol.rmse(r["x"], xa)})
    return filas


def tabla_2gdl():
    """RMSE y variación de energía del sistema de 2 GDL."""
    sol = Solucionador(n_puntos=4000)
    filas = []
    for c1, c2 in ((0.0, 0.0), (3100.0, 3000.0)):
        s = Sistema2GDL(38.0, 395.0, 290000.0, 29300.0, c1, c2, x0=(0.0, 0.05))
        r = sol.resolver_2gdl(s, 3.0)
        xa, _ = sol.libre_analitica_2gdl(s, r["t"])
        filas.append({"c1": c1, "c2": c2, "rmse": sol.rmse(r["x"], xa),
                      "var_E": float((r["E"].max() - r["E"].min()) / r["E"][0])})
    return filas


def figura_regimenes():
    """x(t) numérica y analítica + energía para los cuatro casos."""
    fig, ejes = plt.subplots(2, 4, figsize=(12, 4.6), sharex=True)
    sol = Solucionador(n_puntos=2000)
    for j, (nombre, z) in enumerate(ZETAS.items()):
        s = SistemaVibratorio.desde_zeta(M, K, z, X0, V0)
        r = sol.resolver_1gdl(s, 2.0)
        xa, _ = sol.libre_analitica(s, r["t"])
        e = ejes[0, j]
        e.plot(r["t"], 1000 * r["x"], color="#1f4e79", lw=1.8, label="solve_ivp (RK45)")
        e.plot(r["t"], 1000 * xa, "--", color="#e07a1f", lw=1.2, label="Analítica")
        e.set_title(f"{nombre} (ζ = {z:g})", fontsize=9)
        e.set_ylabel("x [mm]")
        e.set_ylim(-21, 21)
        e2 = ejes[1, j]
        e2.plot(r["t"], 1000 * r["Ec"], color="#c0392b", lw=0.9, label="$E_c$")
        e2.plot(r["t"], 1000 * r["Ep"], color="#2471a3", lw=0.9, label="$E_p$")
        e2.plot(r["t"], 1000 * r["E"], color="#1b1b1b", lw=1.6, label="$E$")
        e2.set_xlabel("Tiempo t [s]")
        e2.set_ylabel("Energía [mJ]")
        e2.set_ylim(0, 88)
        e2.set_xlim(0, 2)
    ejes[0, 0].legend(fontsize=7, loc="lower right")
    ejes[1, 0].legend(fontsize=7, loc="lower right", ncol=3)
    fig.tight_layout()
    fig.savefig(SALIDA / "fig_regimenes.png", dpi=200)
    plt.close(fig)


def main():
    """Calcula todas las tablas, la figura y verificacion.json."""
    datos = {"libre": tabla_libre(), "forzada": tabla_forzada(),
             "rk4_convergencia": tabla_paso_rk4(), "dos_gdl": tabla_2gdl()}
    figura_regimenes()
    with open(SALIDA / "verificacion.json", "w", encoding="utf-8") as f:
        json.dump(datos, f, indent=2, ensure_ascii=False)
    for clave, filas in datos.items():
        print(f"\n== {clave}")
        for fila in filas:
            print({k: (f"{v:.3e}" if isinstance(v, float) else v) for k, v in fila.items()})


if __name__ == "__main__":
    main()
