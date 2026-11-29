"""Comprueba que los números del informe (main.tex) salen de las simulaciones.

Vuelve a calcular cada valor con el simulador (o lo lee de los JSON que
generan verificacion.py y caso_estudio.py), lo formatea como aparece en el
informe y busca ese texto en main.tex.

Uso:
    python herramientas/coherencia_informe.py ../Informe_Overleaf/main.tex resultados
"""

import json
import re
import sys
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from simulador import SistemaVibratorio, Excitacion, Solucionador, razon_desbalance  # noqa: E402

# En LaTeX la coma decimal dentro de fórmulas se escribe {,}; se normaliza a ","
TEX = Path(sys.argv[1]).read_text(encoding="utf-8").replace("{,}", ",")
RES = Path(sys.argv[2] if len(sys.argv) > 2 else RAIZ / "resultados")
CASO = json.loads((RES / "caso_estudio.json").read_text(encoding="utf-8"))
VER = json.loads((RES / "verificacion.json").read_text(encoding="utf-8"))
FALLOS = []
TOTAL = [0]


def c(x, dec):
    """Número con coma decimal y el número de decimales indicado."""
    return f"{x:.{dec}f}".replace(".", ",")


def p(x, dec):
    """Número con punto decimal (formato de \\SI{}{})."""
    return f"{x:.{dec}f}"


def sci(x):
    """Formato \\num{a.bce-N} usado en las tablas."""
    m, e = f"{x:.2e}".split("e")
    return f"\\num{{{m}e{int(e)}}}"


def buscar(descripcion, texto):
    """Registra si el texto esperado aparece en main.tex."""
    TOTAL[0] += 1
    ok = texto in TEX
    print(f"[{'APROBADO' if ok else 'FALLIDO'}] {descripcion}: «{texto}»")
    if not ok:
        FALLOS.append((descripcion, texto))


def main():
    # ---------------- Resultados del módulo 1 y 2 citados en el texto ----------------
    """Compara cada cifra del informe con el valor calculado."""
    s = SistemaVibratorio.desde_zeta(1.0, 400.0, 0.1)
    buscar("ωd del ejemplo del módulo 1", f"\\SI{{{p(s.wd, 2)}}}{{\\radian\\per\\second}}")
    s2 = SistemaVibratorio.desde_zeta(1.0, 400.0, 2.0)
    buscar("raíz s1 del sobreamortiguado", f"s_1=\\SI{{{p(s2.raices()[0].real, 2)}}}")
    sf = SistemaVibratorio(10.0, 4000.0, 40.0)
    exc = Excitacion("armonica", 0.95 * sf.wn, F0=50.0)
    X, _ = Solucionador.amplitud_estacionaria(sf, exc)
    buscar("Amplitud X del módulo 2", f"$X=\\SI{{{p(X * 1000, 1)}}}{{\\milli\\metre}}$")
    buscar("Factor M del módulo 2", f"{c(X / (50 / 4000), 2)} veces")
    buscar("mX/(m0 e) del desbalance r = 2", f"$mX/(m_0e)={c(razon_desbalance(2.0, 0.1), 2)}$")

    # ---------------- Tabla de RMSE ----------------
    metodos = ("RK45", "RK23", "DOP853", "LSODA", "RK4 propio")
    for fila in VER["libre"]:
        celdas = " & ".join(sci(fila[m]) for m in metodos)
        buscar(f"Tabla RMSE, fila {fila['caso']}", celdas)
    libre = {f["caso"]: f for f in VER["libre"]}
    buscar("Variación de energía (ζ = 0)", c(libre["Sin amortiguamiento"]["var_E"] / 1e-8, 1) + "\\times10^{-8}")
    rk4 = VER["rk4_convergencia"]
    razones = [rk4[i]["rmse"] / rk4[i + 1]["rmse"] for i in range(len(rk4) - 1)]
    buscar("Razón de convergencia RK4 mínima", c(min(razones), 1))
    buscar("Razón de convergencia RK4 máxima", c(max(razones), 1))
    forz = [f["rmse"] for f in VER["forzada"] if f["tipo"] in ("armonica", "desbalance", "base")]
    buscar("RMSE forzado mínimo", "\\num{" + f"{min(forz):.1e}".replace("e-0", "e-") + "}")
    buscar("RMSE forzado máximo", "\\SI{" + f"{max(forz):.1e}".replace("e-0", "e-") + "}")
    res0 = [f["rmse"] for f in VER["forzada"] if "zeta=0" in f["tipo"]][0]
    buscar("RMSE resonancia sin amortiguamiento", "\\SI{" + f"{res0:.1e}".replace("e-0", "e-") + "}")
    dos = VER["dos_gdl"]
    buscar("RMSE 2 GDL sin amortiguamiento", "\\SI{" + f"{dos[0]['rmse']:.1e}".replace("e-", "e-") + "}")
    buscar("RMSE 2 GDL con amortiguamiento", "\\SI{" + f"{dos[1]['rmse']:.1e}".replace("e-", "e-") + "}")

    # ---------------- Caso de estudio ----------------
    par, g1, g2 = CASO["parametros"], CASO["1gdl"], CASO["2gdl"]
    buscar("Peso en vacío", f"\\SI{{{par['peso_vacio_kg']:.0f}}}{{\\kilo\\gram}}")
    buscar("Peso en vacío Mercedes-Benz USA", f"(\\SI{{{par['peso_vacio_mb_kg']:.0f}}}{{\\kilo\\gram}})")
    buscar("Suma de las cuatro esquinas", f"=\\SI{{{par['masa_cuatro_ruedas_kg']:.0f}}}{{\\kilo\\gram}}")
    buscar("Masa suspendida", f"\\SI{{{par['m_suspendida_kg']:.0f}}}{{\\kilo\\gram}}")
    buscar("Masa no suspendida", f"\\SI{{{par['m_no_suspendida_kg']:.0f}}}{{\\kilo\\gram}}")
    buscar("Rigidez de la suspensión", f"\\SI{{{par['k_rueda_N_m']:.0f}}}{{\\newton\\per\\metre}}")
    buscar("Amortiguamiento", f"\\SI{{{par['c_rueda_N_s_m']:.0f}}}{{\\newton\\second\\per\\metre}}")
    buscar("Rigidez del neumático", f"\\SI{{{par['k_neumatico_N_m']:.0f}}}{{\\newton\\per\\metre}}")
    buscar("Amortiguamiento del neumático", f"\\SI{{{par['c_neumatico_N_s_m']:.0f}}}{{\\newton\\second\\per\\metre}}")
    buscar("ωn", f"\\SI{{{p(g1['wn'], 2)}}}{{\\radian\\per\\second}}")
    buscar("fn", f"f_n=\\SI{{{p(g1['fn'], 2)}}}{{\\hertz}}")
    buscar("cc", f"\\SI{{{g1['cc']:.0f}}}{{\\newton\\second\\per\\metre}}")
    buscar("ζ", f"\\zeta=\\frac{{{par['c_rueda_N_s_m']:.0f}}}{{{g1['cc']:.0f}}}={c(g1['zeta'], 2)}")
    buscar("ωd del vehículo", f"\\SI{{{p(g1['wd'], 2)}}}{{\\radian\\per\\second}}")
    buscar("Deflexión estática", f"\\SI{{{p(par['deflexion_estatica_m'] * 100, 1)}}}{{\\centi\\metre}}")
    carg = [s for s in CASO["sensibilidad"] if s["caso"] == "cargado"][0]
    buscar("Masa con peso bruto", f"\\SI{{{p(carg['ms'], 1)}}}{{\\kilo\\gram}}")
    buscar("fn con peso bruto", f"$f_n=\\SI{{{p(carg['fn'], 2)}}}{{\\hertz}}$, $\\zeta={c(carg['zeta'], 2)}$")
    buscar("Deflexión con peso bruto", f"deflexión de \\SI{{{p(carg['deflexion_m'] * 100, 1)}}}{{\\centi\\metre}}")
    buscar("f1", f"f_1=\\SI{{{p(g2['f'][0], 3)}}}{{\\hertz}}")
    buscar("f2", f"f_2=\\SI{{{p(g2['f'][1], 2)}}}{{\\hertz}}")
    buscar("Modo 1", f"[{c(g2['phi'][0][0], 3)};\\;1]")
    buscar("Modo 2", f"[-1;\\;{c(g2['phi'][1][1], 3)}]")
    buscar("ζ1 modal", f"\\zeta_1={c(g2['amortiguados'][0][1], 3)}")
    buscar("ζ2 modal", f"\\zeta_2={c(g2['amortiguados'][1][1], 3)}")
    for f in CASO["reductor"]:
        fila = (f"{f['V_kmh']} & {c(f['x2_max_m'] * 100, 1)} & {c(f['a2_pico_m_s2'], 2)} & "
                f"{c(f['recorrido_max_m'] * 100, 1)} & {c(f['fuerza_neum_min_N'] / 1000, 2)}")
        buscar(f"Tabla reductor {f['V_kmh']} km/h", fila)
    o = CASO["ondulada"]
    buscar("Vcrit 1 GDL", f"\\SI{{{p(o['V_critica_1gdl_kmh'], 1)}}}{{\\kilo\\metre\\per\\hour}},")
    buscar("r de la captura a 45 km/h", f"$r={c(2 * np.pi * 12.5 / 10 / g1['wn'], 3)}$")
    buscar("Vcrit modo 1", f"V_{{crit,\\,\\mathrm{{modo}}\\,1}}=f_1\\lambda=\\SI{{{p(o['V_critica_2gdl_modo1_kmh'], 1)}}}")
    buscar("Velocidad del pico |X2/Y|", f"\\SI{{{p(o['V_pico_X2Y_kmh'], 1)}}}{{\\kilo\\metre\\per\\hour}}, con amplificación {c(o['X2Y_max'], 2)}")
    buscar("Pico 1 GDL", f"predice {c(o['TR1_max'], 2)} a \\SI{{{p(o['V_pico_TR1gdl_kmh'], 1)}}}")
    buscar("Vcrit modo 2", f"\\SI{{{o['V_critica_modo2_kmh']:.0f}}}{{\\kilo\\metre\\per\\hour}}")
    for sim in o["simulaciones"]:
        buscar(f"RMS ondulada {sim['V_kmh']} km/h", f"\\SI{{{p(sim['a2_rms_m_s2'], 2)}}}{{\\metre\\per\\second\\squared}} a \\SI{{{sim['V_kmh']}}}")
    prop = CASO["propuesta"]
    for f in prop:
        fila = (f"{c(f['fn'], 2)} & {c(f['zeta'], 2)} & {c(f['X2Y_max'], 2)} & {c(f['X2Y_4_8Hz'], 3)} & "
                f"{c(f['red_a2_pico'], 2)} & {c(f['ond_a2_rms'], 2)}")
        fila_negrita = " & ".join(f"\\textbf{{{x}}}" for x in fila.split(" & "))
        TOTAL[0] += 1
        ok = fila in TEX or fila_negrita in TEX
        print(f"[{'APROBADO' if ok else 'FALLIDO'}] Tabla propuesta {f['variante']}: «{fila}»")
        if not ok:
            FALLOS.append((f"Tabla propuesta {f['variante']}", fila))
    base, final = prop[0], prop[-1]
    cambio = lambda clave: 100 * (final[clave] - base[clave]) / base[clave]  # noqa: E731
    buscar("Reducción de |X2/Y|max", f"baja un \\SI{{{p(-cambio('X2Y_max'), 1)}}}{{\\percent}}")
    buscar("Reducción RMS ondulada", f"baja un \\SI{{{p(-cambio('ond_a2_rms'), 1)}}}{{\\percent}}")
    buscar("Reducción pico reductor", f"baja un \\SI{{{p(-cambio('red_a2_pico'), 1)}}}{{\\percent}}")
    buscar("Cambio 4-8 Hz (propuesta)", f"(frente a \\SI{{{-cambio('X2Y_4_8Hz'):.0f}}}{{\\percent}} con la propuesta)")
    solo_c = 100 * (prop[1]["X2Y_4_8Hz"] - base["X2Y_4_8Hz"]) / base["X2Y_4_8Hz"]
    buscar("Cambio 4-8 Hz (solo c)", f"un \\SI{{{-solo_c:.0f}}}{{\\percent}} (frente a")
    buscar("Aumento del recorrido", f"aumenta un \\SI{{{cambio('red_recorrido'):.0f}}}{{\\percent}}")
    buscar("k propuesta", f"($k=\\SI{{{final['k2']:.0f}}}{{\\newton\\per\\metre}}$)")
    buscar("fn y ζ propuesta", f"$f_n=\\SI{{{p(final['fn'], 2)}}}{{\\hertz}}$, en el centro")
    buscar("ζ propuesta", f"$\\zeta$ sube a {c(final['zeta'], 2)}")
    defl0 = CASO["parametros"]["deflexion_estatica_m"] * 100
    defl = CASO["parametros"]["m_suspendida_kg"] * 9.80665 / final["k2"] * 100
    buscar("Deflexión estática propuesta", f"de {c(defl0, 1)} a \\SI{{{p(defl, 1)}}}{{\\centi\\metre}}")

    # ---------------- Conteo de pruebas ----------------
    import unittest
    n = unittest.defaultTestLoader.discover(str(RAIZ / "tests")).countTestCases()
    buscar("Número de pruebas automáticas citado", f"{n} pruebas automáticas")

    print(f"\nTOTAL: {TOTAL[0]} valores, {TOTAL[0] - len(FALLOS)} coinciden, {len(FALLOS)} no coinciden")
    sys.exit(1 if FALLOS else 0)


if __name__ == "__main__":
    main()
