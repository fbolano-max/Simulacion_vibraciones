"""Auditoría automática de la interfaz gráfica REAL del simulador.

Abre la VentanaPrincipal, acciona los controles reales (botones, casillas,
botones de opción, listas desplegables, deslizadores y menú), ejecuta los tres
módulos y comprueba los resultados, la exportación y los mensajes de error.

Los cuadros de diálogo (messagebox, filedialog) se sustituyen por funciones que
registran la llamada, para que la prueba no se detenga esperando un clic.

Uso (en Linux sin pantalla):
    xvfb-run -s "-screen 0 1400x900x24" python herramientas/auditoria_gui.py salida
En Windows o macOS basta con:
    python herramientas/auditoria_gui.py salida

Termina con código 0 si todas las comprobaciones pasan.
"""

import json
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

import tkinter as tk  # noqa: E402
from tkinter import ttk  # noqa: E402
from simulador import interfaz  # noqa: E402
from simulador.interfaz import VentanaPrincipal  # noqa: E402
from simulador.modelo import (factor_amplificacion, transmisibilidad,  # noqa: E402
                              razon_desbalance, SistemaVibratorio)

SALIDA = Path(sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp())
SALIDA.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------------
# Sustitución de diálogos y registro de excepciones
# ----------------------------------------------------------------------
DIALOGOS = []
PROXIMA_RUTA = {"guardar": None, "abrir": None}
RESPUESTA_SALIR = {"valor": False}


def _registrar(tipo):
    def f(titulo, mensaje=None, **kw):
        """Registra el diálogo en lugar de mostrarlo."""
        DIALOGOS.append((tipo, titulo, mensaje))
        return None
    return f


interfaz.messagebox.showerror = _registrar("error")
interfaz.messagebox.showwarning = _registrar("advertencia")
interfaz.messagebox.showinfo = _registrar("info")
interfaz.messagebox.askokcancel = lambda *a, **k: (DIALOGOS.append(("pregunta", a[0], a[1])),
                                                  RESPUESTA_SALIR["valor"])[1]
interfaz.filedialog.asksaveasfilename = lambda **k: PROXIMA_RUTA["guardar"]
interfaz.filedialog.askopenfilename = lambda **k: PROXIMA_RUTA["abrir"]

EXCEPCIONES = []
RESULTADOS = []


def comprobar(seccion, nombre, condicion, detalle=""):
    """Registra una comprobación (APROBADO o FALLIDO)."""
    estado = "APROBADO" if condicion else "FALLIDO"
    RESULTADOS.append({"seccion": seccion, "prueba": nombre, "estado": estado,
                       "detalle": str(detalle)})
    print(f"[{estado}] {seccion} | {nombre} | {detalle}")
    return condicion


# ----------------------------------------------------------------------
# Utilidades para accionar los widgets reales
# ----------------------------------------------------------------------
def esperar(app, extra=0.15):
    """Procesa eventos hasta que termine la simulación en curso."""
    while app.ocupado:
        app.update()
        time.sleep(0.01)
    fin = time.time() + extra
    while time.time() < fin:
        app.update()
        time.sleep(0.01)


def widgets(raiz, clase=None):
    """Recorre todos los widgets descendientes (opcionalmente de una clase)."""
    pila = [raiz]
    while pila:
        w = pila.pop()
        pila.extend(w.winfo_children())
        if clase is None or isinstance(w, clase):
            yield w


def boton(pestana, texto):
    """Busca un ttk.Button por su texto."""
    for w in widgets(pestana, ttk.Button):
        if w.cget("text") == texto:
            return w
    raise LookupError(texto)


def casilla_o_opcion(pestana, texto, clase):
    """Busca una casilla o botón de opción por su texto."""
    for w in widgets(pestana, clase):
        if w.cget("text") == texto:
            return w
    raise LookupError(texto)


def elegir_combo(pestana, variable, valor):
    """Elige un valor en la lista desplegable asociada a una variable."""
    for w in widgets(pestana, ttk.Combobox):
        if str(w.cget("textvariable")) == str(variable):
            w.set(valor)
            w.event_generate("<<ComboboxSelected>>")
            return w
    raise LookupError(valor)


def simular(app, pestana):
    """Presiona el botón Simular real y devuelve los diálogos que aparecieron."""
    antes = len(DIALOGOS)
    boton(pestana, "Simular").invoke()
    esperar(app)
    return DIALOGOS[antes:]


def lineas(eje):
    """Número de curvas dibujadas en un eje."""
    return len(eje.get_lines())


def texto_resultados(pestana):
    """Texto del cuadro de resultados de una pestaña."""
    return pestana.texto.get("1.0", "end")


def aviso_visible(pestana):
    """True si la franja roja de advertencia está visible."""
    return pestana.aviso.winfo_manager() != ""


# ----------------------------------------------------------------------
def probar_errores(app, pestana, seccion, casos, preparar=None):
    """Cada caso (variable, valor) debe producir un mensaje de error sin cerrar la app."""
    for nombre, var, valor in casos:
        original = var.get()
        if preparar:
            preparar()
        var.set(valor)
        ultimo_antes = pestana.ultimo
        nuevos = simular(app, pestana)
        errores = [d for d in nuevos if d[0] == "error"]
        vivo = bool(app.winfo_exists())
        comprobar(seccion, f"Entrada inválida {nombre} = «{valor}»",
                  len(errores) == 1 and vivo and pestana.ultimo is ultimo_antes and not EXCEPCIONES,
                  errores[0][2] if errores else "sin mensaje")
        var.set(original)


def modulo1(app):
    """Pruebas del módulo 1 (vibración libre)."""
    S = "Módulo 1"
    p = app.pestana_libre
    app.cuaderno.select(p)
    # Valores por defecto
    nuevos = simular(app, p)
    d = p.ultimo
    comprobar(S, "Simula con valores por defecto al abrir", d is not None and not nuevos,
              f"tipo={d['sistema'].tipo_amortiguamiento()}")
    s = d["sistema"]
    comprobar(S, "ωn, fn, Tn, cc, ζ, ωd (m=1, k=400, c=4)",
              np.isclose(s.wn, 20) and np.isclose(s.fn, 20 / 2 / np.pi) and np.isclose(s.Tn, np.pi / 10)
              and np.isclose(s.cc, 40) and np.isclose(s.zeta, 0.1) and np.isclose(s.wd, 20 * np.sqrt(0.99)),
              f"wn={s.wn:.4f}, zeta={s.zeta:.4f}, wd={s.wd:.4f}")
    txt = texto_resultados(p)
    comprobar(S, "Cuadro de resultados muestra tipo y RMSE",
              "Subamortiguado" in txt and "RMSE" in txt, txt.splitlines()[0])
    comprobar(S, "4 gráficas con datos (x, fase, energía, error)",
              all(lineas(e) > 0 for e in p.ejes), [lineas(e) for e in p.ejes])

    # Botones de opción c / ζ y deslizador
    casilla_o_opcion(p, "Ingresar ζ", ttk.Radiobutton).invoke()
    comprobar(S, "Botón de opción «Ingresar ζ» activa ζ y desactiva c",
              p.entrada_c.instate(["disabled"]) and not p.entrada_zeta.instate(["disabled"])
              and str(p.escala_zeta.cget("state")) == "normal")
    p.escala_zeta.set(0.37)
    app.update()
    comprobar(S, "Deslizador de ζ actualiza el campo ζ", p.var_zeta.get() == "0.37", p.var_zeta.get())

    # Regímenes y métodos
    for zeta, tipo in ((0.0, "Sin amortiguamiento"), (0.3, "Subamortiguado"),
                       (1.0, "Críticamente amortiguado"), (2.5, "Sobreamortiguado")):
        p.var_zeta.set(str(zeta))
        for metodo in ("RK45", "RK23", "DOP853", "LSODA"):
            elegir_combo(p, p.var_metodo, metodo)
            simular(app, p)
            d = p.ultimo
            ok = d["sistema"].tipo_amortiguamiento() == tipo and d["rmse"] < 1e-6 and d["rmse_rk4"] < 1e-6
            E = d["res"]["E"]
            if zeta == 0:
                fis = (E.max() - E.min()) / E[0] < 1e-6
            else:
                fis = np.all(np.diff(E) <= 1e-9 * E[0]) and E[-1] < E[0]
            comprobar(S, f"ζ={zeta} con {metodo}: clasificación, RMSE y energía",
                      ok and fis, f"{d['sistema'].tipo_amortiguamiento()}, RMSE={d['rmse']:.2e}, "
                                  f"RK4={d['rmse_rk4']:.2e}")
    elegir_combo(p, p.var_metodo, "RK45")
    # Crítico más rápido que sobreamortiguado
    retorno = {}
    for zeta in (1.0, 2.5):
        p.var_zeta.set(str(zeta))
        simular(app, p)
        t, x = p.ultimo["res"]["t"], p.ultimo["res"]["x"]
        retorno[zeta] = t[np.argmax(np.abs(x) < 0.02 * abs(x[0]))]
    comprobar(S, "Crítico regresa al equilibrio antes que sobreamortiguado",
              retorno[1.0] < retorno[2.5], f"t(2 %): ζ=1 → {retorno[1.0]:.3f} s, ζ=2,5 → {retorno[2.5]:.3f} s")
    # Subamortiguado oscila; sobreamortiguado no cruza cero con v0 = 0
    p.var_zeta.set("0.1"); simular(app, p)
    cruces_sub = np.sum(np.diff(np.sign(p.ultimo["res"]["x"])) != 0)
    p.var_zeta.set("2.5"); simular(app, p)
    cruces_sobre = np.sum(np.diff(np.sign(p.ultimo["res"]["x"][:-1])) != 0)
    comprobar(S, "Subamortiguado oscila y sobreamortiguado no oscila",
              cruces_sub > 10 and cruces_sobre == 0, f"cruces por cero: {cruces_sub} y {cruces_sobre}")

    # Volver a c
    casilla_o_opcion(p, "Ingresar c", ttk.Radiobutton).invoke()
    comprobar(S, "Botón de opción «Ingresar c» reactiva c",
              not p.entrada_c.instate(["disabled"]) and p.entrada_zeta.instate(["disabled"]))
    p.var_m.set("1,5")
    simular(app, p)
    comprobar(S, "Acepta coma decimal (m = 1,5)", np.isclose(p.ultimo["sistema"].m, 1.5))
    p.var_m.set("1.0")

    # Casillas
    simular(app, p)
    n_con = lineas(p.ejes[0])
    casilla_o_opcion(p, "Mostrar solución analítica", ttk.Checkbutton).invoke()
    casilla_o_opcion(p, "Comparar con RK4 propio", ttk.Checkbutton).invoke()
    simular(app, p)
    n_sin = lineas(p.ejes[0])
    comprobar(S, "Casillas «analítica» y «RK4» quitan curvas", n_sin == n_con - 2, f"{n_con} → {n_sin}")
    casilla_o_opcion(p, "Mostrar solución analítica", ttk.Checkbutton).invoke()
    casilla_o_opcion(p, "Comparar con RK4 propio", ttk.Checkbutton).invoke()

    # Superposición y limpiar
    casilla_o_opcion(p, "Superponer simulaciones", ttk.Checkbutton).invoke()
    conteo = []
    for c in ("2", "8", "20"):
        p.var_c.set(c)
        simular(app, p)
        conteo.append(lineas(p.ejes[1]))
    comprobar(S, "Superponer conserva simulaciones anteriores (fase)", conteo[0] < conteo[1] < conteo[2], conteo)
    colores = {l.get_color() for l in p.ejes[1].get_lines()}
    comprobar(S, "Cada simulación superpuesta tiene otro color", len(colores) >= 3, len(colores))
    casilla_o_opcion(p, "Superponer simulaciones", ttk.Checkbutton).invoke()
    p.var_c.set("4")
    boton(p, "Limpiar").invoke(); app.update()
    comprobar(S, "Botón Limpiar borra gráficas y resultados",
              all(lineas(e) == 0 for e in p.ejes) and texto_resultados(p).strip() == "" and p.ultimo is None)

    # Exportar sin simular -> advertencia
    antes = len(DIALOGOS)
    boton(p, "Exportar").invoke()
    comprobar(S, "Exportar sin simular avisa sin fallar",
              any(d[0] == "advertencia" for d in DIALOGOS[antes:]))
    simular(app, p)
    ruta = SALIDA / "auditoria_modulo1.csv"
    PROXIMA_RUTA["guardar"] = str(ruta)
    boton(p, "Exportar").invoke(); app.update()
    tabla = pd.read_csv(ruta)
    columnas = {"tiempo_s", "desplazamiento_m", "velocidad_m_s", "energia_total_J"}
    comprobar(S, "Exportar CSV con tiempo, desplazamiento, velocidad y energía",
              columnas <= set(tabla.columns) and len(tabla) == len(p.ultimo["res"]["t"])
              and np.allclose(tabla["desplazamiento_m"], p.ultimo["res"]["x"], rtol=1e-8, atol=1e-15),
              f"{len(tabla)} filas, {len(tabla.columns)} columnas")
    png = ruta.with_suffix(".png")
    cabecera = png.read_bytes()[:8] if png.exists() else b""
    comprobar(S, "Exportar PNG válido", cabecera == b"\x89PNG\r\n\x1a\n" and png.stat().st_size > 20000,
              f"{png.stat().st_size if png.exists() else 0} bytes")

    # Errores de entrada
    probar_errores(app, p, S, [
        ("m", p.var_m, ""), ("m", p.var_m, "abc"), ("m", p.var_m, "0"), ("m", p.var_m, "-2"),
        ("m", p.var_m, "nan"), ("m", p.var_m, "inf"), ("k", p.var_k, "0"), ("k", p.var_k, "-400"),
        ("c", p.var_c, "-0.1"), ("x₀", p.var_x0, "x"), ("v₀", p.var_v0, "1..2"),
        ("tiempo", p.var_t, "0"), ("tiempo", p.var_t, "-5"), ("tiempo", p.var_t, "1000"),
        ("k (demasiados ciclos)", p.var_k, "1e10"),
    ])
    casilla_o_opcion(p, "Ingresar ζ", ttk.Radiobutton).invoke()
    probar_errores(app, p, S, [("ζ", p.var_zeta, "-0.2"), ("ζ", p.var_zeta, "dos")])
    casilla_o_opcion(p, "Ingresar c", ttk.Radiobutton).invoke()


def modulo2(app):
    """Pruebas del módulo 2 (vibración forzada)."""
    S = "Módulo 2"
    p = app.pestana_forzada
    app.cuaderno.select(p)
    simular(app, p)
    comprobar(S, "Simula con valores por defecto", p.ultimo is not None)
    tipos = {"Fuerza armónica": "armonica", "Desbalance rotatorio": "desbalance",
             "Movimiento de la base": "base"}
    for etiqueta, tipo in tipos.items():
        elegir_combo(p, p.var_tipo, etiqueta)
        activos = {"armonica": p.ent_F0, "desbalance": p.ent_m0, "base": p.ent_Y}
        comprobar(S, f"Lista «{etiqueta}» activa solo sus campos",
                  not activos[tipo].instate(["disabled"])
                  and all(e.instate(["disabled"]) for t, e in activos.items() if t != tipo))
        for r in (0.5, 0.95, 1.0, 1.15, 2.0):
            p.escala_r.set(r)
            app.update()
            simular(app, p)
            d = p.ultimo
            s, exc = d["sistema"], d["exc"]
            r_op = exc.w / s.wn
            z = s.zeta
            if tipo == "armonica":
                X_ref = exc.F0 / s.k * factor_amplificacion(r_op, z)
            elif tipo == "desbalance":
                X_ref = exc.m0 * exc.e / s.m * razon_desbalance(r_op, z)
            else:
                X_ref = abs(exc.Y) * transmisibilidad(r_op, z)
            res = d["res"]
            mitad = res["t"] > 0.6 * res["t"][-1]
            X_sim = np.max(np.abs(res["x"][mitad]))
            debe_avisar = 0.8 < r_op < 1.2
            comprobar(S, f"{etiqueta}, r={r_op:.3f}: RMSE, amplitud estacionaria y aviso",
                      d["rmse"] < 1e-6 and np.isclose(d["X"], X_ref, rtol=1e-9)
                      and np.isclose(X_sim, X_ref, rtol=0.02) and aviso_visible(p) == debe_avisar,
                      f"RMSE={d['rmse']:.1e}, X={d['X']:.4e} m, X_sim={X_sim:.4e} m, "
                      f"aviso={'sí' if aviso_visible(p) else 'no'}")
    # Deslizador actualiza ω
    elegir_combo(p, p.var_tipo, "Fuerza armónica")
    p.escala_r.set(0.5); app.update()
    comprobar(S, "Deslizador r actualiza ω = r·ωn", np.isclose(float(p.var_w.get()), 0.5 * 20.0, rtol=1e-3),
              p.var_w.get())
    # TR < 1 para r > √2
    p.escala_r.set(2.0); app.update(); simular(app, p)
    tr = transmisibilidad(2.0, p.ultimo["sistema"].zeta)
    comprobar(S, "Aislamiento: TR < 1 cuando r > √2", tr < 1, f"TR(2)={tr:.3f}")
    # V y λ
    elegir_combo(p, p.var_tipo, "Movimiento de la base")
    casilla_o_opcion(p, "Calcular ω = 2πV/λ (carretera)", ttk.Checkbutton).invoke()
    p.var_V.set("12.5"); p.var_lam.set("10")
    simular(app, p)
    comprobar(S, "Casilla ω = 2πV/λ calcula ω (V=12,5 m/s, λ=10 m)",
              np.isclose(p.ultimo["exc"].w, 2 * np.pi * 1.25) and p.ent_w.instate(["disabled"]),
              p.var_w.get())
    casilla_o_opcion(p, "Calcular ω = 2πV/λ (carretera)", ttk.Checkbutton).invoke()
    # Resonancia exacta sin amortiguamiento
    elegir_combo(p, p.var_tipo, "Fuerza armónica")
    p.var_c.set("0"); p.var_w.set("20")
    nuevos = simular(app, p)
    d = p.ultimo
    t = d["res"]["t"]
    esperado = 50.0 / (2 * 10 * 20) * t * np.sin(20 * t)
    comprobar(S, "Resonancia exacta sin amortiguamiento (crecimiento lineal)",
              not nuevos and d["rmse"] < 1e-6 and np.allclose(d["an"]["x"], esperado, atol=1e-12)
              and np.isinf(d["X"]) and aviso_visible(p),
              f"RMSE={d['rmse']:.1e}, X={d['X']}")
    p.var_c.set("40")
    # Superposición, limpiar y exportación
    casilla_o_opcion(p, "Superponer simulaciones", ttk.Checkbutton).invoke()
    simular(app, p); n1 = lineas(p.ejes[1])
    p.var_c.set("120"); simular(app, p); n2 = lineas(p.ejes[1])
    comprobar(S, "Superponer agrega la curva M(r) del nuevo ζ", n2 > n1, f"{n1} → {n2}")
    casilla_o_opcion(p, "Superponer simulaciones", ttk.Checkbutton).invoke()
    p.var_c.set("40")
    ruta = SALIDA / "auditoria_modulo2.csv"
    PROXIMA_RUTA["guardar"] = str(ruta)
    boton(p, "Exportar").invoke(); app.update()
    tabla = pd.read_csv(ruta)
    comprobar(S, "Exportar CSV (incluye estacionaria y transitoria) y PNG",
              {"x_estacionaria_m", "x_transitoria_m", "energia_total_J"} <= set(tabla.columns)
              and ruta.with_suffix(".png").exists(), f"{len(tabla.columns)} columnas")
    boton(p, "Limpiar").invoke(); app.update()
    comprobar(S, "Limpiar borra gráficas y la advertencia",
              all(lineas(e) == 0 for e in p.ejes) and not aviso_visible(p))
    # Errores
    probar_errores(app, p, S, [
        ("ω", p.var_w, "0"), ("ω", p.var_w, "-3"), ("c", p.var_c, "-1"), ("m", p.var_m, "0"),
        ("F₀", p.var_F0, "abc"), ("tiempo", p.var_t, "600"),
    ])
    elegir_combo(p, p.var_tipo, "Desbalance rotatorio")
    probar_errores(app, p, S, [("m₀", p.var_m0, "-1"), ("e", p.var_e, "-0.01")])
    elegir_combo(p, p.var_tipo, "Movimiento de la base")
    casilla_o_opcion(p, "Calcular ω = 2πV/λ (carretera)", ttk.Checkbutton).invoke()
    probar_errores(app, p, S, [("V", p.var_V, "0"), ("λ", p.var_lam, "-3")])
    casilla_o_opcion(p, "Calcular ω = 2πV/λ (carretera)", ttk.Checkbutton).invoke()
    elegir_combo(p, p.var_tipo, "Fuerza armónica")


def frecuencia_dominante(t, x):
    """Frecuencia [Hz] del pico del espectro de x(t)."""
    X = np.abs(np.fft.rfft(x - x.mean()))
    f = np.fft.rfftfreq(len(t), t[1] - t[0])
    return f[np.argmax(X)]


def modulo3(app):
    """Pruebas del módulo 3 (2 GDL, cuarto de vehículo)."""
    S = "Módulo 3"
    p = app.pestana_2gdl
    app.cuaderno.select(p)
    simular(app, p)
    d = p.ultimo
    q = d["sistema"]
    w, phi = q.modos()
    a, b, c = q.m1 * q.m2, -((q.k1 + q.k2) * q.m2 + q.k2 * q.m1), q.k1 * q.k2
    w_ref = np.sqrt(np.sort(np.roots([a, b, c])))
    comprobar(S, "Frecuencias de eigh = raíces de det(K − ω²M) = 0",
              np.allclose(w, w_ref, rtol=1e-10), f"f = {w / 2 / np.pi}")
    comprobar(S, "Modo 1 en fase y modo 2 en contrafase",
              phi[0, 0] * phi[1, 0] > 0 and phi[0, 1] * phi[1, 1] < 0)
    comprobar(S, "Respuesta libre: RMSE frente a e^(At)·y0", d["rmse"] < 1e-6, f"{d['rmse']:.2e}")
    # Sin amortiguamiento: energía y superposición modal
    p.var_c1.set("0"); p.var_c2.set("0"); p.var_t.set("2")
    simular(app, p)
    E = p.ultimo["res"]["E"]
    comprobar(S, "C = 0: energía constante y RMSE frente a superposición modal",
              (E.max() - E.min()) / E[0] < 1e-6 and p.ultimo["rmse"] < 1e-6,
              f"ΔE/E={(E.max() - E.min()) / E[0]:.1e}, RMSE={p.ultimo['rmse']:.1e}")
    # Excitar un solo modo
    casilla_o_opcion(p, "Excitar un solo modo", ttk.Checkbutton).invoke()
    for modo in (1, 2):
        casilla_o_opcion(p, f"Modo {modo}", ttk.Radiobutton).invoke()
        p.var_amp.set("0.01")
        p.var_t.set("4" if modo == 1 else "1")
        simular(app, p)
        r = p.ultimo["res"]
        _, phin = p.ultimo["sistema"].modos_normalizados()
        forma = np.outer(phin[:, modo - 1] * 0.01, np.cos(w[modo - 1] * r["t"]))
        fdom = frecuencia_dominante(r["t"], r["x"][1] if modo == 1 else r["x"][0])
        comprobar(S, f"Excitar solo el modo {modo}: forma modal constante y frecuencia f{modo}",
                  np.allclose(r["x"], forma, atol=1e-7)
                  and abs(fdom - w[modo - 1] / 2 / np.pi) < 2 / r["t"][-1],
                  f"f dominante={fdom:.3f} Hz, f{modo}={w[modo - 1] / 2 / np.pi:.3f} Hz")
    casilla_o_opcion(p, "Excitar un solo modo", ttk.Checkbutton).invoke()
    p.var_c1.set("3100"); p.var_c2.set("3000"); p.var_x2.set("0"); p.var_t.set("3.5")
    # Reductor a 20 km/h: comparar con el guion del caso de estudio
    caso = json.loads((RAIZ / "resultados" / "caso_estudio.json").read_text(encoding="utf-8"))
    ref = [f for f in caso["reductor"] if f["V_kmh"] == 20][0]
    elegir_combo(p, p.var_perfil, "Reductor (medio seno)")
    p.var_V.set(str(20 / 3.6)); p.var_h.set("0.075"); p.var_L.set("3"); p.var_m2.set("395")
    p.var_k2.set("29300")
    simular(app, p)
    r = p.ultimo["res"]
    a2 = np.max(np.abs(r["a"][1]))
    x2 = np.max(r["x"][1])
    comprobar(S, "Reductor a 20 km/h: coincide con la tabla del informe",
              np.isclose(a2, ref["a2_pico_m_s2"], rtol=0.01) and np.isclose(x2, ref["x2_max_m"], rtol=0.01),
              f"a2 máx={a2:.3f} (informe {ref['a2_pico_m_s2']:.3f}) m/s², x2 máx={x2:.4f} m")
    comprobar(S, "Reductor: la vía vuelve a cero y la respuesta decae",
              r["y_via"][-1] == 0 and np.max(np.abs(r["x"][1][r["t"] > 3.0])) < 0.2 * x2)
    # Ondulada a 45 km/h
    elegir_combo(p, p.var_perfil, "Carretera ondulada")
    p.var_V.set("12.5"); p.var_Y.set("0.01"); p.var_lam.set("10"); p.var_t.set("8")
    simular(app, p)
    r = p.ultimo["res"]
    amp = np.max(np.abs(r["x"][1][r["t"] > 5]))
    comprobar(S, "Ondulada a 45 km/h: amplificación cercana a la resonancia (> 1,5·Y)",
              amp > 0.015, f"x2 estacionaria={amp * 100:.2f} cm")
    # Superposición, exportación, animación
    casilla_o_opcion(p, "Superponer simulaciones", ttk.Checkbutton).invoke()
    n1 = lineas(p.ejes[0])
    p.var_k2.set("23440"); p.var_c2.set("3000"); simular(app, p)
    comprobar(S, "Superponer compara original y propuesta", lineas(p.ejes[0]) > n1)
    casilla_o_opcion(p, "Superponer simulaciones", ttk.Checkbutton).invoke()
    ruta = SALIDA / "auditoria_modulo3.csv"
    PROXIMA_RUTA["guardar"] = str(ruta)
    boton(p, "Exportar").invoke(); app.update()
    tabla = pd.read_csv(ruta)
    comprobar(S, "Exportar CSV (x1, v1, x2, v2, energía) y PNG",
              {"x1_m", "v1_m_s", "x2_m", "v2_m_s", "energia_total_J"} <= set(tabla.columns)
              and ruta.with_suffix(".png").exists(), f"{len(tabla)} filas")
    tops_antes = [w for w in p.winfo_children() if isinstance(w, tk.Toplevel)]
    boton(p, "Animar movimiento").invoke()
    esperar(app, 1.0)
    tops = [w for w in p.winfo_children() if isinstance(w, tk.Toplevel)]
    comprobar(S, "Animar abre la ventana de animación sin errores",
              len(tops) == len(tops_antes) + 1 and not EXCEPCIONES)
    for w in tops:
        w.destroy()
    # Errores
    elegir_combo(p, p.var_perfil, "Reductor (medio seno)")
    probar_errores(app, p, S, [
        ("m₂", p.var_m2, "-1"), ("k₁", p.var_k1, "0"), ("c₂", p.var_c2, "-5"),
        ("V", p.var_V, "0"), ("L", p.var_L, "0"), ("x₁(0)", p.var_x1, "uno"),
    ])
    casilla_o_opcion(p, "Excitar un solo modo", ttk.Checkbutton).invoke()
    probar_errores(app, p, S, [("amplitud modal", p.var_amp, "abc")])
    casilla_o_opcion(p, "Excitar un solo modo", ttk.Checkbutton).invoke()


def menu(app):
    """Pruebas de la barra de menú, la ayuda y la salida."""
    S = "Menú y ventana"
    barra = app.nametowidget(app.cget("menu"))
    cascadas = [i for i in range(barra.index("end") + 1) if barra.type(i) == "cascade"]
    etiquetas = [barra.entrycget(i, "label") for i in cascadas]
    comprobar(S, "Barra de menú con Archivo y Ayuda", etiquetas == ["Archivo", "Ayuda"], etiquetas)
    archivo = app.nametowidget(barra.entrycget(cascadas[0], "menu"))
    ayuda = app.nametowidget(barra.entrycget(cascadas[1], "menu"))
    op_archivo = [archivo.entrycget(i, "label") for i in range(archivo.index("end") + 1)
                  if archivo.type(i) == "command"]
    comprobar(S, "Archivo: guardar resultados, guardar gráfica, cargar datos y salir",
              len(op_archivo) == 4 and op_archivo[-1] == "Salir", op_archivo)
    # Guardar resultados desde el menú (pestaña 1)
    app.cuaderno.select(app.pestana_libre)
    simular(app, app.pestana_libre)
    ruta = SALIDA / "auditoria_menu.csv"
    PROXIMA_RUTA["guardar"] = str(ruta)
    archivo.invoke(0); app.update()
    comprobar(S, "Archivo › Guardar resultados crea CSV y PNG",
              ruta.exists() and ruta.with_suffix(".png").exists())
    ruta_png = SALIDA / "auditoria_menu_grafica.png"
    PROXIMA_RUTA["guardar"] = str(ruta_png)
    archivo.invoke(1); app.update()
    comprobar(S, "Archivo › Guardar gráfica crea PNG", ruta_png.exists())
    # Cargar datos experimentales (bonificación)
    PROXIMA_RUTA["abrir"] = str(RAIZ / "datos_ejemplo" / "datos_sinteticos_decremento.csv")
    archivo.invoke(2); app.update()
    texto = texto_resultados(app.pestana_libre)
    comprobar(S, "Archivo › Cargar datos experimentales estima ζ (real 0,06)",
              "ζ estimado" in texto and abs(float(texto.split("ζ estimado = δ/√(4π²+δ²) = ")[1].split()[0]) - 0.06) < 0.005,
              [l for l in texto.splitlines() if "ζ estimado" in l])
    malo = SALIDA / "malo.csv"
    malo.write_text("solo_una_columna\n1\n2\n", encoding="utf-8")
    PROXIMA_RUTA["abrir"] = str(malo)
    antes = len(DIALOGOS)
    archivo.invoke(2); app.update()
    comprobar(S, "CSV experimental inválido muestra error sin cerrar",
              any(d[0] == "error" for d in DIALOGOS[antes:]) and app.winfo_exists())
    # Ayuda
    tops_antes = [w for w in app.winfo_children() if isinstance(w, tk.Toplevel)]
    ayuda.invoke(0); app.update()
    tops = [w for w in app.winfo_children() if isinstance(w, tk.Toplevel)]
    comprobar(S, "Ayuda › Instrucciones abre una ventana con el texto de ayuda", len(tops) == len(tops_antes) + 1)
    for w in tops:
        w.destroy()
    antes = len(DIALOGOS)
    ayuda.invoke(1); app.update()
    comprobar(S, "Ayuda › Acerca de muestra información",
              any(d[0] == "info" and d[1] == "Acerca de" for d in DIALOGOS[antes:]))
    # Salir: cancelar y confirmar
    RESPUESTA_SALIR["valor"] = False
    archivo.invoke(4); app.update()
    comprobar(S, "Archivo › Salir pide confirmación y Cancelar mantiene la app", bool(app.winfo_exists()))
    comprobar(S, "Ninguna excepción no controlada durante toda la auditoría", not EXCEPCIONES,
              EXCEPCIONES[:2])
    RESPUESTA_SALIR["valor"] = True
    archivo.invoke(4)


def main():
    """Ejecuta toda la auditoría y guarda auditoria_gui.json."""
    app = VentanaPrincipal()
    app.report_callback_exception = lambda *e: EXCEPCIONES.append("".join(traceback.format_exception(*e)))
    app.update()
    comprobar("Arranque", "La ventana principal abre con 3 pestañas", len(app.cuaderno.tabs()) == 3,
              [app.cuaderno.tab(t, "text").strip() for t in app.cuaderno.tabs()])
    tipos = {type(w).__name__ for w in widgets(app)}
    controles = {"Entry", "Scale", "Combobox", "Checkbutton", "Radiobutton", "Button"} & tipos
    comprobar("Arranque", "Al menos 5 tipos de controles", len(controles) >= 5, sorted(controles))
    comprobar("Arranque", "Gráficas incrustadas con barra de navegación",
              any(type(w).__name__ == "NavigationToolbar2Tk" for w in widgets(app)))
    try:
        modulo1(app)
        modulo2(app)
        modulo3(app)
        menu(app)
    except Exception:
        comprobar("Auditoría", "Ejecución del guion", False, traceback.format_exc())
    try:
        app.update()
        vivo = app.winfo_exists()
    except tk.TclError:
        vivo = False
    comprobar("Menú y ventana", "Archivo › Salir con Aceptar cierra la aplicación", not vivo)

    total = len(RESULTADOS)
    fallidas = [r for r in RESULTADOS if r["estado"] != "APROBADO"]
    (SALIDA / "auditoria_gui.json").write_text(json.dumps(RESULTADOS, indent=1, ensure_ascii=False),
                                               encoding="utf-8")
    print(f"\nTOTAL: {total} comprobaciones, {total - len(fallidas)} aprobadas, {len(fallidas)} fallidas")
    sys.exit(1 if fallidas else 0)


if __name__ == "__main__":
    main()
