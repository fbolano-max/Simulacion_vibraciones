"""Genera capturas de pantalla reales de la aplicación (para el informe y el manual).

Requiere un servidor X (en Linux sin pantalla: ``xvfb-run``) y las
utilidades ``import`` (ImageMagick) y ``xdotool``.

Uso:
    xvfb-run -s "-screen 0 1400x900x24" python herramientas/capturas.py carpeta_salida
"""

import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tkinter import messagebox  # noqa: E402
from simulador.interfaz import VentanaPrincipal  # noqa: E402

SALIDA = Path(sys.argv[1] if len(sys.argv) > 1 else "capturas")
SALIDA.mkdir(parents=True, exist_ok=True)


def esperar(app, segundos=0.6):
    """Procesa eventos hasta que termine la simulación en curso."""
    while app.ocupado:
        app.update()
        time.sleep(0.02)
    fin = time.time() + segundos
    while time.time() < fin:
        app.update()
        time.sleep(0.02)


def capturar(app, nombre):
    """Guarda una captura de la ventana principal."""
    app.update()
    capturar_pantalla(nombre)


def capturar_pantalla(nombre):
    """Captura toda la pantalla (incluye cuadros de diálogo)."""
    destino = SALIDA / f"{nombre}.png"
    subprocess.run(["import", "-window", "root", str(destino)], check=True)
    print("captura:", destino)


def poner(var, valor):
    """Escribe un valor en un campo de texto."""
    var.set(str(valor))


def main():
    """Abre la aplicación, ejecuta cada caso y guarda las capturas."""
    app = VentanaPrincipal()
    app.geometry("1400x900+0+0")
    esperar(app, 1.0)

    # ---- Módulo 1: subamortiguado + superposición de los tres regímenes
    p = app.pestana_libre
    app.cuaderno.select(p)
    p.var_modo_c.set("zeta"); p._modo_amortiguamiento()
    for i, z in enumerate((0.1, 1.0, 2.0)):
        poner(p.var_zeta, z)
        p.var_superponer.set(i > 0)
        p.var_rk4.set(i == 0)
        p.simular(); esperar(app)
    capturar(app, "gui_modulo1_superposicion")
    p.var_superponer.set(False); p.var_rk4.set(True)
    poner(p.var_zeta, 0.1)
    p.simular(); esperar(app)
    capturar(app, "gui_modulo1")
    p.exportar(SALIDA / "ejemplo_modulo1.csv")

    # ---- Bonificación: decremento logarítmico desde CSV (datos sintéticos)
    p.cargar_experimental(Path(__file__).resolve().parents[1] / "datos_ejemplo"
                          / "datos_sinteticos_decremento.csv")
    esperar(app)
    capturar(app, "gui_decremento")

    # ---- Error de entrada: masa negativa (se cierra el cuadro con xdotool)
    poner(p.var_m, -2)
    app.after(1500, lambda: capturar_pantalla("gui_error_entrada"))
    app.after(2200, lambda: subprocess.run(["xdotool", "key", "Return"]))
    p.simular()
    esperar(app, 0.5)
    poner(p.var_m, "abc")
    app.after(1500, lambda: capturar_pantalla("gui_error_texto"))
    app.after(2200, lambda: subprocess.run(["xdotool", "key", "Return"]))
    p.simular()
    esperar(app, 0.5)
    poner(p.var_m, 1.0)

    # ---- Módulo 2: fuerza armónica cerca de resonancia
    p = app.pestana_forzada
    app.cuaderno.select(p)
    p.escala_r.set(0.95); p._r_movido(0.95)
    p.simular(); esperar(app)
    capturar(app, "gui_modulo2_resonancia")
    p.exportar(SALIDA / "ejemplo_modulo2.csv")
    p.var_tipo.set("Desbalance rotatorio"); p._tipo_cambiado()
    p.escala_r.set(2.0); p._r_movido(2.0)
    p.simular(); esperar(app)
    capturar(app, "gui_modulo2_desbalance")
    p.var_tipo.set("Movimiento de la base"); p._tipo_cambiado()
    p.escala_r.set(1.5); p._r_movido(1.5)
    p.simular(); esperar(app)
    capturar(app, "gui_modulo2_base")

    # ---- Módulo 3: vibración libre y reductor
    p = app.pestana_2gdl
    app.cuaderno.select(p)
    p.simular(); esperar(app)
    capturar(app, "gui_modulo3_libre")
    p.var_perfil.set("Reductor (medio seno)")
    p.var_x2.set("0")
    p.var_t.set("3")
    p.simular(); esperar(app)
    capturar(app, "gui_modulo3_reductor")
    p.exportar(SALIDA / "ejemplo_modulo3.csv")
    p.animar(); esperar(app, 2.0)
    capturar_pantalla("gui_animacion")
    for hijo in p.winfo_children():
        if hijo.winfo_class() == "Toplevel":
            hijo.destroy()
    p.var_perfil.set("Ninguna (vibración libre)")
    p.var_modo_solo.set(True); p.var_modo.set(2); p.var_amp.set("0.01")
    p.var_c1.set("0"); p.var_c2.set("0"); p.var_t.set("0.5")
    p.simular(); esperar(app)
    capturar(app, "gui_modulo3_modo2")

    # ---- Caso de estudio: carretera ondulada con el modelo de 1 GDL (módulo 2)
    p = app.pestana_forzada
    app.cuaderno.select(p)
    p.var_tipo.set("Movimiento de la base"); p.var_usar_V.set(True); p._tipo_cambiado()
    for var, val in ((p.var_m, 395), (p.var_k, 29300), (p.var_c, 3000), (p.var_Y, 0.01),
                     (p.var_V, 12.5), (p.var_lam, 10), (p.var_t, 10), (p.var_x0, 0), (p.var_v0, 0)):
        poner(var, val)
    p.simular(); esperar(app)
    capturar(app, "gui_caso_ondulada")

    # ---- Caso de estudio: original vs propuesta en el reductor (módulo 3)
    p = app.pestana_2gdl
    app.cuaderno.select(p)
    p.var_modo_solo.set(False)
    p.var_perfil.set("Reductor (medio seno)")
    for var, val in ((p.var_m1, 38), (p.var_m2, 395), (p.var_k1, 290000), (p.var_c1, 3100),
                     (p.var_k2, 29300), (p.var_c2, 3000), (p.var_x1, 0), (p.var_x2, 0),
                     (p.var_V, 5.556), (p.var_h, 0.075), (p.var_L, 3.0), (p.var_t, 3.5)):
        poner(var, val)
    p.var_superponer.set(False)
    p.simular(); esperar(app)
    poner(p.var_k2, 23440); poner(p.var_c2, 3000)
    p.var_superponer.set(True)
    p.simular(); esperar(app)
    capturar(app, "gui_caso_propuesta")
    p.var_superponer.set(False)

    # ---- Menú de ayuda
    app.instrucciones(); esperar(app, 0.8)
    capturar_pantalla("gui_ayuda")

    app.destroy()


if __name__ == "__main__":
    main()
