"""Interfaz gráfica del simulador (Tkinter/ttk + Matplotlib incrustado).

Es la única capa que importa Tkinter. Toda la física está en ``modelo.py``
y todos los cálculos en ``solucionador.py``.

Clases
------
VentanaPrincipal : ventana con menú, pestañas, barra de estado y progreso.
PestanaBase      : estructura común de cada pestaña (panel de parámetros a la
                   izquierda, gráficas a la derecha, botones y exportación).
PestanaLibre     : Módulo 1, vibración libre de 1 GDL.
PestanaForzada   : Módulo 2, vibración forzada de 1 GDL.
Pestana2GDL      : Módulo 3, sistema de 2 GDL (cuarto de vehículo).
"""

import queue
import threading
import tkinter as tk
from tkinter import ttk, messagebox, filedialog

import numpy as np
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib import animation

from .modelo import (SistemaVibratorio, Excitacion, Sistema2GDL, PerfilCarretera,
                     factor_amplificacion, transmisibilidad, razon_desbalance,
                     angulo_fase, angulo_fase_base, pico_resonancia,
                     cerca_de_resonancia)
from .solucionador import Solucionador
from . import exportar

# Paleta elegida para todas las gráficas (no se usan los colores por defecto)
COLOR_NUM = "#1f4e79"      # solución numérica
COLOR_AN = "#e07a1f"       # solución analítica
COLOR_RK4 = "#2e8b57"      # RK4 propio
COLOR_EC = "#c0392b"       # energía cinética
COLOR_EP = "#2471a3"       # energía potencial
COLOR_E = "#1b1b1b"        # energía total
COLOR_VIA = "#7f8c8d"      # perfil de la vía
CICLO = ["#1f4e79", "#c0392b", "#2e8b57", "#8e44ad", "#d68910", "#17a589", "#5d6d7e"]

T_MAX = 500.0              # tiempo máximo de simulación permitido [s]

TEXTO_AYUDA = """INSTRUCCIONES DE USO

1. Elija la pestaña del módulo: vibración libre, vibración forzada o
   sistema de 2 GDL (cuarto de vehículo).
2. Escriba los parámetros en el panel izquierdo. Las unidades (SI) están
   junto a cada campo. Puede usar punto o coma decimal.
3. Presione «Simular». Las gráficas y los resultados aparecen a la derecha.
4. Para comparar, marque «Superponer simulaciones», cambie un parámetro y
   vuelva a simular: las curvas anteriores se conservan.
5. «Limpiar» borra gráficas y resultados. «Exportar» guarda los datos en
   CSV y la figura en PNG (también desde el menú Archivo).
6. La barra de herramientas bajo las gráficas permite hacer zoom, mover
   y guardar la imagen.
7. Si un dato no es válido (texto, m ≤ 0, k ≤ 0, c < 0, ...), aparece un
   mensaje de error y la aplicación sigue abierta.

Módulo 1: c puede ingresarse directamente o mediante ζ (deslizador).
Módulo 2: el sistema avisa cuando 0,8 < r < 1,2 (zona de resonancia).
Módulo 3: la masa 1 está unida al soporte (rueda) y la masa 2 a la masa 1
(carrocería). Puede excitar un solo modo o simular un reductor o una
carretera ondulada. «Animar» muestra el movimiento de las masas.
Archivo > Cargar datos experimentales estima ζ por decremento logarítmico.
"""


def leer_numero(var, nombre):
    """Lee un número de un campo de texto aceptando coma o punto decimal.

    Raises
    ------
    ValueError
        Si el campo está vacío o no es numérico.
    """
    texto = var.get().strip().replace(",", ".")
    if texto == "":
        raise ValueError(f"El campo «{nombre}» está vacío.")
    try:
        valor = float(texto)
    except ValueError:
        raise ValueError(f"El campo «{nombre}» debe ser un número "
                         f"(se escribió «{var.get()}»).")
    if not np.isfinite(valor):
        raise ValueError(f"El campo «{nombre}» debe ser un número finito.")
    return valor


def leer_tiempo(var):
    """Lee y valida el tiempo de simulación 0 < t <= T_MAX [s]."""
    t = leer_numero(var, "tiempo de simulación")
    if t <= 0 or t > T_MAX:
        raise ValueError(f"El tiempo de simulación debe estar entre 0 y {T_MAX:g} s.")
    return t


MAX_CICLOS = 5000          # ciclos máximos del periodo más corto por simulación


def numero_puntos(t_final, periodo_min):
    """Puntos de salida: al menos 40 por periodo más corto (2 000 a 200 000).

    Raises
    ------
    ValueError
        Si el tiempo abarca más de MAX_CICLOS periodos (cálculo demasiado largo).
    """
    ciclos = t_final / periodo_min
    if ciclos > MAX_CICLOS:
        raise ValueError(f"El tiempo de simulación abarca {ciclos:,.0f} ciclos del periodo más "
                         f"corto ({periodo_min:.3g} s). Reduzca el tiempo a menos de "
                         f"{MAX_CICLOS * periodo_min:.3g} s.")
    return int(min(200000, max(2000, 40 * ciclos)))


def fmt(valor, dec=4):
    """Formatea un número para el panel de resultados."""
    if isinstance(valor, str):
        return valor
    if valor is None or not np.isfinite(valor):
        return "—"
    return f"{valor:.{dec}g}"


class PanelDesplazable(ttk.Frame):
    """Marco con barra de desplazamiento vertical para el panel de parámetros."""

    def __init__(self, padre, ancho=372):
        super().__init__(padre)
        self.lienzo = tk.Canvas(self, width=ancho, highlightthickness=0)
        barra = ttk.Scrollbar(self, orient="vertical", command=self.lienzo.yview)
        self.interior = ttk.Frame(self.lienzo)
        self.interior.bind("<Configure>", lambda e: self.lienzo.configure(
            scrollregion=self.lienzo.bbox("all")))
        self.lienzo.create_window((0, 0), window=self.interior, anchor="nw")
        self.lienzo.configure(yscrollcommand=barra.set)
        self.lienzo.pack(side="left", fill="y", expand=False)
        barra.pack(side="right", fill="y")
        self.lienzo.bind("<Enter>", self._activar_rueda)
        self.lienzo.bind("<Leave>", self._desactivar_rueda)

    def _activar_rueda(self, _evento):
        # Windows/macOS usan <MouseWheel>; Linux usa <Button-4>/<Button-5>
        self.lienzo.bind_all("<MouseWheel>", self._rueda)
        self.lienzo.bind_all("<Button-4>", lambda e: self.lienzo.yview_scroll(-1, "units"))
        self.lienzo.bind_all("<Button-5>", lambda e: self.lienzo.yview_scroll(1, "units"))

    def _desactivar_rueda(self, _evento):
        for evento in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            self.lienzo.unbind_all(evento)

    def _rueda(self, evento):
        self.lienzo.yview_scroll(int(-evento.delta / 120), "units")


class PestanaBase(ttk.Frame):
    """Estructura común: parámetros a la izquierda y gráficas a la derecha.

    Las subclases implementan:
        crear_controles() -> agrega campos al panel izquierdo
        calcular()        -> lee entradas y devuelve una función sin argumentos
                             que hace el cálculo (se ejecuta en un hilo)
        dibujar(datos)    -> actualiza gráficas y resultados (hilo principal)
        tabla_exportar()  -> DataFrame con los últimos resultados
    """

    filas_graficas = 2
    columnas_graficas = 2

    def __init__(self, padre, ventana):
        super().__init__(padre)
        self.ventana = ventana
        self.solucionador = Solucionador()
        self.ultimo = None          # últimos resultados (para exportar)
        self.n_simulaciones = 0     # contador para colores al superponer
        self.var_superponer = tk.BooleanVar(value=False)

        # --- Panel izquierdo de parámetros
        self.panel = PanelDesplazable(self)
        self.panel.pack(side="left", fill="y", padx=(6, 2), pady=6)
        self.controles = self.panel.interior
        self.fila = 0

        # --- Panel derecho: figura + barra de navegación + resultados
        derecho = ttk.Frame(self)
        derecho.pack(side="left", fill="both", expand=True, padx=(2, 6), pady=6)
        # El cuadro de resultados se empaca antes que la figura para que
        # siempre conserve su altura.
        self.aviso = tk.Label(derecho, text="", fg="white", bg="#c0392b",
                              font=("TkDefaultFont", 10, "bold"))
        self.texto = tk.Text(derecho, height=7, wrap="word", font=("Courier", 10))
        self.texto.pack(side="bottom", fill="x")
        self.figura = Figure(figsize=(9.5, 5.6), dpi=100, constrained_layout=True)
        self.ejes = [self.figura.add_subplot(self.filas_graficas, self.columnas_graficas, i + 1)
                     for i in range(self.filas_graficas * self.columnas_graficas)]
        self.lienzo = FigureCanvasTkAgg(self.figura, master=derecho)
        barra_nav = NavigationToolbar2Tk(self.lienzo, derecho, pack_toolbar=False)
        barra_nav.update()
        barra_nav.pack(side="bottom", fill="x")
        self.lienzo.get_tk_widget().pack(side="top", fill="both", expand=True)

        self.crear_controles()
        self.crear_botones()
        self.preparar_ejes()
        self.lienzo.draw()

    # ------------------------------------------------------------------
    # Ayudas para construir el panel de parámetros
    # ------------------------------------------------------------------
    def titulo(self, texto):
        """Agrega un subtítulo al panel de parámetros."""
        ttk.Label(self.controles, text=texto, font=("TkDefaultFont", 10, "bold")).grid(
            row=self.fila, column=0, columnspan=3, sticky="w", pady=(8, 2))
        self.fila += 1

    def campo(self, etiqueta, unidad, defecto):
        """Campo de texto con su unidad visible. Devuelve (StringVar, Entry)."""
        var = tk.StringVar(value=str(defecto))
        ttk.Label(self.controles, text=etiqueta).grid(row=self.fila, column=0, sticky="w", padx=2)
        entrada = ttk.Entry(self.controles, textvariable=var, width=11)
        entrada.grid(row=self.fila, column=1, sticky="ew", padx=2, pady=1)
        ttk.Label(self.controles, text=unidad, foreground="#555555").grid(
            row=self.fila, column=2, sticky="w")
        self.fila += 1
        return var, entrada

    def casilla(self, texto, valor=False, comando=None):
        """Casilla de verificación. Devuelve su BooleanVar."""
        var = tk.BooleanVar(value=valor)
        ttk.Checkbutton(self.controles, text=texto, variable=var, command=comando).grid(
            row=self.fila, column=0, columnspan=3, sticky="w", pady=1)
        self.fila += 1
        return var

    def lista(self, etiqueta, opciones, defecto, comando=None):
        """Lista desplegable (ttk.Combobox). Devuelve su StringVar."""
        var = tk.StringVar(value=defecto)
        ttk.Label(self.controles, text=etiqueta).grid(row=self.fila, column=0, sticky="w")
        combo = ttk.Combobox(self.controles, textvariable=var, values=opciones,
                             state="readonly", width=22)
        combo.grid(row=self.fila, column=1, columnspan=2, sticky="ew", pady=2)
        if comando:
            combo.bind("<<ComboboxSelected>>", lambda e: comando())
        self.fila += 1
        return var

    def crear_botones(self):
        """Botones Simular, Limpiar y Exportar al final del panel."""
        marco = ttk.Frame(self.controles)
        marco.grid(row=self.fila, column=0, columnspan=3, pady=(12, 4), sticky="ew")
        self.fila += 1
        ttk.Button(marco, text="Simular", command=self.simular).pack(side="left", expand=True, fill="x", padx=1)
        ttk.Button(marco, text="Limpiar", command=self.limpiar).pack(side="left", expand=True, fill="x", padx=1)
        ttk.Button(marco, text="Exportar", command=self.exportar).pack(side="left", expand=True, fill="x", padx=1)

    # ------------------------------------------------------------------
    # Flujo de simulación (con hilo y barra de progreso)
    # ------------------------------------------------------------------
    def simular(self):
        """Valida las entradas, calcula en un hilo y luego dibuja."""
        try:
            tarea = self.calcular()
        except ValueError as error:
            messagebox.showerror("Entrada no válida", str(error), parent=self)
            self.ventana.estado(f"Error de entrada: {error}")
            return
        self.ventana.ejecutar(tarea, self._terminar)

    def _terminar(self, datos, error):
        if error is not None:
            messagebox.showerror("Error de cálculo", str(error), parent=self)
            self.ventana.estado(f"Error: {error}")
            return
        if not self.var_superponer.get():
            self.preparar_ejes()
            self.n_simulaciones = 0
        self.dibujar(datos)
        self.n_simulaciones += 1
        self.ultimo = datos
        self.lienzo.draw_idle()
        self.ventana.estado("Simulación terminada.")

    def color(self):
        """Color de la simulación actual (cambia al superponer)."""
        return CICLO[self.n_simulaciones % len(CICLO)]

    def limpiar(self):
        """Borra gráficas, resultados y el historial de superposición."""
        self.preparar_ejes()
        self.n_simulaciones = 0
        self.ultimo = None
        self.texto.delete("1.0", "end")
        self.aviso.pack_forget()
        self.lienzo.draw_idle()
        self.ventana.estado("Gráficas y resultados borrados.")

    def mostrar_resultados(self, lineas):
        """Escribe las líneas de resultados en el cuadro de texto."""
        self.texto.delete("1.0", "end")
        self.texto.insert("end", "\n".join(lineas))

    def mostrar_aviso(self, texto):
        """Muestra u oculta la franja roja de advertencia."""
        if texto:
            self.aviso.configure(text=texto)
            self.aviso.pack(side="bottom", fill="x", after=self.texto)
        else:
            self.aviso.pack_forget()

    @staticmethod
    def formato_eje(eje, titulo, xlabel, ylabel):
        """Aplica título, rótulos con unidades y rejilla a un eje."""
        eje.set_title(titulo, fontsize=10)
        eje.set_xlabel(xlabel)
        eje.set_ylabel(ylabel)
        eje.grid(True, alpha=0.35)

    # ------------------------------------------------------------------
    # Exportación
    # ------------------------------------------------------------------
    def exportar(self, ruta=None):
        """Exporta los resultados a CSV y la figura a PNG (mismo nombre)."""
        if self.ultimo is None:
            messagebox.showwarning("Exportar", "Primero ejecute una simulación.", parent=self)
            return None
        if ruta is None:
            ruta = filedialog.asksaveasfilename(
                parent=self, title="Exportar resultados", defaultextension=".csv",
                filetypes=[("Archivo CSV", "*.csv")], initialfile=self.nombre_archivo)
            if not ruta:
                return None
        try:
            ruta_csv = exportar.guardar_csv(self.tabla_exportar(), ruta)
            ruta_png = exportar.guardar_png(self.figura, ruta_csv.with_suffix(".png"))
        except OSError as error:
            messagebox.showerror("Exportar", f"No se pudo guardar: {error}", parent=self)
            return None
        self.ventana.estado(f"Guardado: {ruta_csv.name} y {ruta_png.name}")
        return ruta_csv, ruta_png

    def exportar_png(self, ruta=None):
        """Guarda solo la figura actual en PNG."""
        if ruta is None:
            ruta = filedialog.asksaveasfilename(
                parent=self, title="Guardar gráfica", defaultextension=".png",
                filetypes=[("Imagen PNG", "*.png")], initialfile=self.nombre_archivo)
            if not ruta:
                return None
        ruta = exportar.guardar_png(self.figura, ruta)
        self.ventana.estado(f"Gráfica guardada: {ruta.name}")
        return ruta


# ======================================================================
# Módulo 1: vibración libre
# ======================================================================
class PestanaLibre(PestanaBase):
    """Módulo 1: vibración libre de 1 GDL con comparación numérica/analítica."""

    nombre_archivo = "vibracion_libre"

    def crear_controles(self):
        """Crea los campos, listas, casillas y deslizadores del panel izquierdo."""
        self.titulo("Parámetros del sistema")
        self.var_m, _ = self.campo("Masa m", "kg", 1.0)
        self.var_k, _ = self.campo("Rigidez k", "N/m", 400.0)

        self.titulo("Amortiguamiento")
        self.var_modo_c = tk.StringVar(value="c")
        ttk.Radiobutton(self.controles, text="Ingresar c", variable=self.var_modo_c,
                        value="c", command=self._modo_amortiguamiento).grid(
            row=self.fila, column=0, sticky="w")
        ttk.Radiobutton(self.controles, text="Ingresar ζ", variable=self.var_modo_c,
                        value="zeta", command=self._modo_amortiguamiento).grid(
            row=self.fila, column=1, sticky="w")
        self.fila += 1
        self.var_c, self.entrada_c = self.campo("Coef. c", "N·s/m", 4.0)
        self.var_zeta, self.entrada_zeta = self.campo("Razón ζ", "–", 0.1)
        self.escala_zeta = tk.Scale(self.controles, from_=0.0, to=3.0, resolution=0.01,
                                    orient="horizontal", label="Deslizador de ζ",
                                    command=lambda v: self.var_zeta.set(v), length=220)
        self.escala_zeta.set(0.1)
        self.escala_zeta.grid(row=self.fila, column=0, columnspan=3, sticky="ew")
        self.fila += 1

        self.titulo("Condiciones iniciales y tiempo")
        self.var_x0, _ = self.campo("x₀", "m", 0.02)
        self.var_v0, _ = self.campo("v₀", "m/s", 0.0)
        self.var_t, _ = self.campo("Tiempo", "s", 5.0)

        self.titulo("Opciones")
        self.var_metodo = self.lista("Método", ["RK45", "RK23", "DOP853", "LSODA"], "RK45")
        self.var_analitica = self.casilla("Mostrar solución analítica", True)
        self.var_rk4 = self.casilla("Comparar con RK4 propio", True)
        self.var_superponer = self.casilla("Superponer simulaciones", False)
        self._modo_amortiguamiento()

    def _modo_amortiguamiento(self):
        """Activa el campo c o el de ζ según el botón de opción."""
        if self.var_modo_c.get() == "c":
            self.entrada_c.state(["!disabled"])
            self.entrada_zeta.state(["disabled"])
            self.escala_zeta.configure(state="disabled")
        else:
            self.entrada_c.state(["disabled"])
            self.entrada_zeta.state(["!disabled"])
            self.escala_zeta.configure(state="normal")

    def preparar_ejes(self):
        """Borra las gráficas y les pone títulos, rótulos con unidades y rejilla."""
        for eje in self.ejes:
            eje.clear()
        self.formato_eje(self.ejes[0], "Desplazamiento", "Tiempo t [s]", "x [m]")
        self.formato_eje(self.ejes[1], "Diagrama de fase", "x [m]", "ẋ [m/s]")
        self.formato_eje(self.ejes[2], "Energía mecánica", "Tiempo t [s]", "Energía [J]")
        self.formato_eje(self.ejes[3], "Error numérico − analítico", "Tiempo t [s]", "x_num − x_an [m]")

    def leer_sistema(self):
        """Construye el SistemaVibratorio a partir de las entradas."""
        m = leer_numero(self.var_m, "masa m")
        k = leer_numero(self.var_k, "rigidez k")
        x0 = leer_numero(self.var_x0, "x₀")
        v0 = leer_numero(self.var_v0, "v₀")
        if self.var_modo_c.get() == "c":
            c = leer_numero(self.var_c, "coeficiente c")
            return SistemaVibratorio(m, k, c, x0, v0)
        zeta = leer_numero(self.var_zeta, "razón ζ")
        return SistemaVibratorio.desde_zeta(m, k, zeta, x0, v0)

    def calcular(self):
        """Lee y valida las entradas; devuelve la tarea de cálculo que se ejecuta en un hilo.

        Raises
        ------
        ValueError
            Si algún dato no es numérico o es físicamente imposible.
        """
        sistema = self.leer_sistema()
        t_final = leer_tiempo(self.var_t)
        metodo = self.var_metodo.get()
        usar_rk4 = self.var_rk4.get()
        n = numero_puntos(t_final, sistema.Tn)
        if usar_rk4:
            n = max(n, int(min(200000, 200 * t_final / sistema.Tn)))
        sol = Solucionador(metodo=metodo, n_puntos=n)

        def tarea():
            """Cálculo numérico y analítico (se ejecuta en un hilo aparte)."""
            res = sol.resolver_1gdl(sistema, t_final)
            xa, va = sol.libre_analitica(sistema, res["t"])
            datos = {"sistema": sistema, "res": res, "xa": xa, "va": va,
                     "rmse": sol.rmse(res["x"], xa), "metodo": metodo}
            if usar_rk4:
                r4 = sol.resolver_1gdl(sistema, t_final, metodo="RK4 propio")
                datos["rk4"] = r4
                datos["rmse_rk4"] = sol.rmse(r4["x"], xa)
            return datos
        return tarea

    def dibujar(self, d):
        """Dibuja los resultados en las cuatro gráficas y escribe el cuadro de resultados."""
        s, res = d["sistema"], d["res"]
        t = res["t"]
        col = self.color()
        etiqueta = f"ζ={s.zeta:.3g}, ωn={s.wn:.3g}"
        e0, e1, e2, e3 = self.ejes
        e0.plot(t, res["x"], color=col, lw=1.6, label=f"{d['metodo']} ({etiqueta})")
        if self.var_analitica.get():
            e0.plot(t, d["xa"], "--", color=COLOR_AN if self.n_simulaciones == 0 else col,
                    lw=1.2, label="Analítica")
        if "rk4" in d:
            e0.plot(t, d["rk4"]["x"], ":", color=COLOR_RK4, lw=1.4, label="RK4 propio")
            e3.plot(t, d["rk4"]["x"] - d["xa"], color=COLOR_RK4, lw=1.0, label="RK4 propio")
        e3.plot(t, res["x"] - d["xa"], color=col, lw=1.0, label=d["metodo"])
        e1.plot(res["x"], res["v"], color=col, lw=1.2, label=etiqueta)
        e1.plot(res["x"][0], res["v"][0], "o", color=col, ms=5)
        if self.n_simulaciones == 0:
            e2.plot(t, res["Ec"], color=COLOR_EC, lw=1.0, label="E cinética")
            e2.plot(t, res["Ep"], color=COLOR_EP, lw=1.0, label="E potencial")
            e2.plot(t, res["E"], color=COLOR_E, lw=1.8, label="E total")
        else:
            e2.plot(t, res["E"], color=col, lw=1.6, label=f"E total ({etiqueta})")
        for eje in self.ejes:
            eje.legend(fontsize=7, loc="best")
        e0.set_xlim(0, t[-1])
        e2.set_xlim(0, t[-1])
        e3.set_xlim(0, t[-1])
        e3.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))

        E0 = res["E"][0]
        var_E = (res["E"].max() - res["E"].min()) / E0 if E0 > 0 else np.nan
        lineas = [
            f"Tipo de amortiguamiento: {s.tipo_amortiguamiento()}",
            f"ωn = {fmt(s.wn)} rad/s   fn = {fmt(s.fn)} Hz   Tn = {fmt(s.Tn)} s",
            f"cc = {fmt(s.cc)} N·s/m   c = {fmt(s.c)} N·s/m   ζ = {fmt(s.zeta)}   ωd = {fmt(s.wd)} rad/s",
            f"RMSE ({d['metodo']} vs analítica) = {d['rmse']:.3e} m",
        ]
        if "rmse_rk4" in d:
            lineas.append(f"RMSE (RK4 propio vs analítica)  = {d['rmse_rk4']:.3e} m")
        if s.c == 0:
            lineas.append(f"Variación relativa de E (debe ser ≈ 0): {var_E:.2e}")
        else:
            lineas.append(f"Energía disipada en {t[-1]:g} s: {E0 - res['E'][-1]:.4g} J "
                          f"({100 * (E0 - res['E'][-1]) / E0:.1f} % de E₀)" if E0 > 0 else "")
        self.mostrar_resultados(lineas)

    def tabla_exportar(self):
        """Devuelve un DataFrame con los resultados de la última simulación."""
        return exportar.resultados_1gdl_a_tabla(self.ultimo["res"], self.ultimo["xa"])

    def cargar_experimental(self, ruta=None):
        """Bonificación: estima ζ por decremento logarítmico desde un CSV."""
        if ruta is None:
            ruta = filedialog.askopenfilename(parent=self, title="Datos experimentales",
                                              filetypes=[("Archivo CSV", "*.csv")])
            if not ruta:
                return None
        try:
            t, x = exportar.leer_datos_experimentales(ruta)
            r = Solucionador.decremento_logaritmico(t, x)
        except (ValueError, OSError) as error:
            messagebox.showerror("Datos experimentales", str(error), parent=self)
            return None
        self.preparar_ejes()
        self.n_simulaciones = 0
        e0 = self.ejes[0]
        e0.set_title("Datos experimentales y picos detectados", fontsize=10)
        e0.plot(t, x, ".", color="#5d6d7e", ms=2, label="Datos experimentales")
        e0.set_xlim(t[0], t[-1])
        e0.plot(r["t_picos"], r["x_picos"], "v", color="#c0392b", ms=6, label="Picos")
        e0.legend(fontsize=7)
        self.lienzo.draw_idle()
        self.mostrar_resultados([
            "DECREMENTO LOGARÍTMICO (datos experimentales)",
            f"Picos usados: {r['n_picos']}   δ = {r['delta']:.4f}",
            f"ζ estimado = δ/√(4π²+δ²) = {r['zeta']:.4f}",
            f"Periodo amortiguado Td = {r['Td']:.4f} s  →  ωd = {2 * np.pi / r['Td']:.4f} rad/s",
        ])
        self.ventana.estado("ζ estimado por decremento logarítmico.")
        return r


# ======================================================================
# Módulo 2: vibración forzada
# ======================================================================
class PestanaForzada(PestanaBase):
    """Módulo 2: vibración forzada armónica, desbalance o movimiento de base."""

    nombre_archivo = "vibracion_forzada"
    TIPOS = {"Fuerza armónica": "armonica", "Desbalance rotatorio": "desbalance",
             "Movimiento de la base": "base"}
    ZETAS = (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0)

    def crear_controles(self):
        """Crea los campos, listas, casillas y deslizadores del panel izquierdo."""
        self.titulo("Tipo de excitación")
        self.var_tipo = self.lista("Excitación", list(self.TIPOS), "Fuerza armónica",
                                   comando=self._tipo_cambiado)
        self.titulo("Parámetros del sistema")
        self.var_m, _ = self.campo("Masa m", "kg", 10.0)
        self.var_k, _ = self.campo("Rigidez k", "N/m", 4000.0)
        self.var_c, _ = self.campo("Coef. c", "N·s/m", 40.0)
        self.titulo("Parámetros de la excitación")
        self.var_F0, self.ent_F0 = self.campo("F₀", "N", 50.0)
        self.var_m0, self.ent_m0 = self.campo("m₀ (desbalance)", "kg", 0.5)
        self.var_e, self.ent_e = self.campo("e (excentricidad)", "m", 0.01)
        self.var_Y, self.ent_Y = self.campo("Y (base)", "m", 0.01)
        self.var_w, self.ent_w = self.campo("ω", "rad/s", 15.0)
        self.escala_r = tk.Scale(self.controles, from_=0.05, to=3.0, resolution=0.01,
                                 orient="horizontal", label="Deslizador r = ω/ωn",
                                 command=self._r_movido, length=220)
        self.escala_r.set(0.75)
        self.escala_r.grid(row=self.fila, column=0, columnspan=3, sticky="ew")
        self.fila += 1
        self.var_usar_V = self.casilla("Calcular ω = 2πV/λ (carretera)", False,
                                       comando=self._tipo_cambiado)
        self.var_V, self.ent_V = self.campo("V", "m/s", 10.0)
        self.var_lam, self.ent_lam = self.campo("λ", "m", 5.0)
        self.titulo("Condiciones iniciales y tiempo")
        self.var_x0, _ = self.campo("x₀", "m", 0.0)
        self.var_v0, _ = self.campo("v₀", "m/s", 0.0)
        self.var_t, _ = self.campo("Tiempo", "s", 10.0)
        self.titulo("Opciones")
        self.var_metodo = self.lista("Método", ["RK45", "RK23", "DOP853", "LSODA"], "RK45")
        self.var_componentes = self.casilla("Mostrar transitoria y estacionaria", True)
        self.var_superponer = self.casilla("Superponer simulaciones", False)
        self._tipo_cambiado()

    def _r_movido(self, valor):
        """Al mover el deslizador se recalcula ω = r ωn (si m y k son válidos)."""
        try:
            m = float(self.var_m.get().replace(",", "."))
            k = float(self.var_k.get().replace(",", "."))
            if m > 0 and k > 0 and not self.var_usar_V.get():
                self.var_w.set(f"{float(valor) * np.sqrt(k / m):.4g}")
        except ValueError:
            pass

    def _tipo_cambiado(self):
        """Activa solo los campos que usa la excitación elegida."""
        tipo = self.TIPOS[self.var_tipo.get()]
        estados = {self.ent_F0: tipo == "armonica",
                   self.ent_m0: tipo == "desbalance", self.ent_e: tipo == "desbalance",
                   self.ent_Y: tipo == "base",
                   self.ent_V: self.var_usar_V.get(), self.ent_lam: self.var_usar_V.get(),
                   self.ent_w: not self.var_usar_V.get()}
        for entrada, activo in estados.items():
            entrada.state(["!disabled"] if activo else ["disabled"])

    def preparar_ejes(self):
        """Borra las gráficas y les pone títulos, rótulos con unidades y rejilla."""
        for eje in self.ejes:
            eje.clear()
        self.formato_eje(self.ejes[0], "Respuesta en el tiempo", "Tiempo t [s]", "x [m]")
        self.formato_eje(self.ejes[1], "Factor de amplificación M(r)", "r = ω/ωn [–]", "M = X/X_st [–]")
        self.formato_eje(self.ejes[2], "Transmisibilidad TR(r)", "r = ω/ωn [–]", "TR [–]")
        self.formato_eje(self.ejes[3], "Ángulo de fase", "r = ω/ωn [–]", "φ [°]")

    @staticmethod
    def fase(r, zeta, tipo):
        """Ángulo de fase (retraso) de la respuesta respecto a la excitación [rad]."""
        return angulo_fase_base(r, zeta) if tipo == "base" else angulo_fase(r, zeta)

    def calcular(self):
        """Lee y valida las entradas; devuelve la tarea de cálculo que se ejecuta en un hilo.

        Raises
        ------
        ValueError
            Si algún dato no es numérico o es físicamente imposible.
        """
        m = leer_numero(self.var_m, "masa m")
        k = leer_numero(self.var_k, "rigidez k")
        c = leer_numero(self.var_c, "coeficiente c")
        x0 = leer_numero(self.var_x0, "x₀")
        v0 = leer_numero(self.var_v0, "v₀")
        sistema = SistemaVibratorio(m, k, c, x0, v0)
        tipo = self.TIPOS[self.var_tipo.get()]
        if self.var_usar_V.get():
            w = Excitacion.omega_desde_velocidad(leer_numero(self.var_V, "V"),
                                                 leer_numero(self.var_lam, "λ"))
            self.var_w.set(f"{w:.4g}")
        else:
            w = leer_numero(self.var_w, "ω")
        exc = Excitacion(tipo, w,
                         F0=leer_numero(self.var_F0, "F₀") if tipo == "armonica" else 0.0,
                         m0=leer_numero(self.var_m0, "m₀") if tipo == "desbalance" else 0.0,
                         e=leer_numero(self.var_e, "e") if tipo == "desbalance" else 0.0,
                         Y=leer_numero(self.var_Y, "Y") if tipo == "base" else 0.0)
        t_final = leer_tiempo(self.var_t)
        n = numero_puntos(t_final, min(sistema.Tn, 2 * np.pi / w))
        sol = Solucionador(metodo=self.var_metodo.get(), n_puntos=n)

        def tarea():
            """Cálculo numérico y analítico (se ejecuta en un hilo aparte)."""
            res = sol.resolver_1gdl(sistema, t_final, exc)
            an = sol.forzada_analitica(sistema, exc, res["t"])
            X, phi = sol.amplitud_estacionaria(sistema, exc)
            return {"sistema": sistema, "exc": exc, "res": res, "an": an, "X": X, "phi": phi,
                    "rmse": sol.rmse(res["x"], an["x"]), "metodo": sol.metodo}
        return tarea

    def dibujar(self, d):
        """Dibuja los resultados en las cuatro gráficas y escribe el cuadro de resultados."""
        s, exc, res, an = d["sistema"], d["exc"], d["res"], d["an"]
        t = res["t"]
        z = s.zeta
        r_op = exc.w / s.wn
        col = self.color()
        e0, e1, e2, e3 = self.ejes
        etiqueta = f"r={r_op:.3g}, ζ={z:.3g}"
        e0.plot(t, res["x"], color=col, lw=1.4, label=f"Numérica ({etiqueta})")
        e0.plot(t, an["x"], "--", color=COLOR_AN if self.n_simulaciones == 0 else col,
                lw=1.0, label="Analítica")
        if self.var_componentes.get() and self.n_simulaciones == 0:
            e0.plot(t, an["x_estacionaria"], color="#7d3c98", lw=0.9, alpha=0.8, label="Estacionaria")
            e0.plot(t, an["x_transitoria"], color="#16a085", lw=0.9, alpha=0.8, label="Transitoria")
        if exc.tipo == "base":
            e0.plot(t, exc.desplazamiento_base(t), color=COLOR_VIA, lw=0.8, label="Base y(t)")
        e0.set_xlim(0, t[-1])

        r = np.linspace(0.0, 3.0, 1201)
        if self.n_simulaciones == 0:
            for i, zi in enumerate(self.ZETAS):
                tono = str(0.15 + 0.6 * i / len(self.ZETAS))
                e1.plot(r, factor_amplificacion(r, zi), color=tono, lw=0.9, label=f"ζ={zi}")
                e2.plot(r, transmisibilidad(r, zi), color=tono, lw=0.9, label=f"ζ={zi}")
                if exc.tipo == "desbalance":
                    e3.plot(r, razon_desbalance(r, zi), color=tono, lw=0.9, label=f"ζ={zi}")
                else:
                    e3.plot(r, np.degrees(self.fase(r, zi, exc.tipo)), color=tono, lw=0.9, label=f"ζ={zi}")
            for eje in (e1, e2):
                eje.axvspan(0.8, 1.2, color="#f5b7b1", alpha=0.35, label="Zona 0,8<r<1,2")
            e2.axvline(np.sqrt(2), color="#555555", ls=":", lw=1)
            e2.axhline(1.0, color="#555555", ls=":", lw=1)
        with np.errstate(divide="ignore"):
            M_op = factor_amplificacion(r_op, z)
            TR_op = transmisibilidad(r_op, z)
        e1.plot(r, factor_amplificacion(r, z), color=col, lw=2.0, label=f"ζ actual={z:.3g}")
        e1.plot(r_op, M_op, "*", color=col, ms=14, mec="k", label="Punto de operación")
        e2.plot(r, transmisibilidad(r, z), color=col, lw=2.0, label=f"ζ actual={z:.3g}")
        e2.plot(r_op, TR_op, "*", color=col, ms=14, mec="k", label="Punto de operación")
        if exc.tipo == "desbalance":
            e3.set_title("Desbalance: mX/(m₀e)", fontsize=10)
            e3.set_ylabel("mX/(m₀e) [–]")
            e3.plot(r, razon_desbalance(r, z), color=col, lw=2.0)
            e3.plot(r_op, razon_desbalance(r_op, z), "*", color=col, ms=14, mec="k")
            e3.set_ylim(0, min(10, 1.2 * max(1.0, float(np.nanmax(razon_desbalance(r, max(z, 0.05)))))))
        else:
            if exc.tipo == "base":
                e3.set_title("Ángulo de fase de x respecto a y(t)", fontsize=10)
            e3.plot(r, np.degrees(self.fase(r, z, exc.tipo)), color=col, lw=2.0)
            e3.plot(r_op, np.degrees(self.fase(r_op, z, exc.tipo)), "*", color=col, ms=14, mec="k")
            e3.set_ylim(0, 180)
        techo = min(10.0, 1.15 * max(3.0, float(M_op) if np.isfinite(M_op) else 3.0))
        e1.set_ylim(0, techo)
        e2.set_ylim(0, techo)
        for eje in (e1, e2, e3):
            eje.set_xlim(0, 3)
        e1.legend(fontsize=6, ncol=2)
        e2.legend(fontsize=6, ncol=2)
        e0.legend(fontsize=7)

        X, phi = d["X"], d["phi"]
        A, B = exc.coeficientes(s)
        F_amp = np.hypot(A, B)
        F_T = X * np.hypot(s.k, s.c * exc.w)
        r_pico, M_max = pico_resonancia(z)
        lineas = [
            f"Excitación: {self.var_tipo.get()}   ω = {fmt(exc.w)} rad/s   r = ω/ωn = {fmt(r_op)}",
            f"ωn = {fmt(s.wn)} rad/s   fn = {fmt(s.fn)} Hz   ζ = {fmt(z)}   Tipo: {s.tipo_amortiguamiento()}",
            f"Amplitud estacionaria X = {X:.4e} m   fase φ = {np.degrees(phi):.2f}°",
            f"M = {fmt(M_op)}   TR = {fmt(TR_op)}   r_pico = {fmt(r_pico)}   M_max = {fmt(M_max)}",
        ]
        if exc.tipo == "armonica":
            lineas.append(f"Fuerza transmitida a la base F_T = {F_T:.4g} N (F₀ = {F_amp:.4g} N)")
        elif exc.tipo == "desbalance":
            lineas.append(f"mX/(m₀e) = {s.m * X / (exc.m0 * exc.e):.4g}   F_T = {F_T:.4g} N" if exc.m0 * exc.e > 0 else "")
        else:
            lineas.append(f"X/Y = {X / abs(exc.Y):.4g} (igual a TR)" if exc.Y != 0 else "")
        lineas.append(f"RMSE (numérica vs analítica) = {d['rmse']:.3e} m")
        self.mostrar_resultados(lineas)
        if cerca_de_resonancia(r_op):
            self.mostrar_aviso(f"⚠ ADVERTENCIA: el sistema opera cerca de la resonancia "
                               f"(r = {r_op:.3f}, zona 0,8 < r < 1,2). Amplitud amplificada {M_op:.2f} veces.")
            self.ventana.estado("Advertencia: operación cerca de la resonancia.")
        else:
            self.mostrar_aviso("")

    def tabla_exportar(self):
        """Devuelve un DataFrame con los resultados de la última simulación."""
        d = self.ultimo
        tabla = exportar.resultados_1gdl_a_tabla(d["res"], d["an"]["x"])
        tabla["x_estacionaria_m"] = d["an"]["x_estacionaria"]
        tabla["x_transitoria_m"] = d["an"]["x_transitoria"]
        return tabla


# ======================================================================
# Módulo 3: 2 GDL (cuarto de vehículo)
# ======================================================================
class Pestana2GDL(PestanaBase):
    """Módulo 3: sistema de dos grados de libertad (cuarto de vehículo)."""

    nombre_archivo = "sistema_2gdl"
    PERFILES = {"Ninguna (vibración libre)": "ninguno",
                "Reductor (medio seno)": "reductor",
                "Carretera ondulada": "ondulada"}

    def crear_controles(self):
        """Crea los campos, listas, casillas y deslizadores del panel izquierdo."""
        self.titulo("Masas (1 = rueda, 2 = carrocería)")
        self.var_m1, _ = self.campo("m₁ no suspendida", "kg", 38.0)
        self.var_m2, _ = self.campo("m₂ suspendida", "kg", 395.0)
        self.titulo("Rigideces y amortiguamientos")
        self.var_k1, _ = self.campo("k₁ neumático", "N/m", 290000.0)
        self.var_k2, _ = self.campo("k₂ suspensión", "N/m", 29300.0)
        self.var_c1, _ = self.campo("c₁ neumático", "N·s/m", 3100.0)
        self.var_c2, _ = self.campo("c₂ amortiguador", "N·s/m", 3000.0)
        self.titulo("Condiciones iniciales")
        self.var_x1, _ = self.campo("x₁(0)", "m", 0.0)
        self.var_x2, _ = self.campo("x₂(0)", "m", 0.05)
        self.var_v1, _ = self.campo("v₁(0)", "m/s", 0.0)
        self.var_v2, _ = self.campo("v₂(0)", "m/s", 0.0)
        self.var_modo_solo = self.casilla("Excitar un solo modo", False)
        self.var_modo = tk.IntVar(value=1)
        marco = ttk.Frame(self.controles)
        marco.grid(row=self.fila, column=0, columnspan=3, sticky="w")
        ttk.Radiobutton(marco, text="Modo 1", variable=self.var_modo, value=1).pack(side="left")
        ttk.Radiobutton(marco, text="Modo 2", variable=self.var_modo, value=2).pack(side="left")
        self.fila += 1
        self.var_amp, _ = self.campo("Amplitud modal", "m", 0.05)
        self.titulo("Excitación de la vía")
        self.var_perfil = self.lista("Perfil", list(self.PERFILES), "Ninguna (vibración libre)")
        self.var_V, _ = self.campo("Velocidad V", "m/s", 8.33)
        self.var_h, _ = self.campo("Altura reductor h", "m", 0.075)
        self.var_L, _ = self.campo("Longitud reductor L", "m", 3.0)
        self.var_Y, _ = self.campo("Amplitud ondulación Y", "m", 0.01)
        self.var_lam, _ = self.campo("Longitud de onda λ", "m", 10.0)
        self.var_t, _ = self.campo("Tiempo", "s", 4.0)
        self.titulo("Opciones")
        self.var_metodo = self.lista("Método", ["RK45", "RK23", "DOP853", "LSODA"], "RK45")
        self.var_superponer = self.casilla("Superponer simulaciones", False)
        ttk.Button(self.controles, text="Animar movimiento", command=self.animar).grid(
            row=self.fila, column=0, columnspan=3, sticky="ew", pady=(6, 0))
        self.fila += 1

    def preparar_ejes(self):
        """Borra las gráficas y les pone títulos, rótulos con unidades y rejilla."""
        for eje in self.ejes:
            eje.clear()
        self.formato_eje(self.ejes[0], "Respuesta en el tiempo", "Tiempo t [s]", "Desplazamiento [m]")
        self.formato_eje(self.ejes[1], "Modos de vibración", "Masa", "Amplitud modal normalizada [–]")
        self.formato_eje(self.ejes[2], "Aceleración de la carrocería", "Tiempo t [s]", "ẍ₂ [m/s²]")
        self.formato_eje(self.ejes[3], "Respuesta en frecuencia (vía armónica)", "f [Hz]", "|X/Y| [–]")

    def leer_sistema(self):
        """Construye el Sistema2GDL a partir de las entradas."""
        datos = {n: leer_numero(v, n) for n, v in (
            ("m₁", self.var_m1), ("m₂", self.var_m2), ("k₁", self.var_k1),
            ("k₂", self.var_k2), ("c₁", self.var_c1), ("c₂", self.var_c2))}
        x0 = (leer_numero(self.var_x1, "x₁(0)"), leer_numero(self.var_x2, "x₂(0)"))
        v0 = (leer_numero(self.var_v1, "v₁(0)"), leer_numero(self.var_v2, "v₂(0)"))
        sistema = Sistema2GDL(datos["m₁"], datos["m₂"], datos["k₁"], datos["k₂"],
                              datos["c₁"], datos["c₂"], x0, v0)
        if self.var_modo_solo.get():
            amp = leer_numero(self.var_amp, "amplitud modal")
            sistema.x0 = Solucionador.condiciones_modo(sistema, self.var_modo.get(), amp)
            sistema.v0 = np.zeros(2)
        return sistema

    def leer_perfil(self):
        """Construye el PerfilCarretera elegido en la lista (None si no hay excitación)."""
        tipo = self.PERFILES[self.var_perfil.get()]
        if tipo == "ninguno":
            return None
        return PerfilCarretera(tipo, V=leer_numero(self.var_V, "V"),
                               h=leer_numero(self.var_h, "h"), L=leer_numero(self.var_L, "L"),
                               Y=leer_numero(self.var_Y, "Y"),
                               longitud_onda=leer_numero(self.var_lam, "λ"))

    def calcular(self):
        """Lee y valida las entradas; devuelve la tarea de cálculo que se ejecuta en un hilo.

        Raises
        ------
        ValueError
            Si algún dato no es numérico o es físicamente imposible.
        """
        sistema = self.leer_sistema()
        perfil = self.leer_perfil()
        t_final = leer_tiempo(self.var_t)
        w, _ = sistema.modos()
        sol = Solucionador(metodo=self.var_metodo.get(),
                           n_puntos=numero_puntos(t_final, 2 * np.pi / w[-1]))

        def tarea():
            """Cálculo numérico y analítico (se ejecuta en un hilo aparte)."""
            res = sol.resolver_2gdl(sistema, t_final, perfil)
            datos = {"sistema": sistema, "perfil": perfil, "res": res}
            if perfil is None:
                xa, _ = sol.libre_analitica_2gdl(sistema, res["t"])
                datos["xa"] = xa
                datos["rmse"] = sol.rmse(res["x"], xa)
            return datos
        return tarea

    def dibujar(self, d):
        """Dibuja los resultados en las cuatro gráficas y escribe el cuadro de resultados."""
        s, res = d["sistema"], d["res"]
        t = res["t"]
        col = self.color()
        e0, e1, e2, e3 = self.ejes
        w, phi = s.modos_normalizados()
        etiqueta = f"k₂={s.k2:.3g}, c₂={s.c2:.3g}"
        e0.plot(t, res["x"][1], color=col, lw=1.6, label=f"x₂ carrocería ({etiqueta})")
        e0.plot(t, res["x"][0], color=col, lw=1.0, ls="-.", label="x₁ rueda")
        if "xa" in d:
            e0.plot(t, d["xa"][1], "--", color=COLOR_AN, lw=1.0, label="x₂ analítica")
            e0.plot(t, d["xa"][0], ":", color=COLOR_AN, lw=1.0, label="x₁ analítica")
        if d["perfil"] is not None and self.n_simulaciones == 0:
            e0.plot(t, res["y_via"], color=COLOR_VIA, lw=1.0, label="Vía y(t)")
        e0.set_xlim(0, t[-1])
        e0.legend(fontsize=7)

        if self.n_simulaciones == 0 or not self.var_superponer.get():
            e1.clear()
            self.formato_eje(e1, "Modos de vibración", "Amplitud modal normalizada [–]", "Posición")
            for i, (cmodo, nombre) in enumerate(((COLOR_NUM, "Modo 1"), (COLOR_EC, "Modo 2"))):
                xs = [0.0, phi[0, i], phi[1, i]]
                ys = [0.0, 1.0, 2.0]
                e1.plot(xs, ys, "-o", color=cmodo, lw=2, ms=9,
                        label=f"{nombre}: f={w[i] / (2 * np.pi):.3g} Hz")
            e1.axvline(0, color="#555555", lw=0.8)
            e1.set_yticks([0, 1, 2], ["Vía", "m₁ rueda", "m₂ carrocería"])
            e1.set_xlim(-1.2, 1.2)
            e1.legend(fontsize=7, loc="lower left")

        e2.plot(t, res["a"][1], color=col, lw=1.2, label=etiqueta)
        e2.set_xlim(0, t[-1])
        e2.legend(fontsize=7)

        f = np.linspace(0.05, 25, 2000)
        H1, H2 = Solucionador.transmisibilidad_2gdl(s, 2 * np.pi * f)
        e3.semilogy(f, H2, color=col, lw=1.6, label=f"|X₂/Y| ({etiqueta})")
        e3.semilogy(f, H1, color=col, lw=1.0, ls="-.", label="|X₁/Y|")
        for wi in w:
            e3.axvline(wi / (2 * np.pi), color="#999999", ls=":", lw=1)
        e3.set_xlim(0, 25)
        e3.legend(fontsize=7)

        amort = s.modos_amortiguados()
        _, phi_m = s.modos()
        lineas = [
            f"ω₁ = {w[0]:.4g} rad/s (f₁ = {w[0] / (2 * np.pi):.4g} Hz)    "
            f"ω₂ = {w[1]:.4g} rad/s (f₂ = {w[1] / (2 * np.pi):.4g} Hz)",
            f"Modo 1 (normalizado) = [{phi[0, 0]:.4f}, {phi[1, 0]:.4f}]  → masas en fase",
            f"Modo 2 (normalizado) = [{phi[0, 1]:.4f}, {phi[1, 1]:.4f}]  → masas en contrafase",
            "Con amortiguamiento: " + "   ".join(
                f"ζ{i + 1} = {fila[1]:.3f}, ωd{i + 1} = {fila[2]:.4g} rad/s" for i, fila in enumerate(amort)),
            f"x₂ máx = {np.max(np.abs(res['x'][1])):.4g} m   |ẍ₂| máx = {np.max(np.abs(res['a'][1])):.4g} m/s²   "
            f"ẍ₂ RMS = {np.sqrt(np.mean(res['a'][1] ** 2)):.4g} m/s²",
        ]
        if "rmse" in d:
            lineas.append(f"RMSE (numérica vs analítica) = {d['rmse']:.3e} m")
        self.mostrar_resultados(lineas)

    def tabla_exportar(self):
        """Devuelve un DataFrame con los resultados de la última simulación."""
        return exportar.resultados_2gdl_a_tabla(self.ultimo["res"])

    def animar(self):
        """Bonificación: animación del movimiento de las dos masas."""
        if self.ultimo is None:
            messagebox.showinfo("Animar", "Primero ejecute una simulación.", parent=self)
            return
        res = self.ultimo["res"]
        t, x = res["t"], res["x"]
        y = res["y_via"]
        escala = 0.6 / max(1e-9, np.max(np.abs(np.concatenate([x[0], x[1], y]))))
        escala = min(escala, 20.0)
        ventana = tk.Toplevel(self)
        ventana.title("Animación del cuarto de vehículo")
        fig = Figure(figsize=(4, 6), dpi=100)
        eje = fig.add_subplot(111)
        eje.set_xlim(-1.5, 1.5)
        eje.set_ylim(-1, 5.2)
        eje.set_aspect("equal")
        eje.axis("off")
        lienzo = FigureCanvasTkAgg(fig, master=ventana)
        lienzo.get_tk_widget().pack(fill="both", expand=True)

        def resorte(y_a, y_b, x_c=0.0, n=8, ancho=0.25):
            """Coordenadas de un resorte en zigzag entre las alturas y_a y y_b."""
            ys = np.linspace(y_a, y_b, 2 * n + 1)
            xs = x_c + np.array([0] + [ancho * (-1) ** i for i in range(2 * n - 1)] + [0])
            return xs, ys

        via, = eje.plot([], [], color=COLOR_VIA, lw=4)
        r1, = eje.plot([], [], color="k", lw=1.2)
        r2, = eje.plot([], [], color="k", lw=1.2)
        rueda = matplotlib.patches.Rectangle((-0.5, 0), 1.0, 0.6, fc="#5d6d7e")
        carro = matplotlib.patches.Rectangle((-1.0, 0), 2.0, 0.9, fc=COLOR_NUM)
        eje.add_patch(rueda)
        eje.add_patch(carro)
        texto = eje.text(-1.4, 5.0, "", fontsize=9)
        paso = max(1, len(t) // 300)

        def cuadro(j):
            """Actualiza la posición de la vía, la rueda y la carrocería en el cuadro j."""
            i = j * paso
            yv = escala * y[i]
            y1 = 1.4 + escala * x[0, i]
            y2 = 3.4 + escala * x[1, i]
            via.set_data([-1.5, 1.5], [yv, yv])
            xs, ys = resorte(yv, y1)
            r1.set_data(xs, ys)
            xs, ys = resorte(y1 + 0.6, y2)
            r2.set_data(xs, ys)
            rueda.set_y(y1)
            carro.set_y(y2)
            texto.set_text(f"t = {t[i]:.2f} s  (escala ×{escala:.1f})")
            return via, r1, r2, rueda, carro, texto

        ventana.anim = animation.FuncAnimation(fig, cuadro, frames=len(t) // paso,
                                               interval=30, blit=False, repeat=True)
        lienzo.draw()


# ======================================================================
# Ventana principal
# ======================================================================
class VentanaPrincipal(tk.Tk):
    """Ventana principal: menú, pestañas de los tres módulos y barra de estado."""

    def __init__(self):
        super().__init__()
        self.title("Simulador de vibraciones mecánicas — Programación para Ingenieros")
        self.geometry("1400x860")
        self.minsize(1100, 700)
        self.protocol("WM_DELETE_WINDOW", self.salir)
        self._cola = queue.Queue()
        self.ocupado = False

        self.crear_menu()
        # La barra de estado se empaca primero para que nunca quede oculta
        barra = ttk.Frame(self)
        barra.pack(side="bottom", fill="x")
        self.var_estado = tk.StringVar(value="Listo. Ingrese los parámetros y presione «Simular».")
        ttk.Label(barra, textvariable=self.var_estado, anchor="w").pack(side="left", fill="x", expand=True, padx=6)
        self.progreso = ttk.Progressbar(barra, mode="indeterminate", length=180)
        self.progreso.pack(side="right", padx=6, pady=2)

        self.cuaderno = ttk.Notebook(self)
        self.cuaderno.pack(fill="both", expand=True)
        self.pestana_libre = PestanaLibre(self.cuaderno, self)
        self.pestana_forzada = PestanaForzada(self.cuaderno, self)
        self.pestana_2gdl = Pestana2GDL(self.cuaderno, self)
        self.cuaderno.add(self.pestana_libre, text="  1. Vibración libre (1 GDL)  ")
        self.cuaderno.add(self.pestana_forzada, text="  2. Vibración forzada (1 GDL)  ")
        self.cuaderno.add(self.pestana_2gdl, text="  3. Sistema de 2 GDL (cuarto de vehículo)  ")

    def crear_menu(self):
        """Barra de menú: Archivo y Ayuda."""
        menu = tk.Menu(self)
        archivo = tk.Menu(menu, tearoff=0)
        archivo.add_command(label="Guardar resultados (CSV + PNG)...", command=lambda: self.actual().exportar())
        archivo.add_command(label="Guardar gráfica (PNG)...", command=lambda: self.actual().exportar_png())
        archivo.add_command(label="Cargar datos experimentales (decremento logarítmico)...",
                            command=self.cargar_experimental)
        archivo.add_separator()
        archivo.add_command(label="Salir", command=self.salir)
        menu.add_cascade(label="Archivo", menu=archivo)
        ayuda = tk.Menu(menu, tearoff=0)
        ayuda.add_command(label="Instrucciones de uso", command=self.instrucciones)
        ayuda.add_command(label="Acerca de", command=self.acerca_de)
        menu.add_cascade(label="Ayuda", menu=ayuda)
        self.config(menu=menu)

    def actual(self):
        """Pestaña visible en este momento."""
        return self.nametowidget(self.cuaderno.select())

    def estado(self, texto):
        """Escribe un mensaje en la barra de estado."""
        self.var_estado.set(texto)

    def ejecutar(self, tarea, al_terminar):
        """Ejecuta 'tarea' en un hilo y llama a al_terminar(datos, error)."""
        if self.ocupado:
            self.estado("Espere: hay una simulación en curso.")
            return
        self.ocupado = True
        self.progreso.start(10)
        self.estado("Calculando...")

        def trabajo():
            """Ejecuta la tarea y deja el resultado (o el error) en la cola."""
            try:
                self._cola.put((tarea(), None))
            except Exception as error:  # se informa en la interfaz
                self._cola.put((None, error))
        threading.Thread(target=trabajo, daemon=True).start()
        self.after(30, self._revisar, al_terminar)

    def _revisar(self, al_terminar):
        try:
            datos, error = self._cola.get_nowait()
        except queue.Empty:
            self.after(30, self._revisar, al_terminar)
            return
        self.progreso.stop()
        self.ocupado = False
        al_terminar(datos, error)

    def cargar_experimental(self):
        """Abre la pestaña 1 y carga un CSV experimental (decremento logarítmico)."""
        self.cuaderno.select(self.pestana_libre)
        self.pestana_libre.cargar_experimental()

    def instrucciones(self):
        """Abre una ventana con las instrucciones de uso."""
        ventana = tk.Toplevel(self)
        ventana.title("Instrucciones de uso")
        texto = tk.Text(ventana, width=78, height=30, wrap="word")
        texto.insert("1.0", TEXTO_AYUDA)
        texto.configure(state="disabled")
        texto.pack(fill="both", expand=True, padx=8, pady=8)

    def acerca_de(self):
        """Muestra la información del programa."""
        messagebox.showinfo(
            "Acerca de",
            "Simulador de vibraciones mecánicas v1.0\n\n"
            "Programación para Ingenieros\nDepartamento de Ingeniería Mecánica\n"
            "Universidad de Córdoba\n\n"
            "Python, NumPy, SciPy (solve_ivp, eigh), Matplotlib y Tkinter.",
            parent=self)

    def salir(self):
        """Pide confirmación y cierra la aplicación."""
        if messagebox.askokcancel("Salir", "¿Desea cerrar el simulador?", parent=self):
            self.destroy()
