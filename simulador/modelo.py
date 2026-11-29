"""Modelo físico del simulador de vibraciones mecánicas.

Este módulo NO depende de la interfaz gráfica: sus clases pueden usarse
desde la consola, un cuaderno de Jupyter o una prueba automática.

Clases
------
SistemaVibratorio
    Sistema masa-resorte-amortiguador de un grado de libertad (1 GDL).
Excitacion
    Excitación armónica externa: fuerza armónica, desbalance rotatorio o
    movimiento armónico de la base.
Sistema2GDL
    Sistema de dos masas en serie (modelo de cuarto de vehículo).

Todas las magnitudes están en el Sistema Internacional (kg, N/m, N·s/m,
m, s, rad/s).
"""

import numpy as np
from scipy.linalg import eigh

# Tolerancia para decidir si zeta es "igual" a 1 (amortiguamiento crítico)
TOL_CRITICO = 1e-9


def validar_positivo(valor, nombre, permitir_cero=False):
    """Comprueba que un parámetro sea un número real finito y positivo.

    Parameters
    ----------
    valor : float
        Valor a revisar.
    nombre : str
        Nombre del parámetro (se usa en el mensaje de error).
    permitir_cero : bool
        Si es True acepta valor == 0 (por ejemplo c = 0).

    Returns
    -------
    float
        El valor convertido a float.

    Raises
    ------
    ValueError
        Si el valor no es numérico, no es finito o es negativo/cero.
    """
    try:
        valor = float(valor)
    except (TypeError, ValueError):
        raise ValueError(f"El parámetro '{nombre}' debe ser un número.")
    if not np.isfinite(valor):
        raise ValueError(f"El parámetro '{nombre}' debe ser un número finito.")
    if permitir_cero:
        if valor < 0:
            raise ValueError(f"El parámetro '{nombre}' no puede ser negativo "
                             f"(se recibió {valor:g}).")
    elif valor <= 0:
        raise ValueError(f"El parámetro '{nombre}' debe ser mayor que cero "
                         f"(se recibió {valor:g}).")
    return valor


def validar_real(valor, nombre):
    """Comprueba que un valor sea un número real finito (puede ser negativo)."""
    try:
        valor = float(valor)
    except (TypeError, ValueError):
        raise ValueError(f"El parámetro '{nombre}' debe ser un número.")
    if not np.isfinite(valor):
        raise ValueError(f"El parámetro '{nombre}' debe ser un número finito.")
    return valor


class SistemaVibratorio:
    """Sistema de un grado de libertad: m x'' + c x' + k x = F(t).

    Parameters
    ----------
    m : float
        Masa [kg], m > 0.
    k : float
        Rigidez del resorte [N/m], k > 0.
    c : float
        Coeficiente de amortiguamiento viscoso [N·s/m], c >= 0.
    x0 : float
        Desplazamiento inicial [m].
    v0 : float
        Velocidad inicial [m/s].

    Examples
    --------
    >>> s = SistemaVibratorio(m=1.0, k=100.0, c=2.0, x0=0.01)
    >>> round(s.wn, 3), round(s.zeta, 3), s.tipo_amortiguamiento()
    (10.0, 0.1, 'Subamortiguado')
    """

    def __init__(self, m, k, c, x0=0.0, v0=0.0):
        self.m = validar_positivo(m, "m")
        self.k = validar_positivo(k, "k")
        self.c = validar_positivo(c, "c", permitir_cero=True)
        self.x0 = validar_real(x0, "x0")
        self.v0 = validar_real(v0, "v0")

    @classmethod
    def desde_zeta(cls, m, k, zeta, x0=0.0, v0=0.0):
        """Crea el sistema a partir de la razón de amortiguamiento zeta.

        c = zeta * c_c = 2 * zeta * sqrt(k m)
        """
        zeta = validar_positivo(zeta, "zeta", permitir_cero=True)
        m = validar_positivo(m, "m")
        k = validar_positivo(k, "k")
        return cls(m, k, 2.0 * zeta * np.sqrt(k * m), x0, v0)

    # ------------------------------------------------------------------
    # Parámetros característicos (sección 1.2 de la guía)
    # ------------------------------------------------------------------
    @property
    def wn(self):
        """Frecuencia natural no amortiguada omega_n = sqrt(k/m) [rad/s]."""
        return np.sqrt(self.k / self.m)

    @property
    def fn(self):
        """Frecuencia natural f_n = omega_n / (2 pi) [Hz]."""
        return self.wn / (2.0 * np.pi)

    @property
    def Tn(self):
        """Periodo natural T_n = 1 / f_n [s]."""
        return 1.0 / self.fn

    @property
    def cc(self):
        """Amortiguamiento crítico c_c = 2 sqrt(k m) [N·s/m]."""
        return 2.0 * np.sqrt(self.k * self.m)

    @property
    def zeta(self):
        """Razón de amortiguamiento zeta = c / c_c [-]."""
        return self.c / self.cc

    @property
    def wd(self):
        """Frecuencia amortiguada omega_d = omega_n sqrt(1 - zeta^2) [rad/s].

        Solo existe en el caso subamortiguado; en otro caso devuelve nan.
        """
        if self.zeta < 1.0 - TOL_CRITICO:
            return self.wn * np.sqrt(1.0 - self.zeta ** 2)
        return np.nan

    def raices(self):
        """Raíces r1, r2 de r^2 + 2 zeta wn r + wn^2 = 0 (pueden ser complejas)."""
        disc = np.sqrt(complex(self.zeta ** 2 - 1.0))
        r1 = -self.zeta * self.wn + self.wn * disc
        r2 = -self.zeta * self.wn - self.wn * disc
        return r1, r2

    def tipo_amortiguamiento(self):
        """Clasifica automáticamente el sistema según zeta.

        Returns
        -------
        str
            'Sin amortiguamiento', 'Subamortiguado',
            'Críticamente amortiguado' o 'Sobreamortiguado'.
        """
        z = self.zeta
        if z == 0.0:
            return "Sin amortiguamiento"
        elif z < 1.0 - TOL_CRITICO:
            return "Subamortiguado"
        elif abs(z - 1.0) <= TOL_CRITICO:
            return "Críticamente amortiguado"
        else:
            return "Sobreamortiguado"

    # ------------------------------------------------------------------
    # Energía (sección 1.6)
    # ------------------------------------------------------------------
    def energia(self, x, v):
        """Energías cinética, potencial y total [J] para arreglos x, v."""
        x = np.asarray(x, dtype=float)
        v = np.asarray(v, dtype=float)
        ec = 0.5 * self.m * v ** 2
        ep = 0.5 * self.k * x ** 2
        return ec, ep, ec + ep

    def resumen(self):
        """Diccionario con los parámetros característicos (para mostrar)."""
        return {
            "wn [rad/s]": self.wn,
            "fn [Hz]": self.fn,
            "Tn [s]": self.Tn,
            "cc [N·s/m]": self.cc,
            "zeta [-]": self.zeta,
            "wd [rad/s]": self.wd,
            "Tipo": self.tipo_amortiguamiento(),
        }

    def __repr__(self):
        return (f"SistemaVibratorio(m={self.m:g} kg, k={self.k:g} N/m, "
                f"c={self.c:g} N·s/m, zeta={self.zeta:.4f})")


class Excitacion:
    """Excitación armónica de un sistema de 1 GDL.

    Tipos admitidos
    ---------------
    'armonica'   : F(t) = F0 cos(w t)                       (F0 en N)
    'desbalance' : F(t) = m0 e w^2 sin(w t)                 (m0 en kg, e en m)
    'base'       : y(t) = Y sin(w t);  F_ef = c y' + k y     (Y en m)

    En los tres casos el lado derecho se escribe como
    F(t) = A cos(w t) + B sin(w t), lo que permite una única solución
    analítica de régimen estacionario.

    Parameters
    ----------
    tipo : str
        'armonica', 'desbalance' o 'base'.
    w : float
        Frecuencia de excitación [rad/s], w > 0.
    F0 : float
        Amplitud de fuerza [N] (tipo 'armonica').
    m0 : float
        Masa desbalanceada [kg] (tipo 'desbalance').
    e : float
        Excentricidad [m] (tipo 'desbalance').
    Y : float
        Amplitud del movimiento de la base [m] (tipo 'base').
    """

    TIPOS = ("armonica", "desbalance", "base")

    def __init__(self, tipo, w, F0=0.0, m0=0.0, e=0.0, Y=0.0):
        if tipo not in self.TIPOS:
            raise ValueError(f"Tipo de excitación desconocido: {tipo}")
        self.tipo = tipo
        self.w = validar_positivo(w, "omega")
        self.F0 = validar_real(F0, "F0")
        self.m0 = validar_positivo(m0, "m0", permitir_cero=True)
        self.e = validar_positivo(e, "e", permitir_cero=True)
        self.Y = validar_real(Y, "Y")

    @staticmethod
    def omega_desde_velocidad(V, longitud_onda):
        """Frecuencia de excitación de una carretera ondulada w = 2 pi V / lambda.

        Parameters
        ----------
        V : float
            Velocidad del vehículo [m/s].
        longitud_onda : float
            Longitud de onda de la ondulación [m].
        """
        V = validar_positivo(V, "V")
        longitud_onda = validar_positivo(longitud_onda, "lambda")
        return 2.0 * np.pi * V / longitud_onda

    def coeficientes(self, sistema):
        """Devuelve (A, B) tales que F(t) = A cos(wt) + B sin(wt) [N]."""
        w = self.w
        if self.tipo == "armonica":
            return self.F0, 0.0
        elif self.tipo == "desbalance":
            return 0.0, self.m0 * self.e * w ** 2
        else:  # base: c*y' + k*y con y = Y sin(wt)
            return sistema.c * self.Y * w, sistema.k * self.Y

    def fuerza(self, t, sistema):
        """Fuerza (efectiva) aplicada a la masa F(t) [N]."""
        A, B = self.coeficientes(sistema)
        return A * np.cos(self.w * t) + B * np.sin(self.w * t)

    def desplazamiento_base(self, t):
        """Movimiento de la base y(t) [m] (cero si el tipo no es 'base')."""
        if self.tipo == "base":
            return self.Y * np.sin(self.w * np.asarray(t, dtype=float))
        return np.zeros_like(np.asarray(t, dtype=float))

    def velocidad_base(self, t):
        """Velocidad de la base y'(t) [m/s]."""
        if self.tipo == "base":
            return self.Y * self.w * np.cos(self.w * np.asarray(t, dtype=float))
        return np.zeros_like(np.asarray(t, dtype=float))


# ----------------------------------------------------------------------
# Funciones de respuesta en frecuencia (secciones 1.4 y 1.5)
# ----------------------------------------------------------------------
def factor_amplificacion(r, zeta):
    """M = X/X_st = 1 / sqrt((1 - r^2)^2 + (2 zeta r)^2)  [-]."""
    r = np.asarray(r, dtype=float)
    with np.errstate(divide="ignore"):  # r = 1 y zeta = 0 da M infinito
        return 1.0 / np.sqrt((1.0 - r ** 2) ** 2 + (2.0 * zeta * r) ** 2)


def angulo_fase(r, zeta):
    """phi = arctan2(2 zeta r, 1 - r^2) en [0, pi]  [rad]."""
    r = np.asarray(r, dtype=float)
    return np.arctan2(2.0 * zeta * r, 1.0 - r ** 2)


def angulo_fase_base(r, zeta):
    """Retraso de x respecto al movimiento de la base y = Y sin(wt) [rad].

    tan(phi) = 2 zeta r^3 / (1 - r^2 + (2 zeta r)^2)   (Rao, 2012).
    """
    r = np.asarray(r, dtype=float)
    return np.arctan2(2.0 * zeta * r ** 3, 1.0 - r ** 2 + (2.0 * zeta * r) ** 2)


def transmisibilidad(r, zeta):
    """TR = sqrt(1 + (2 zeta r)^2) / sqrt((1 - r^2)^2 + (2 zeta r)^2)  [-].

    También es la razón de amplitudes X/Y para excitación por la base.
    """
    r = np.asarray(r, dtype=float)
    num = np.sqrt(1.0 + (2.0 * zeta * r) ** 2)
    return num * factor_amplificacion(r, zeta)


def razon_desbalance(r, zeta):
    """m X / (m0 e) = r^2 / sqrt((1 - r^2)^2 + (2 zeta r)^2)  [-]."""
    r = np.asarray(r, dtype=float)
    return r ** 2 * factor_amplificacion(r, zeta)


def pico_resonancia(zeta):
    """(r_pico, M_max) del factor de amplificación; nan si zeta >= 1/sqrt(2)."""
    if zeta <= 0:
        return 1.0, np.inf
    if zeta >= 1.0 / np.sqrt(2.0):
        return np.nan, np.nan
    return np.sqrt(1.0 - 2.0 * zeta ** 2), 1.0 / (2.0 * zeta * np.sqrt(1.0 - zeta ** 2))


def cerca_de_resonancia(r, r_min=0.8, r_max=1.2):
    """True si la razón de frecuencias está en la banda de resonancia (0,8; 1,2)."""
    return r_min < r < r_max


class Sistema2GDL:
    """Dos masas en serie unidas a un soporte (modelo de cuarto de vehículo).

    Topología (igual a las ecuaciones de la sección 1.7 de la guía)::

        soporte/carretera --[k1, c1]-- m1 --[k2, c2]-- m2

    M = [[m1, 0], [0, m2]]
    C = [[c1 + c2, -c2], [-c2, c2]]
    K = [[k1 + k2, -k2], [-k2, k2]]

    Para el cuarto de vehículo la masa unida a la carretera es la rueda:
    m1 = masa no suspendida, k1 = rigidez del neumático, c1 = amortiguamiento
    del neumático; m2 = masa suspendida (carrocería), k2 y c2 = resorte y
    amortiguador de la suspensión.

    Parameters
    ----------
    m1, m2 : float
        Masas [kg].
    k1, k2 : float
        Rigideces [N/m].
    c1, c2 : float
        Coeficientes de amortiguamiento [N·s/m].
    x0 : array_like de 2 elementos
        Desplazamientos iniciales [m].
    v0 : array_like de 2 elementos
        Velocidades iniciales [m/s].
    """

    def __init__(self, m1, m2, k1, k2, c1=0.0, c2=0.0, x0=(0.0, 0.0), v0=(0.0, 0.0)):
        self.m1 = validar_positivo(m1, "m1")
        self.m2 = validar_positivo(m2, "m2")
        self.k1 = validar_positivo(k1, "k1")
        self.k2 = validar_positivo(k2, "k2")
        self.c1 = validar_positivo(c1, "c1", permitir_cero=True)
        self.c2 = validar_positivo(c2, "c2", permitir_cero=True)
        self.x0 = np.array([validar_real(x0[0], "x1(0)"), validar_real(x0[1], "x2(0)")])
        self.v0 = np.array([validar_real(v0[0], "v1(0)"), validar_real(v0[1], "v2(0)")])

    @property
    def M(self):
        """Matriz de masa [kg]."""
        return np.array([[self.m1, 0.0], [0.0, self.m2]])

    @property
    def C(self):
        """Matriz de amortiguamiento [N·s/m]."""
        return np.array([[self.c1 + self.c2, -self.c2], [-self.c2, self.c2]])

    @property
    def K(self):
        """Matriz de rigidez [N/m]."""
        return np.array([[self.k1 + self.k2, -self.k2], [-self.k2, self.k2]])

    def modos(self):
        """Frecuencias naturales y modos de vibración (sin amortiguamiento).

        Resuelve (K - w^2 M) phi = 0 con scipy.linalg.eigh(K, M).

        Returns
        -------
        w : ndarray (2,)
            Frecuencias naturales w1 < w2 [rad/s].
        phi : ndarray (2, 2)
            Modos normalizados respecto a la masa (columna i = modo i),
            es decir phi.T @ M @ phi = I.
        """
        lam, phi = eigh(self.K, self.M)
        w = np.sqrt(lam)
        # Signo convencional: componente de la masa 2 positiva
        for i in range(2):
            if phi[1, i] < 0:
                phi[:, i] = -phi[:, i]
        return w, phi

    def modos_normalizados(self):
        """Modos escalados para que su mayor componente valga 1 (para graficar)."""
        w, phi = self.modos()
        phi_n = phi / np.max(np.abs(phi), axis=0)
        return w, phi_n

    def matriz_estado(self):
        """Matriz A (4x4) del sistema de primer orden y' = A y + b(t)."""
        Minv = np.linalg.inv(self.M)
        A = np.zeros((4, 4))
        A[0:2, 2:4] = np.eye(2)
        A[2:4, 0:2] = -Minv @ self.K
        A[2:4, 2:4] = -Minv @ self.C
        return A

    def modos_amortiguados(self):
        """Frecuencias amortiguadas y razones de amortiguamiento modales.

        Se obtienen de los valores propios lambda = -zeta wn ± i wd de A.

        Returns
        -------
        list de tuplas (wn_i, zeta_i, wd_i) ordenadas por wn.
        """
        lam = np.linalg.eigvals(self.matriz_estado())
        resultado = []
        for l in lam:
            if l.imag >= 0:  # tomar uno de cada par conjugado
                wn = abs(l)
                zeta = -l.real / wn if wn > 0 else np.nan
                if abs(zeta) < 1e-12:
                    zeta = 0.0
                resultado.append((wn, zeta, abs(l.imag)))
        resultado.sort(key=lambda fila: fila[0])
        return resultado

    def energia(self, x, v):
        """Energía cinética, potencial y total [J] (x, v de forma (2, N))."""
        x = np.asarray(x, dtype=float)
        v = np.asarray(v, dtype=float)
        ec = 0.5 * self.m1 * v[0] ** 2 + 0.5 * self.m2 * v[1] ** 2
        ep = 0.5 * self.k1 * x[0] ** 2 + 0.5 * self.k2 * (x[1] - x[0]) ** 2
        return ec, ep, ec + ep

    def __repr__(self):
        return (f"Sistema2GDL(m1={self.m1:g}, m2={self.m2:g}, k1={self.k1:g}, "
                f"k2={self.k2:g}, c1={self.c1:g}, c2={self.c2:g})")


# ----------------------------------------------------------------------
# Perfiles de carretera para el caso de estudio
# ----------------------------------------------------------------------
class PerfilCarretera:
    """Perfil vertical de la vía y(t) que recorre un vehículo a velocidad V.

    Tipos
    -----
    'reductor' : resalto de forma medio seno de altura h [m] y longitud L [m]
                 que empieza en el tiempo t0 [s].
    'ondulada' : y = Y sin(2 pi V t / lambda).
    'ninguno'  : y = 0.
    """

    def __init__(self, tipo="ninguno", V=10.0, h=0.075, L=3.0, t0=0.5,
                 Y=0.01, longitud_onda=10.0):
        if tipo not in ("reductor", "ondulada", "ninguno"):
            raise ValueError(f"Tipo de perfil desconocido: {tipo}")
        self.tipo = tipo
        self.V = validar_positivo(V, "V")
        self.h = validar_positivo(h, "h", permitir_cero=True)
        self.L = validar_positivo(L, "L")
        self.t0 = validar_positivo(t0, "t0", permitir_cero=True)
        self.Y = validar_real(Y, "Y")
        self.longitud_onda = validar_positivo(longitud_onda, "lambda")

    @property
    def w(self):
        """Frecuencia de excitación de la carretera ondulada [rad/s]."""
        return 2.0 * np.pi * self.V / self.longitud_onda

    def y(self, t):
        """Desplazamiento vertical de la vía bajo la rueda [m]."""
        t = np.asarray(t, dtype=float)
        if self.tipo == "reductor":
            dur = self.L / self.V
            dentro = (t >= self.t0) & (t <= self.t0 + dur)
            return np.where(dentro, self.h * np.sin(np.pi * (t - self.t0) / dur), 0.0)
        if self.tipo == "ondulada":
            return self.Y * np.sin(self.w * t)
        return np.zeros_like(t)

    def dy(self, t):
        """Velocidad vertical de la vía bajo la rueda [m/s]."""
        t = np.asarray(t, dtype=float)
        if self.tipo == "reductor":
            dur = self.L / self.V
            dentro = (t >= self.t0) & (t <= self.t0 + dur)
            return np.where(dentro, self.h * np.pi / dur
                            * np.cos(np.pi * (t - self.t0) / dur), 0.0)
        if self.tipo == "ondulada":
            return self.Y * self.w * np.cos(self.w * t)
        return np.zeros_like(t)
