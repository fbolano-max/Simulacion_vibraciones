"""Soluciones numéricas y analíticas de los modelos de vibración.

La clase :class:`Solucionador` agrupa:

* la integración numérica con ``scipy.integrate.solve_ivp`` (RK45, RK23,
  DOP853, LSODA, Radau, BDF),
* un Runge-Kutta de cuarto orden propio (sección 1.8 de la guía) para
  compararlo con ``solve_ivp``,
* las soluciones analíticas de la vibración libre (tres regímenes) y de la
  vibración forzada armónica (transitoria + estacionaria),
* la solución exacta del sistema de 2 GDL (superposición modal o
  exponencial de matriz),
* el error RMSE y la estimación de zeta por decremento logarítmico.

No usa la interfaz gráfica.
"""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm
from scipy.signal import find_peaks

from .modelo import SistemaVibratorio, TOL_CRITICO

METODOS_SOLVE_IVP = ("RK45", "RK23", "DOP853", "LSODA", "Radau", "BDF")


class Solucionador:
    """Resuelve los modelos de 1 y 2 GDL de forma numérica y analítica.

    Parameters
    ----------
    metodo : str
        Método de ``solve_ivp`` ('RK45', 'RK23', 'DOP853', 'LSODA', ...)
        o 'RK4 propio' para usar el Runge-Kutta implementado en la clase.
    rtol, atol : float
        Tolerancias relativa y absoluta de ``solve_ivp``.
    n_puntos : int
        Número de instantes de tiempo en los que se entrega la solución.
    """

    def __init__(self, metodo="RK45", rtol=1e-9, atol=1e-12, n_puntos=2000):
        if metodo not in METODOS_SOLVE_IVP and metodo != "RK4 propio":
            raise ValueError(f"Método no disponible: {metodo}")
        self.metodo = metodo
        self.rtol = rtol
        self.atol = atol
        self.n_puntos = int(n_puntos)
        if self.n_puntos < 10:
            raise ValueError("Se necesitan al menos 10 puntos de tiempo.")

    # ------------------------------------------------------------------
    # Utilidades generales
    # ------------------------------------------------------------------
    def vector_tiempo(self, t_final):
        """Instantes equiespaciados de 0 a t_final [s]."""
        if not np.isfinite(t_final) or t_final <= 0:
            raise ValueError("El tiempo de simulación debe ser mayor que cero.")
        return np.linspace(0.0, t_final, self.n_puntos)

    @staticmethod
    def rk4(f, t, y0):
        """Runge-Kutta clásico de cuarto orden con paso h = t[i+1] - t[i].

        Parameters
        ----------
        f : callable
            Función f(t, y) que devuelve dy/dt (arreglo).
        t : ndarray
            Instantes de tiempo (paso constante o variable).
        y0 : array_like
            Estado inicial.

        Returns
        -------
        ndarray de forma (len(y0), len(t))
        """
        y = np.zeros((len(y0), len(t)))
        y[:, 0] = y0
        for i in range(len(t) - 1):
            h = t[i + 1] - t[i]
            yi = y[:, i]
            k1 = np.asarray(f(t[i], yi))
            k2 = np.asarray(f(t[i] + h / 2, yi + h / 2 * k1))
            k3 = np.asarray(f(t[i] + h / 2, yi + h / 2 * k2))
            k4 = np.asarray(f(t[i] + h, yi + h * k3))
            y[:, i + 1] = yi + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        return y

    def integrar(self, f, t, y0, max_step=np.inf, metodo=None):
        """Integra y' = f(t, y) en los instantes t con el método elegido."""
        metodo = metodo or self.metodo
        if metodo == "RK4 propio":
            return self.rk4(f, t, y0)
        sol = solve_ivp(f, (t[0], t[-1]), y0, method=metodo, t_eval=t,
                        rtol=self.rtol, atol=self.atol, max_step=max_step)
        if not sol.success:
            raise RuntimeError(f"solve_ivp no convergió: {sol.message}")
        return sol.y

    @staticmethod
    def rmse(x_num, x_an):
        """Raíz del error cuadrático medio entre dos arreglos [mismas unidades]."""
        x_num = np.asarray(x_num, dtype=float)
        x_an = np.asarray(x_an, dtype=float)
        return float(np.sqrt(np.mean((x_num - x_an) ** 2)))

    # ------------------------------------------------------------------
    # 1 GDL: ecuación en espacio de estados (sección 1.8)
    # ------------------------------------------------------------------
    @staticmethod
    def ecuacion_1gdl(sistema, fuerza=None):
        """Devuelve f(t, y) = [y2, (F(t) - c y2 - k y1)/m]."""
        m, c, k = sistema.m, sistema.c, sistema.k

        def f(t, y):
            """Derivada del vector de estado dy/dt."""
            F = fuerza(t) if fuerza is not None else 0.0
            return np.array([y[1], (F - c * y[1] - k * y[0]) / m])
        return f

    def resolver_1gdl(self, sistema, t_final, excitacion=None, metodo=None):
        """Solución numérica de m x'' + c x' + k x = F(t).

        Returns
        -------
        dict con t, x, v, a (aceleración), F, Ec, Ep, E.
        """
        t = self.vector_tiempo(t_final)
        fuerza = None
        max_step = sistema.Tn / 20.0
        if excitacion is not None:
            fuerza = lambda tt: excitacion.fuerza(tt, sistema)
            max_step = min(max_step, 2 * np.pi / excitacion.w / 20.0)
        f = self.ecuacion_1gdl(sistema, fuerza)
        y = self.integrar(f, t, [sistema.x0, sistema.v0], max_step, metodo)
        x, v = y[0], y[1]
        F = fuerza(t) if fuerza is not None else np.zeros_like(t)
        a = (F - sistema.c * v - sistema.k * x) / sistema.m
        ec, ep, e = sistema.energia(x, v)
        return {"t": t, "x": x, "v": v, "a": a, "F": F, "Ec": ec, "Ep": ep, "E": e}

    # ------------------------------------------------------------------
    # 1 GDL: soluciones analíticas (secciones 1.3 y 1.4)
    # ------------------------------------------------------------------
    @staticmethod
    def libre_analitica(sistema, t, x0=None, v0=None):
        """Vibración libre exacta x(t), v(t) para los tres regímenes.

        Parameters
        ----------
        sistema : SistemaVibratorio
        t : ndarray
            Tiempos [s].
        x0, v0 : float, opcional
            Condiciones iniciales; por defecto las del sistema.
        """
        t = np.asarray(t, dtype=float)
        x0 = sistema.x0 if x0 is None else x0
        v0 = sistema.v0 if v0 is None else v0
        wn, z = sistema.wn, sistema.zeta

        if z < 1.0 - TOL_CRITICO:
            # Subamortiguado (incluye zeta = 0, donde wd = wn)
            a = z * wn
            wd = wn * np.sqrt(1.0 - z ** 2)
            B = (v0 + a * x0) / wd
            ex = np.exp(-a * t)
            cs, sn = np.cos(wd * t), np.sin(wd * t)
            x = ex * (x0 * cs + B * sn)
            v = ex * (v0 * cs - (a * B + x0 * wd) * sn)
        elif abs(z - 1.0) <= TOL_CRITICO:
            # Críticamente amortiguado
            A = v0 + wn * x0
            ex = np.exp(-wn * t)
            x = (x0 + A * t) * ex
            v = (A - wn * (x0 + A * t)) * ex
        else:
            # Sobreamortiguado
            r1 = -z * wn + wn * np.sqrt(z ** 2 - 1.0)
            r2 = -z * wn - wn * np.sqrt(z ** 2 - 1.0)
            C1 = (v0 - r2 * x0) / (r1 - r2)
            C2 = (r1 * x0 - v0) / (r1 - r2)
            x = C1 * np.exp(r1 * t) + C2 * np.exp(r2 * t)
            v = C1 * r1 * np.exp(r1 * t) + C2 * r2 * np.exp(r2 * t)
        return x, v

    @staticmethod
    def estacionaria_analitica(sistema, excitacion, t):
        """Respuesta particular (estacionaria) exacta.

        Para F(t) = A cos(wt) + B sin(wt) se usa la función de respuesta en
        frecuencia H(w) = 1 / (k - m w^2 + i c w):
            x_p(t) = Re[(A - iB) H(w) e^{iwt}] = X cos(wt - phi) (armónica).
        En el caso sin amortiguamiento y en resonancia exacta se usa
            x_p(t) = (A t sin(wt) - B t cos(wt)) / (2 m w).

        Returns
        -------
        xp, vp : ndarray
        """
        t = np.asarray(t, dtype=float)
        A, B = excitacion.coeficientes(sistema)
        w = excitacion.w
        m, c, k = sistema.m, sistema.c, sistema.k
        if c == 0.0 and abs(w - sistema.wn) <= 1e-12 * sistema.wn:
            cs, sn = np.cos(w * t), np.sin(w * t)
            xp = (A * t * sn - B * t * cs) / (2 * m * w)
            vp = (A * (sn + w * t * cs) - B * (cs - w * t * sn)) / (2 * m * w)
            return xp, vp
        Z = (A - 1j * B) / (k - m * w ** 2 + 1j * c * w)
        e = np.exp(1j * w * t)
        xp = np.real(Z * e)
        vp = np.real(1j * w * Z * e)
        return xp, vp

    def forzada_analitica(self, sistema, excitacion, t):
        """Solución completa x = x_h (transitoria) + x_p (estacionaria).

        La parte transitoria es la vibración libre con condiciones iniciales
        x0 - x_p(0) y v0 - x_p'(0).

        Returns
        -------
        dict con x, v, x_estacionaria, x_transitoria.
        """
        t = np.asarray(t, dtype=float)
        xp, vp = self.estacionaria_analitica(sistema, excitacion, t)
        xh, vh = self.libre_analitica(sistema, t, sistema.x0 - xp[0], sistema.v0 - vp[0])
        return {"x": xh + xp, "v": vh + vp, "x_estacionaria": xp, "x_transitoria": xh}

    @staticmethod
    def amplitud_estacionaria(sistema, excitacion):
        """Amplitud X [m] y retraso de fase phi [rad] de la respuesta estacionaria.

        La fase se mide respecto a la excitación de referencia de cada tipo:
        F0 cos(wt) (armónica), m0 e w^2 sin(wt) (desbalance) e
        Y sin(wt) (movimiento de la base).
        """
        A, B = excitacion.coeficientes(sistema)
        w = excitacion.w
        denominador = sistema.k - sistema.m * w ** 2 + 1j * sistema.c * w
        if abs(denominador) <= 1e-12 * sistema.k:
            # Resonancia exacta sin amortiguamiento: la amplitud crece sin límite
            return float("inf"), float(np.pi / 2)
        Z = (A - 1j * B) / denominador
        referencia = 0.0 if excitacion.tipo == "armonica" else -np.pi / 2
        phi = np.angle(np.exp(1j * (referencia - np.angle(Z))))
        return float(abs(Z)), float(phi)

    # ------------------------------------------------------------------
    # Decremento logarítmico (bonificación)
    # ------------------------------------------------------------------
    @staticmethod
    def decremento_logaritmico(t, x):
        """Estima zeta a partir de los picos positivos de una señal x(t).

        Usa scipy.signal.find_peaks y promedia sobre todos los ciclos.

        delta = ln(x_i / x_{i+1}) (pendiente del ajuste de ln x_i contra i);
        zeta = delta / sqrt(4 pi^2 + delta^2)

        Returns
        -------
        dict con delta, zeta, n_picos, t_picos, x_picos y periodo amortiguado Td.
        """
        t = np.asarray(t, dtype=float)
        x = np.asarray(x, dtype=float)
        # Solo picos claros (altura y prominencia >= 5 % del máximo) para que el
        # ruido de medición no se confunda con un pico.
        umbral = 0.05 * np.max(np.abs(x))
        idx, _ = find_peaks(x, height=umbral, prominence=umbral)
        if len(idx) < 2:
            raise ValueError("Se necesitan al menos dos picos positivos para "
                             "calcular el decremento logarítmico.")
        xp, tp = x[idx], t[idx]
        n = len(idx) - 1
        # Ajuste por mínimos cuadrados de ln(x_i) = ln(x_1) - delta (i - 1):
        # con dos picos coincide con delta = ln(x1/x2) y con más picos
        # reduce el efecto del ruido.
        delta = -np.polyfit(np.arange(n + 1), np.log(xp), 1)[0]
        zeta = delta / np.sqrt(4 * np.pi ** 2 + delta ** 2)
        Td = (tp[-1] - tp[0]) / n
        return {"delta": delta, "zeta": zeta, "n_picos": len(idx),
                "t_picos": tp, "x_picos": xp, "Td": Td}

    # ------------------------------------------------------------------
    # 2 GDL (secciones 1.7 y 1.8)
    # ------------------------------------------------------------------
    @staticmethod
    def ecuacion_2gdl(sistema, perfil=None):
        """f(t, y) = A y + [0, M^-1 F(t)] con F = [k1 y_r + c1 y_r', 0]."""
        A = sistema.matriz_estado()
        Minv = np.linalg.inv(sistema.M)

        def f(t, y):
            """Derivada del vector de estado dy/dt."""
            dy = A @ y
            if perfil is not None:
                F = np.array([sistema.k1 * float(perfil.y(t)) + sistema.c1 * float(perfil.dy(t)), 0.0])
                dy[2:4] += Minv @ F
            return dy
        return f

    def resolver_2gdl(self, sistema, t_final, perfil=None, metodo=None):
        """Solución numérica del sistema de 2 GDL.

        Returns
        -------
        dict con t, x (2xN), v (2xN), a (2xN), y_via, Ec, Ep, E.
        """
        t = self.vector_tiempo(t_final)
        w, _ = sistema.modos()
        max_step = 2 * np.pi / w[-1] / 20.0
        if perfil is not None and perfil.tipo == "reductor":
            max_step = min(max_step, perfil.L / perfil.V / 50.0)
        if perfil is not None and perfil.tipo == "ondulada":
            max_step = min(max_step, 2 * np.pi / perfil.w / 20.0)
        f = self.ecuacion_2gdl(sistema, perfil)
        y0 = np.concatenate([sistema.x0, sistema.v0])
        y = self.integrar(f, t, y0, max_step, metodo)
        x, v = y[0:2], y[2:4]
        a = np.array([f(ti, y[:, i])[2:4] for i, ti in enumerate(t)]).T
        ec, ep, e = sistema.energia(x, v)
        y_via = perfil.y(t) if perfil is not None else np.zeros_like(t)
        return {"t": t, "x": x, "v": v, "a": a, "y_via": y_via, "Ec": ec, "Ep": ep, "E": e}

    @staticmethod
    def libre_analitica_2gdl(sistema, t):
        """Respuesta libre exacta del sistema de 2 GDL.

        * Si C = 0: superposición modal con modos normalizados a la masa,
          x(t) = sum_i phi_i [ (phi_i^T M x0) cos(w_i t) + (phi_i^T M v0)/w_i sin(w_i t) ].
        * Si C != 0: y(t) = expm(A t) y0 (solución exacta del sistema lineal).

        Returns
        -------
        x, v : ndarray (2, N)
        """
        t = np.asarray(t, dtype=float)
        if sistema.c1 == 0.0 and sistema.c2 == 0.0:
            w, phi = sistema.modos()
            M = sistema.M
            x = np.zeros((2, len(t)))
            v = np.zeros((2, len(t)))
            for i in range(2):
                q0 = phi[:, i] @ M @ sistema.x0
                dq0 = phi[:, i] @ M @ sistema.v0
                q = q0 * np.cos(w[i] * t) + dq0 / w[i] * np.sin(w[i] * t)
                dq = -q0 * w[i] * np.sin(w[i] * t) + dq0 * np.cos(w[i] * t)
                x += np.outer(phi[:, i], q)
                v += np.outer(phi[:, i], dq)
            return x, v
        A = sistema.matriz_estado()
        y0 = np.concatenate([sistema.x0, sistema.v0])
        dt = t[1] - t[0]
        paso = expm(A * dt)
        y = np.zeros((4, len(t)))
        y[:, 0] = expm(A * t[0]) @ y0
        for i in range(1, len(t)):
            y[:, i] = paso @ y[:, i - 1]
        return y[0:2], y[2:4]

    @staticmethod
    def condiciones_modo(sistema, modo, amplitud):
        """Desplazamientos iniciales proporcionales al modo elegido (1 o 2).

        La componente de mayor valor absoluto vale 'amplitud' [m].
        """
        if modo not in (1, 2):
            raise ValueError("El modo debe ser 1 o 2.")
        _, phi_n = sistema.modos_normalizados()
        return amplitud * phi_n[:, modo - 1]

    # ------------------------------------------------------------------
    # Respuesta en frecuencia del cuarto de vehículo
    # ------------------------------------------------------------------
    @staticmethod
    def transmisibilidad_2gdl(sistema, w):
        """|X2/Y| y |X1/Y| para excitación armónica de la vía y = Y e^{iwt}.

        Se resuelve (K - w^2 M + i w C) X = [k1 + i w c1, 0]^T Y.
        """
        w = np.atleast_1d(np.asarray(w, dtype=float))
        H1 = np.zeros_like(w)
        H2 = np.zeros_like(w)
        for i, wi in enumerate(w):
            D = sistema.K - wi ** 2 * sistema.M + 1j * wi * sistema.C
            b = np.array([sistema.k1 + 1j * wi * sistema.c1, 0.0])
            X = np.linalg.solve(D, b)
            H1[i], H2[i] = abs(X[0]), abs(X[1])
        return H1, H2
