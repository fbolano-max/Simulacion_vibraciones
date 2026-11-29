"""Pruebas automáticas del modelo y del solucionador (sin interfaz gráfica).

Ejecutar desde la carpeta Simulador_Python:
    python -m unittest discover -s tests -v
"""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulador.modelo import (SistemaVibratorio, Excitacion, Sistema2GDL, PerfilCarretera,
                              factor_amplificacion, transmisibilidad, razon_desbalance,
                              angulo_fase, angulo_fase_base, pico_resonancia,
                              cerca_de_resonancia)
from simulador.solucionador import Solucionador
from simulador import exportar

TOL_RMSE = 1e-6  # m


class TestValidacion(unittest.TestCase):
    """Entradas físicamente imposibles o no numéricas deben dar ValueError."""

    def test_masa_no_positiva(self):
        for m in (0, -1):
            with self.assertRaises(ValueError):
                SistemaVibratorio(m, 100, 1)

    def test_rigidez_no_positiva(self):
        for k in (0, -5):
            with self.assertRaises(ValueError):
                SistemaVibratorio(1, k, 1)

    def test_amortiguamiento_negativo(self):
        with self.assertRaises(ValueError):
            SistemaVibratorio(1, 100, -0.1)

    def test_texto(self):
        with self.assertRaises(ValueError):
            SistemaVibratorio("abc", 100, 1)
        with self.assertRaises(ValueError):
            SistemaVibratorio(1, 100, 1, x0="x")

    def test_no_finito(self):
        with self.assertRaises(ValueError):
            SistemaVibratorio(np.inf, 100, 1)
        with self.assertRaises(ValueError):
            SistemaVibratorio(1, np.nan, 1)

    def test_2gdl_y_excitacion(self):
        with self.assertRaises(ValueError):
            Sistema2GDL(1, -1, 10, 10)
        with self.assertRaises(ValueError):
            Excitacion("armonica", 0.0, F0=1)
        with self.assertRaises(ValueError):
            Excitacion("otra", 1.0)
        with self.assertRaises(ValueError):
            Solucionador().vector_tiempo(-1)

    def test_c_cero_es_valido(self):
        self.assertEqual(SistemaVibratorio(1, 100, 0).zeta, 0.0)


class TestParametros(unittest.TestCase):
    """Parámetros característicos y clasificación automática."""

    def test_valores(self):
        s = SistemaVibratorio(m=4.0, k=1600.0, c=16.0)
        self.assertAlmostEqual(s.wn, 20.0)
        self.assertAlmostEqual(s.fn, 20.0 / (2 * np.pi))
        self.assertAlmostEqual(s.Tn, 2 * np.pi / 20.0)
        self.assertAlmostEqual(s.cc, 160.0)
        self.assertAlmostEqual(s.zeta, 0.1)
        self.assertAlmostEqual(s.wd, 20.0 * np.sqrt(0.99))

    def test_dimensiones(self):
        # [k/m] = (N/m)/kg = 1/s^2  ->  wn en rad/s ;  [c/cc] adimensional
        s = SistemaVibratorio.desde_zeta(2.0, 800.0, 0.25)
        self.assertAlmostEqual(s.c, 0.25 * 2 * np.sqrt(800.0 * 2.0))

    def test_clasificacion(self):
        casos = {0.0: "Sin amortiguamiento", 0.3: "Subamortiguado",
                 1.0: "Críticamente amortiguado", 1.8: "Sobreamortiguado"}
        for z, nombre in casos.items():
            s = SistemaVibratorio.desde_zeta(1.0, 100.0, z)
            self.assertEqual(s.tipo_amortiguamiento(), nombre)

    def test_raices(self):
        s = SistemaVibratorio.desde_zeta(1.0, 100.0, 2.0)
        r1, r2 = s.raices()
        for r in (r1, r2):
            self.assertAlmostEqual(abs(r ** 2 + 2 * s.zeta * s.wn * r + s.wn ** 2), 0.0, places=8)


class TestVibracionLibre(unittest.TestCase):
    """Solución analítica vs numérica en los cuatro casos."""

    ZETAS = (0.0, 0.05, 0.5, 1.0, 1.5, 4.0)

    def test_condiciones_iniciales_analitica(self):
        for z in self.ZETAS:
            s = SistemaVibratorio.desde_zeta(2.0, 500.0, z, x0=0.03, v0=-0.4)
            x, v = Solucionador.libre_analitica(s, np.array([0.0]))
            self.assertAlmostEqual(x[0], 0.03, places=12)
            self.assertAlmostEqual(v[0], -0.4, places=12)

    def test_analitica_cumple_edo(self):
        """Residuo m x'' + c x' + k x ≈ 0 con diferencias finitas."""
        for z in self.ZETAS:
            s = SistemaVibratorio.desde_zeta(2.0, 500.0, z, x0=0.03, v0=0.2)
            t = np.linspace(0, 2, 20001)
            x, v = Solucionador.libre_analitica(s, t)
            a = np.gradient(v, t)
            residuo = s.m * a[5:-5] + s.c * v[5:-5] + s.k * x[5:-5]
            escala = s.k * 0.05
            self.assertLess(np.max(np.abs(residuo)) / escala, 1e-3)
            self.assertLess(np.max(np.abs(np.gradient(x, t) - v)[5:-5]), 1e-3)

    def test_rmse_metodos(self):
        for metodo in ("RK45", "RK23", "DOP853", "LSODA", "RK4 propio"):
            sol = Solucionador(metodo=metodo, n_puntos=4000)
            for z in self.ZETAS:
                s = SistemaVibratorio.desde_zeta(1.0, 400.0, z, x0=0.02, v0=0.1)
                r = sol.resolver_1gdl(s, 5.0)
                xa, _ = sol.libre_analitica(s, r["t"])
                self.assertLess(sol.rmse(r["x"], xa), TOL_RMSE, f"{metodo}, zeta={z}")

    def test_energia_conservativa(self):
        s = SistemaVibratorio(1.0, 400.0, 0.0, x0=0.02, v0=0.1)
        for metodo in ("RK45", "RK4 propio"):
            r = Solucionador(metodo=metodo, n_puntos=5000).resolver_1gdl(s, 10.0)
            variacion = (r["E"].max() - r["E"].min()) / r["E"][0]
            self.assertLess(variacion, 1e-6, metodo)

    def test_balance_energia_con_amortiguamiento(self):
        """E(t) - E(0) = -∫ c v² dt (sección 1.6)."""
        s = SistemaVibratorio(1.0, 400.0, 4.0, x0=0.02)
        r = Solucionador(n_puntos=20001).resolver_1gdl(s, 3.0)
        disipada = np.concatenate([[0], np.cumsum(0.5 * (r["v"][1:] ** 2 + r["v"][:-1] ** 2)
                                                  * np.diff(r["t"]))]) * s.c
        error = np.max(np.abs(r["E"] - r["E"][0] + disipada)) / r["E"][0]
        self.assertLess(error, 1e-5)
        self.assertTrue(np.all(np.diff(r["E"]) <= 1e-12))  # nunca aumenta

    def test_critico_es_el_mas_rapido(self):
        """El caso crítico vuelve al equilibrio antes que el sobreamortiguado."""
        t = np.linspace(0, 3, 3001)
        tiempos = {}
        for z in (1.0, 2.0):
            s = SistemaVibratorio.desde_zeta(1.0, 100.0, z, x0=0.01)
            x, _ = Solucionador.libre_analitica(s, t)
            tiempos[z] = t[np.argmax(np.abs(x) < 0.0002)]
        self.assertLess(tiempos[1.0], tiempos[2.0])

    def test_decremento_logaritmico(self):
        s = SistemaVibratorio.desde_zeta(1.0, 400.0, 0.05, x0=0.02)
        sol = Solucionador(n_puntos=20000)
        r = sol.resolver_1gdl(s, 5.0)
        d = sol.decremento_logaritmico(r["t"], r["x"])
        self.assertAlmostEqual(d["zeta"], 0.05, places=4)
        self.assertAlmostEqual(2 * np.pi / d["Td"], s.wd, places=2)


class TestVibracionForzada(unittest.TestCase):
    """Respuesta forzada y curvas de respuesta en frecuencia."""

    def setUp(self):
        self.s = SistemaVibratorio(10.0, 4000.0, 40.0, x0=0.005, v0=0.0)
        self.sol = Solucionador(n_puntos=8000)

    def test_rmse_tres_excitaciones(self):
        for tipo in Excitacion.TIPOS:
            for r_op in (0.3, 0.9, 1.0, 2.5):
                w = r_op * self.s.wn
                exc = Excitacion(tipo, w, F0=50.0, m0=0.5, e=0.01, Y=0.01)
                res = self.sol.resolver_1gdl(self.s, 8.0, exc)
                an = self.sol.forzada_analitica(self.s, exc, res["t"])
                self.assertLess(self.sol.rmse(res["x"], an["x"]), TOL_RMSE, f"{tipo}, r={r_op}")

    def test_amplitudes_con_formulas_de_la_guia(self):
        z = self.s.zeta
        for r_op in (0.2, 0.8, 1.0, 1.7, 3.0):
            w = r_op * self.s.wn
            X, phi = self.sol.amplitud_estacionaria(self.s, Excitacion("armonica", w, F0=50.0))
            self.assertAlmostEqual(X, 50.0 / self.s.k * factor_amplificacion(r_op, z), places=12)
            self.assertAlmostEqual(phi, angulo_fase(r_op, z), places=10)
            X, phi = self.sol.amplitud_estacionaria(self.s, Excitacion("base", w, Y=0.01))
            self.assertAlmostEqual(X / 0.01, transmisibilidad(r_op, z), places=10)
            self.assertAlmostEqual(phi, angulo_fase_base(r_op, z), places=10)
            X, phi = self.sol.amplitud_estacionaria(self.s, Excitacion("desbalance", w, m0=0.5, e=0.01))
            self.assertAlmostEqual(self.s.m * X / (0.5 * 0.01), razon_desbalance(r_op, z), places=10)
            self.assertAlmostEqual(phi, angulo_fase(r_op, z), places=10)

    def test_fase_en_cuadrante_correcto(self):
        self.assertAlmostEqual(angulo_fase(1.0, 0.1), np.pi / 2)
        self.assertGreater(angulo_fase(2.0, 0.1), np.pi / 2)
        self.assertLessEqual(angulo_fase(10.0, 0.1), np.pi)

    def test_pico(self):
        r = np.linspace(0, 2, 200001)
        for z in (0.05, 0.2, 0.5):
            M = factor_amplificacion(r, z)
            r_p, M_max = pico_resonancia(z)
            self.assertAlmostEqual(r[np.argmax(M)], r_p, places=4)
            self.assertAlmostEqual(M.max(), M_max, places=6)

    def test_aislamiento(self):
        for z in (0.05, 0.3, 0.7):
            self.assertLess(transmisibilidad(1.5, z), 1.0)
            self.assertGreater(transmisibilidad(1.3, z), 1.0)
            self.assertAlmostEqual(float(transmisibilidad(np.sqrt(2), z)), 1.0, places=12)

    def test_resonancia_sin_amortiguamiento(self):
        """x_p = F0 t sin(wn t) / (2 m wn): crecimiento lineal."""
        s = SistemaVibratorio(2.0, 800.0, 0.0)
        exc = Excitacion("armonica", s.wn, F0=10.0)
        res = self.sol.resolver_1gdl(s, 6.0, exc)
        an = self.sol.forzada_analitica(s, exc, res["t"])
        esperado = 10.0 / (2 * s.m * s.wn) * res["t"] * np.sin(s.wn * res["t"])
        self.assertLess(self.sol.rmse(an["x"], esperado), 1e-14)
        self.assertLess(self.sol.rmse(res["x"], an["x"]), TOL_RMSE)
        X, _ = self.sol.amplitud_estacionaria(s, exc)
        self.assertTrue(np.isinf(X))

    def test_balance_energia_forzado(self):
        """dE/dt = -c v² + F v (sección 1.6)."""
        exc = Excitacion("armonica", 15.0, F0=50.0)
        r = Solucionador(n_puntos=40001).resolver_1gdl(self.s, 4.0, exc)
        integrando = -self.s.c * r["v"] ** 2 + r["F"] * r["v"]
        trabajo = np.concatenate([[0], np.cumsum(0.5 * (integrando[1:] + integrando[:-1])
                                                 * np.diff(r["t"]))])
        self.assertLess(np.max(np.abs(r["E"] - r["E"][0] - trabajo)), 1e-5 * np.max(r["E"]))

    def test_banda_resonancia_y_velocidad(self):
        self.assertTrue(cerca_de_resonancia(1.0))
        self.assertFalse(cerca_de_resonancia(0.8))
        self.assertFalse(cerca_de_resonancia(1.25))
        self.assertAlmostEqual(Excitacion.omega_desde_velocidad(10.0, 5.0), 4 * np.pi)


class Test2GDL(unittest.TestCase):
    """Frecuencias, modos y respuestas del sistema de dos grados de libertad."""

    def setUp(self):
        self.s = Sistema2GDL(45.0, 442.0, 250000.0, 27000.0, 0.0, 0.0, x0=(0.0, 0.05))

    def test_matrices(self):
        np.testing.assert_allclose(self.s.K, [[277000.0, -27000.0], [-27000.0, 27000.0]])
        np.testing.assert_allclose(self.s.M, np.diag([45.0, 442.0]))

    def test_frecuencias_cumplen_determinante(self):
        w, phi = self.s.modos()
        for wi in w:
            D = self.s.K - wi ** 2 * self.s.M
            self.assertLess(abs(np.linalg.det(D)) / np.linalg.norm(self.s.K) ** 2, 1e-10)
        # Comparación con la fórmula cerrada de la ecuación característica
        m1, m2, k1, k2 = self.s.m1, self.s.m2, self.s.k1, self.s.k2
        a = m1 * m2
        b = -((k1 + k2) * m2 + k2 * m1)
        c = k1 * k2
        lam = np.sort(np.roots([a, b, c]))
        np.testing.assert_allclose(w, np.sqrt(lam), rtol=1e-12)

    def test_ortogonalidad_y_forma(self):
        w, phi = self.s.modos()
        np.testing.assert_allclose(phi.T @ self.s.M @ phi, np.eye(2), atol=1e-12)
        np.testing.assert_allclose(phi.T @ self.s.K @ phi, np.diag(w ** 2), rtol=1e-10, atol=1e-6)
        self.assertGreater(phi[0, 0] * phi[1, 0], 0)   # modo 1 en fase
        self.assertLess(phi[0, 1] * phi[1, 1], 0)      # modo 2 en contrafase

    def test_rmse_sin_y_con_amortiguamiento(self):
        sol = Solucionador(n_puntos=6000)
        for c1, c2 in ((0.0, 0.0), (0.0, 1700.0), (300.0, 2500.0)):
            s = Sistema2GDL(45.0, 442.0, 250000.0, 27000.0, c1, c2, x0=(0.01, 0.05), v0=(0.0, -0.2))
            r = sol.resolver_2gdl(s, 3.0)
            xa, _ = sol.libre_analitica_2gdl(s, r["t"])
            self.assertLess(sol.rmse(r["x"], xa), TOL_RMSE)

    def test_energia_conservativa(self):
        r = Solucionador(n_puntos=8000).resolver_2gdl(self.s, 3.0)
        self.assertLess((r["E"].max() - r["E"].min()) / r["E"][0], 1e-6)

    def test_excitacion_modo_individual(self):
        sol = Solucionador(n_puntos=6000)
        w, _ = self.s.modos()
        for modo in (1, 2):
            s = Sistema2GDL(45.0, 442.0, 250000.0, 27000.0)
            s.x0 = sol.condiciones_modo(s, modo, 0.01)
            r = sol.resolver_2gdl(s, 2.0)
            # La razón x1/x2 se mantiene constante (forma modal) y la frecuencia es w_modo
            _, phi = s.modos_normalizados()
            np.testing.assert_allclose(r["x"], np.outer(phi[:, modo - 1] * 0.01,
                                                        np.cos(w[modo - 1] * r["t"])), atol=1e-7)

    def test_modos_amortiguados(self):
        s = Sistema2GDL(45.0, 442.0, 250000.0, 27000.0, 0.0, 1700.0)
        filas = s.modos_amortiguados()
        self.assertEqual(len(filas), 2)
        for wn, z, wd in filas:
            self.assertTrue(0 < z < 1)
            self.assertAlmostEqual(wd, wn * np.sqrt(1 - z ** 2), places=8)

    def test_transmisibilidad_baja_frecuencia(self):
        s = Sistema2GDL(45.0, 442.0, 250000.0, 27000.0, 0.0, 1700.0)
        H1, H2 = Solucionador.transmisibilidad_2gdl(s, np.array([1e-3]))
        self.assertAlmostEqual(H1[0], 1.0, places=5)
        self.assertAlmostEqual(H2[0], 1.0, places=5)

    def test_perfil_reductor(self):
        p = PerfilCarretera("reductor", V=5.0, h=0.08, L=2.0, t0=0.5)
        t = np.array([0.0, 0.5, 0.7, 0.9, 1.0])
        np.testing.assert_allclose(p.y(t), [0, 0, 0.08, 0, 0], atol=1e-12)


class TestExportacion(unittest.TestCase):
    """CSV y PNG se escriben y se pueden volver a leer."""

    def test_csv_png(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        s = SistemaVibratorio(1.0, 100.0, 1.0, x0=0.01)
        sol = Solucionador(n_puntos=500)
        r = sol.resolver_1gdl(s, 2.0)
        xa, _ = sol.libre_analitica(s, r["t"])
        with tempfile.TemporaryDirectory() as carpeta:
            ruta = exportar.guardar_csv(exportar.resultados_1gdl_a_tabla(r, xa), Path(carpeta) / "a")
            tabla = pd.read_csv(ruta)
            for col in ("tiempo_s", "desplazamiento_m", "velocidad_m_s", "energia_total_J"):
                self.assertIn(col, tabla.columns)
            self.assertEqual(len(tabla), 500)
            np.testing.assert_allclose(tabla["desplazamiento_m"], r["x"], rtol=1e-9)
            fig, eje = plt.subplots()
            eje.plot(r["t"], r["x"])
            png = exportar.guardar_png(fig, Path(carpeta) / "b")
            self.assertTrue(png.exists() and png.stat().st_size > 1000)
            plt.close(fig)
            t, x = exportar.leer_datos_experimentales(ruta)
            self.assertEqual(len(t), 500)

    def test_2gdl_csv(self):
        s = Sistema2GDL(45.0, 442.0, 250000.0, 27000.0, 0.0, 1700.0)
        r = Solucionador(n_puntos=300).resolver_2gdl(s, 2.0, PerfilCarretera("reductor", V=8.0))
        tabla = exportar.resultados_2gdl_a_tabla(r)
        self.assertEqual(tabla.shape, (300, 11))


if __name__ == "__main__":
    unittest.main(verbosity=2)
