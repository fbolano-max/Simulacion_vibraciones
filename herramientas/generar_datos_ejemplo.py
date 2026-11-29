"""Genera un archivo CSV SINTÉTICO para probar el decremento logarítmico.

Los datos NO son mediciones: se simulan con el propio modelo (m = 1 kg,
k = 400 N/m, zeta = 0,06, x0 = 20 mm) y se les suma ruido gaussiano de
0,1 mm para imitar un sensor. Sirven solo para demostrar la función.

Uso:
    python herramientas/generar_datos_ejemplo.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from simulador import SistemaVibratorio, Solucionador  # noqa: E402

DESTINO = Path(__file__).resolve().parents[1] / "datos_ejemplo" / "datos_sinteticos_decremento.csv"


def main():
    """Simula, agrega ruido y guarda el CSV de ejemplo."""
    s = SistemaVibratorio.desde_zeta(1.0, 400.0, 0.06, x0=0.02)
    sol = Solucionador(n_puntos=1001)
    r = sol.resolver_1gdl(s, 3.0)
    ruido = np.random.default_rng(2026).normal(0.0, 1e-4, r["t"].size)
    tabla = pd.DataFrame({"tiempo_s": r["t"], "desplazamiento_m": r["x"] + ruido})
    DESTINO.parent.mkdir(exist_ok=True)
    tabla.to_csv(DESTINO, index=False, float_format="%.6e")
    print("Archivo escrito:", DESTINO)


if __name__ == "__main__":
    main()
