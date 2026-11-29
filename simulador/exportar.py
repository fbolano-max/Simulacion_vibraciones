"""Exportación de resultados a CSV y de figuras a PNG.

Funciones independientes de la interfaz: pueden usarse desde la consola.
"""

from pathlib import Path

import numpy as np
import pandas as pd


def resultados_1gdl_a_tabla(resultado, analitica=None):
    """Convierte un resultado de 1 GDL en un DataFrame de pandas.

    Columnas: tiempo [s], desplazamiento [m], velocidad [m/s],
    aceleración [m/s²], fuerza [N], energía cinética, potencial y total [J]
    y, si se entrega, la solución analítica y el error.
    """
    datos = {
        "tiempo_s": resultado["t"],
        "desplazamiento_m": resultado["x"],
        "velocidad_m_s": resultado["v"],
        "aceleracion_m_s2": resultado["a"],
        "fuerza_N": resultado["F"],
        "energia_cinetica_J": resultado["Ec"],
        "energia_potencial_J": resultado["Ep"],
        "energia_total_J": resultado["E"],
    }
    if analitica is not None:
        datos["desplazamiento_analitico_m"] = analitica
        datos["error_m"] = np.asarray(resultado["x"]) - np.asarray(analitica)
    return pd.DataFrame(datos)


def resultados_2gdl_a_tabla(resultado):
    """Convierte un resultado de 2 GDL en un DataFrame de pandas."""
    return pd.DataFrame({
        "tiempo_s": resultado["t"],
        "desplazamiento_via_m": resultado["y_via"],
        "x1_m": resultado["x"][0],
        "v1_m_s": resultado["v"][0],
        "a1_m_s2": resultado["a"][0],
        "x2_m": resultado["x"][1],
        "v2_m_s": resultado["v"][1],
        "a2_m_s2": resultado["a"][1],
        "energia_cinetica_J": resultado["Ec"],
        "energia_potencial_J": resultado["Ep"],
        "energia_total_J": resultado["E"],
    })


def guardar_csv(tabla, ruta):
    """Guarda un DataFrame en CSV (separador coma, punto decimal, UTF-8).

    Returns
    -------
    pathlib.Path de la ruta escrita.
    """
    ruta = Path(ruta)
    if ruta.suffix.lower() != ".csv":
        ruta = ruta.with_suffix(".csv")
    tabla.to_csv(ruta, index=False, encoding="utf-8", float_format="%.10e")
    return ruta


def guardar_png(figura, ruta, dpi=200):
    """Guarda una figura de Matplotlib como PNG."""
    ruta = Path(ruta)
    if ruta.suffix.lower() != ".png":
        ruta = ruta.with_suffix(".png")
    figura.savefig(ruta, dpi=dpi, bbox_inches="tight")
    return ruta


def leer_datos_experimentales(ruta):
    """Lee un CSV con dos columnas numéricas: tiempo [s] y desplazamiento [m].

    Acepta encabezados cualesquiera; usa las dos primeras columnas.

    Raises
    ------
    ValueError
        Si el archivo no tiene al menos dos columnas numéricas y 5 filas.
    """
    tabla = pd.read_csv(ruta)
    if tabla.shape[1] < 2:
        raise ValueError("El archivo debe tener dos columnas: tiempo y desplazamiento.")
    t = pd.to_numeric(tabla.iloc[:, 0], errors="coerce").to_numpy()
    x = pd.to_numeric(tabla.iloc[:, 1], errors="coerce").to_numpy()
    validos = np.isfinite(t) & np.isfinite(x)
    if validos.sum() < 5:
        raise ValueError("El archivo no tiene suficientes datos numéricos.")
    return t[validos], x[validos]
