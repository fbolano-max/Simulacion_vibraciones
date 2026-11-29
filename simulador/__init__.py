"""Paquete del simulador de vibraciones mecánicas.

Separación por capas:
    modelo.py        -> modelo físico (SistemaVibratorio, Excitacion, Sistema2GDL)
    solucionador.py  -> cálculos numéricos y analíticos (Solucionador)
    exportar.py      -> exportación CSV / PNG
    interfaz.py      -> interfaz gráfica (VentanaPrincipal), única capa con Tkinter
"""

from .modelo import (SistemaVibratorio, Excitacion, Sistema2GDL, PerfilCarretera,
                     factor_amplificacion, transmisibilidad, razon_desbalance,
                     angulo_fase, angulo_fase_base, pico_resonancia, cerca_de_resonancia)
from .solucionador import Solucionador

__all__ = ["SistemaVibratorio", "Excitacion", "Sistema2GDL", "PerfilCarretera",
           "Solucionador", "factor_amplificacion", "transmisibilidad",
           "razon_desbalance", "angulo_fase", "angulo_fase_base", "pico_resonancia", "cerca_de_resonancia"]

__version__ = "1.0.0"
