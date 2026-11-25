"""Punto de entrada del simulador de vibraciones mecánicas.

Ejecución:
    python main.py
"""

from simulador.interfaz import VentanaPrincipal


def main():
    """Crea la ventana principal y arranca el ciclo de eventos de Tkinter."""
    app = VentanaPrincipal()
    app.mainloop()


if __name__ == "__main__":
    main()
