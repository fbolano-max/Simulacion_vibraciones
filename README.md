# Simulador de vibraciones mecánicas con interfaz gráfica

Aplicación de escritorio en Python para simular sistemas vibratorios de uno y dos
grados de libertad. Trabajo del curso **Programación para Ingenieros**, Departamento
de Ingeniería Mecánica, Universidad de Córdoba (docente: Jesús David Rhenals Julio).

**Integrantes:** Freilen Bolaño Caballero, Santiago Vásquez Guzmán y José Elías García Martínez

## Funciones

| Módulo | Qué hace |
|---|---|
| 1. Vibración libre (1 GDL) | Entradas m, k, c (o ζ con deslizador), x₀, v₀ y tiempo. Calcula ωn, fn, Tn, c_c, ζ y ωd, y clasifica el amortiguamiento automáticamente. Grafica x(t) numérica y analítica, el diagrama de fase, la energía y el error, y muestra el RMSE (solve_ivp y RK4 propio). |
| 2. Vibración forzada (1 GDL) | Fuerza armónica, desbalance rotatorio o movimiento de la base (ω directa o ω = 2πV/λ). Muestra la respuesta transitoria y estacionaria, M(r) para varios ζ, TR(r), la fase o mX/(m₀e) y el punto de operación, y advierte cuando 0,8 < r < 1,2. |
| 3. Sistema de 2 GDL | Cuarto de vehículo: matrices M, C y K, frecuencias y modos con `scipy.linalg.eigh`, ζ modal, respuesta temporal, excitación de un solo modo, reductor de velocidad, carretera ondulada, respuesta en frecuencia y animación. |

También incluye validación de entradas con mensajes de error (la ventana no se cierra),
exportación a CSV y PNG, superposición de simulaciones, menú **Archivo/Ayuda**, cálculo en
un hilo con barra de progreso y estimación de ζ por decremento logarítmico desde un CSV.

## Instalación

```bash
# 1. Python 3.10 o superior (https://www.python.org). En Linux: sudo apt install python3-tk
# 2. (Opcional) entorno virtual
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
# 3. Dependencias
pip install -r requirements.txt
```

## Ejecución

```bash
python main.py
```

La ventana abre con valores por defecto válidos; basta presionar **Simular**.

## Uso del modelo sin interfaz

```python
from simulador import SistemaVibratorio, Excitacion, Sistema2GDL, Solucionador

s = SistemaVibratorio(m=1.0, k=400.0, c=4.0, x0=0.02)   # kg, N/m, N·s/m, m
print(s.wn, s.zeta, s.tipo_amortiguamiento())

sol = Solucionador(metodo="RK45")
res = sol.resolver_1gdl(s, t_final=5.0)
x_an, v_an = sol.libre_analitica(s, res["t"])
print("RMSE =", sol.rmse(res["x"], x_an), "m")

q = Sistema2GDL(m1=38, m2=395, k1=290000, k2=29300, c1=3100, c2=3000)
w, phi = q.modos()          # rad/s y modos normalizados a la masa
```

## Pruebas y resultados del informe

```bash
python -m unittest discover -s tests -v                 # 37 pruebas
python herramientas/verificacion.py resultados          # tablas de RMSE y fig_regimenes.png
python herramientas/caso_estudio.py resultados          # caso Mercedes-AMG SLC 43: figuras y caso_estudio.json
python herramientas/generar_datos_ejemplo.py            # CSV sintético para el decremento logarítmico
python herramientas/coherencia_informe.py ../Informe_Overleaf/main.tex resultados   # cifras del informe = simulador
# Auditoría de la interfaz real (119 comprobaciones; en Windows/macOS sin xvfb-run):
xvfb-run -s "-screen 0 1400x900x24" python herramientas/auditoria_gui.py resultados/auditoria
# Capturas de la interfaz (Linux sin pantalla, requiere xvfb, ImageMagick y xdotool):
xvfb-run -s "-screen 0 1400x900x24" python herramientas/capturas.py resultados/capturas
```

`datos_ejemplo/datos_sinteticos_decremento.csv` es un archivo **sintético** generado con
el propio modelo (ζ = 0,06 con ruido de 0,1 mm). No es una medición experimental.

## Estructura

```
Simulador_Python/
├── main.py                  # punto de entrada
├── requirements.txt
├── simulador/
│   ├── modelo.py            # SistemaVibratorio, Excitacion, Sistema2GDL, PerfilCarretera
│   ├── solucionador.py      # Solucionador: solve_ivp, RK4, soluciones analíticas, RMSE
│   ├── exportar.py          # CSV y PNG
│   └── interfaz.py          # VentanaPrincipal y pestañas (Tkinter + Matplotlib)
├── tests/test_simulador.py  # pruebas automáticas (unittest)
├── herramientas/            # guiones de verificación, caso de estudio y capturas
├── datos_ejemplo/           # CSV sintético para el decremento logarítmico
└── resultados/              # figuras, JSON y capturas generadas
```

## Ejecutable sin Python (bonificación opcional)

```bash
pip install pyinstaller
pyinstaller --onefile --windowed --name SimuladorVibraciones main.py
# El ejecutable queda en dist/. Debe generarse en el mismo sistema operativo en el que se usará.
```

## Repositorio en GitHub

```bash
git init
git add .
git commit -m "Versión inicial del simulador"
git branch -M main
git remote add origin https://github.com/USUARIO/simulador-vibraciones.git
git push -u origin main
```

La guía exige commits de **todos** los integrantes: cada persona debe hacer sus propios
commits desde su cuenta (por ejemplo, una persona el módulo 2 y otra el caso de estudio).

## Librerías

NumPy, SciPy (`solve_ivp`, `linalg.eigh`, `signal.find_peaks`), Matplotlib
(`FigureCanvasTkAgg`, `NavigationToolbar2Tk`, `animation`), pandas y Tkinter/ttk.
