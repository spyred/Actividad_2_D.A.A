"""Punto de entrada único: pruebas + instancias + experimentos + métricas y gráficas.

    python ejecutar.py             # todo (≈ 10 min: el B&B se corta a los 30 s por réplica)
    python ejecutar.py --rapido    # versión corta (2 réplicas, B&B con límite de 5 s)
    python ejecutar.py --demo      # sólo una demostración con la instancia N = 10

Equivale a `make run`. Útil en Windows, donde `make` no suele estar instalado.
"""

import subprocess
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parent


def paso(titulo, args):
    print(f"\n=== {titulo} ===", flush=True)
    t0 = time.time()
    subprocess.run([sys.executable, *args], cwd=RAIZ, check=True)
    print(f"({time.time() - t0:.1f} s)")


if __name__ == "__main__":
    if "--demo" in sys.argv:
        paso("Demostración (N = 10, los cuatro algoritmos)",
             ["main.py", "--instance", "datos/instancias/drones_N10.json", "--algo", "all",
              "--plot", "resultados/demo_N10.png"])
        sys.exit()
    reps, bb = ("2", "5") if "--rapido" in sys.argv else ("5", "30")
    paso("Pruebas de corrección", ["-m", "unittest", "discover", "-s", "tests", "-v"])
    paso("Generación de instancias", ["-m", "bench.gen_instances"])
    paso("Experimentos", ["-m", "bench.run_experiments", "--reps", reps, "--bb-time", bb])
    if "--rapido" not in sys.argv:
        paso("Escalabilidad del B&B exacto", ["-m", "bench.bb_scaling"])
    paso("Métricas, tablas y gráficas", ["-m", "bench.analyze"])
    print("\nResultados en la carpeta resultados/")
