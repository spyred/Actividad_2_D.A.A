# Planificación multiobjetivo de rutas de drones: Branch-and-Bound, heurística geométrica y MOSA

Actividad 2 de **Diseño Avanzado de Algoritmos**. Un dron sale de un hub central, visita **todos los
destinos una sola vez** y vuelve (circuito hamiltoniano) sin atravesar **zonas no-fly** (polígonos),
con batería limitada y **estaciones de recarga**. Se minimizan a la vez la **distancia**, el
**riesgo** acumulado y el **número de recargas**, y se aproxima la frontera de Pareto con tres técnicas.

| Carpeta | Técnica | Tiempo | Resultado |
|---|---|---|---|
| `exact_bb/`      | Branch-and-Bound con cotas inferiores vectoriales y poda por dominancia | O(N!·N²) peor caso | frontera exacta (≤ 13 destinos en < 30 s) |
| `geo_heuristic/` | Grafo de visibilidad + inserción desde el cierre convexo + descruzado con `segments_intersect` + 2-opt/or-opt | polinómico | soluciones soportadas, determinista |
| `metaheuristic/` | Recocido simulado multiobjetivo (MOSA) con archivo y crowding de NSGA-II; `solve_hybrid` = geo + MOSA | 6000·N iteraciones | frontera aproximada, estocástica |

Los algoritmos, las pruebas y los experimentos usan únicamente la biblioteca estándar de Python
(≥ 3.9). Para generar las gráficas se requiere `matplotlib` (`pip install -r requirements.txt`).

## Ejecución

```bash
python ejecutar.py            # pruebas, instancias, experimentos (5 réplicas), tablas y gráficas (≈ 10 min)
python ejecutar.py --rapido   # versión corta (2 réplicas, B&B con límite de 5 s)
python ejecutar.py --demo     # demostración con la instancia N = 10
python main.py --instance datos/instancias/drones_N15.json --algo mosa   # cualquier instancia .json
python -m unittest discover -s tests -v                                 # sólo pruebas unitarias
```

Con `make` (Linux/macOS): `make run`, `make solve INST=mapa.json ALGO=geo`, `make demo`, `make test`.
`--algo` admite `bb`, `geo`, `mosa`, `hyb` o `all`.

## Estructura del proyecto

```
exact_bb/        Branch-and-Bound multiobjetivo (bb.py)
geo_heuristic/   heurística geométrica de visibilidad (geo.py)
metaheuristic/   MOSA y variante híbrida (mosa.py)
common/
  geometry.py    orient, segments_intersect, punto en polígono, distancias
  problem.py     instancia .json, grafo de visibilidad, pesos <d, r, e> y decodificador con recargas
  pareto.py      dominancia, archivo, ordenación no dominada y crowding (NSGA-II), HV 2D/3D, diversidad
bench/
  gen_instances.py    genera las instancias (semillas fijas)
  run_experiments.py  5 réplicas por algoritmo e instancia: tiempo, memoria pico y frontera
  bb_scaling.py       escalabilidad del B&B exacto en sub-instancias (n = 6..13)
  analyze.py          métricas, tablas y gráficas
datos/instancias/  drones_N10/15/20/25.json (dataset)
resultados/        crudos/*.json (fronteras), resumen.csv/.md, entorno.json, figuras PNG
memoria/           memoria técnica (Word y PDF)
tests/             pruebas unitarias (unittest)
main.py            resolver una instancia concreta
ejecutar.py        punto de entrada único
```

## Formato de instancia (.json)

```json
{
  "name": "drones_N10",
  "hub": [50, 50],
  "destinations": [[x, y], ...],
  "stations": [[x, y], ...],
  "nofly": [[[x, y], [x, y], ...], ...],
  "sensitive": [{"center": [x, y], "radius": r, "weight": 1.0}],
  "battery": {"capacity": 154.8, "per_distance": 1.0, "per_turn": 1.5, "per_hop": 2.0},
  "risk": {"sensitive_weight": 0.1}
}
```

`nofly` es una lista de polígonos simples (convexos o no) y `sensitive`, una lista de zonas
circulares que se pueden sobrevolar con penalización de riesgo.

## Publicar el repositorio en GitHub

```bash
git init
git add .
git commit -m "Actividad 2: rutas de drones multiobjetivo (B&B, heurística geométrica y MOSA)"
git branch -M main
git remote add origin https://github.com/spyred/Actividad_2_D.A.A.git
git push -u origin main
```
