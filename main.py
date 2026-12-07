"""
Punto de entrada: resuelve UNA instancia .json con uno o varios algoritmos.

Ejemplos:
  python main.py --instance datos/instancias/drones_N10.json --algo all
  python main.py --instance mi_mapa.json --algo mosa --seed 7 --plot ruta.png
  python main.py --instance datos/instancias/drones_N15.json --algo bb --time-limit 60
"""
from __future__ import annotations

import argparse
import json
import time

from common.problem import Problem
from exact_bb import bb
from geo_heuristic import geo
from metaheuristic import mosa

SOLVERS = {"bb": bb.solve, "geo": geo.solve, "mosa": mosa.solve, "hyb": mosa.solve_hybrid}


def main():
    ap = argparse.ArgumentParser(description="Planificación multiobjetivo de rutas de drones")
    ap.add_argument("--instance", required=True, help="fichero .json de la instancia")
    ap.add_argument("--algo", choices=list(SOLVERS) + ["all"], default="all")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--time-limit", type=float, default=60.0, help="límite de tiempo del B&B (s)")
    ap.add_argument("--json-out", help="guarda las fronteras en este fichero")
    ap.add_argument("--plot", help="guarda un mapa con la ruta de mínima distancia")
    args = ap.parse_args()

    t0 = time.perf_counter()
    pr = Problem.from_json(args.instance)
    print(f"Instancia {pr.name}: N={pr.n_dest}, estaciones={pr.n_stations}, no-fly={len(pr.nofly)}, "
          f"capacidad={pr.capacity}  (grafo de visibilidad: {len(pr.vis_nodes)} nodos, "
          f"{len(pr.vis_edges)} aristas, {time.perf_counter() - t0:.2f}s)")
    out = {}
    for name in (SOLVERS if args.algo == "all" else [args.algo]):
        kw = {"seed": args.seed}
        if name == "bb":
            kw["time_limit"] = args.time_limit
        res = SOLVERS[name](pr, **kw)
        front = sorted(res["front"])
        extra = "" if res.get("complete", True) else "  [límite de tiempo alcanzado]"
        print(f"\n== {name}: {len(front)} soluciones no dominadas en {res['time']:.2f}s{extra}")
        print(f"{'distancia':>10} {'riesgo':>8} {'recargas':>8}  ruta (con estaciones)")
        for f, perm in front:
            print(f"{f[0]:10.2f} {f[1]:8.3f} {int(f[2]):8d}  {pr.full_route(perm)}")
        out[name] = [{"f": list(f), "perm": p, "route": pr.full_route(p)} for f, p in front]
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=1)
    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from bench.analyze import plot_map
        f, perm = min(((tuple(s["f"]), s["perm"]) for v in out.values() for s in v))
        fig, ax = plt.subplots(figsize=(5, 5))
        plot_map(ax, pr)
        poly = pr.route_polyline(perm)
        ax.plot([p[0] for p in poly], [p[1] for p in poly], "-", color="#c00000")
        ax.set_title(f"d={f[0]:.1f}  r={f[1]:.2f}  recargas={int(f[2])}")
        fig.savefig(args.plot, dpi=150, bbox_inches="tight")
        print(f"\nMapa guardado en {args.plot}")


if __name__ == "__main__":
    main()
