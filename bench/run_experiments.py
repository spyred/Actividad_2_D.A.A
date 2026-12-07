"""
Banco de experimentos.

Para cada instancia y cada algoritmo:
  * 5 réplicas cronometradas (semillas 1..5) -> tiempo medio y desviación;
  * 1 ejecución adicional con tracemalloc -> memoria pico (no se cronometra,
    porque tracemalloc ralentiza la ejecución);
  * se guarda la frontera de cada réplica en resultados/crudos/*.json.

Uso:
  python -m bench.run_experiments --algos bb geo mosa --reps 5 --bb-time 30
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
import tracemalloc

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common.problem import Problem  # noqa: E402
from exact_bb import bb  # noqa: E402
from geo_heuristic import geo  # noqa: E402
from metaheuristic import mosa  # noqa: E402

ALGOS = {"bb": bb.solve, "geo": geo.solve, "mosa": mosa.solve, "hyb": mosa.solve_hybrid}


def run_one(algo, pr, seed, bb_time):
    kw = {"seed": seed}
    if algo == "bb":
        kw["time_limit"] = bb_time
    t0 = time.perf_counter()
    res = ALGOS[algo](pr, **kw)
    res["wall"] = time.perf_counter() - t0
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", default="datos/instancias")
    ap.add_argument("--out", default="resultados/crudos")
    ap.add_argument("--algos", nargs="+", default=list(ALGOS))
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--bb-time", type=float, default=30.0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    import platform
    entorno = {"python": platform.python_version(), "sistema": platform.platform(),
               "procesador": platform.processor() or platform.machine(), "cpus": os.cpu_count()}
    with open(os.path.join(os.path.dirname(os.path.abspath(args.out)), "entorno.json"), "w", encoding="utf-8") as fh:
        json.dump(entorno, fh, indent=1)
    files = sorted(glob.glob(os.path.join(args.instances, "*.json")),
                   key=lambda p: int(''.join(c for c in os.path.basename(p) if c.isdigit()) or 0))
    for path in files:
        pr = Problem.from_json(path)
        for algo in args.algos:
            # memoria pico (ejecución aparte)
            tracemalloc.start()
            run_one(algo, pr, 0, args.bb_time)
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            reps = []
            for r in range(1, args.reps + 1):
                res = run_one(algo, pr, r, args.bb_time)
                feas = all(pr.check_route_feasible(s) for _, s in res["front"])
                reps.append({
                    "seed": r, "time": res["wall"], "complete": res.get("complete", True),
                    "nodes": res.get("nodes"), "feasible_no_fly": feas,
                    "front": [{"f": list(f), "perm": s} for f, s in res["front"]],
                })
                print(f"{pr.name:12s} {algo:5s} rep{r} t={res['wall']:.2f}s |F|={len(res['front'])} "
                      f"completo={res.get('complete', True)} sin_no_fly={feas}", flush=True)
            out = {"instance": pr.name, "N": pr.n_dest, "algo": algo, "peak_mem_bytes": peak,
                   "bb_time_limit": args.bb_time if algo == "bb" else None, "reps": reps}
            with open(os.path.join(args.out, f"{pr.name}_{algo}.json"), "w", encoding="utf-8") as fh:
                json.dump(out, fh)


if __name__ == "__main__":
    main()
