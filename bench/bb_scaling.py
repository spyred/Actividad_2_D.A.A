"""
Escalabilidad del Branch-and-Bound exacto: se resuelven sub-instancias con
los n primeros destinos de la instancia N=15 (mismo mapa) para n = 6..13 y se
registra tiempo y nodos explorados hasta completar la búsqueda.

Uso: python -m bench.bb_scaling --limit 300
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.problem import Problem  # noqa: E402
from exact_bb import bb  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="datos/instancias/drones_N15.json")
    ap.add_argument("--limit", type=float, default=300)
    ap.add_argument("--out", default="resultados/escalabilidad_bb.json")
    a = ap.parse_args()
    base = json.load(open(a.base, encoding="utf-8"))
    rows = []
    for n in range(6, 14):
        d = dict(base)
        d["destinations"] = base["destinations"][:n]
        d["name"] = f"sub_N{n}"
        pr = Problem.from_dict(d)
        r = bb.solve(pr, time_limit=a.limit)
        rows.append({"n": n, "time": r["time"], "nodes": r["nodes"], "pruned": r["pruned"],
                     "complete": r["complete"], "front": len(r["front"])})
        print(rows[-1], flush=True)
        json.dump(rows, open(a.out, "w"), indent=1)
        if not r["complete"]:
            break


if __name__ == "__main__":
    main()
