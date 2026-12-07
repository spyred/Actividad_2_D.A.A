"""
Generador de instancias sintéticas (.json) reproducibles.

Mapa de 100x100 con el hub en el centro, N destinos, K estaciones de recarga,
P >= 3 polígonos no-fly (rectángulos, polígonos convexos y uno en forma de L,
no convexo) y Z zonas sensibles circulares (colegios, hospitales...) que sí se
pueden sobrevolar pero penalizan el riesgo.

La capacidad de batería se fija para que un circuito típico necesite entre 1 y 3
recargas; después se prueban 3.000 órdenes de visita aleatorios y, si alguno
no es decodificable, se aumenta la capacidad un 5 % y se repite.

Uso:  python -m bench.gen_instances --out datos/instancias
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common import geometry as G  # noqa: E402
from common.problem import Problem  # noqa: E402

CONFIGS = [  # (N, estaciones, polígonos, zonas sensibles, semilla)
    (10, 3, 3, 2, 101),
    (15, 3, 4, 2, 202),
    (20, 4, 4, 3, 303),
    (25, 4, 5, 3, 404),
]


def random_polygon(rng: random.Random):
    kind = rng.choice(["rect", "convex", "L"])
    cx, cy = rng.uniform(15, 85), rng.uniform(15, 85)
    if kind == "rect":
        w, h = rng.uniform(8, 18), rng.uniform(8, 18)
        return [(cx - w / 2, cy - h / 2), (cx + w / 2, cy - h / 2), (cx + w / 2, cy + h / 2), (cx - w / 2, cy + h / 2)]
    if kind == "convex":
        r = rng.uniform(6, 10)
        pts = [(cx + r * math.cos(a), cy + r * math.sin(a))
               for a in sorted(rng.uniform(0, 2 * math.pi) for _ in range(7))]
        hull = G.convex_hull(pts)
        return [pts[i] for i in hull]
    w, h, t = rng.uniform(12, 18), rng.uniform(12, 18), rng.uniform(4, 6)
    x0, y0 = cx - w / 2, cy - h / 2
    return [(x0, y0), (x0 + w, y0), (x0 + w, y0 + t), (x0 + t, y0 + t), (x0 + t, y0 + h), (x0, y0 + h)]


def bbox(poly, margin=0.0):
    xs, ys = [p[0] for p in poly], [p[1] for p in poly]
    return min(xs) - margin, min(ys) - margin, max(xs) + margin, max(ys) + margin


def boxes_overlap(a, b):
    return not (a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1])


def far_from_polys(p, polys, margin):
    for poly in polys:
        if G.point_in_polygon(p, poly):
            return False
        n = len(poly)
        if min(G.point_segment_distance(p, poly[i], poly[(i + 1) % n]) for i in range(n)) < margin:
            return False
    return True


def make_instance(N, K, P, Z, seed):
    rng = random.Random(seed)
    hub = (50.0, 50.0)
    polys = []
    while len(polys) < P:
        poly = random_polygon(rng)
        bb = bbox(poly, 4)
        if any(boxes_overlap(bb, bbox(q, 4)) for q in polys):
            continue
        if far_from_polys(hub, [poly], 5):
            polys.append([(round(x, 2), round(y, 2)) for x, y in poly])

    def sample_point(existing):
        while True:
            p = (round(rng.uniform(3, 97), 2), round(rng.uniform(3, 97), 2))
            if far_from_polys(p, polys, 1.5) and all(G.dist(p, q) > 4 for q in existing):
                return p

    used = [hub]
    dests = []
    for _ in range(N):
        p = sample_point(used)
        dests.append(p)
        used.append(p)
    stations = []
    # estaciones repartidas por cuadrantes para que la red de recarga sea útil
    quads = [(0, 50, 0, 50), (50, 100, 0, 50), (0, 50, 50, 100), (50, 100, 50, 100)]
    rng.shuffle(quads)
    for k in range(K):
        x0, x1, y0, y1 = quads[k % 4]
        while True:
            p = (round(rng.uniform(x0 + 8, x1 - 8), 2), round(rng.uniform(y0 + 8, y1 - 8), 2))
            if far_from_polys(p, polys, 1.5) and all(G.dist(p, q) > 4 for q in used):
                break
        stations.append(p)
        used.append(p)
    sensitive = []
    for _ in range(Z):
        c = (round(rng.uniform(15, 85), 2), round(rng.uniform(15, 85), 2))
        sensitive.append({"center": list(c), "radius": round(rng.uniform(7, 12), 2), "weight": 1.0})

    data = {
        "name": f"drones_N{N}",
        "seed": seed,
        "area": [100, 100],
        "hub": list(hub),
        "destinations": [list(p) for p in dests],
        "stations": [list(p) for p in stations],
        "nofly": [[list(v) for v in poly] for poly in polys],
        "sensitive": sensitive,
        "battery": {"capacity": 0.0, "per_distance": 1.0, "per_turn": 1.5, "per_hop": 2.0},
        "risk": {"sensitive_weight": 0.1},
    }
    # capacidad: ~ 1/2.5 de la longitud de un circuito de vecino más próximo,
    # y se aumenta si alguno de los 3.000 órdenes aleatorios probados no es decodificable.
    data["battery"]["capacity"] = 1e9
    pr = Problem.from_dict(data)
    tour, cur, left = [], 0, set(pr.dests)
    while left:
        nxt = min(left, key=lambda v: pr.D[cur][v])
        tour.append(nxt)
        left.remove(nxt)
        cur = nxt
    nn_energy = sum(pr.E[a][b] for a, b in zip([0] + tour, tour + [0]))
    cap = round(nn_energy / 2.5, 1)
    while True:
        data["battery"]["capacity"] = cap
        pr = Problem.from_dict(data)
        ok = True
        for _ in range(3000):
            perm = pr.dests[:]
            rng.shuffle(perm)
            if pr.evaluate(perm)[0] == math.inf:
                ok = False
                break
        if ok:
            break
        cap = round(cap * 1.05, 1)
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="datos/instancias")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for N, K, P, Z, seed in CONFIGS:
        data = make_instance(N, K, P, Z, seed)
        path = os.path.join(args.out, f"drones_N{N}.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=1)
        print(f"{path}: N={N} K={K} no-fly={P} sensibles={Z} capacidad={data['battery']['capacity']}")


if __name__ == "__main__":
    main()
