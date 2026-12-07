"""
Heurística geométrica basada en visibilidad e intersección de segmentos.

Idea: aprovechar la geometría del plano para construir rápido rutas factibles
y razonablemente buenas, y barrer varias ponderaciones de los objetivos para
obtener una aproximación de la frontera de Pareto.

  1. Grafo de visibilidad (común a los tres enfoques, ver common/problem.py):
     los tramos se calculan con los tests de intersección segmento-polígono,
     de modo que cualquier secuencia de vértices es ya un camino sin zonas
     no-fly.
  2. Construcción por inserción desde el cierre convexo: el circuito inicial
     es el cierre convexo de {hub} U destinos (en un TSP euclídeo los puntos
     del cierre aparecen en el óptimo en el mismo orden) y el resto se inserta
     con la regla de inserción más barata usando el coste escalarizado
     c_lambda(a,b) = lambda*D(a,b)/D0 + (1-lambda)*R(a,b)/R0.
  3. Descruzado geométrico: si dos tramos rectos de la ruta se cortan
     (segments_intersect), se invierte el tramo intermedio (movimiento 2-opt)
     y se acepta si mejora el objetivo escalarizado.
  4. Búsqueda local 2-opt + or-opt (primera mejora) sobre el objetivo
     escalarizado completo (incluye recargas mediante el decodificador).
  5. Todas las soluciones aceptadas entran en un archivo de Pareto.

Es determinista: las réplicas sólo varían en tiempo.
"""
from __future__ import annotations

import time
from typing import Dict, List

from common import geometry as G
from common.pareto import ParetoArchive
from common.problem import INF, Problem
from exact_bb.bb import nearest_neighbor


def hull_insertion(pr: Problem, cost) -> List[int]:
    ids = [0] + pr.dests
    pts = [pr.pts[i] for i in ids]
    hull = [ids[k] for k in G.convex_hull(pts)]
    tour = hull[:]
    if 0 not in tour:  # el hub no está en el cierre: se inserta en el mejor hueco
        k = min(range(len(tour)), key=lambda k: cost(tour[k], 0) + cost(0, tour[(k + 1) % len(tour)])
                - cost(tour[k], tour[(k + 1) % len(tour)]))
        tour.insert(k + 1, 0)
    rest = [v for v in pr.dests if v not in tour]
    while rest:
        best = None
        for v in rest:
            for k in range(len(tour)):
                a, b = tour[k], tour[(k + 1) % len(tour)]
                delta = cost(a, v) + cost(v, b) - cost(a, b)
                if best is None or delta < best[0]:
                    best = (delta, v, k)
        _, v, k = best
        tour.insert(k + 1, v)
        rest.remove(v)
    h = tour.index(0)
    tour = tour[h:] + tour[:h]
    return tour[1:]  # permutación de destinos (el hub queda implícito)


def _scal(f, lam, mu, ds, rs):
    if f[0] == INF:
        return INF
    return lam * f[0] / ds + (1 - lam) * f[1] / rs + mu * f[2]


def uncross(pr: Problem, perm: List[int], score, archive) -> List[int]:
    """Elimina cruces entre tramos rectos usando segments_intersect."""
    improved = True
    cur = perm[:]
    fcur = pr.evaluate(cur)
    scur = score(fcur)
    while improved:
        improved = False
        seq = [0] + cur + [0]
        P = [pr.pts[v] for v in seq]
        m = len(seq) - 1
        for i in range(m - 2):
            for j in range(i + 2, m):
                if i == 0 and j == m - 1:
                    continue
                if G.segments_cross_properly(P[i], P[i + 1], P[j], P[j + 1]):
                    cand = cur[:i] + cur[i:j][::-1] + cur[j:]
                    f = pr.evaluate(cand)
                    s = score(f)
                    if s < scur - 1e-12:
                        cur, fcur, scur = cand, f, s
                        archive.add(f, cur)
                        improved = True
                        break
            if improved:
                break
    return cur


def local_search(pr: Problem, perm: List[int], score, archive) -> List[int]:
    cur = perm[:]
    fcur = pr.evaluate(cur)
    scur = score(fcur)
    n = len(cur)
    improved = True
    while improved:
        improved = False
        # 2-opt
        for i in range(n - 1):
            for j in range(i + 2, n + 1):
                cand = cur[:i] + cur[i:j][::-1] + cur[j:]
                f = pr.evaluate(cand)
                s = score(f)
                if s < scur - 1e-12:
                    cur, fcur, scur = cand, f, s
                    archive.add(f, cur)
                    improved = True
        # or-opt (mover segmentos de 1..3 destinos)
        for L in (1, 2, 3):
            for i in range(n - L + 1):
                seg = cur[i:i + L]
                rest = cur[:i] + cur[i + L:]
                for k in range(len(rest) + 1):
                    if k == i:
                        continue
                    cand = rest[:k] + seg + rest[k:]
                    f = pr.evaluate(cand)
                    s = score(f)
                    if s < scur - 1e-12:
                        cur, fcur, scur = cand, f, s
                        archive.add(f, cur)
                        improved = True
                        break
    return cur


def solve(pr: Problem, n_weights: int = 11, mus=(0.0, 0.25), seed: int = 0, **_) -> Dict:
    t0 = time.perf_counter()
    archive = ParetoArchive()
    nn = nearest_neighbor(pr)
    f_nn = pr.evaluate(nn)
    ds, rs = f_nn[0], f_nn[1]  # escalas de normalización
    archive.add(f_nn, nn)
    for mu in mus:
        for k in range(n_weights):
            lam = k / (n_weights - 1)
            cost = lambda a, b, lam=lam: lam * pr.D[a][b] / ds + (1 - lam) * pr.R[a][b] / rs
            score = lambda f, lam=lam, mu=mu: _scal(f, lam, mu, ds, rs)
            perm = hull_insertion(pr, cost)
            archive.add(pr.evaluate(perm), perm)
            perm = uncross(pr, perm, score, archive)
            perm = local_search(pr, perm, score, archive)
            archive.add(pr.evaluate(perm), perm)
    return {"front": [(f, s) for f, s in archive.items], "time": time.perf_counter() - t0,
            "complete": True}
