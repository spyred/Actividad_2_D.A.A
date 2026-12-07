"""
Branch-and-Bound multiobjetivo (backtracking con poda por cotas).

Espacio de búsqueda: árbol de permutaciones de los destinos. Cada nodo del
árbol es un prefijo de ruta con su estado (vértice actual, batería restante y
vector de costes acumulado (distancia, riesgo, recargas)), que se extiende con
el mismo decodificador que usan los otros dos enfoques: todos optimizan
exactamente el mismo modelo.

Cota inferior del nodo (vector):
    LB = coste_acumulado + (LB_dist, LB_riesgo, LB_recargas) del resto, con
    LB_x = suma, para el vértice actual y cada destino no visitado, del arco
    "más barato" que sale de él hacia un no visitado o hacia el hub (salida
    mínima, cota clásica del TSP). Para que siga siendo válida con paradas de
    recarga, el arco mínimo se calcula sobre w*(a,b) = min(w(a,b),
    min_s w(a,s)+w(s,b)).
    LB_recargas = ceil((LB_energia - bateria_actual) / capacidad), ya que cada
    recarga aporta como mucho una batería completa.

Poda: si algún punto del archivo de Pareto domina débilmente LB, ninguna
completación del prefijo puede aportar una solución no dominada -> se poda.
El archivo se inicializa con una solución voraz (vecino más próximo) para
tener cotas desde el principio y los hijos se exploran en orden de distancia
(primero el más cercano) para encontrar pronto buenas soluciones.

Con N grande la búsqueda exacta es intratable (N! hojas): se admite un límite
de tiempo; si se alcanza, el resultado es la frontera encontrada hasta ese
momento (B&B "anytime") y se marca como no completado.
"""
from __future__ import annotations

import math
import time
from typing import Dict, List, Optional

from common.pareto import ParetoArchive, weakly_dominates
from common.problem import INF, Problem


class _Timeout(Exception):
    pass


def _detour_matrix(pr: Problem, M: List[List[float]]) -> List[List[float]]:
    S = pr.stations
    n = len(M)
    out = [[0.0] * n for _ in range(n)]
    for a in range(n):
        for b in range(n):
            if a == b:
                continue
            best = M[a][b]
            for s in S:
                if s != a and s != b:
                    best = min(best, M[a][s] + M[s][b])
            out[a][b] = best
    return out


def nearest_neighbor(pr: Problem) -> List[int]:
    tour, cur, left = [], 0, set(pr.dests)
    while left:
        nxt = min(left, key=lambda v: pr.D[cur][v])
        tour.append(nxt)
        left.remove(nxt)
        cur = nxt
    return tour


def solve(pr: Problem, time_limit: Optional[float] = 60.0, seed: int = 0) -> Dict:
    """Devuelve dict con 'front' [(f, perm)], 'nodes', 'pruned', 'complete'."""
    Dd = _detour_matrix(pr, pr.D)
    Rd = _detour_matrix(pr, pr.R)
    Ed = _detour_matrix(pr, pr.E)
    B = pr.capacity
    dests = pr.dests
    archive = ParetoArchive()
    nn = nearest_neighbor(pr)
    archive.add(pr.evaluate(nn), nn)

    stats = {"nodes": 0, "pruned": 0}
    t0 = time.perf_counter()
    deadline = t0 + time_limit if time_limit else None
    order_cache = {u: sorted(dests, key=lambda v: pr.D[u][v]) for u in [0] + dests}

    def lower_bound(u: int, unvisited: List[int], b: float):
        targets = unvisited + [0]
        ld = lr = le = 0.0
        for x in [u] + unvisited:
            md = mr = me = INF
            for w in targets:
                if w == x:
                    continue
                if Dd[x][w] < md:
                    md = Dd[x][w]
                if Rd[x][w] < mr:
                    mr = Rd[x][w]
                if Ed[x][w] < me:
                    me = Ed[x][w]
            ld += md
            lr += mr
            le += me
        lc = max(0, math.ceil((le - b) / B - 1e-9))
        return ld, lr, lc

    perm: List[int] = []
    visited = set()

    def rec(u: int, b: float, d: float, r: float, c: int):
        stats["nodes"] += 1
        if deadline and (stats["nodes"] & 1023) == 0 and time.perf_counter() > deadline:
            raise _Timeout
        unvisited = [v for v in dests if v not in visited]
        if not unvisited:
            st = pr.step(u, 0, b)
            if st is not None:
                f = (d + st[0], r + st[1], c + st[2])
                archive.add(f, perm)
            return
        ld, lr, lc = lower_bound(u, unvisited, b)
        if archive.is_dominated((d + ld, r + lr, c + lc)):
            stats["pruned"] += 1
            return
        for v in order_cache[u]:
            if v in visited:
                continue
            st = pr.step(u, v, b)
            if st is None:
                continue
            dd, rr, cc, nb, _ = st
            # poda rápida sólo con el coste acumulado
            f_part = (d + dd, r + rr, c + cc)
            if any(weakly_dominates(g, f_part) for g in archive.objectives()):
                stats["pruned"] += 1
                continue
            visited.add(v)
            perm.append(v)
            rec(v, nb, d + dd, r + rr, c + cc)
            perm.pop()
            visited.discard(v)

    complete = True
    try:
        rec(0, B, 0.0, 0.0, 0)
    except _Timeout:
        complete = False
    return {
        "front": [(f, s) for f, s in archive.items],
        "nodes": stats["nodes"],
        "pruned": stats["pruned"],
        "complete": complete,
        "time": time.perf_counter() - t0,
    }
