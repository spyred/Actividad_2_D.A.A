"""
Metaheurística aleatorizada: recocido simulado multiobjetivo (MOSA) con archivo.

Basado en el MOSA de Ulungu et al. (pesos aleatorios) con un archivo externo
de no dominadas acotado mediante la distancia de crowding de NSGA-II.

  * Solución: permutación de destinos (decodificada como en los demás enfoques).
  * Vecindario aleatorio: 2-opt (inversión), intercambio (swap) o reinserción
    de un destino (or-opt de 1); el 2-opt es el operador que deshace cruces.
  * Escalarización con pesos w ~ Dirichlet(1,1,1) que se re-sortean cada
    `segment` iteraciones para dirigir la búsqueda hacia distintas zonas de la
    frontera:  s_w(f) = w1*d/D0 + w2*r/R0 + w3*c/C0.
  * Aceptación de Metropolis: acepta si delta <= 0 o con prob. exp(-delta/T).
  * Enfriamiento geométrico T_k = T0 * (Tf/T0)^(k/iters).
  * Al cambiar de pesos, con prob. 0.5 se reinicia desde un miembro aleatorio
    del archivo (refinamiento de soluciones ya buenas).
  * solve_hybrid(): variante en la que MOSA parte de la frontera que construye
    la heurística geométrica y se dedica a refinarla.

Cada réplica usa una semilla distinta: así se mide la robustez estocástica.
"""
from __future__ import annotations

import math
import random
import time
from typing import Dict, List

from common.pareto import ParetoArchive
from common.problem import INF, Problem
from exact_bb.bb import nearest_neighbor


def _neighbor(perm: List[int], rng: random.Random) -> List[int]:
    n = len(perm)
    y = perm[:]
    op = rng.random()
    i, j = sorted(rng.sample(range(n), 2))
    if op < 0.5:              # 2-opt
        y[i:j + 1] = reversed(y[i:j + 1])
    elif op < 0.75:           # swap
        y[i], y[j] = y[j], y[i]
    else:                     # reinserción
        v = y.pop(i)
        y.insert(j, v)
    return y


def solve(pr: Problem, iters: int = 0, T0: float = 0.5, Tf: float = 1e-3, segment: int = 500,
          archive_size: int = 100, seed: int = 0, init=None, **_) -> Dict:
    rng = random.Random(seed)
    n = pr.n_dest
    iters = iters or 6000 * n
    t0 = time.perf_counter()
    nn = nearest_neighbor(pr)
    f_nn = pr.evaluate(nn)
    D0, R0, C0 = f_nn[0], f_nn[1], max(1, f_nn[2])
    archive = ParetoArchive(max_size=archive_size)

    # inicio aleatorio o, en modo híbrido, desde soluciones ya construidas
    for p0 in (init or []):
        archive.add(pr.evaluate(p0), p0)
    if init:
        x = list(rng.choice(init))
    else:
        x = pr.dests[:]
        rng.shuffle(x)
    fx = pr.evaluate(x)
    while fx[0] == INF:
        rng.shuffle(x)
        fx = pr.evaluate(x)
    archive.add(fx, x)

    def new_weights():
        g = [rng.expovariate(1.0) for _ in range(3)]
        s = sum(g)
        return [v / s for v in g]

    w = new_weights()

    def scal(f):
        return w[0] * f[0] / D0 + w[1] * f[1] / R0 + w[2] * f[2] / C0

    sx = scal(fx)
    accepted = 0
    for k in range(iters):
        if k and k % segment == 0:
            w = new_weights()
            if rng.random() < 0.5 and len(archive):
                _, x = rng.choice(archive.items)
                x = list(x)
                fx = pr.evaluate(x)
            sx = scal(fx)
        T = T0 * (Tf / T0) ** (k / iters)
        y = _neighbor(x, rng)
        fy = pr.evaluate(y)
        if fy[0] == INF:
            continue
        archive.add(fy, y)  # todo vecino factible es candidato a la frontera
        sy = scal(fy)
        delta = sy - sx
        if delta <= 0 or rng.random() < math.exp(-delta / T):
            x, fx, sx = y, fy, sy
            accepted += 1
    return {"front": [(f, s) for f, s in archive.items], "time": time.perf_counter() - t0,
            "iters": iters, "accepted": accepted, "complete": True}


def solve_hybrid(pr: Problem, seed: int = 0, **kw) -> Dict:
    """Variante híbrida: la heurística geométrica genera la frontera inicial y
    MOSA la refina (mismo presupuesto de iteraciones)."""
    from geo_heuristic import geo
    t0 = time.perf_counter()
    g = geo.solve(pr)
    res = solve(pr, seed=seed, init=[p for _, p in g["front"]], **kw)
    res["time"] = time.perf_counter() - t0
    return res
