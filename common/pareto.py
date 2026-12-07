"""
Herramientas multiobjetivo (todas las funciones MINIMIZAN):

  * dominancia de Pareto y archivo de no dominadas,
  * ordenación no dominada rápida y distancia de crowding (NSGA-II),
  * hipervolumen exacto en 2D y 3D,
  * diversidad de la frontera (distancia media entre soluciones) y spacing.
"""
from __future__ import annotations

import math
from typing import Iterable, List, Optional, Sequence, Tuple

Vec = Tuple[float, ...]


def dominates(a: Sequence[float], b: Sequence[float]) -> bool:
    """a domina a b: no peor en ningún objetivo y mejor en al menos uno."""
    better = False
    for x, y in zip(a, b):
        if x > y + 1e-12:
            return False
        if x < y - 1e-12:
            better = True
    return better


def weakly_dominates(a: Sequence[float], b: Sequence[float]) -> bool:
    return all(x <= y + 1e-12 for x, y in zip(a, b))


class ParetoArchive:
    """Conjunto de soluciones mutuamente no dominadas (objetivos + solución)."""

    def __init__(self, max_size: Optional[int] = None):
        self.items: List[Tuple[Vec, list]] = []
        self.max_size = max_size

    def __len__(self) -> int:
        return len(self.items)

    def is_dominated(self, f: Sequence[float]) -> bool:
        """¿Algún miembro domina débilmente a f? (sirve para podar en B&B)."""
        return any(weakly_dominates(g, f) for g, _ in self.items)

    def add(self, f: Vec, sol: list) -> bool:
        if any(weakly_dominates(g, f) for g, _ in self.items):
            return False
        self.items = [(g, s) for g, s in self.items if not dominates(f, g)]
        self.items.append((tuple(f), list(sol)))
        if self.max_size and len(self.items) > self.max_size:
            self._truncate()
        return True

    def _truncate(self) -> None:
        """Elimina la solución más 'apiñada' (menor crowding, como NSGA-II)."""
        while len(self.items) > self.max_size:
            cd = crowding_distance([f for f, _ in self.items])
            worst = min(range(len(cd)), key=lambda i: cd[i])
            self.items.pop(worst)

    def objectives(self) -> List[Vec]:
        return [f for f, _ in self.items]


def nondominated(points: Iterable[Sequence[float]]) -> List[Vec]:
    pts = [tuple(p) for p in points]
    out = []
    for i, p in enumerate(pts):
        if not any(dominates(q, p) for j, q in enumerate(pts) if j != i):
            if p not in out:
                out.append(p)
    return out


def fast_nondominated_sort(F: List[Sequence[float]]) -> List[List[int]]:
    """Frentes de Pareto (Deb et al., NSGA-II)."""
    n = len(F)
    S = [[] for _ in range(n)]
    cnt = [0] * n
    fronts: List[List[int]] = [[]]
    for p in range(n):
        for q in range(n):
            if dominates(F[p], F[q]):
                S[p].append(q)
            elif dominates(F[q], F[p]):
                cnt[p] += 1
        if cnt[p] == 0:
            fronts[0].append(p)
    i = 0
    while fronts[i]:
        nxt = []
        for p in fronts[i]:
            for q in S[p]:
                cnt[q] -= 1
                if cnt[q] == 0:
                    nxt.append(q)
        i += 1
        fronts.append(nxt)
    return fronts[:-1]


def crowding_distance(F: List[Sequence[float]]) -> List[float]:
    n = len(F)
    if n <= 2:
        return [math.inf] * n
    m = len(F[0])
    cd = [0.0] * n
    for k in range(m):
        order = sorted(range(n), key=lambda i: F[i][k])
        lo, hi = F[order[0]][k], F[order[-1]][k]
        cd[order[0]] = cd[order[-1]] = math.inf
        if hi - lo < 1e-12:
            continue
        for a in range(1, n - 1):
            cd[order[a]] += (F[order[a + 1]][k] - F[order[a - 1]][k]) / (hi - lo)
    return cd


# ---------------------------------------------------------------------------
# Normalización y métricas
# ---------------------------------------------------------------------------
def normalize(points: List[Sequence[float]], ideal: Sequence[float], nadir: Sequence[float]) -> List[Vec]:
    out = []
    for p in points:
        out.append(tuple((x - lo) / (hi - lo) if hi - lo > 1e-12 else 0.0
                         for x, lo, hi in zip(p, ideal, nadir)))
    return out


def hv2d(points: List[Sequence[float]], ref: Sequence[float]) -> float:
    pts = sorted({(p[0], p[1]) for p in points if p[0] < ref[0] and p[1] < ref[1]})
    hv, best_y = 0.0, ref[1]
    for x, y in pts:
        if y < best_y:
            hv += (ref[0] - x) * (best_y - y)
            best_y = y
    return hv


def hv3d(points: List[Sequence[float]], ref: Sequence[float]) -> float:
    """Hipervolumen 3D exacto por barrido en el tercer objetivo."""
    pts = sorted([p for p in points if all(x < r for x, r in zip(p, ref))], key=lambda p: p[2])
    if not pts:
        return 0.0
    hv = 0.0
    zs = sorted({p[2] for p in pts}) + [ref[2]]
    for z0, z1 in zip(zs, zs[1:]):
        active = [p for p in pts if p[2] <= z0]
        hv += hv2d(active, ref) * (z1 - z0)
    return hv


def mean_pairwise_distance(points: List[Sequence[float]]) -> float:
    """Diversidad: distancia euclídea media entre todos los pares de soluciones."""
    n = len(points)
    if n < 2:
        return 0.0
    s = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            s += math.dist(points[i], points[j])
    return s / (n * (n - 1) / 2)


def spacing(points: List[Sequence[float]]) -> float:
    """Métrica de Schott: desviación de la distancia al vecino más cercano."""
    n = len(points)
    if n < 2:
        return 0.0
    d = [min(sum(abs(a - b) for a, b in zip(points[i], points[j])) for j in range(n) if j != i)
         for i in range(n)]
    mu = sum(d) / n
    return math.sqrt(sum((x - mu) ** 2 for x in d) / (n - 1))
