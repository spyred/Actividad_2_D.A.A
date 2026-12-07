"""
Primitivas de geometría computacional (orientación, intersección de segmentos,
punto en polígono, distancias) usadas para:

  * decidir si un tramo de vuelo atraviesa una zona no-fly,
  * construir el grafo de visibilidad,
  * calcular el riesgo de cada tramo (distancia mínima a las zonas no-fly),
  * detectar cruces en una ruta (2-opt geométrico de la heurística).

Sigue la formulación vista en clase: orient(p, q, r) con el producto cruzado 2D
y la regla de cruce con los casos especiales (colineales / tocar extremo).
"""
from __future__ import annotations

import math
from typing import List, Sequence, Tuple

Point = Tuple[float, float]
Polygon = Sequence[Point]

EPS = 1e-9


# ---------------------------------------------------------------------------
# Predicados básicos
# ---------------------------------------------------------------------------
def cross(o: Point, a: Point, b: Point) -> float:
    """Producto cruzado 2D de los vectores OA y OB."""
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def orient(p: Point, q: Point, r: Point, eps: float = EPS) -> int:
    """+1 si r está a la izquierda de pq, -1 a la derecha, 0 si colineales."""
    v = cross(p, q, r)
    if v > eps:
        return 1
    if v < -eps:
        return -1
    return 0


def on_seg(p: Point, q: Point, r: Point, eps: float = EPS) -> bool:
    """Supuesto r colineal con pq: ¿está r dentro de la caja de pq?"""
    return (min(p[0], q[0]) - eps <= r[0] <= max(p[0], q[0]) + eps and
            min(p[1], q[1]) - eps <= r[1] <= max(p[1], q[1]) + eps)


def segments_intersect(p1: Point, p2: Point, q1: Point, q2: Point) -> bool:
    """True si los segmentos p1-p2 y q1-q2 se tocan en algún punto."""
    o1, o2 = orient(p1, p2, q1), orient(p1, p2, q2)
    o3, o4 = orient(q1, q2, p1), orient(q1, q2, p2)
    if o1 != o2 and o3 != o4:          # caso general: cruce en "X"
        return True
    if o1 == 0 and on_seg(p1, p2, q1):  # casos especiales (colineal / extremo)
        return True
    if o2 == 0 and on_seg(p1, p2, q2):
        return True
    if o3 == 0 and on_seg(q1, q2, p1):
        return True
    if o4 == 0 and on_seg(q1, q2, p2):
        return True
    return False


def segments_cross_properly(p1: Point, p2: Point, q1: Point, q2: Point) -> bool:
    """Cruce estricto en "X" (sin contar extremos compartidos ni colinealidad)."""
    o1, o2 = orient(p1, p2, q1), orient(p1, p2, q2)
    o3, o4 = orient(q1, q2, p1), orient(q1, q2, p2)
    return o1 * o2 < 0 and o3 * o4 < 0


# ---------------------------------------------------------------------------
# Polígonos
# ---------------------------------------------------------------------------
def point_on_boundary(pt: Point, poly: Polygon) -> bool:
    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        if orient(a, b, pt) == 0 and on_seg(a, b, pt):
            return True
    return False


def point_in_polygon(pt: Point, poly: Polygon) -> bool:
    """Ray casting. Devuelve True sólo si pt está ESTRICTAMENTE dentro."""
    if point_on_boundary(pt, poly):
        return False
    x, y = pt
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            xin = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if xin > x:
                inside = not inside
    return inside


def _seg_param(p1: Point, p2: Point, pt: Point) -> float:
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    L2 = dx * dx + dy * dy
    if L2 == 0:
        return 0.0
    return ((pt[0] - p1[0]) * dx + (pt[1] - p1[1]) * dy) / L2


def segment_enters_polygon(p1: Point, p2: Point, poly: Polygon) -> bool:
    """¿El segmento p1-p2 pasa por el INTERIOR del polígono?

    Se permite recorrer el borde o tocar vértices (así funcionan los caminos
    del grafo de visibilidad). Método:
      1) cruce propio con alguna arista -> entra seguro;
      2) se recogen los parámetros t de todos los contactos con el borde y se
         comprueba el punto medio de cada sub-tramo con punto-en-polígono.
    """
    n = len(poly)
    ts = [0.0, 1.0]
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        if segments_cross_properly(p1, p2, a, b):
            return True
        if segments_intersect(p1, p2, a, b):
            for q in (a, b):
                if orient(p1, p2, q) == 0 and on_seg(p1, p2, q):
                    ts.append(_seg_param(p1, p2, q))
            for q in (p1, p2):
                if orient(a, b, q) == 0 and on_seg(a, b, q):
                    ts.append(_seg_param(p1, p2, q))
    ts = sorted(set(min(1.0, max(0.0, t)) for t in ts))
    for t0, t1 in zip(ts, ts[1:]):
        if t1 - t0 < 1e-12:
            continue
        tm = (t0 + t1) / 2
        mid = (p1[0] + tm * (p2[0] - p1[0]), p1[1] + tm * (p2[1] - p1[1]))
        if point_in_polygon(mid, poly):
            return True
    return False


def segment_blocked(p1: Point, p2: Point, polygons: Sequence[Polygon]) -> bool:
    return any(segment_enters_polygon(p1, p2, poly) for poly in polygons)


# ---------------------------------------------------------------------------
# Distancias
# ---------------------------------------------------------------------------
def dist(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def point_segment_distance(p: Point, a: Point, b: Point) -> float:
    t = max(0.0, min(1.0, _seg_param(a, b, p)))
    proj = (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))
    return dist(p, proj)


def segment_segment_distance(p1: Point, p2: Point, q1: Point, q2: Point) -> float:
    if segments_intersect(p1, p2, q1, q2):
        return 0.0
    return min(point_segment_distance(p1, q1, q2), point_segment_distance(p2, q1, q2),
               point_segment_distance(q1, p1, p2), point_segment_distance(q2, p1, p2))


def segment_polygon_distance(p1: Point, p2: Point, poly: Polygon) -> float:
    n = len(poly)
    return min(segment_segment_distance(p1, p2, poly[i], poly[(i + 1) % n]) for i in range(n))


def segment_circle_overlap(p1: Point, p2: Point, c: Point, r: float) -> float:
    """Longitud del segmento p1-p2 contenida en el círculo (c, r)."""
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    fx, fy = p1[0] - c[0], p1[1] - c[1]
    A = dx * dx + dy * dy
    if A == 0:
        return 0.0
    B = 2 * (fx * dx + fy * dy)
    C = fx * fx + fy * fy - r * r
    disc = B * B - 4 * A * C
    if disc <= 0:
        return 0.0
    s = math.sqrt(disc)
    t1, t2 = (-B - s) / (2 * A), (-B + s) / (2 * A)
    lo, hi = max(0.0, t1), min(1.0, t2)
    return max(0.0, hi - lo) * math.sqrt(A)


def convex_hull(points: List[Point]) -> List[int]:
    """Índices del cierre convexo (Andrew monotone chain), sentido antihorario."""
    idx = sorted(range(len(points)), key=lambda i: points[i])
    if len(idx) <= 2:
        return idx
    lower: List[int] = []
    for i in idx:
        while len(lower) >= 2 and cross(points[lower[-2]], points[lower[-1]], points[i]) <= 0:
            lower.pop()
        lower.append(i)
    upper: List[int] = []
    for i in reversed(idx):
        while len(upper) >= 2 and cross(points[upper[-2]], points[upper[-1]], points[i]) <= 0:
            upper.pop()
        upper.append(i)
    return lower[:-1] + upper[:-1]
