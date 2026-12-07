"""
Modelo del problema: carga de una instancia .json, construcción del grafo de
visibilidad (evitando zonas no-fly) y precálculo de los pesos vectoriales
w(u,v) = <distancia, riesgo, consumo de batería> entre todos los puntos de interés.

Índices de los vértices:
    0                -> hub central (también se puede recargar en él)
    1 .. N           -> destinos (deben visitarse exactamente una vez)
    N+1 .. N+K       -> estaciones de recarga (opcionales, 0..n veces)

Una solución es una permutación de los destinos. El *decodificador* recorre la
permutación desde el hub, inserta paradas de recarga cuando la batería no
alcanza (regla voraz: la estación factible que menos distancia añade) y vuelve
al hub. Devuelve el vector objetivo (distancia, riesgo, nº de recargas).
"""
from __future__ import annotations

import heapq
import json
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from . import geometry as G

INF = float("inf")


@dataclass
class Problem:
    name: str
    pts: List[G.Point]
    n_dest: int
    n_stations: int
    nofly: List[List[G.Point]]
    sensitive: List[dict]
    capacity: float
    per_distance: float
    per_turn: float
    per_hop: float
    risk_weight_sensitive: float
    # matrices (listas de listas para velocidad en Python puro)
    D: List[List[float]] = field(default_factory=list)
    R: List[List[float]] = field(default_factory=list)
    E: List[List[float]] = field(default_factory=list)
    paths: Dict[Tuple[int, int], List[G.Point]] = field(default_factory=dict)
    vis_nodes: List[G.Point] = field(default_factory=list)
    vis_edges: List[Tuple[int, int]] = field(default_factory=list)

    # ------------------------------------------------------------------
    @property
    def dests(self) -> List[int]:
        return list(range(1, self.n_dest + 1))

    @property
    def stations(self) -> List[int]:
        """Puntos donde se puede recargar (el hub incluido)."""
        return [0] + list(range(self.n_dest + 1, self.n_dest + 1 + self.n_stations))

    # ------------------------------------------------------------------
    # Construcción
    # ------------------------------------------------------------------
    @staticmethod
    def from_json(path: str) -> "Problem":
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        return Problem.from_dict(data)

    @staticmethod
    def from_dict(data: dict) -> "Problem":
        pts = [tuple(data["hub"])] + [tuple(p) for p in data["destinations"]] + \
              [tuple(p) for p in data["stations"]]
        bat = data["battery"]
        pr = Problem(
            name=data.get("name", "instancia"),
            pts=pts,
            n_dest=len(data["destinations"]),
            n_stations=len(data["stations"]),
            nofly=[[tuple(v) for v in poly] for poly in data["nofly"]],
            sensitive=data.get("sensitive", []),
            capacity=float(bat["capacity"]),
            per_distance=float(bat.get("per_distance", 1.0)),
            per_turn=float(bat.get("per_turn", 0.0)),
            per_hop=float(bat.get("per_hop", 0.0)),
            risk_weight_sensitive=float(data.get("risk", {}).get("sensitive_weight", 0.1)),
        )
        for p in pts:
            for poly in pr.nofly:
                if G.point_in_polygon(p, poly):
                    raise ValueError(f"El punto {p} está dentro de una zona no-fly")
        pr._build()
        return pr

    # ------------------------------------------------------------------
    def leg_risk(self, a: G.Point, b: G.Point) -> float:
        """Riesgo de un tramo recto (fórmula de clase + zonas sensibles).

        r = 1 / (1 + d_min)  con d_min = distancia mínima del tramo a las zonas
        no-fly, más  w * (longitud del tramo dentro de zonas sensibles).
        """
        dmin = min((G.segment_polygon_distance(a, b, poly) for poly in self.nofly), default=INF)
        r = 1.0 / (1.0 + dmin)
        for z in self.sensitive:
            r += self.risk_weight_sensitive * z.get("weight", 1.0) * \
                G.segment_circle_overlap(a, b, tuple(z["center"]), z["radius"])
        return r

    def _build(self) -> None:
        """Grafo de visibilidad + Dijkstra desde cada punto de interés."""
        n_poi = len(self.pts)
        nodes = list(self.pts)
        for poly in self.nofly:
            nodes.extend(poly)
        self.vis_nodes = nodes
        m = len(nodes)
        adj: List[List[Tuple[int, float]]] = [[] for _ in range(m)]
        for i in range(m):
            for j in range(i + 1, m):
                a, b = nodes[i], nodes[j]
                if G.dist(a, b) < 1e-12:
                    continue
                if not G.segment_blocked(a, b, self.nofly):
                    d = G.dist(a, b)
                    adj[i].append((j, d))
                    adj[j].append((i, d))
                    self.vis_edges.append((i, j))

        D = [[0.0] * n_poi for _ in range(n_poi)]
        R = [[0.0] * n_poi for _ in range(n_poi)]
        E = [[0.0] * n_poi for _ in range(n_poi)]
        for s in range(n_poi):
            dist = [INF] * m
            prev = [-1] * m
            dist[s] = 0.0
            pq = [(0.0, s)]
            while pq:
                d, u = heapq.heappop(pq)
                if d > dist[u]:
                    continue
                for v, w in adj[u]:
                    nd = d + w
                    if nd < dist[v] - 1e-12:
                        dist[v], prev[v] = nd, u
                        heapq.heappush(pq, (nd, v))
            for t in range(n_poi):
                if t == s:
                    continue
                if dist[t] == INF:
                    raise ValueError(f"Puntos {s} y {t} no conectados (zonas no-fly cierran el paso)")
                seq = [t]
                while seq[-1] != s:
                    seq.append(prev[seq[-1]])
                seq.reverse()
                coords = [nodes[k] for k in seq]
                self.paths[(s, t)] = coords
                legs = list(zip(coords, coords[1:]))
                D[s][t] = dist[t]
                R[s][t] = sum(self.leg_risk(a, b) for a, b in legs)
                E[s][t] = (self.per_distance * dist[t] + self.per_turn * (len(legs) - 1)
                           + self.per_hop)
        self.D, self.R, self.E = D, R, E
        self._prepare_decoder()

    # ------------------------------------------------------------------
    # Decodificador (permutación -> ruta con recargas -> vector objetivo)
    # ------------------------------------------------------------------
    def _prepare_decoder(self) -> None:
        S = self.stations
        n = len(self.pts)
        B = self.capacity
        # reserva: energía mínima para llegar desde v a algún punto de recarga
        self.reserve = [0.0 if v in S else min(self.E[v][s] for s in S if s != v) for v in range(n)]
        self.reserve[0] = 0.0
        # candidatos de recarga para cada par (u,v): estaciones s desde las que,
        # con batería llena, se llega a v manteniendo la reserva; ordenadas por
        # la distancia añadida D[u][s] + D[s][v].
        self.cand: List[List[List[int]]] = [[[] for _ in range(n)] for _ in range(n)]
        for u in range(n):
            for v in range(n):
                if u == v:
                    continue
                c = [s for s in S if s != u and s != v and B >= self.E[s][v] + self.reserve[v] - 1e-9]
                c.sort(key=lambda s: self.D[u][s] + self.D[s][v])
                self.cand[u][v] = c

    def step(self, u: int, v: int, b: float):
        """Vuela de u a v con batería b.

        Devuelve (dDist, dRiesgo, dRecargas, nueva_bateria, estacion|None) o
        None si es imposible (ni directo ni con una parada de recarga).
        """
        E = self.E
        need = E[u][v] + self.reserve[v]
        if b >= need - 1e-9:
            return self.D[u][v], self.R[u][v], 0, b - E[u][v], None
        for s in self.cand[u][v]:
            if E[u][s] <= b + 1e-9:
                return (self.D[u][s] + self.D[s][v], self.R[u][s] + self.R[s][v], 1,
                        self.capacity - E[s][v], s)
        return None

    def evaluate(self, perm: Sequence[int]) -> Tuple[float, float, int]:
        """Vector objetivo (distancia, riesgo, recargas). INF si no factible."""
        u, b = 0, self.capacity
        d = r = 0.0
        c = 0
        for v in list(perm) + [0]:
            st = self.step(u, v, b)
            if st is None:
                return (INF, INF, 10 ** 6)
            dd, rr, cc, b, _ = st
            d += dd
            r += rr
            c += cc
            u = v
        return (d, r, c)

    def full_route(self, perm: Sequence[int]) -> List[int]:
        """Secuencia completa de vértices, con las estaciones insertadas."""
        u, b = 0, self.capacity
        route = [0]
        for v in list(perm) + [0]:
            st = self.step(u, v, b)
            if st is None:
                raise ValueError("ruta infactible")
            _, _, _, b, s = st
            if s is not None:
                route.append(s)
            route.append(v)
            u = v
        return route

    def route_polyline(self, perm: Sequence[int]) -> List[G.Point]:
        route = self.full_route(perm)
        poly: List[G.Point] = [self.pts[0]]
        for a, b in zip(route, route[1:]):
            poly.extend(self.paths[(a, b)][1:])
        return poly

    def check_route_feasible(self, perm: Sequence[int]) -> bool:
        """Verificación independiente: ningún tramo atraviesa zonas no-fly."""
        poly = self.route_polyline(perm)
        return not any(G.segment_blocked(a, b, self.nofly) for a, b in zip(poly, poly[1:]))
