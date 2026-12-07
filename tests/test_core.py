"""Pruebas unitarias básicas (python -m unittest discover -s tests)."""
import itertools
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common import geometry as G  # noqa: E402
from common import pareto as P  # noqa: E402
from common.problem import Problem  # noqa: E402
from exact_bb import bb  # noqa: E402

SQUARE = [(2, 2), (4, 2), (4, 4), (2, 4)]


class TestGeometry(unittest.TestCase):
    def test_segments_intersect_cases(self):  # mismos casos límite vistos en clase
        cases = [((0, 0), (4, 4), (0, 4), (4, 0), True),   # cruce en X
                 ((0, 0), (4, 0), (4, 0), (4, 3), True),   # comparten extremo
                 ((0, 0), (4, 0), (0, 1), (4, 1), False),  # paralelos
                 ((0, 0), (4, 0), (2, 0), (6, 0), True),   # colineales solapados
                 ((0, 0), (1, 0), (2, 0), (3, 0), False)]  # colineales disjuntos
        for p1, p2, q1, q2, exp in cases:
            self.assertEqual(G.segments_intersect(p1, p2, q1, q2), exp)

    def test_segment_polygon(self):
        self.assertTrue(G.segment_enters_polygon((0, 3), (6, 3), SQUARE))     # atraviesa
        self.assertFalse(G.segment_enters_polygon((0, 0), (6, 0), SQUARE))    # pasa por debajo
        self.assertFalse(G.segment_enters_polygon((2, 2), (4, 2), SQUARE))    # recorre el borde
        self.assertTrue(G.segment_enters_polygon((2, 2), (4, 4), SQUARE))     # diagonal interior
        self.assertFalse(G.segment_enters_polygon((0, 0), (2, 2), SQUARE))    # toca un vértice
        L = [(0, 0), (6, 0), (6, 2), (2, 2), (2, 6), (0, 6)]                  # polígono no convexo
        self.assertFalse(G.segment_enters_polygon((3, 3), (5, 5), L))         # en la "concavidad"
        self.assertFalse(G.segment_enters_polygon((6, 2), (2, 6), L))  # cuerda exterior

    def test_circle_overlap(self):
        self.assertAlmostEqual(G.segment_circle_overlap((-5, 0), (5, 0), (0, 0), 2), 4.0)


class TestPareto(unittest.TestCase):
    def test_hv(self):
        self.assertAlmostEqual(P.hv2d([(0, 1), (1, 0)], (2, 2)), 3.0)
        self.assertAlmostEqual(P.hv3d([(0, 0, 0)], (1, 1, 1)), 1.0)
        self.assertAlmostEqual(P.hv3d([(0, 0, 0.5), (0.5, 0.5, 0)], (1, 1, 1)), 0.5 + 0.25 * 0.5)

    def test_archive(self):
        A = P.ParetoArchive()
        A.add((1, 2, 0), [1])
        A.add((2, 1, 0), [2])
        A.add((3, 3, 1), [3])  # dominada
        A.add((0.5, 0.5, 0), [4])  # domina a todas
        self.assertEqual(A.objectives(), [(0.5, 0.5, 0)])


class TestExactness(unittest.TestCase):
    def test_bb_equals_bruteforce(self):
        """En una instancia pequeña el B&B recupera la frontera exacta."""
        data = {"name": "mini", "hub": [50, 50],
                "destinations": [[10, 10], [90, 15], [85, 85], [20, 80], [50, 90], [60, 20], [30, 40]],
                "stations": [[25, 60], [75, 40]],
                "nofly": [[[40, 60], [60, 60], [60, 70], [40, 70]], [[65, 25], [80, 25], [80, 35]],
                          [[15, 20], [25, 20], [25, 30], [15, 30]]],
                "sensitive": [{"center": [70, 70], "radius": 10}],
                "battery": {"capacity": 120, "per_distance": 1.0, "per_turn": 1.5, "per_hop": 2.0}}
        pr = Problem.from_dict(data)
        brute = P.nondominated(tuple(round(x, 6) for x in pr.evaluate(p)) for p in itertools.permutations(pr.dests))
        res = bb.solve(pr, time_limit=None)
        got = sorted(f for f, _ in res["front"])
        self.assertEqual(len(got), len(brute))
        for a, b in zip(got, sorted(brute)):
            for x, y in zip(a, b):
                self.assertAlmostEqual(x, y, places=6)
        for _, perm in res["front"]:
            self.assertTrue(pr.check_route_feasible(perm))


if __name__ == "__main__":
    unittest.main()
