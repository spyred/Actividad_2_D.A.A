"""
Análisis de resultados: métricas (hipervolumen, diversidad, tamaño de frontera,
cobertura del frente exacto) y gráficas.

Normalización por instancia: ideal y nadir del conjunto unión de todas las
soluciones obtenidas por todas las técnicas y réplicas; punto de referencia
del hipervolumen r = (1.1, 1.1, 1.1) en el espacio normalizado
(distancia, riesgo, recargas).

Uso: python -m bench.analyze
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import statistics as st
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import pareto as P  # noqa: E402
from common.problem import Problem  # noqa: E402

LABEL = {"bb": "Branch & Bound", "geo": "Heurística geométrica", "mosa": "MOSA (recocido)",
         "hyb": "Híbrido geo+MOSA"}
COLOR = {"bb": "#1f4e79", "geo": "#c55a11", "mosa": "#548235", "hyb": "#7030a0"}
MARK = {"bb": "s", "geo": "^", "mosa": "o", "hyb": "D"}
REF = (1.1, 1.1, 1.1)


def mean_sd(v):
    return (st.mean(v), st.stdev(v) if len(v) > 1 else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="resultados/crudos")
    ap.add_argument("--instances", default="datos/instancias")
    ap.add_argument("--out", default="resultados")
    args = ap.parse_args()
    figdir = args.out
    os.makedirs(figdir, exist_ok=True)

    data = defaultdict(dict)  # N -> algo -> json
    for f in glob.glob(os.path.join(args.raw, "*.json")):
        d = json.load(open(f, encoding="utf-8"))
        data[d["N"]][d["algo"]] = d
    Ns = sorted(data)
    algos = [a for a in ("bb", "geo", "mosa", "hyb") if any(a in data[n] for n in Ns)]

    rows = []
    metrics = defaultdict(dict)  # (N, algo) -> dict
    ref_fronts = {}
    for n in Ns:
        allpts = [tuple(s["f"]) for a in data[n] for r in data[n][a]["reps"] for s in r["front"]]
        ideal = [min(p[i] for p in allpts) for i in range(3)]
        nadir = [max(p[i] for p in allpts) for i in range(3)]
        ref_fronts[n] = P.nondominated(allpts)
        exact = None
        if "bb" in data[n] and all(r["complete"] for r in data[n]["bb"]["reps"]):
            exact = [tuple(s["f"]) for s in data[n]["bb"]["reps"][0]["front"]]
        for a in data[n]:
            d = data[n][a]
            hv, div, size, sp, cov = [], [], [], [], []
            for r in d["reps"]:
                F = [tuple(s["f"]) for s in r["front"]]
                Fn = P.normalize(F, ideal, nadir)
                hv.append(P.hv3d(Fn, REF))
                div.append(P.mean_pairwise_distance(Fn))
                sp.append(P.spacing(Fn))
                size.append(len(F))
                if exact:
                    found = sum(1 for e in exact if any(all(abs(x - y) < 1e-6 for x, y in zip(e, f)) for f in F))
                    cov.append(found / len(exact))
            t = [r["time"] for r in d["reps"]]
            m = {
                "N": n, "algo": a,
                "time_mean": mean_sd(t)[0], "time_sd": mean_sd(t)[1],
                "peak_mem_kb": d["peak_mem_bytes"] / 1024,
                "hv_mean": mean_sd(hv)[0], "hv_sd": mean_sd(hv)[1],
                "div_mean": mean_sd(div)[0], "div_sd": mean_sd(div)[1],
                "spacing_mean": st.mean(sp), "size_mean": st.mean(size),
                "complete": all(r["complete"] for r in d["reps"]),
                "exact_coverage": st.mean(cov) if cov else None,
                "feasible": all(r["feasible_no_fly"] for r in d["reps"]),
            }
            metrics[(n, a)] = m
            rows.append(m)
        hv_ref = P.hv3d(P.normalize(ref_fronts[n], ideal, nadir), REF)
        for a in data[n]:
            metrics[(n, a)]["hv_ratio"] = metrics[(n, a)]["hv_mean"] / hv_ref
            metrics[(n, a)]["hvr_mean"] = metrics[(n, a)]["hv_mean"] / hv_ref
            metrics[(n, a)]["hvr_sd"] = metrics[(n, a)]["hv_sd"] / hv_ref

    with open(os.path.join(args.out, "resumen.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) + ["hv_ratio", "hvr_mean", "hvr_sd"])
        w.writeheader()
        for r in sorted(rows, key=lambda r: (r["N"], r["algo"])):
            w.writerow(r)
    with open(os.path.join(args.out, "resumen.md"), "w", encoding="utf-8") as fh:
        fh.write("| N | Algoritmo | Tiempo medio (s) | Memoria pico (KB) | |F| | HV (media ± sd) | HV/HV_ref | Diversidad | Cobertura exacta |\n")
        fh.write("|---|---|---|---|---|---|---|---|---|\n")
        for r in sorted(rows, key=lambda r: (r["N"], r["algo"])):
            cov = "-" if r["exact_coverage"] is None else f"{100 * r['exact_coverage']:.0f} %"
            lim = "" if r["complete"] else " (límite)"
            fh.write(f"| {r['N']} | {LABEL[r['algo']]} | {r['time_mean']:.3f} ± {r['time_sd']:.3f}{lim} | "
                     f"{r['peak_mem_kb']:.0f} | {r['size_mean']:.1f} | {r['hv_mean']:.4f} ± {r['hv_sd']:.4f} | "
                     f"{metrics[(r['N'], r['algo'])]['hv_ratio']:.3f} | {r['div_mean']:.3f} ± {r['div_sd']:.3f} | {cov} |\n")

    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3})

    # 1) Tiempo vs N (escala log)
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for a in algos:
        xs = [n for n in Ns if (n, a) in metrics]
        ys = [metrics[(n, a)]["time_mean"] for n in xs]
        es = [metrics[(n, a)]["time_sd"] for n in xs]
        ax.errorbar(xs, ys, yerr=es, marker=MARK[a], color=COLOR[a], label=LABEL[a], capsize=3)
        for n in xs:
            if not metrics[(n, a)]["complete"]:
                ax.scatter([n], [metrics[(n, a)]["time_mean"]], s=110, facecolors="none", edgecolors="red", zorder=5)
    if any(not metrics[(n, "bb")]["complete"] for n in Ns if (n, "bb") in metrics):
        ax.scatter([], [], s=110, facecolors="none", edgecolors="red", label="B&B corta por límite de tiempo")
    ax.set_yscale("log")
    ax.set_xticks(Ns)
    ax.set_xlabel("N (destinos)")
    ax.set_ylabel("Tiempo medio (s, escala log)")
    ax.set_title("Tiempo de ejecución vs. N (5 réplicas)")
    ax.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "fig_time.png"), dpi=200)
    plt.close(fig)

    # 2) y 3) Hipervolumen y diversidad (barras agrupadas)
    for key, title, fname, ylab in (("hvr", "Hipervolumen dominado relativo al frente de referencia", "fig_hv.png",
                                     "HV técnica / HV referencia"),
                                    ("div", "Diversidad: distancia media entre soluciones", "fig_div.png",
                                     "Distancia media (espacio normalizado)")):
        fig, ax = plt.subplots(figsize=(5.6, 3.5))
        width = 0.8 / len(algos)
        for k, a in enumerate(algos):
            xs = [i + (k - (len(algos) - 1) / 2) * width for i, n in enumerate(Ns)]
            ys = [metrics[(n, a)][f"{key}_mean"] if (n, a) in metrics else 0 for n in Ns]
            es = [metrics[(n, a)][f"{key}_sd"] if (n, a) in metrics else 0 for n in Ns]
            ax.bar(xs, ys, width, yerr=es, color=COLOR[a], label=LABEL[a], capsize=2)
        ax.set_xticks(range(len(Ns)))
        ax.set_xticklabels([f"N={n}" for n in Ns])
        ax.set_ylabel(ylab)
        if key == "hvr":
            ax.set_ylim(0, 1.05)
            ax.axhline(1.0, color="grey", lw=0.8, ls="--")
        ax.set_title(title)
        ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=4, frameon=False)
        fig.tight_layout()
        fig.savefig(os.path.join(figdir, fname), dpi=200)
        plt.close(fig)

    # 4) Fronteras (distancia vs riesgo; tamaño/etiqueta = recargas)
    fig, axs = plt.subplots(2, 2, figsize=(7.4, 5.6))
    for ax, n in zip(axs.flat, Ns):
        for a in algos:
            if a not in data[n]:
                continue
            pts = P.nondominated(tuple(s["f"]) for r in data[n][a]["reps"] for s in r["front"])
            for c in sorted({p[2] for p in pts}):
                sub = [p for p in pts if p[2] == c]
                ax.scatter([p[0] for p in sub], [p[1] for p in sub], marker=MARK[a], color=COLOR[a],
                           s=14 + 10 * (c - min(q[2] for q in pts)), alpha=0.75,
                           label=LABEL[a] if c == min(p[2] for p in pts) else None)
        recs = sorted({p[2] for p in ref_fronts[n]})
        ax.set_title(f"N={n}  (recargas en la frontera: {', '.join(str(int(c)) for c in recs)})", fontsize=8.5)
        ax.set_xlabel("Distancia total")
        ax.set_ylabel("Riesgo acumulado")
    axs.flat[0].legend(fontsize=7)
    fig.suptitle("Aproximaciones a la frontera de Pareto (unión de réplicas; tamaño del marcador ∝ nº de recargas)",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "fig_fronts.png"), dpi=200)
    plt.close(fig)

    # 5) Memoria pico
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    for a in algos:
        xs = [n for n in Ns if (n, a) in metrics]
        ax.plot(xs, [metrics[(n, a)]["peak_mem_kb"] for n in xs], marker=MARK[a], color=COLOR[a], label=LABEL[a])
    ax.set_yscale("log")
    ax.set_xticks(Ns)
    ax.set_xlabel("N (destinos)")
    ax.set_ylabel("Memoria pico (KB, log)")
    ax.set_title("Memoria pico (tracemalloc)")
    ax.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "fig_mem.png"), dpi=200)
    plt.close(fig)

    # 5b) Escalabilidad del B&B exacto (si se ha ejecutado bench.bb_scaling)
    sc_path = os.path.join(args.out, "escalabilidad_bb.json")
    if os.path.exists(sc_path):
        sc = json.load(open(sc_path, encoding="utf-8"))
        fig, ax = plt.subplots(figsize=(5.2, 3.0))
        ax.plot([r["n"] for r in sc], [r["time"] for r in sc], "s-", color=COLOR["bb"], label="tiempo (s)")
        ax.set_yscale("log")
        ax.set_xlabel("n (destinos de la sub-instancia)")
        ax.set_ylabel("Tiempo hasta completar (s, log)")
        ax2 = ax.twinx()
        ax2.plot([r["n"] for r in sc], [r["nodes"] for r in sc], "o--", color="#7f7f7f", label="nodos")
        ax2.set_yscale("log")
        ax2.set_ylabel("Nodos explorados (log)")
        ax2.grid(False)
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="upper left")
        ax.set_title("B&B exacto: crecimiento con n (sub-instancias del mapa N=15)")
        fig.tight_layout()
        fig.savefig(os.path.join(figdir, "fig_bb_scaling.png"), dpi=200)
        plt.close(fig)

    # 6) Mapa con dos rutas extremas de la frontera de referencia
    for n in Ns:
        inst = os.path.join(args.instances, f"drones_N{n}.json")
        if not os.path.exists(inst):
            continue
        pr = Problem.from_json(inst)
        sols = [(tuple(s["f"]), s["perm"]) for a in data[n] for r in data[n][a]["reps"] for s in r["front"]]
        best_d = min(sols, key=lambda x: (x[0][0], x[0][1]))
        best_r = min(sols, key=lambda x: (x[0][1], x[0][0]))
        fig, axs = plt.subplots(1, 2, figsize=(8.6, 4.2))
        for ax, (f, perm), ttl in ((axs[0], best_d, "mínima distancia"), (axs[1], best_r, "mínimo riesgo")):
            plot_map(ax, pr)
            poly = pr.route_polyline(perm)
            ax.plot([p[0] for p in poly], [p[1] for p in poly], "-", color="#c00000", lw=1.3)
            route = pr.full_route(perm)
            for s in route:
                if s in pr.stations and s != 0:
                    ax.scatter(*pr.pts[s], s=120, facecolors="none", edgecolors="#c00000", lw=1.5, zorder=6)
            ax.set_title(f"Ruta de {ttl}: d={f[0]:.1f}, r={f[1]:.2f}, recargas={int(f[2])}", fontsize=8.5)
        fig.tight_layout()
        fig.savefig(os.path.join(figdir, f"fig_map_N{n}.png"), dpi=200)
        plt.close(fig)
    print(open(os.path.join(args.out, "resumen.md"), encoding="utf-8").read())


def plot_map(ax, pr: Problem):
    from matplotlib.patches import Circle, Polygon as MPoly
    for i, poly in enumerate(pr.nofly):
        ax.add_patch(MPoly(poly, closed=True, color="#7f7f7f", alpha=0.45, label="no-fly" if i == 0 else None))
    for i, z in enumerate(pr.sensitive):
        ax.add_patch(Circle(z["center"], z["radius"], color="#ffc000", alpha=0.25,
                            label="zona sensible" if i == 0 else None))
    d = pr.dests
    ax.scatter([pr.pts[v][0] for v in d], [pr.pts[v][1] for v in d], s=14, color="#1f4e79", label="destino", zorder=4)
    S = pr.stations[1:]
    ax.scatter([pr.pts[v][0] for v in S], [pr.pts[v][1] for v in S], marker="P", s=55, color="#548235",
               label="estación recarga", zorder=5)
    ax.scatter(*pr.pts[0], marker="*", s=160, color="black", label="hub", zorder=6)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_aspect("equal")
    ax.legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=5, frameon=False,
              handletextpad=0.3, columnspacing=0.8)


if __name__ == "__main__":
    main()
