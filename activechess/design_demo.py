"""Generative design demo: evolve positions that maximally separate hypotheses,
explain what each designed position tests, and render it.

    python -m activechess.design_demo --out results
"""
from __future__ import annotations

import argparse
import json
import os
import time
from typing import List, Optional, Sequence

import chess
import chess.svg
import numpy as np

try:  # python-chess >= 2.0 moved Arrow to chess.pgn
    from chess.pgn import Arrow
except ImportError:  # pragma: no cover
    from chess.svg import Arrow

from .agents import DEFAULT_HYPOTHESES, AgentSpec
from .design import (PositionPool, design_objective, explain, hill_climb_restarts, policy_matrix,
                     random_position)

PALETTE = ["#d62728", "#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b", "#e377c2", "#17becf"]


def render(board: chess.Board, specs: Sequence[AgentSpec], path: str, prior: Optional[np.ndarray] = None) -> dict:
    moves, P = policy_matrix(board, specs)
    groups = explain(board, specs, P)
    arrows = []
    legend = []
    for k, (san, members) in enumerate(groups.items()):
        mv = board.parse_san(san)
        arrows.append(Arrow(mv.from_square, mv.to_square, color=PALETTE[k % len(PALETTE)]))
        legend.append({"move": san, "color": PALETTE[k % len(PALETTE)], "hypotheses": members})
    svg = chess.svg.board(board, arrows=arrows, orientation=board.turn, size=360)
    with open(path, "w") as f:
        f.write(svg)
    return {"fen": board.fen(), "side_to_move": "white" if board.turn else "black",
            "eig_uniform": design_objective(P, None, "mi"),
            "eig_prior": design_objective(P, prior, "mi") if prior is not None else None,
            "groups": legend, "svg": os.path.basename(path)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--restarts", type=int, default=8)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--n-random", type=int, default=400, help="random pool size for the baseline comparison")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    specs = list(DEFAULT_HYPOTHESES)
    rng = np.random.default_rng(args.seed)
    report = {"hypotheses": [s.describe() for s in specs], "global": [], "pairwise": []}

    # 1) Baseline: how informative are *random* positions?
    t = time.time()
    pool = PositionPool.build(specs, args.n_random, rng, workers=args.workers)
    rnd = pool.scores(None, "mi")
    report["random_pool"] = {"n": len(pool), "eig_mean": float(rnd.mean()), "eig_median": float(np.median(rnd)),
                             "eig_max": float(rnd.max()), "eig_p90": float(np.percentile(rnd, 90)),
                             "log_K": float(np.log(len(specs)))}
    print(f"random pool ({len(pool)}): EIG mean={rnd.mean():.3f} median={np.median(rnd):.3f} max={rnd.max():.3f}  (log K = {np.log(len(specs)):.3f})  [{time.time()-t:.0f}s]")

    # 2) Global designs: separate all hypotheses at once (uniform prior).
    t = time.time()
    seeds = [args.seed * 100 + i for i in range(args.restarts)]
    results = hill_climb_restarts(specs, seeds, prior=None, n_steps=args.steps, workers=args.workers)
    results.sort(key=lambda r: -r.score)
    print(f"hill climbing: best EIG={results[0].score:.3f}, restarts={[round(r.score,3) for r in results]} [{time.time()-t:.0f}s]")
    for k, r in enumerate(results[:4]):
        b = chess.Board(r.fen)
        info = render(b, specs, os.path.join(args.out, f"design_global_{k}.svg"))
        info["trace"] = r.trace
        report["global"].append(info)
        print(f"  design {k}: EIG={r.score:.3f} {r.fen}")
        for g in info["groups"]:
            print(f"     {g['move']:8s} <- {', '.join(g['hypotheses'])}")

    # 3) Pairwise designs: the position that tells hypothesis A from B.
    pairs = [("greedy-material", "lookahead-material"),
             ("lookahead-material", "lookahead-positional"),
             ("lookahead-material", "lookahead-cautious"),
             ("greedy-material", "noisy-greedy")]
    names = [s.name for s in specs]
    for a, b_ in pairs:
        prior = np.full(len(specs), 1e-6)
        prior[names.index(a)] = prior[names.index(b_)] = 0.5
        prior /= prior.sum()
        t = time.time()
        res = hill_climb_restarts(specs, seeds[: max(2, args.restarts // 2)], prior=prior, n_steps=args.steps, workers=args.workers)
        res.sort(key=lambda r: -r.score)
        bd = chess.Board(res[0].fen)
        info = render(bd, specs, os.path.join(args.out, f"design_pair_{a}_vs_{b_}.svg"), prior=prior)
        info["pair"] = [a, b_]
        info["trace"] = res[0].trace
        report["pairwise"].append(info)
        print(f"pair {a} vs {b_}: EIG={res[0].score:.3f} (max log2 = {np.log(2):.3f}) {res[0].fen} [{time.time()-t:.0f}s]")
        for g in info["groups"]:
            print(f"     {g['move']:8s} <- {', '.join(g['hypotheses'])}")

    with open(os.path.join(args.out, "designs.json"), "w") as f:
        json.dump(report, f, indent=1)
    print("wrote", os.path.join(args.out, "designs.json"))


if __name__ == "__main__":
    main()
