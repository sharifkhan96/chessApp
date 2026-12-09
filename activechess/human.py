"""Be the black box yourself.

The system designs positions on the fly to work out which of its hypotheses
best explains *your* moves.  A strong human player will not be in the
hypothesis space at all; the interesting output is which crude model you are
closest to, and where you diverge from all of them.

    python -m activechess.human --steps 12
"""
from __future__ import annotations

import argparse
import json
import os
import time

import chess
import numpy as np

from .agents import DEFAULT_HYPOTHESES
from .design import PositionPool, design_objective, explain
from .inference import HypothesisPosterior


def bar(p: float, width: int = 30) -> str:
    n = int(round(p * width))
    return "#" * n + "." * (width - n)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--n-pool", type=int, default=250)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--seed", type=int, default=int(time.time()) % 100_000)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    specs = list(DEFAULT_HYPOTHESES)
    rng = np.random.default_rng(args.seed)
    print(f"Building {args.n_pool} candidate positions and {len(specs)} hypotheses...")
    pool = PositionPool.build(specs, args.n_pool, rng, workers=args.workers)
    post = HypothesisPosterior(specs)
    used = set()
    log = {"seed": args.seed, "hypotheses": [s.describe() for s in specs], "trials": []}

    print("\nHypotheses about you:")
    for s in specs:
        print("  -", s.describe())
    print("\nEnter moves in SAN (e.g. Nf3, exd5, O-O, e8=Q). 'q' quits.\n")

    for t in range(args.steps):
        i = pool.select(post.probs, "mi", exclude=used)
        used.add(i)
        board = pool.board(i)
        P = pool.hyp_matrix(i)
        print(f"=== Position {t+1}/{args.steps}   (expected information gain {design_objective(P, post.probs):.2f} nats)")
        print(board.unicode(orientation=board.turn, borders=True))
        print(f"{'White' if board.turn else 'Black'} to move.   FEN: {board.fen()}")
        while True:
            raw = input("your move: ").strip()
            if raw.lower() in ("q", "quit"):
                print("bye")
                return
            try:
                mv = board.parse_san(raw)
                break
            except ValueError:
                print("  not a legal move here; try again (SAN, e.g. Nf3)")
        m = pool.moves[i].index(mv.uci())
        post.update(P, m)
        groups = explain(board, specs, P)
        print("  what the hypotheses would have played:")
        for san, members in groups.items():
            print(f"     {san:8s} <- {', '.join(members)}")
        print("  posterior over hypotheses:")
        for s, p in sorted(zip(specs, post.probs), key=lambda z: -z[1]):
            print(f"     {s.name:24s} {bar(p)} {p:.2f}")
        print()
        log["trials"].append({"fen": board.fen(), "move": raw, "posterior": post.probs.tolist(),
                              "groups": groups})

    k = post.map_index()
    print(f"Closest hypothesis to your play: {specs[k].name}  (P={post.probs[k]:.2f})")
    print("Remember: you are almost certainly NOT in this hypothesis space; the fun part is")
    print("comparing where your moves disagreed with every model (see the log).")
    path = os.path.join(args.out, f"human_session_{args.seed}.json")
    with open(path, "w") as f:
        json.dump(log, f, indent=1)
    print("session log:", path)


if __name__ == "__main__":
    main()
