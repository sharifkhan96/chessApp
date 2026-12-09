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
from .design import PositionPool, design_objective, explain, with_lapse
from .inference import HypothesisPosterior


def draw(board: chess.Board, orientation: bool, unicode: bool) -> str:
    if unicode:
        return board.unicode(orientation=orientation, borders=True)
    ranks = range(7, -1, -1) if orientation else range(8)
    files = range(8) if orientation else range(7, -1, -1)
    rows = []
    for r in ranks:
        cells = []
        for f in files:
            pc = board.piece_at(chess.square(f, r))
            cells.append(pc.symbol() if pc else ".")
        rows.append(f"{r+1} | " + " ".join(cells) + " |")
    rows.append("    " + " ".join(chess.FILE_NAMES[f] for f in files))
    return "\n".join(rows)


def select_with_lapse(pool: PositionPool, prior, used, eps: float) -> int:
    import numpy as _np
    scores = _np.array([design_objective(with_lapse(pool.hyp_matrix(i), eps), prior) for i in range(len(pool))])
    for i in used:
        scores[i] = -_np.inf
    return int(_np.argmax(scores))


def parse_move(board: chess.Board, raw: str):
    """Forgiving move parser: SAN, UCI, 'Pc3', lowercase piece letters."""
    cands = [raw]
    if raw[:1] in ("P", "p") and len(raw) >= 3:
        cands.append(raw[1:])
    if raw[:1] in "nbrqk" and len(raw) >= 3:
        cands.append(raw[0].upper() + raw[1:])
    for c in cands:
        try:
            return board.parse_san(c)
        except ValueError:
            pass
    try:
        mv = chess.Move.from_uci(raw.lower())
        if mv in board.legal_moves:
            return mv
    except ValueError:
        pass
    return None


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
    ap.add_argument("--flip", action="store_true", help="draw the board from the side to move (default: always from White's side)")
    ap.add_argument("--unicode", action="store_true", help="draw pieces as unicode glyphs instead of letters")
    ap.add_argument("--lapse", type=float, default=0.05,
                    help="lapse rate: probability mass each hypothesis spreads uniformly over all legal moves (robustness to blunders/misreads)")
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
    print("\nThis is NOT a game: there is no opponent. You will see independent positions,")
    print("like puzzles. In each one, type the single move YOU would play for the side to move.")
    print("Moves are in SAN (e.g. Nf3, exd5, O-O, e8=Q). '?' lists the legal moves, 'q' quits.\n")

    for t in range(args.steps):
        i = select_with_lapse(pool, post.probs, used, args.lapse)
        used.add(i)
        board = pool.board(i)
        P = with_lapse(pool.hyp_matrix(i), args.lapse)
        print(f"=== Position {t+1}/{args.steps}   (expected information gain {design_objective(P, post.probs):.2f} nats)")
        orientation = board.turn if args.flip else chess.WHITE
        side = "White" if board.turn else "Black"
        view = "White" if orientation else "Black"
        print(draw(board, orientation, args.unicode))
        print(f">>> {side.upper()} TO MOVE <<<   (board drawn from {view}'s side; "
              + ("outlined glyphs = White, filled = Black)" if args.unicode else "UPPERCASE = White, lowercase = Black)"))
        print(f"FEN: {board.fen()}")
        print(f"see it on a real board: https://lichess.org/analysis/standard/{board.fen().replace(' ', '_')}")
        while True:
            raw = input(f"your move for {side}: ").strip()
            if raw.lower() in ("q", "quit"):
                print("bye")
                return
            if raw == "?":
                print("  legal moves:", " ".join(board.san(m) for m in board.legal_moves))
                continue
            mv = parse_move(board, raw)
            if mv is not None:
                break
            print("  not a legal move here. Pawn moves are just the square (c3), captures use x (exd5).")
            print("  legal moves:", " ".join(board.san(m) for m in board.legal_moves))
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
