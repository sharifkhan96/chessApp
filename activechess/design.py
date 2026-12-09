"""Experiment design: which position should we show the agent next?

An experiment here is a single chess position; the agent's response is its
move.  With a finite hypothesis set and a one-move response the *exact*
expected information gain is tractable:

    EIG(s) = I(H ; A | s)
           = sum_h p(h) sum_a pi_h(a|s) log [ pi_h(a|s) / sum_h' p(h') pi_h'(a|s) ]

ATLAS (Eltető et al. 2026, Eq. 2) approximates EIG for sequential tasks by the
mean pairwise "self-agreement minus cross-agreement" of simulated
trajectories, which for a one-step experiment reduces to the mean pairwise
KL divergence between hypothesis policies.  Both objectives are implemented
so they can be compared.

Two designers are provided:

* `PositionPool`: pool-based active learning (precompute every hypothesis's
  policy on a large pool of candidate positions, then pick the pool member
  with the highest posterior-weighted EIG at each step).
* `hill_climb`: generative design in the spirit of ATLAS's optimiser: start
  from a random position and apply piece-level mutations, keeping each
  mutation that increases EIG, with random restarts.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import chess
import numpy as np

from .agents import AgentSpec, legal_moves_sorted

EPS = 1e-12


# ---------------------------------------------------------------------------
# Objectives
# ---------------------------------------------------------------------------
def mutual_information(P: np.ndarray, prior: Optional[np.ndarray] = None) -> float:
    """Exact EIG = I(H; A) for a K x A matrix of policies and a prior over K."""
    K = P.shape[0]
    prior = np.full(K, 1.0 / K) if prior is None else np.asarray(prior, dtype=float)
    P = np.clip(P, EPS, 1.0)
    marg = prior @ P
    return float(np.sum(prior[:, None] * P * (np.log(P) - np.log(marg)[None, :])))


def pairwise_kl(P: np.ndarray, prior: Optional[np.ndarray] = None) -> float:
    """ATLAS-style objective: prior-weighted mean of KL(pi_i || pi_j) over i != j.

    For a single-step experiment  l_ii - l_ij  (self-agreement minus
    cross-agreement in ATLAS Eq. 1-2) equals exactly KL(pi_i || pi_j).
    """
    K = P.shape[0]
    prior = np.full(K, 1.0 / K) if prior is None else np.asarray(prior, dtype=float)
    logP = np.log(np.clip(P, EPS, 1.0))
    ent = -(P * logP).sum(axis=1)             # H(pi_i)
    cross = -(P @ logP.T)                      # cross[i, j] = -sum_a pi_i(a) log pi_j(a)
    KL = cross - ent[:, None]                  # KL[i, j]
    W = np.outer(prior, prior)
    np.fill_diagonal(W, 0.0)
    return float((W * KL).sum() / max(W.sum(), EPS))


def with_lapse(P: np.ndarray, eps: float) -> np.ndarray:
    """Mix every policy with a uniform 'lapse' component: p' = (1-eps) p + eps / A.

    Softmax policies assign ~0 probability to moves they dislike, so one
    unexpected move (a blunder, a misread, a different objective) would
    otherwise collapse the posterior.  A lapse rate is the usual remedy in
    cognitive modelling and keeps inference robust to misspecification.
    """
    if eps <= 0:
        return P
    A = P.shape[1]
    return (1.0 - eps) * P + eps / A


def design_objective(P: np.ndarray, prior: Optional[np.ndarray], kind: str = "mi") -> float:
    if kind == "mi":
        return mutual_information(P, prior)
    if kind == "pairwise_kl":
        return pairwise_kl(P, prior)
    raise ValueError(f"unknown objective {kind!r}")


def policy_matrix(board: chess.Board, specs: Sequence[AgentSpec]) -> Tuple[List[chess.Move], np.ndarray]:
    """Stack every hypothesis's policy on `board` into a K x A matrix."""
    moves = legal_moves_sorted(board)
    P = np.zeros((len(specs), len(moves)))
    for i, spec in enumerate(specs):
        pol = spec.policy(board)
        assert tuple(pol.moves) == tuple(moves)
        P[i] = pol.probs
    return moves, P


def _policy_matrix_fen(args: Tuple[str, Sequence[AgentSpec]]):
    fen, specs = args
    moves, P = policy_matrix(chess.Board(fen), specs)
    return fen, [m.uci() for m in moves], P


# ---------------------------------------------------------------------------
# Candidate positions
# ---------------------------------------------------------------------------
def usable(board: chess.Board, min_moves: int = 3) -> bool:
    """A position is an informative experiment only if it is legal and the
    side to move has a real choice."""
    if not board.is_valid():
        return False
    if board.is_game_over():
        return False
    return board.legal_moves.count() >= min_moves


def _normalise(board: chess.Board) -> chess.Board:
    b = chess.Board(board.fen())
    b.castling_rights = b.clean_castling_rights()
    b.halfmove_clock = 0
    b.fullmove_number = 1
    return b


def random_playout_position(rng: np.random.Generator, min_plies: int = 6, max_plies: int = 40, min_moves: int = 3) -> chess.Board:
    """Reach a 'chess-like' position by random legal play from the start."""
    for _ in range(100):
        b = chess.Board()
        n = int(rng.integers(min_plies, max_plies + 1))
        for _ in range(n):
            moves = legal_moves_sorted(b)
            if not moves:
                break
            b.push(moves[int(rng.integers(len(moves)))])
        b = _normalise(b)
        if usable(b, min_moves):
            return b
    raise RuntimeError("could not generate a usable playout position")


def sparse_random_position(rng: np.random.Generator, n_extra: Optional[int] = None, min_moves: int = 3) -> chess.Board:
    """Kings plus a handful of random pieces: cheap to search, often tactical."""
    pts = [chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN]
    pp = np.array([0.4, 0.2, 0.2, 0.12, 0.08])
    for _ in range(200):
        b = chess.Board(None)
        squares = list(rng.permutation(64))
        wk, bk = int(squares.pop()), int(squares.pop())
        if chess.square_distance(wk, bk) < 2:
            continue
        b.set_piece_at(wk, chess.Piece(chess.KING, chess.WHITE))
        b.set_piece_at(bk, chess.Piece(chess.KING, chess.BLACK))
        k = int(rng.integers(2, 10)) if n_extra is None else n_extra
        for _ in range(k):
            sq = int(squares.pop())
            pt = int(rng.choice(pts, p=pp))
            if pt == chess.PAWN and chess.square_rank(sq) in (0, 7):
                pt = chess.KNIGHT
            b.set_piece_at(sq, chess.Piece(pt, bool(rng.integers(2))))
        b.turn = bool(rng.integers(2))
        b = _normalise(b)
        if usable(b, min_moves):
            return b
    raise RuntimeError("could not generate a usable sparse position")


def random_position(rng: np.random.Generator, p_sparse: float = 0.5, **kw) -> chess.Board:
    if rng.random() < p_sparse:
        return sparse_random_position(rng, **kw)
    return random_playout_position(rng, **kw)


def mutate(board: chess.Board, rng: np.random.Generator, min_moves: int = 3, attempts: int = 30) -> Optional[chess.Board]:
    """One piece-level edit: relocate / remove / add a piece, or flip the side to move."""
    pts = [chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN]
    pp = np.array([0.4, 0.2, 0.2, 0.12, 0.08])
    for _ in range(attempts):
        b = chess.Board(board.fen())
        pm = b.piece_map()
        op = rng.choice(["move", "remove", "add", "flip"], p=[0.5, 0.2, 0.2, 0.1])
        if op == "move":
            sq = int(rng.choice(list(pm)))
            piece = pm[sq]
            empties = [s for s in chess.SQUARES if s not in pm]
            dst = int(rng.choice(empties))
            if piece.piece_type == chess.PAWN and chess.square_rank(dst) in (0, 7):
                continue
            b.remove_piece_at(sq)
            b.set_piece_at(dst, piece)
        elif op == "remove":
            cands = [s for s, p in pm.items() if p.piece_type != chess.KING]
            if not cands:
                continue
            b.remove_piece_at(int(rng.choice(cands)))
        elif op == "add":
            if len(pm) >= 32:
                continue
            empties = [s for s in chess.SQUARES if s not in pm]
            dst = int(rng.choice(empties))
            pt = int(rng.choice(pts, p=pp))
            if pt == chess.PAWN and chess.square_rank(dst) in (0, 7):
                continue
            b.set_piece_at(dst, chess.Piece(pt, bool(rng.integers(2))))
        else:
            b.turn = not b.turn
        b = _normalise(b)
        if usable(b, min_moves):
            return b
    return None


# ---------------------------------------------------------------------------
# Pool-based designer
# ---------------------------------------------------------------------------
@dataclass
class PositionPool:
    """Candidate positions with every model's policy precomputed.

    `specs` may contain more models than the hypothesis set (e.g. black-box
    targets that are secretly out of family); `hyp_idx` selects the rows used
    as hypotheses.
    """
    specs: Sequence[AgentSpec]
    fens: List[str]
    moves: List[List[str]]           # per position, uci strings in canonical order
    P: List[np.ndarray]              # per position, len(specs) x A
    hyp_idx: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))

    @classmethod
    def build(cls, specs: Sequence[AgentSpec], n: int, rng: np.random.Generator, workers: int = 1,
              p_sparse: float = 0.5, hyp_idx: Optional[Sequence[int]] = None, boards: Optional[Sequence[chess.Board]] = None) -> "PositionPool":
        if boards is None:
            boards = [random_position(rng, p_sparse=p_sparse) for _ in range(n)]
        fens = [b.fen() for b in boards]
        jobs = [(f, tuple(specs)) for f in fens]
        if workers > 1:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                results = list(ex.map(_policy_matrix_fen, jobs, chunksize=4))
        else:
            results = [_policy_matrix_fen(j) for j in jobs]
        moves = [r[1] for r in results]
        P = [r[2] for r in results]
        hi = np.arange(len(specs)) if hyp_idx is None else np.asarray(hyp_idx, dtype=int)
        return cls(list(specs), fens, moves, P, hi)

    def __len__(self) -> int:
        return len(self.fens)

    def board(self, i: int) -> chess.Board:
        return chess.Board(self.fens[i])

    def hyp_matrix(self, i: int) -> np.ndarray:
        return self.P[i][self.hyp_idx]

    def scores(self, prior: Optional[np.ndarray], objective: str = "mi") -> np.ndarray:
        return np.array([design_objective(self.hyp_matrix(i), prior, objective) for i in range(len(self))])

    def select(self, prior: Optional[np.ndarray], objective: str = "mi", exclude: Set[int] = frozenset()) -> int:
        s = self.scores(prior, objective)
        for i in exclude:
            s[i] = -np.inf
        return int(np.argmax(s))

    def subset(self, idx: Sequence[int]) -> "PositionPool":
        idx = list(idx)
        return PositionPool(self.specs, [self.fens[i] for i in idx], [self.moves[i] for i in idx],
                            [self.P[i] for i in idx], self.hyp_idx)


# ---------------------------------------------------------------------------
# Generative designer (ATLAS-style hill climbing over positions)
# ---------------------------------------------------------------------------
@dataclass
class DesignResult:
    fen: str
    score: float
    trace: List[float]
    n_evals: int


def _score_board(board: chess.Board, specs: Sequence[AgentSpec], prior, objective: str, cache: Dict[str, float]) -> float:
    key = board.epd()
    if key not in cache:
        _, P = policy_matrix(board, specs)
        cache[key] = design_objective(P, prior, objective)
    return cache[key]


def hill_climb(specs: Sequence[AgentSpec], rng: np.random.Generator, prior: Optional[np.ndarray] = None,
               start: Optional[chess.Board] = None, n_steps: int = 100, objective: str = "mi",
               patience: int = 40, cache: Optional[Dict[str, float]] = None) -> DesignResult:
    """Greedy mutational hill climbing from one start position (one 'restart')."""
    cache = {} if cache is None else cache
    board = start if start is not None else random_position(rng)
    best = _score_board(board, specs, prior, objective, cache)
    trace = [best]
    since_improve = 0
    for _ in range(n_steps):
        cand = mutate(board, rng)
        if cand is None:
            continue
        s = _score_board(cand, specs, prior, objective, cache)
        if s > best:
            board, best = cand, s
            since_improve = 0
        else:
            since_improve += 1
        trace.append(best)
        if since_improve >= patience:
            break
    return DesignResult(board.fen(), best, trace, len(cache))


def _hill_climb_job(args) -> DesignResult:
    specs, seed, prior, n_steps, objective, start_fen = args
    rng = np.random.default_rng(seed)
    start = chess.Board(start_fen) if start_fen else None
    return hill_climb(specs, rng, prior=prior, start=start, n_steps=n_steps, objective=objective)


def hill_climb_restarts(specs: Sequence[AgentSpec], seeds: Sequence[int], prior=None, n_steps: int = 100,
                        objective: str = "mi", workers: int = 1, starts: Optional[Sequence[str]] = None) -> List[DesignResult]:
    jobs = [(tuple(specs), s, prior, n_steps, objective, (starts[k] if starts else None)) for k, s in enumerate(seeds)]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            return list(ex.map(_hill_climb_job, jobs))
    return [_hill_climb_job(j) for j in jobs]


# ---------------------------------------------------------------------------
# Interpretability: what does a designed position actually test?
# ---------------------------------------------------------------------------
def explain(board: chess.Board, specs: Sequence[AgentSpec], P: Optional[np.ndarray] = None) -> Dict[str, List[str]]:
    """Group hypotheses by the move they would most likely play here."""
    moves, P = policy_matrix(board, specs) if P is None else (legal_moves_sorted(board), P)
    groups: Dict[str, List[str]] = {}
    for i, spec in enumerate(specs):
        top = moves[int(np.argmax(P[i]))]
        san = board.san(top)
        groups.setdefault(san, []).append(f"{spec.name} ({P[i].max():.2f})")
    return groups
