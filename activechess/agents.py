"""Parametrised chess agents.

Every agent is a depth-limited negamax search over a weighted static
evaluation, turned into a *stochastic policy* with a softmax over root-move
scores.  The same class serves two roles:

* as a **hypothesis** about how a black-box agent decides (we need a
  likelihood  pi_h(move | position)  for Bayesian inference), and
* as a **target**: a black box we probe by showing it positions.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Protocol, Sequence, Tuple

import chess
import numpy as np

PIECE_VALUES: Dict[int, float] = {
    chess.PAWN: 1.0, chess.KNIGHT: 3.0, chess.BISHOP: 3.0,
    chess.ROOK: 5.0, chess.QUEEN: 9.0, chess.KING: 0.0,
}
CENTER = chess.SquareSet([chess.D4, chess.E4, chess.D5, chess.E5])
MATE_SCORE = 100.0
SCORE_CLIP = 30.0  # pawn units; keeps the softmax numerically sane around mates


@dataclass(frozen=True)
class EvalWeights:
    """Weights of the static evaluation terms (all in pawn units)."""
    material: float = 1.0
    mobility: float = 0.0      # 0.1 pawn per attacked square (own minus theirs)
    center: float = 0.0        # 0.25 pawn per attack on d4/e4/d5/e5
    king_safety: float = 0.0   # 0.3 pawn per enemy attack into a king zone


def static_eval(board: chess.Board, w: EvalWeights) -> float:
    """Evaluate from the perspective of the side to move."""
    us, them = board.turn, not board.turn
    score = 0.0
    if w.material:
        mat = 0.0
        for pt, v in PIECE_VALUES.items():
            if v:
                mat += v * (len(board.pieces(pt, us)) - len(board.pieces(pt, them)))
        score += w.material * mat
    if w.mobility or w.center:
        mob = 0.0
        cen = 0.0
        for sq, piece in board.piece_map().items():
            sign = 1.0 if piece.color == us else -1.0
            att = board.attacks(sq)
            mob += sign * len(att)
            cen += sign * len(att & CENTER)
        score += w.mobility * 0.1 * mob + w.center * 0.25 * cen
    if w.king_safety:
        ks = 0.0
        for color, sign in ((us, -1.0), (them, 1.0)):
            ksq = board.king(color)
            if ksq is None:
                continue
            zone = board.attacks(ksq) | chess.SquareSet(chess.BB_SQUARES[ksq])
            ks += sign * sum(len(board.attackers(not color, z)) for z in zone)
        score += w.king_safety * 0.3 * ks
    return score


def _negamax(board: chess.Board, depth: int, alpha: float, beta: float, w: EvalWeights) -> float:
    moves = list(board.legal_moves)
    if not moves:
        # mate sooner is better for the attacker => larger remaining depth = worse for us
        return (-MATE_SCORE - depth) if board.is_check() else 0.0
    if depth == 0:
        return static_eval(board, w)
    best = -math.inf
    for mv in moves:
        board.push(mv)
        val = -_negamax(board, depth - 1, -beta, -alpha, w)
        board.pop()
        if val > best:
            best = val
        if best > alpha:
            alpha = best
        if alpha >= beta:
            break
    return best


def root_move_scores(board: chess.Board, depth: int, w: EvalWeights) -> Dict[chess.Move, float]:
    """Exact minimax score of every legal root move (full window per child)."""
    scores: Dict[chess.Move, float] = {}
    for mv in board.legal_moves:
        board.push(mv)
        scores[mv] = -_negamax(board, depth - 1, -math.inf, math.inf, w)
        board.pop()
    return scores


def legal_moves_sorted(board: chess.Board) -> List[chess.Move]:
    """Canonical move order so policies of different agents line up."""
    return sorted(board.legal_moves, key=lambda m: m.uci())


@dataclass(frozen=True)
class Policy:
    moves: Tuple[chess.Move, ...]
    probs: np.ndarray  # same order as moves

    def prob(self, move: chess.Move) -> float:
        try:
            return float(self.probs[self.moves.index(move)])
        except ValueError:
            return 0.0

    def sample(self, rng: np.random.Generator) -> chess.Move:
        return self.moves[int(rng.choice(len(self.moves), p=self.probs))]

    def top(self) -> chess.Move:
        return self.moves[int(np.argmax(self.probs))]


@dataclass(frozen=True)
class AgentSpec:
    """A point in hypothesis space: how deep it looks, what it values, how noisy it is."""
    name: str
    depth: int = 1
    weights: EvalWeights = field(default_factory=EvalWeights)
    beta: float = 4.0  # softmax inverse temperature; 0 => uniformly random mover

    def policy(self, board: chess.Board) -> Policy:
        moves = tuple(legal_moves_sorted(board))
        if not moves:
            return Policy(moves, np.zeros(0))
        if self.beta <= 0 or self.depth <= 0:
            return Policy(moves, np.full(len(moves), 1.0 / len(moves)))
        scores = root_move_scores(board, self.depth, self.weights)
        s = np.array([scores[m] for m in moves], dtype=float)
        s = np.clip(s, -SCORE_CLIP, SCORE_CLIP)
        z = self.beta * (s - s.max())
        p = np.exp(z)
        p /= p.sum()
        return Policy(moves, p)

    def describe(self) -> str:
        w = self.weights
        terms = [f"material×{w.material:g}"]
        if w.mobility:
            terms.append(f"mobility×{w.mobility:g}")
        if w.center:
            terms.append(f"center×{w.center:g}")
        if w.king_safety:
            terms.append(f"king-safety×{w.king_safety:g}")
        if self.beta <= 0:
            return f"{self.name}: uniformly random mover"
        return f"{self.name}: depth {self.depth}, eval = {' + '.join(terms)}, β={self.beta:g}"


class Agent(Protocol):
    """Anything that can be probed: returns a move for a position."""
    name: str

    def choose(self, board: chess.Board) -> chess.Move: ...


class ModelAgent:
    """A black box that behaves according to an AgentSpec (samples from its policy)."""

    def __init__(self, spec: AgentSpec, rng: Optional[np.random.Generator] = None) -> None:
        self.spec = spec
        self.name = spec.name
        self.rng = rng or np.random.default_rng(0)

    def choose(self, board: chess.Board) -> chess.Move:
        return self.spec.policy(board).sample(self.rng)


class RandomAgent:
    name = "random"

    def __init__(self, rng: Optional[np.random.Generator] = None) -> None:
        self.rng = rng or np.random.default_rng(0)

    def choose(self, board: chess.Board) -> chess.Move:
        moves = legal_moves_sorted(board)
        return moves[int(self.rng.integers(len(moves)))]


# ---------------------------------------------------------------------------
# Default hypothesis space: 8 qualitatively different ways to play chess.
# ---------------------------------------------------------------------------
MATERIAL = EvalWeights()
POSITIONAL = EvalWeights(material=1.0, mobility=1.0, center=1.0)
CAUTIOUS = EvalWeights(material=1.0, king_safety=1.0)

DEFAULT_HYPOTHESES: Sequence[AgentSpec] = (
    AgentSpec("greedy-material", depth=1, weights=MATERIAL, beta=4.0),
    AgentSpec("greedy-positional", depth=1, weights=POSITIONAL, beta=4.0),
    AgentSpec("lookahead-material", depth=2, weights=MATERIAL, beta=4.0),
    AgentSpec("lookahead-positional", depth=2, weights=POSITIONAL, beta=4.0),
    AgentSpec("lookahead-cautious", depth=2, weights=CAUTIOUS, beta=4.0),
    AgentSpec("noisy-greedy", depth=1, weights=MATERIAL, beta=1.0),
    AgentSpec("noisy-lookahead", depth=2, weights=MATERIAL, beta=1.0),
    AgentSpec("random-mover", depth=0, weights=MATERIAL, beta=0.0),
)

# Agents that are NOT in the hypothesis space: used to test misspecification,
# the caveat the ATLAS authors themselves raise ("if the question is wrong...").
OUT_OF_FAMILY: Sequence[AgentSpec] = (
    AgentSpec("oof-deep-material", depth=3, weights=MATERIAL, beta=4.0),
    AgentSpec("oof-greedy-cautious-hot", depth=1, weights=EvalWeights(1.0, 0.5, 0.0, 2.0), beta=2.0),
)


def hypothesis_grid(depths=(1, 2), evals=(("material", MATERIAL), ("positional", POSITIONAL)), betas=(1.0, 4.0)) -> List[AgentSpec]:
    """Factory for a larger, systematic hypothesis space."""
    out = []
    for d in depths:
        for ename, w in evals:
            for b in betas:
                out.append(AgentSpec(f"d{d}-{ename}-b{b:g}", depth=d, weights=w, beta=b))
    return out
