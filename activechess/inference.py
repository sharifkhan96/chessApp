"""Bayesian identification of a black-box agent from its moves."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Set

import chess
import numpy as np

from .agents import AgentSpec
from .design import PositionPool, EPS


@dataclass
class HypothesisPosterior:
    specs: Sequence[AgentSpec]
    log_w: np.ndarray = field(default=None)

    def __post_init__(self) -> None:
        if self.log_w is None:
            self.log_w = np.zeros(len(self.specs))

    @property
    def probs(self) -> np.ndarray:
        z = self.log_w - self.log_w.max()
        p = np.exp(z)
        return p / p.sum()

    def entropy(self) -> float:
        p = self.probs
        return float(-(p * np.log(np.clip(p, EPS, 1))).sum())

    def map_index(self) -> int:
        return int(np.argmax(self.log_w))

    def update(self, P_hyp: np.ndarray, move_index: int) -> None:
        """P_hyp: K x A policies of the hypotheses; move_index: observed move column."""
        self.log_w = self.log_w + np.log(np.clip(P_hyp[:, move_index], EPS, 1.0))

    def predictive(self, P_hyp: np.ndarray) -> np.ndarray:
        """Posterior-mixture predictive distribution over moves."""
        return self.probs @ P_hyp


class PoolTarget:
    """A black box whose behaviour is one row of the pool's precomputed policies
    (lets us probe in-family *and* secretly out-of-family agents cheaply)."""

    def __init__(self, spec_index: int, rng: np.random.Generator) -> None:
        self.spec_index = spec_index
        self.rng = rng

    def choose_index(self, pool: PositionPool, i: int) -> int:
        p = pool.P[i][self.spec_index]
        return int(self.rng.choice(len(p), p=p))


class BlackBoxTarget:
    """Wraps any object with .choose(board) -> chess.Move (an engine, an LLM, a human)."""

    def __init__(self, agent) -> None:
        self.agent = agent

    def choose_index(self, pool: PositionPool, i: int) -> int:
        mv = self.agent.choose(pool.board(i))
        return pool.moves[i].index(mv.uci())


@dataclass
class RunResult:
    strategy: str
    chosen: List[int]
    observed: List[int]
    posterior: List[np.ndarray]       # after each step (index 0 = prior)
    entropy: List[float]
    heldout_ll: List[float]
    eig_of_choice: List[float]


def heldout_loglik(post: HypothesisPosterior, pool: PositionPool, target_moves: Sequence[int]) -> float:
    """Behavioural similarity: mean log-prob the posterior predictive assigns
    to the target's actual moves on a held-out battery of positions."""
    lls = []
    for i, m in enumerate(target_moves):
        pred = post.predictive(pool.hyp_matrix(i))
        lls.append(np.log(max(pred[m], EPS)))
    return float(np.mean(lls))


def run_adaptive(pool: PositionPool, target, strategy: str, n_steps: int, rng: np.random.Generator,
                 objective: str = "mi", heldout: Optional[PositionPool] = None,
                 heldout_moves: Optional[Sequence[int]] = None, allow_repeat: bool = False) -> RunResult:
    """Probe `target` for n_steps positions chosen by `strategy`:

    * "active": maximise posterior-weighted EIG at every step (adaptive)
    * "static": maximise EIG under the uniform prior (informative but not adaptive)
    * "random": uniform random positions from the pool
    """
    K = len(pool.hyp_idx)
    post = HypothesisPosterior([pool.specs[i] for i in pool.hyp_idx])
    used: Set[int] = set()
    res = RunResult(strategy, [], [], [post.probs.copy()], [post.entropy()], [], [])
    if heldout is not None:
        res.heldout_ll.append(heldout_loglik(post, heldout, heldout_moves))
    static_order = None
    if strategy == "static":
        static_order = list(np.argsort(-pool.scores(None, objective)))
    for t in range(n_steps):
        exclude = frozenset() if allow_repeat else used
        if strategy == "active":
            i = pool.select(post.probs, objective, exclude=exclude)
        elif strategy == "static":
            i = next(j for j in static_order if j not in exclude)
        elif strategy == "random":
            cands = [j for j in range(len(pool)) if j not in exclude]
            i = int(rng.choice(cands))
        else:
            raise ValueError(strategy)
        i = int(i)
        used.add(i)
        from .design import design_objective
        res.eig_of_choice.append(design_objective(pool.hyp_matrix(i), post.probs, objective))
        m = target.choose_index(pool, i)
        post.update(pool.hyp_matrix(i), m)
        res.chosen.append(i)
        res.observed.append(m)
        res.posterior.append(post.probs.copy())
        res.entropy.append(post.entropy())
        if heldout is not None:
            res.heldout_ll.append(heldout_loglik(post, heldout, heldout_moves))
    return res
