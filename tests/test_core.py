import chess
import numpy as np
import pytest

from activechess import (DEFAULT_HYPOTHESES, OUT_OF_FAMILY, AgentSpec, EvalWeights, HypothesisPosterior,
                         PositionPool, mutual_information, pairwise_kl, policy_matrix, run_adaptive)
from activechess.design import mutate, random_playout_position, sparse_random_position, usable, hill_climb
from activechess.inference import PoolTarget


def test_policy_is_distribution_in_canonical_order():
    b = chess.Board()
    for s in DEFAULT_HYPOTHESES:
        pol = s.policy(b)
        assert abs(pol.probs.sum() - 1) < 1e-9
        assert [m.uci() for m in pol.moves] == sorted(m.uci() for m in b.legal_moves)


def test_depth1_finds_mate_in_one():
    b = chess.Board("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1")
    pol = AgentSpec("t", depth=1).policy(b)
    assert b.san(pol.top()) == "Ra8#"
    assert pol.probs.max() > 0.99


def test_lookahead_avoids_poisoned_capture_greedy_takes_it():
    # Black to move: Rxc1 wins a rook for a depth-1 agent, but Qxc1 recaptures,
    # which a depth-2 agent sees.
    b = chess.Board("2r3k1/5ppp/8/8/8/8/5PPP/2RQ2K1 b - - 0 1")
    greedy = AgentSpec("g", depth=1, beta=8).policy(b)
    look = AgentSpec("l", depth=2, beta=8).policy(b)
    assert b.san(greedy.top()) == "Rxc1"
    assert b.san(look.top()) != "Rxc1"


def test_objectives_bounds_and_identities():
    rng = np.random.default_rng(0)
    K, A = 5, 7
    P = rng.dirichlet(np.ones(A), size=K)
    mi = mutual_information(P)
    assert 0 <= mi <= np.log(K) + 1e-9
    assert mutual_information(np.tile(P[0], (K, 1))) == pytest.approx(0.0, abs=1e-9)
    # for K = 2 pairwise_kl is the symmetrised KL of the two rows
    p, q = P[0], P[1]
    kl = lambda a, b_: float(np.sum(a * (np.log(a) - np.log(b_))))
    assert pairwise_kl(P[:2]) == pytest.approx(0.5 * (kl(p, q) + kl(q, p)), rel=1e-6)
    # deterministic, fully disagreeing hypotheses give the maximum MI = log K
    E = np.eye(K)
    assert mutual_information(E) == pytest.approx(np.log(K), rel=1e-6)


def test_posterior_concentrates_on_truth():
    rng = np.random.default_rng(1)
    specs = list(DEFAULT_HYPOTHESES[:3])
    post = HypothesisPosterior(specs)
    P = np.array([[0.9, 0.05, 0.05], [0.05, 0.9, 0.05], [1 / 3, 1 / 3, 1 / 3]])
    for _ in range(20):
        post.update(P, int(rng.choice(3, p=P[1])))
    assert post.map_index() == 1
    assert post.probs[1] > 0.95


def test_position_generators_and_mutation():
    rng = np.random.default_rng(2)
    for _ in range(5):
        b = random_playout_position(rng)
        assert usable(b)
        m = mutate(b, rng)
        assert m is not None and usable(m)
        s = sparse_random_position(rng)
        assert usable(s)


def test_pool_and_adaptive_run_all_strategies():
    rng = np.random.default_rng(3)
    specs = list(DEFAULT_HYPOTHESES) + list(OUT_OF_FAMILY)
    pool = PositionPool.build(specs, 12, rng, workers=1, hyp_idx=range(len(DEFAULT_HYPOTHESES)))
    held = PositionPool.build(specs, 4, rng, workers=1, hyp_idx=range(len(DEFAULT_HYPOTHESES)))
    tgt = PoolTarget(0, np.random.default_rng(0))
    hm = [tgt.choose_index(held, i) for i in range(len(held))]
    for strat in ("active", "static", "random"):
        r = run_adaptive(pool, PoolTarget(0, np.random.default_rng(0)), strat, 5, rng, heldout=held, heldout_moves=hm)
        assert len(r.posterior) == 6 and len(r.heldout_ll) == 6
        assert all(abs(p.sum() - 1) < 1e-9 for p in r.posterior)


def test_hill_climb_never_decreases():
    rng = np.random.default_rng(4)
    r = hill_climb(list(DEFAULT_HYPOTHESES[:4]), rng, n_steps=15, patience=15)
    assert all(b >= a for a, b in zip(r.trace, r.trace[1:]))
    assert usable(chess.Board(r.fen))
