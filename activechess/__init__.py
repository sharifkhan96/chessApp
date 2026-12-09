"""activechess: active experiment design for identifying how a chess agent decides.

The loop mirrors ATLAS (Eltető et al., 2026) but the *experiment* is a chess
position rather than a bandit reward schedule:

    hypotheses (parametrised agents)  ->  design a position that maximally
    separates them  ->  show it to the black-box agent  ->  observe its move
    ->  Bayesian update over hypotheses  ->  repeat.
"""
from .agents import AgentSpec, EvalWeights, Policy, ModelAgent, RandomAgent, DEFAULT_HYPOTHESES, OUT_OF_FAMILY
from .design import mutual_information, pairwise_kl, design_objective, policy_matrix, hill_climb, PositionPool, with_lapse
from .inference import HypothesisPosterior, run_adaptive

__all__ = [
    "AgentSpec", "EvalWeights", "Policy", "ModelAgent", "RandomAgent",
    "DEFAULT_HYPOTHESES", "OUT_OF_FAMILY",
    "mutual_information", "pairwise_kl", "design_objective", "policy_matrix", "hill_climb", "PositionPool", "with_lapse",
    "HypothesisPosterior", "run_adaptive",
]
