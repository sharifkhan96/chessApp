# activechess — active game design for studying how a chess agent thinks

> Given a black box that plays chess, which positions should you show it to find out,
> as fast as possible, *how it decides*?  This repo answers that question with a
> closed loop of hypothesis models, information-optimal position design and Bayesian
> inference, in the spirit of [ATLAS](https://arxiv.org/abs/2606.12386) but with
> *chess positions* as the experiments instead of bandit reward schedules.

<p align="center"><img src="results/benchmark.png" width="900"></p>

## The idea in one paragraph

Studying agent behaviour usually means running an agent on a fixed benchmark and
staring at aggregate statistics. Active experiment design flips this around: keep a
set of competing hypotheses about the agent's algorithm, and at every step show the
agent the experiment on which the hypotheses *disagree most*, so that its answer is
maximally informative. ATLAS (Éltető, Daw, Stachenfeld & Miller, 2026) showed that
this recovers interpretable models of RL agents from bandit tasks with roughly ten
times fewer experiments than random testing. Here the experiment is a **game
position**, the response is the **move the agent plays**, and the design space is the
**space of legal chess positions**, which the designer explores by evolving positions
piece by piece.

## Paper

The write-up is in [paper/](paper/): [activechess-paper.pdf](paper/activechess-paper.pdf)
(preprint, 17 pages) with the LaTeX source in [paper/main.tex](paper/main.tex) and
[paper/refs.bib](paper/refs.bib). `make` in that folder builds it with pdflatex;
`make nolatex` builds it without a TeX installation (pandoc + LibreOffice), which is how
the committed PDF was produced.

## What is in the loop

| Stage | What it is here | File |
|---|---|---|
| Hypotheses | 8 parametrised chess agents: depth-limited negamax over a weighted evaluation (material, mobility, centre, king safety), softmax temperature; includes a uniformly random mover as the null hypothesis | [activechess/agents.py](activechess/agents.py) |
| Likelihood | each hypothesis gives a full distribution π_h(move \| position), so inference is exact Bayes over the hypothesis set | [activechess/inference.py](activechess/inference.py) |
| Design objective | exact expected information gain I(H; move \| position), and the ATLAS pairwise "self-agreement minus cross-agreement" objective (which for a one-move experiment is exactly the mean pairwise KL) | [activechess/design.py](activechess/design.py) |
| Designers | (a) pool-based: pick the pool position with maximal posterior-weighted EIG; (b) generative: ATLAS-style hill climbing over piece-level mutations with random restarts | [activechess/design.py](activechess/design.py) |
| Interpretability | every designed position is explained by which hypotheses would play which move | `explain()` in [activechess/design.py](activechess/design.py) |
| Targets | in-family agents, two deliberately **out-of-family** agents (to study misspecification, the caveat the ATLAS authors raise themselves), and a mode where **you** are the black box | [activechess/human.py](activechess/human.py) |

Because the hypothesis set is finite and the response is a single move, the expected
information gain is computed *exactly* (no trajectory sampling), which makes the whole
loop run on a laptop in minutes.

## Results

### 1. Actively designed positions identify an agent several times faster

Setup: 8 hypotheses, a pool of 400 candidate positions (half reached by random play
from the start position, half sparse random placements), a held-out battery of 80
positions, 30 probes per run, 5 seeds per target. Three ways of choosing the next
position: **active** (maximise expected information gain under the current
posterior), **static** (the most informative positions under the uniform prior, in a
fixed order, i.e. a good benchmark but not adaptive) and **random**.

| target | in the hypothesis set? | active: positions until P(true) ≥ 0.95 | static | random | model the system settles on |
|---|---|---|---|---|---|
| greedy-material | yes | **5** | 5 | 7 | greedy-material (5/5 seeds) |
| lookahead-positional | yes | **3** | 9 | 10 | lookahead-positional (5/5) |
| lookahead-cautious | yes | **2** | 3 | 8 | lookahead-cautious (5/5) |
| noisy-lookahead | yes | **4** | 16 | 14 | noisy-lookahead (5/5) |
| oof-deep-material (depth 3) | **no** | – | – | – | noisy-lookahead (5/5) |
| oof-greedy-cautious-hot | **no** | – | – | – | greedy-material (4/5) |

(medians over 5 seeds; every run of every strategy eventually identified the in-family
agents, the difference is how many positions it took. Full numbers: [results/benchmark_summary.md](results/benchmark_summary.md).)

<p align="center"><img src="results/benchmark_per_target.png" width="1000"></p>

Three things worth noticing:

* **Adaptivity matters most when the agent is noisy.** For the noisy depth-2 agent a
  fixed set of "good" positions is no better than random (16 vs 14 probes); the
  adaptive designer, which re-targets its positions at whatever hypotheses are still in
  play, needs 4.
* **A random position is usually a bad experiment.** The mean information gain of a
  random position is 0.41 nats against a maximum of log 8 = 2.08: in most positions
  every hypothesis agrees on the obvious move, so observing it tells you nothing except
  that the agent is not the random mover.
* **Misspecification is visible, and informative.** The depth-3 agent is not in the
  hypothesis set; the system consistently explains it as a *noisy* depth-2 agent, i.e.
  the depth it cannot represent is absorbed as noise. Its held-out log-likelihood stays
  well below that of any in-family agent, which is the signal that the hypothesis class
  must grow. For the second out-of-family agent the held-out likelihood even *falls*
  with more data, under every strategy: the posterior collapses onto the nearest wrong
  model and becomes over-confident. This is the caveat the ATLAS authors raise ("if the
  question is wrong, the answer may lead us further astray") and the motivation for
  roadmap item 1 below.

### 2. The designer invents positions that are far more informative than any random one

Instead of picking from a pool, the generative designer starts from a random position
and keeps piece-level edits (move / add / remove a piece, flip the side to move) that
increase the expected information gain, with 8 random restarts (ATLAS's hill-climbing
optimiser, with positions instead of reward schedules). Every designed position comes
with an explanation: which hypothesis would play which move.

Information gain of a random position (n = 300): mean 0.41, 90th percentile 0.74, best 1.00 nats; theoretical maximum log 8 = 2.08.

| | global design 1 | global design 2 |
|---|---|---|
| | <img src="results/design_global_0.svg" width="340"> | <img src="results/design_global_1.svg" width="340"> |
| EIG | **1.35 nats**, white to move | **1.31 nats**, white to move |
| FEN | `1nb1k3/1RPp3R/B1N1P3/qppp4/B1N2q2/p1PK2QP/1Pp4p/1Nb4r w - - 0 1` | `1n2kb1r/RB4pr/p3b1Pp/Rpp3nn/1P1n1P1N/2PN2Nb/Q2Q4/3NK3 w - - 0 1` |

**Global design 1**, what each hypothesis plays:

| move | played by (prob.) |
|---|---|
| **cxb8=Q** | greedy-material (1.00), noisy-greedy (0.70) |
| **Qxf4** | greedy-positional (0.99) |
| **exd7+** | lookahead-material (0.20), noisy-lookahead (0.19) |
| **Rh8+** | lookahead-positional (0.92) |
| **Qg8+** | lookahead-cautious (0.99) |
| **Bb3** | random-mover (0.02) |

**Global design 2**, what each hypothesis plays:

| move | played by (prob.) |
|---|---|
| **gxh7** | greedy-material (1.00), noisy-greedy (0.51) |
| **Qxe6+** | greedy-positional (0.98) |
| **Qa1** | lookahead-material (0.12), noisy-lookahead (0.11), random-mover (0.02) |
| **Qe3** | lookahead-positional (0.98) |
| **Bc6+** | lookahead-cautious (0.90) |

Pairwise designs (prior concentrated on two hypotheses; the maximum is log 2 = 0.69 nats):

| which two hypotheses | EIG | position | the split |
|---|---|---|---|
| greedy-material vs lookahead-material | 0.69 | <img src="results/design_pair_greedy-material_vs_lookahead-material.svg" width="260"> | **Nxh4**: greedy-material, noisy-greedy<br>**Nxc6**: greedy-positional<br>**Bxb4+**: lookahead-material, lookahead-positional, noisy-lookahead<br>**Ng6+**: lookahead-cautious<br>**Nb3**: random-mover |
| lookahead-material vs lookahead-positional | 0.69 | <img src="results/design_pair_lookahead-material_vs_lookahead-positional.svg" width="260"> | **Bxb1**: greedy-material, lookahead-material, lookahead-cautious, noisy-greedy, noisy-lookahead<br>**Qxd6**: greedy-positional, lookahead-positional<br>**a3**: random-mover |
| lookahead-material vs lookahead-cautious | 0.69 | <img src="results/design_pair_lookahead-material_vs_lookahead-cautious.svg" width="260"> | **Rxd1**: greedy-material, lookahead-material, noisy-greedy, noisy-lookahead<br>**Nab5**: greedy-positional, random-mover<br>**exf3+**: lookahead-positional, lookahead-cautious |
| greedy-material vs noisy-greedy | 0.42 | <img src="results/design_pair_greedy-material_vs_noisy-greedy.svg" width="260"> | **cxb2**: greedy-material, greedy-positional, noisy-greedy<br>**Nxc2+**: lookahead-material, lookahead-positional, lookahead-cautious, noisy-lookahead<br>**Ra1**: random-mover |

**A chess player's reading of these positions.** The pairwise designs are the
interpretable ones. The greedy-vs-lookahead position reaches the theoretical maximum of
0.69 nats with a single idea: a rook hangs on h4, a one-ply agent takes it, a two-ply
agent sees what happens next and plays the check instead. That is exactly the "poisoned
piece" motif a coach would use to test whether a student calculates at all. The
greedy-vs-noisy-greedy pair is the hardest (0.42 of 0.69) and the reason is instructive:
these two hypotheses differ only in *temperature*, so no single critical move separates
them; the designer has to build a position with several nearly-equal captures, where a
noisy agent spreads its probability and a sharp one does not. Temperature is identified
by breadth, depth by one critical move.

The global designs that separate all eight hypotheses at once are a different story:
they are chaotic, materially absurd positions (two black queens, pieces hanging
everywhere) that exploit the crude evaluation functions of the hypothesis models rather
than test chess understanding. This is a real limitation of unconstrained design and a
good research question: constrain the design space to *plausible* positions (reachable
from master games, or scored by a plausibility prior) and measure how much information
is lost. A strong human player is the right judge of whether the resulting positions are
meaningful, which is one reason I want to work on this.


### 3. A human in the loop

I ran the probe on myself (12 positions, 5% lapse rate; trace in
[results/human_trace.md](results/human_trace.md)). The verdict was **noisy-lookahead with
probability 1.00**, the same label the system gave the out-of-family depth-3 agent in the
benchmark, and for the same reason.

<p align="center"><img src="results/human_session_terminal.png" width="900"></p>

| # | side | human move | models whose first choice it was | max P(move) under any non-random model |
|---|---|---|---|---|
| 1 | B | Qe4+ | look-mat, look-pos, look-caut, noisy-look | 1.00 |
| 2 | B | Qc3+ | look-pos, look-caut | 0.48 |
| 3 | B | Kb6 | greedy-mat, look-mat, noisy-greedy, noisy-look | 0.33 |
| 4 | B | Nh6 | **none** | 0.07 |
| 5 | B | Bb7 | **none** | 0.09 |
| 6 | W | Ne2 | **none** | 0.04 |
| 7 | B | Nxc6 | look-mat, look-pos, look-caut, noisy-look | 1.00 |
| 8 | B | Qxg3+ | look-mat, look-pos, look-caut, noisy-look | 0.98 |
| 9 | B | Rh8 | look-mat, look-caut, noisy-look | 0.96 |
| 10 | W | Qg6+ | **none** | 0.08 |
| 11 | W | b6 | **none** | 0.07 |
| 12 | W | Bg5 | **none** | 0.03 |

When my move coincided with a model's first choice it was always the two-ply family
(forcing checks, a clean capture, a rook lift). The other half of the moves, quiet
developing and prophylactic choices such as Ne2, b6 or Bg5, had near-zero probability
under *every* model. Only the low-temperature hypothesis survives that, so "noisy
lookahead" is really the system saying: *calculates at least two plies, and does things
whose value none of my hypotheses can express.* The 6/12 unexplained moves, not the
posterior, are the informative output; each one is a concrete hypothesis the program-search
step in the roadmap should be able to propose (piece activity, king safety beyond
attacker counts, pawn structure).

## Run it

```bash
git clone https://github.com/sharifkhan96/chessApp && cd chessApp
python -m venv .venv && source .venv/bin/activate     # or: uv venv .venv
pip install -r requirements.txt
pytest tests                                          # ~10 s

python -m activechess.design_demo --out results       # evolve maximally informative positions, render SVGs
python -m activechess.experiment  --out results       # active vs fixed vs random identification benchmark
python -m activechess.human --steps 12                # be the black box yourself ('?' lists legal moves)
```

Human mode mixes every hypothesis with a 5% lapse rate (`--lapse`), so one blunder or
misread does not collapse the posterior onto the random mover; the board is drawn from
White's side with letters (uppercase = White) and each position comes with a lichess link.

Probing any other agent (an engine, an LLM, a human) only needs an object with
`choose(board) -> chess.Move`; wrap it in `BlackBoxTarget` and call `run_adaptive`.

## Roadmap: from positions to games, from a menu to programs, from toy agents to frontier models

This repo is the loop. The three things that would turn it into a tool for studying
how an advanced agent reasons are:

1. **Hypotheses as programs, not a menu.** Replace the fixed eight agents with symbolic
   hypotheses, Python programs that map a position to a move distribution, proposed by
   an LLM-driven program search (FunSearch-style, as in *Discovering Symbolic Cognitive
   Models from Human and Animal Behavior*) and re-fitted to the probed agent's moves
   after every cycle. The likelihood, posterior and EIG code here stay unchanged: they only
   need a policy per hypothesis. ATLAS does the same with an ensemble of sparse RNNs; a
   program is the more interpretable choice, at the cost of a harder proposal step.
2. **Design the game, not just the position.** Make an experiment a short game under
   *generated rules*: a VGDL-style description of pieces, moves, win conditions and
   rewards, so that the designer edits mechanics ("the knight also captures backwards",
   "the king must reach the far rank") rather than only piece placement. EIG for a
   multi-move experiment is then estimated by simulation, exactly as ATLAS does for
   trajectories (self-agreement minus cross-agreement, Eq. 2 of that paper). The chess
   position designer in this repo is the degenerate case: fixed rules, one move.
3. **Frontier models as targets.** The target interface is one function, `choose(board)`,
   so an LLM playing chess (or a generated game) from a textual description plugs in
   directly. The question then becomes the real one: how many designed games does it take
   to recover a faithful symbolic model of the LLM's strategy from behaviour alone, and
   does the recovered program agree with the model's own stated reasoning?

Smaller items: non-myopic (batch / RL) design instead of greedy one-step EIG; a
plausibility constraint on designed positions (see the gallery discussion); Maia and
Stockfish at fixed depths as calibrated targets.

## Why chess, and why me

Chess has an enormous, fully legal, *interpretable* design space: a designed position
is something a human can look at and understand ("this is a poisoned pawn; a greedy
agent takes it"). I play chess at a top-1% level on chess.com (sharifdanish1), which makes it possible to judge whether
the positions the optimiser invents are meaningful tests of chess understanding, and to
act as a strong out-of-family black box myself.

I am an MSc Advanced Computing student at King's College London (Agents & Multi-Agent
Systems, Software Testing & Measurement, Computer Vision, Security Engineering). This
project sits where two of those meet: it is a *testing and measurement* loop whose
system-under-test is an *agent*, and the multi-agent extension (designing games that
reveal how agents coordinate or deceive each other) is the next thing I want to build.

## Origin

This started as a from-scratch turtle-graphics chess GUI ([chessApp2.py](chessApp2.py));
the rules engine was swapped for [python-chess](https://github.com/niklasf/python-chess)
so that the research part could use a trusted, fast move generator.

## References

* Éltető, N., Daw, N. D., Stachenfeld, K. L. & Miller, K. J. (2026). *ATLAS: Active Theory
  Learning for Automated Science.* arXiv:2606.12386.
* Houlsby, N. et al. (2011). *Bayesian active learning for classification and preference
  learning* (BALD). arXiv:1112.5745.
* Miller, K. J. et al. (2023). *Cognitive model discovery via disentangled RNNs.* NeurIPS.
