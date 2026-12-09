Information gain of a random position (n = 300): mean 0.41, 90th percentile 0.74, best 1.00 nats; theoretical maximum log 8 = 2.08.

| | global design 1 | global design 2 |
|---|---|---|
| | <img src="design_global_0.svg" width="340"> | <img src="design_global_1.svg" width="340"> |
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
| greedy-material vs lookahead-material | 0.69 | <img src="design_pair_greedy-material_vs_lookahead-material.svg" width="260"> | **Nxh4**: greedy-material, noisy-greedy<br>**Nxc6**: greedy-positional<br>**Bxb4+**: lookahead-material, lookahead-positional, noisy-lookahead<br>**Ng6+**: lookahead-cautious<br>**Nb3**: random-mover |
| lookahead-material vs lookahead-positional | 0.69 | <img src="design_pair_lookahead-material_vs_lookahead-positional.svg" width="260"> | **Bxb1**: greedy-material, lookahead-material, lookahead-cautious, noisy-greedy, noisy-lookahead<br>**Qxd6**: greedy-positional, lookahead-positional<br>**a3**: random-mover |
| lookahead-material vs lookahead-cautious | 0.69 | <img src="design_pair_lookahead-material_vs_lookahead-cautious.svg" width="260"> | **Rxd1**: greedy-material, lookahead-material, noisy-greedy, noisy-lookahead<br>**Nab5**: greedy-positional, random-mover<br>**exf3+**: lookahead-positional, lookahead-cautious |
| greedy-material vs noisy-greedy | 0.42 | <img src="design_pair_greedy-material_vs_noisy-greedy.svg" width="260"> | **cxb2**: greedy-material, greedy-positional, noisy-greedy<br>**Nxc2+**: lookahead-material, lookahead-positional, lookahead-cautious, noisy-lookahead<br>**Ra1**: random-mover |
