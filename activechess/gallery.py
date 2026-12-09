"""Turn results/designs.json into a markdown gallery (used by the README).

    python -m activechess.gallery --out results
"""
from __future__ import annotations

import argparse
import json
import os

import chess
import numpy as np


def group_table(info: dict) -> str:
    rows = ["| move | played by (prob.) |", "|---|---|"]
    for g in info["groups"]:
        rows.append(f"| **{g['move']}** | {', '.join(g['hypotheses'])} |")
    return "\n".join(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    rep = json.load(open(os.path.join(args.out, "designs.json")))
    rp = rep["random_pool"]
    md = []
    md.append(f"Information gain of a random position (n = {rp['n']}): mean {rp['eig_mean']:.2f}, "
              f"90th percentile {rp['eig_p90']:.2f}, best {rp['eig_max']:.2f} nats; theoretical maximum log 8 = {rp['log_K']:.2f}.\n")
    md.append("| | global design 1 | global design 2 |\n|---|---|---|")
    g = rep["global"]
    md.append(f"| | <img src=\"{g[0]['svg']}\" width=\"340\"> | <img src=\"{g[1]['svg']}\" width=\"340\"> |")
    md.append(f"| EIG | **{g[0]['eig_uniform']:.2f} nats**, {g[0]['side_to_move']} to move | **{g[1]['eig_uniform']:.2f} nats**, {g[1]['side_to_move']} to move |")
    md.append(f"| FEN | `{g[0]['fen']}` | `{g[1]['fen']}` |\n")
    for k, info in enumerate(g[:2]):
        md.append(f"**Global design {k+1}**, what each hypothesis plays:\n")
        md.append(group_table(info) + "\n")
    md.append("Pairwise designs (prior concentrated on two hypotheses; the maximum is log 2 = 0.69 nats):\n")
    md.append("| which two hypotheses | EIG | position | the split |\n|---|---|---|---|")
    for info in rep["pairwise"]:
        a, b = info["pair"]
        splits = "<br>".join(f"**{g['move']}**: {', '.join(h.split(' (')[0] for h in g['hypotheses'])}" for g in info["groups"])
        md.append(f"| {a} vs {b} | {info['eig_prior']:.2f} | <img src=\"{info['svg']}\" width=\"260\"> | {splits} |")
    out = os.path.join(args.out, "designs.md")
    with open(out, "w") as f:
        f.write("\n".join(md) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
