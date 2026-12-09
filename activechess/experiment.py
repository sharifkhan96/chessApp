"""End-to-end benchmark: does active design identify an agent faster than
random or fixed experiments?  (The ATLAS headline question, on chess.)

    python -m activechess.experiment --out results --n-pool 400 --steps 30 --seeds 5
"""
from __future__ import annotations

import argparse
import json
import os
import time
from typing import Dict, List

import numpy as np

from .agents import DEFAULT_HYPOTHESES, OUT_OF_FAMILY, AgentSpec
from .design import PositionPool
from .inference import PoolTarget, run_adaptive

STRATEGIES = ("active", "static", "random")


def build_pools(n_pool: int, n_heldout: int, seed: int, workers: int):
    specs = list(DEFAULT_HYPOTHESES) + list(OUT_OF_FAMILY)
    hyp_idx = list(range(len(DEFAULT_HYPOTHESES)))
    rng = np.random.default_rng(seed)
    t = time.time()
    pool = PositionPool.build(specs, n_pool, rng, workers=workers, hyp_idx=hyp_idx)
    heldout = PositionPool.build(specs, n_heldout, rng, workers=workers, hyp_idx=hyp_idx)
    print(f"built pool={len(pool)} heldout={len(heldout)} in {time.time()-t:.1f}s")
    return specs, pool, heldout


def run_benchmark(pool: PositionPool, heldout: PositionPool, targets: List[int], seeds: int, steps: int,
                  objective: str = "mi", strategies=STRATEGIES) -> Dict:
    specs = pool.specs
    K = len(pool.hyp_idx)
    out = {"targets": {}, "steps": steps, "seeds": seeds, "hypotheses": [s.name for s in specs[:K]]}
    for ti in targets:
        tname = specs[ti].name
        in_family = ti in set(pool.hyp_idx.tolist())
        true_k = int(np.where(pool.hyp_idx == ti)[0][0]) if in_family else None
        rec = {"in_family": in_family, "true_index": true_k, "runs": {s: [] for s in strategies}}
        for seed in range(seeds):
            rng_h = np.random.default_rng(10_000 + 97 * ti + seed)
            tgt_h = PoolTarget(ti, rng_h)
            heldout_moves = [tgt_h.choose_index(heldout, i) for i in range(len(heldout))]
            for strat in strategies:
                rng = np.random.default_rng(1_000 + 31 * ti + seed)
                tgt = PoolTarget(ti, np.random.default_rng(5_000 + 31 * ti + seed))
                r = run_adaptive(pool, tgt, strat, steps, rng, objective=objective,
                                 heldout=heldout, heldout_moves=heldout_moves)
                post = np.array(r.posterior)
                rec["runs"][strat].append({
                    "p_true": post[:, true_k].tolist() if in_family else None,
                    "entropy": r.entropy,
                    "heldout_ll": r.heldout_ll,
                    "map_final": specs[int(pool.hyp_idx[int(np.argmax(post[-1]))])].name,
                    "chosen": r.chosen,
                    "eig_of_choice": r.eig_of_choice,
                })
            print(f"  target={tname:26s} seed={seed} done")
        out["targets"][tname] = rec
    return out


def summarise(res: Dict, threshold: float = 0.95) -> str:
    lines = []
    strategies = list(next(iter(res["targets"].values()))["runs"].keys())
    lines.append("| target | in family? | " + " | ".join(f"{s}: steps to P(true)≥{threshold:.0%}" for s in strategies) + " | " + " | ".join(f"{s}: held-out LL@end" for s in strategies) + " | MAP at end (active) |")
    lines.append("|" + "---|" * (2 + 2 * len(strategies) + 1))
    for tname, rec in res["targets"].items():
        cells = []
        for s in strategies:
            if rec["in_family"]:
                steps = []
                for run in rec["runs"][s]:
                    p = np.array(run["p_true"])
                    hit = np.where(p >= threshold)[0]
                    steps.append(int(hit[0]) if len(hit) else np.nan)
                med = np.nanmedian(steps) if not all(np.isnan(steps)) else float("nan")
                n_hit = sum(not np.isnan(x) for x in steps)
                cells.append(f"{med:.0f} ({n_hit}/{len(steps)} runs)" if n_hit else f"never ({len(steps)} runs)")
            else:
                cells.append("n/a")
        for s in strategies:
            ll = np.mean([run["heldout_ll"][-1] for run in rec["runs"][s]])
            cells.append(f"{ll:.3f}")
        maps = [run["map_final"] for run in rec["runs"]["active"]]
        top = max(set(maps), key=maps.count)
        cells.append(f"{top} ({maps.count(top)}/{len(maps)})")
        lines.append(f"| {tname} | {'yes' if rec['in_family'] else 'no'} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def plot(res: Dict, out_dir: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    strategies = list(next(iter(res["targets"].values()))["runs"].keys())
    colors = {"active": "#d62728", "static": "#1f77b4", "random": "#7f7f7f"}
    styles = {"active": "-", "static": "--", "random": ":"}
    steps = res["steps"]
    x = np.arange(steps + 1)

    def agg(key, only_in_family):
        curves = {s: [] for s in strategies}
        for rec in res["targets"].values():
            if only_in_family and not rec["in_family"]:
                continue
            for s in strategies:
                for run in rec["runs"][s]:
                    if run[key] is not None:
                        curves[s].append(run[key])
        return {s: np.array(v) for s, v in curves.items()}

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    panels = [
        ("p_true", True, "posterior probability of the true hypothesis", "in-family targets"),
        ("entropy", False, "posterior entropy (nats)", "all targets"),
        ("heldout_ll", False, "held-out predictive log-likelihood of target's moves", "all targets"),
    ]
    for ax, (key, infam, ylabel, title) in zip(axes, panels):
        c = agg(key, infam)
        for s in strategies:
            if len(c[s]) == 0:
                continue
            m = c[s].mean(axis=0)
            se = c[s].std(axis=0) / np.sqrt(len(c[s]))
            ax.plot(x, m, styles.get(s, "-"), color=colors.get(s), label=s, lw=2)
            ax.fill_between(x, m - se, m + se, color=colors.get(s), alpha=0.15)
        ax.set_xlabel("number of positions shown to the agent")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(alpha=0.3)
    axes[0].legend(title="design strategy")
    fig.suptitle("Identifying a black-box chess agent: actively designed positions vs. fixed vs. random")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "benchmark.png"), dpi=150)

    # per-target panels for P(true) / held-out LL
    names = list(res["targets"].keys())
    fig, axes = plt.subplots(2, len(names), figsize=(3.6 * len(names), 7), squeeze=False)
    for j, name in enumerate(names):
        rec = res["targets"][name]
        for row, key in enumerate(("p_true", "heldout_ll")):
            ax = axes[row][j]
            for s in strategies:
                runs = [r[key] for r in rec["runs"][s] if r[key] is not None]
                if not runs:
                    ax.text(0.5, 0.5, "out of family:\nno true hypothesis", ha="center", va="center", transform=ax.transAxes)
                    continue
                a = np.array(runs)
                ax.plot(x, a.mean(axis=0), styles.get(s, "-"), color=colors.get(s), label=s, lw=2)
            ax.set_title(name if row == 0 else "")
            ax.set_ylabel("P(true hypothesis)" if row == 0 else "held-out log-lik")
            ax.grid(alpha=0.3)
            if row == 1:
                ax.set_xlabel("positions shown")
    axes[0][0].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "benchmark_per_target.png"), dpi=130)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--n-pool", type=int, default=400)
    ap.add_argument("--n-heldout", type=int, default=80)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--objective", default="mi", choices=["mi", "pairwise_kl"])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    specs, pool, heldout = build_pools(args.n_pool, args.n_heldout, args.seed, args.workers)
    names = [s.name for s in specs]
    targets = [names.index(n) for n in ("greedy-material", "lookahead-positional", "lookahead-cautious", "noisy-lookahead")]
    targets += [names.index(s.name) for s in OUT_OF_FAMILY]

    res = run_benchmark(pool, heldout, targets, args.seeds, args.steps, args.objective)
    res["pool_fens"] = pool.fens
    res["pool_scores_uniform"] = pool.scores(None, args.objective).tolist()
    with open(os.path.join(args.out, "benchmark.json"), "w") as f:
        json.dump(res, f, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    summary = summarise(res)
    with open(os.path.join(args.out, "benchmark_summary.md"), "w") as f:
        f.write(summary + "\n")
    print(summary)
    plot(res, args.out)
    print("wrote", os.path.join(args.out, "benchmark.png"))


if __name__ == "__main__":
    main()
