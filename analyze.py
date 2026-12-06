"""Turn the raw evaluations into overtuning statistics, tables and figures.

Usage: python analyze.py [--raw results/raw] [--out results]
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import overtuning as ot

# chart styling: three categorical slots in fixed order, neutral text inks
SCHEME_COLORS = {"holdout": "#257de0", "reshuffled_holdout": "#f47230", "cv5": "#00b894"}
SCHEME_LABELS = {"holdout": "Holdout (fixed 80/20)", "reshuffled_holdout": "Reshuffled holdout",
                 "cv5": "5-fold CV"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
                     "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.titlecolor": TEXT,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
                     "figure.facecolor": "white", "axes.facecolor": "white"})

RUN_KEYS = ["task", "n_train", "learner", "seed", "optimizer", "scheme"]


def direct_labels(ax, x, items, min_gap_frac=0.07):
    """Write series names at the right end of lines, nudged apart so they never overlap.
    items: list of (y_end, text)."""
    lo, hi = ax.get_ylim()
    gap = min_gap_frac * (hi - lo)
    items = sorted(items)
    ys = [y for y, _ in items]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + gap)
    for (y0, text), y in zip(items, ys):
        ax.annotate(text, (x, y0), xytext=(x, y), textcoords="data", va="center", fontsize=9,
                    color=TEXT, annotation_clip=False,
                    arrowprops=None)


def load(raw_dir: str) -> pd.DataFrame:
    files = sorted(glob.glob(f"{raw_dir}/*.csv"))
    if not files:
        raise SystemExit(f"no result files in {raw_dir}")
    return pd.concat((pd.read_csv(f) for f in files), ignore_index=True)


def per_run(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One row per (run, metric) with final-step statistics, plus step-wise curves."""
    rows, curves = [], []
    for key, g in df.sort_values("step").groupby(RUN_KEYS, sort=False):
        for m in ot.METRICS:
            val, test = g[f"val_{m}"].to_numpy(), g[f"test_{m}"].to_numpy()
            inc, test_inc, over = ot.incumbent_trajectory(val, test)
            rows.append(dict(zip(RUN_KEYS, key), metric=m,
                             overtuning=over[-1],
                             rel_overtuning=ot.relative_overtuning(test_inc),
                             test_default=test_inc[0], test_final=test_inc[-1],
                             test_best_incumbent=test_inc.min(),
                             val_final=val[inc[-1]],
                             meta_overfit=test_inc[-1] - val[inc[-1]],
                             n_incumbent_changes=int((np.diff(inc) != 0).sum())))
            curves.append(pd.DataFrame(dict(zip(RUN_KEYS, key)) | {"metric": m,
                          "step": np.arange(len(over)), "overtuning": over}))
    return pd.DataFrame(rows), pd.concat(curves, ignore_index=True)


def summarise(r: pd.DataFrame) -> pd.DataFrame:
    valid = r["rel_overtuning"].notna()
    return pd.Series({
        "runs": len(r),
        "share_any_overtuning": float((r["overtuning"] > 1e-12).mean()),
        "runs_with_gain": int(valid.sum()),
        "median_rel_overtuning": float(r.loc[valid, "rel_overtuning"].median()) if valid.any() else np.nan,
        "share_rel_below_0.1": float((r.loc[valid, "rel_overtuning"] < 0.1).mean()) if valid.any() else np.nan,
        "share_severe_rel_ge_1": float((r.loc[valid, "rel_overtuning"] >= 1).mean()) if valid.any() else np.nan,
        "share_final_worse_than_default": float((r["test_final"] > r["test_default"] + 1e-12).mean()),
        "mean_overtuning": float(r["overtuning"].mean()),
    })


def paired_tests(runs: pd.DataFrame) -> pd.DataFrame:
    """Wilcoxon signed-rank tests between schemes on identical candidates
    (random search, matched on task x learner x seed), Holm-corrected."""
    rs = runs[runs.optimizer == "random"]
    out = []
    for m in ot.METRICS:
        piv_ot = rs[rs.metric == m].pivot_table(index=["task", "learner", "seed"], columns="scheme",
                                               values="overtuning")
        piv_te = rs[rs.metric == m].pivot_table(index=["task", "learner", "seed"], columns="scheme",
                                               values="test_final")
        for a, b in [("holdout", "cv5"), ("holdout", "reshuffled_holdout"), ("reshuffled_holdout", "cv5")]:
            for what, piv in [("overtuning", piv_ot), ("final_test_loss", piv_te)]:
                d = (piv[a] - piv[b]).dropna()
                nz = d[d.abs() > 1e-12]
                p = wilcoxon(nz).pvalue if len(nz) >= 6 else np.nan
                out.append(dict(metric=m, quantity=what, scheme_a=a, scheme_b=b, pairs=len(d),
                                mean_a_minus_b=float(d.mean()), median_a_minus_b=float(d.median()),
                                a_larger=int((d > 1e-12).sum()), b_larger=int((d < -1e-12).sum()),
                                p_wilcoxon=float(p)))
    res = pd.DataFrame(out)
    # Holm-Bonferroni over all tests
    order = res["p_wilcoxon"].fillna(1.0).sort_values().index
    k, adj, running = len(order), {}, 0.0
    for i, idx in enumerate(order):
        running = max(running, min(1.0, (k - i) * res.loc[idx, "p_wilcoxon"]))
        adj[idx] = running
    res["p_holm"] = pd.Series(adj)
    return res


def fig_size_effect(runs, out):
    syn = runs[(runs.optimizer == "random") & runs.task.str.startswith("synth") & (runs.metric == "logloss")]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ns = sorted(syn.n_train.unique())
    ends = []
    for scheme in ot.SCHEMES:
        s = syn[syn.scheme == scheme].groupby("n_train")["overtuning"]
        mean, se = s.mean(), s.std() / np.sqrt(s.count())
        ax.errorbar(ns, mean.loc[ns], yerr=se.loc[ns], color=SCHEME_COLORS[scheme], lw=2,
                    marker="o", ms=7, capsize=3)
        ends.append((mean.loc[ns[-1]], SCHEME_LABELS[scheme]))
    ax.set_xscale("log")
    ax.set_xticks(ns, [str(n) for n in ns])
    ax.minorticks_off()
    ax.set_xlim(ns[0] * 0.85, ns[-1] * 2.6)
    ax.set_ylim(bottom=0)
    direct_labels(ax, ns[-1] * 1.12, ends)
    ax.set_xlabel("Training-set size n")
    ax.set_ylabel("Overtuning after 50 evaluations\n(test log-loss, mean ± s.e.)")
    ax.set_title("Overtuning shrinks with more data and with cross-validation",
                 loc="left", fontsize=11)
    ax.legend([plt.Line2D([], [], color=SCHEME_COLORS[s], lw=2, marker="o") for s in ot.SCHEMES],
              [SCHEME_LABELS[s] for s in ot.SCHEMES], frameon=False, fontsize=8, loc="upper right")
    fig.text(0.01, 0.01, "Random search, 3 learners x 10 seeds per point, synthetic tasks with 20,000-point test sets.",
             fontsize=7.5, color=TEXT2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out / "fig_dataset_size.png", dpi=200)
    plt.close(fig)


def fig_over_time(curves, out):
    c = curves[(curves.optimizer == "random") & (curves.metric == "logloss")]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ends = []
    for scheme in ot.SCHEMES:
        s = c[c.scheme == scheme].groupby("step")["overtuning"].mean()
        ax.plot(s.index + 1, s.values, color=SCHEME_COLORS[scheme], lw=2)
        ends.append((s.values[-1], SCHEME_LABELS[scheme]))
    ax.set_xlim(1, c.step.max() + 1 + 16)
    ax.set_ylim(bottom=0)
    direct_labels(ax, c.step.max() + 2.5, ends)
    ax.set_xlabel("Number of configurations evaluated")
    ax.set_ylabel("Mean overtuning (test log-loss)")
    ax.set_title("Longer tuning, more overtuning", loc="left", fontsize=11)
    ax.legend([plt.Line2D([], [], color=SCHEME_COLORS[s], lw=2) for s in ot.SCHEMES],
              [SCHEME_LABELS[s] for s in ot.SCHEMES], frameon=False, fontsize=8, loc="upper left")
    fig.text(0.01, 0.01, "Random search, all 5 tasks x 3 learners x 10 seeds.", fontsize=7.5, color=TEXT2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out / "fig_over_time.png", dpi=200)
    plt.close(fig)


def fig_example(df, runs, out):
    """Validation vs test loss of the incumbent for the run with the largest overtuning."""
    r = runs[(runs.optimizer == "random") & (runs.metric == "logloss")]
    worst = r.loc[r.overtuning.idxmax()]
    g = df[(df[RUN_KEYS[:-1]] == worst[RUN_KEYS[:-1]].values).all(axis=1) & (df.scheme == worst.scheme)]
    g = g.sort_values("step")
    inc, test_inc, _ = ot.incumbent_trajectory(g.val_logloss.to_numpy(), g.test_logloss.to_numpy())
    steps = np.arange(1, len(inc) + 1)
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.step(steps, g.val_logloss.to_numpy()[inc], where="post", color="#257de0", lw=2)
    ax.step(steps, test_inc, where="post", color="#f47230", lw=2)
    final_cfg = json.loads(g.config.to_numpy()[inc[-1]])
    ax.set_xlabel("Number of configurations evaluated")
    ax.set_ylabel("Log-loss of the incumbent")
    ax.set_title(f"Worst case: {worst.task}, {worst.learner}, {SCHEME_LABELS[worst.scheme].lower()}, seed {worst.seed}",
                 loc="left", fontsize=10)
    ax.legend([plt.Line2D([], [], color=c, lw=2) for c in ("#257de0", "#f47230")],
              ["Validation loss (what tuning sees)", "Test loss (what it gets)"],
              frameon=False, fontsize=8, loc="center right")
    fig.text(0.01, 0.01, f"Final incumbent: {json.dumps(final_cfg)}; validation loss "
             f"{g.val_logloss.to_numpy()[inc[-1]]:.3f}, test loss {test_inc[-1]:.3f}.",
             fontsize=7.5, color=TEXT2)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out / "fig_worst_case.png", dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="results/raw")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    df = load(args.raw)
    runs, curves = per_run(df)
    runs.to_csv(out / "runs.csv", index=False)

    # Bayesian optimisation was steered by validation log-loss only, so its runs
    # are summarised for that loss only.
    keep = (runs.optimizer == "random") | (runs.metric == "logloss")
    overall = runs[keep].groupby(["optimizer", "metric"]).apply(summarise, include_groups=False).reset_index()
    by_scheme = runs[runs.optimizer == "random"].groupby(["metric", "scheme"]).apply(
        summarise, include_groups=False).reset_index()
    by_task = runs[(runs.optimizer == "random") & (runs.metric == "logloss")].groupby(
        ["task", "n_train", "scheme"]).apply(summarise, include_groups=False).reset_index()
    by_learner = runs[(runs.optimizer == "random") & (runs.metric == "logloss")].groupby(
        ["learner"]).apply(summarise, include_groups=False).reset_index()
    bo_vs_rs = runs[(runs.seed < runs[runs.optimizer == "bo"].seed.max() + 1) & (runs.metric == "logloss")]
    bo_vs_rs = bo_vs_rs.groupby(["optimizer", "scheme"]).apply(summarise, include_groups=False).reset_index()
    tests = paired_tests(runs)

    for name, t in [("summary_overall", overall), ("summary_by_scheme", by_scheme),
                    ("summary_by_task", by_task), ("summary_by_learner", by_learner),
                    ("summary_bo_vs_random", bo_vs_rs), ("paired_tests", tests)]:
        t.to_csv(out / f"{name}.csv", index=False)

    fig_size_effect(runs, out)
    fig_over_time(curves, out)
    fig_example(df, runs, out)

    headline = {
        "n_evaluations_per_run": int(df.step.max() + 1),
        "n_runs_random": int(len(runs[(runs.optimizer == "random") & (runs.metric == "logloss")])),
        "n_runs_bo": int(len(runs[(runs.optimizer == "bo") & (runs.metric == "logloss")])),
        "overall": overall.round(4).to_dict(orient="records"),
    }
    (out / "headline.json").write_text(json.dumps(headline, indent=2))
    pd.set_option("display.width", 200, "display.max_columns", 20)
    print(overall.round(3).to_string(index=False))
    print()
    print(by_scheme.round(3).to_string(index=False))
    print()
    print(by_learner.round(3).to_string(index=False))
    print()
    print(bo_vs_rs.round(3).to_string(index=False))
    print()
    print(tests.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
