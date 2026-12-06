"""Run the overtuning study and write one CSV of evaluations per job.

Random search: the same sequence of configurations (library default first) is
validated under all three resampling schemes, so schemes are compared on
identical candidates. Every configuration is also refit on the full outer
training set and scored on the outer test set.

Bayesian optimisation (GP + expected improvement on log validation log-loss):
one run per scheme, because the configurations it proposes depend on the
validation scores it sees.

Usage:
    python run_study.py                    # full study (about 1 hour on 2 CPU cores)
    python run_study.py --quick            # smoke test (1 seed, 10 evaluations)
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import overtuning as ot


def run_random(task, learner, seed, n_evals):
    Xtr, ytr, Xte, yte = ot.load_task(task, seed)
    res = ot.Resampler(Xtr, ytr, seed)
    rows = []
    for step, cfg in enumerate(ot.random_search_configs(learner, n_evals, seed)):
        test = ot.fit_score(learner, cfg, Xtr, ytr, Xte, yte, seed)
        for scheme in ot.SCHEMES:
            val = res.validate(scheme, learner, cfg, step)
            rows.append(dict(task=task, n_train=len(ytr), learner=learner, seed=seed,
                             optimizer="random", scheme=scheme, step=step,
                             config=ot.cfg_json(cfg),
                             **{f"val_{m}": val[m] for m in ot.METRICS},
                             **{f"test_{m}": test[m] for m in ot.METRICS}))
    return rows


def run_bo(task, learner, seed, n_evals, n_init=10):
    Xtr, ytr, Xte, yte = ot.load_task(task, seed)
    res = ot.Resampler(Xtr, ytr, seed)
    d = len(ot.SPACES[learner])
    rows = []
    for scheme in ot.SCHEMES:
        rng = np.random.default_rng(seed + 7919)
        U = [ot.encode(learner, ot.DEFAULTS[learner])] + [rng.random(d) for _ in range(n_init - 1)]
        cfgs = [dict(ot.DEFAULTS[learner])] + [ot.decode(learner, u) for u in U[1:]]
        y = []
        for step in range(n_evals):
            if step >= n_init:
                u = ot.bo_propose(np.array(U), np.log(np.array(y) + 1e-12), rng)
                U.append(u)
                cfgs.append(ot.decode(learner, u))
            cfg = cfgs[step]
            val = res.validate(scheme, learner, cfg, step)
            test = ot.fit_score(learner, cfg, Xtr, ytr, Xte, yte, seed)
            y.append(val["logloss"])
            rows.append(dict(task=task, n_train=len(ytr), learner=learner, seed=seed,
                             optimizer="bo", scheme=scheme, step=step,
                             config=ot.cfg_json(cfg),
                             **{f"val_{m}": val[m] for m in ot.METRICS},
                             **{f"test_{m}": test[m] for m in ot.METRICS}))
    return rows


def job(task, learner, seed, optimizer, n_evals, out_dir):
    out = Path(out_dir) / f"{optimizer}__{task}__{learner}__s{seed}.csv"
    if out.exists():
        return str(out), 0.0
    t0 = time.time()
    rows = (run_random if optimizer == "random" else run_bo)(task, learner, seed, n_evals)
    pd.DataFrame(rows).to_csv(out, index=False)
    return str(out), time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--n-evals", type=int, default=50)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--bo-seeds", type=int, default=5)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--out", default="results/raw")
    args = ap.parse_args()
    if args.quick:
        args.n_evals, args.seeds, args.bo_seeds, args.out = 12, 1, 1, "results/quick"
    Path(args.out).mkdir(parents=True, exist_ok=True)

    jobs = [(t, l, s, "random") for s in range(args.seeds) for t in ot.TASKS for l in ot.LEARNERS]
    jobs += [(t, l, s, "bo") for s in range(args.bo_seeds) for t in ot.TASKS for l in ot.LEARNERS]
    # put the slow gradient-boosting jobs first so the pool finishes evenly
    jobs.sort(key=lambda j: (j[1] != "hgb", j[3] != "bo"))
    print(f"{len(jobs)} jobs, {args.n_evals} evaluations each", flush=True)
    t0 = time.time()
    done = Parallel(n_jobs=args.jobs, verbose=5)(
        delayed(job)(*j, args.n_evals, args.out) for j in jobs)
    print(f"finished {len(done)} jobs in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
