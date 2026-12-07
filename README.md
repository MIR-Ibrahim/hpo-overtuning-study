# When does hyperparameter tuning overfit?

A small benchmark study of **overtuning**: tuning keeps lowering the validation loss, but the configuration it ends up with generalises *worse* than one it had already found. The study asks how often this happens, and how strongly it depends on dataset size, the resampling scheme used for validation, the learner and the optimiser.

**Status:** version 1 complete (December 2026); possible extensions are listed under *Limitations and next steps*. Muhammad Ibrahim.

## Why this question

Schneider, Bischl and Feurer (AutoML 2025, best paper award) gave overtuning a formal definition and showed on large existing benchmarks that it is usually mild but sometimes severe, and most common on small data and with holdout validation. Nagler, Schneider, Bischl and Feurer (NeurIPS 2024) showed that drawing a fresh train/validation split for every configuration ("reshuffling") can make cheap holdout validation generalise about as well as cross-validation.

This project re-tests those claims in a controlled setting I built from scratch: identical candidate configurations under three resampling schemes, synthetic tasks with very large test sets so the "true" generalisation error is known precisely, and paired significance tests. It builds on my MS courses in Optimization Methods for Data Science & ML (Spring 2026; my course presentation was on Gaussian-process optimisation, which is the Bayesian optimiser used here) and Advanced Machine Learning (bias-variance and model selection), and on the evaluation habits from my DTW-AkNN course project (Wilcoxon signed-rank tests with Holm correction).

## Setup

| | |
|---|---|
| Tasks | `breast_cancer` (569 rows) and `digits` 0-4 vs 5-9 (1,797 rows), each with a fresh stratified 70/30 outer split per seed; synthetic `make_classification` tasks with n = 500, 1,000 and 2,000 training rows, 20 features, 10% label noise and an independent 20,000-row test set |
| Learners and search spaces | histogram gradient boosting (6 hyperparameters), k-nearest neighbours (k, weighting, distance), elastic-net logistic regression (C, l1 ratio) |
| Resampling for validation | fixed holdout (80/20), reshuffled holdout (new 80/20 split per configuration), 5-fold cross-validation |
| Optimisers | random search (the library default is always evaluated first); Gaussian-process Bayesian optimisation with expected improvement (10 initial points, then 40 proposals) |
| Budget | 50 configurations per run; 10 seeds for random search, 5 for Bayesian optimisation |
| Losses tracked | log-loss, classification error, 1 − ROC AUC (each run gives one incumbent trajectory per loss) |
| Test loss of a configuration | refit on the whole outer training set, scored on the outer test set |

Random search validates the **same** sequence of configurations under all three schemes, so differences between schemes are not caused by different candidates.

**Definitions** (from Schneider et al., 2025). The incumbent after *t* evaluations is the configuration with the lowest validation loss so far. *Overtuning* at step *t* is the incumbent's test loss minus the lowest test loss of any earlier incumbent. *Relative overtuning* divides that by the test improvement over the first incumbent (here the library default); it is only computed when that improvement exceeds 0.001. Relative overtuning ≥ 1 ("severe") means tuning ended up no better than the default.

## Results

675 tuning runs: 450 with random search (5 tasks × 3 learners × 10 seeds × 3 schemes) and 225 with Bayesian optimisation (5 seeds), 50 configurations each (33,750 configuration evaluations in total). Unless stated otherwise, numbers are for random search tuned on log-loss.

### How common is overtuning?

| | Runs with any overtuning | Relative overtuning < 0.1 | Severe (relative ≥ 1) | Final choice worse than the default |
|---|---|---|---|---|
| Tuned on log-loss | 58% | 67% | 8.7% | 25% |
| Tuned on classification error | 46% | 64% | 15% | 28% |
| Tuned on 1 − AUC | 56% | 60% | 15% | 31% |

Overtuning is common but usually mild, and occasionally severe, which is the same picture as Schneider et al. (2025): about 70% of their runs had relative overtuning below 0.1 and about 10% were severe. A quarter of the tuned models here ended up generalising *worse than the untuned library default*.

### Resampling matters most

| Resampling (log-loss) | Any overtuning | Mean overtuning | Severe | Worse than default |
|---|---|---|---|---|
| 5-fold CV | 43% | 0.006 | 1.6% | 11% |
| Fixed holdout | 61% | 0.034 | 8.7% | 25% |
| Reshuffled holdout | 71% | 0.083 | 17.9% | 37% |

![Overtuning by training-set size](results/fig_dataset_size.png)

![Overtuning grows with the tuning budget](results/fig_over_time.png)

- **Cross-validation clearly beats holdout.** On identical candidates, holdout led to a worse final test loss than 5-fold CV in 95 of 150 paired comparisons (CV worse in 30; Wilcoxon signed-rank, Holm-corrected p < 0.001).
- **More data, less overtuning.** On the synthetic tasks, mean overtuning with holdout fell from 0.050 (n = 500) to 0.030 (n = 1,000) to 0.011 (n = 2,000); with CV it stayed below 0.01 throughout.
- **Longer tuning, more overtuning:** with holdout, most of the overtuning appears within the first 10–20 configurations and then levels off.

### A result that differs from the literature: reshuffling made things worse here

Nagler et al. (NeurIPS 2024) found that drawing a fresh train/validation split for each configuration often *improves* generalisation. In this setup it did the opposite for log-loss: reshuffled holdout overtuned more than fixed holdout and its final choices were worse in 99 of 150 paired comparisons (better in 43; Holm-corrected p < 0.001). The pattern holds for all three learners and is strongest for k-nearest neighbours.

![Worst case](results/fig_worst_case.png)

A likely reason is a *winner's curse* under independent split noise. When every configuration gets its own split, the search rewards high-variance configurations that happened to get a lucky split. A 1-nearest-neighbour model can score a perfect validation log-loss on one split and be badly overconfident everywhere else (the worst case above: validation 0.000, test 1.475). With reshuffling, kNN ended with k ≤ 3 in 32% of runs, compared with 18% for fixed holdout and 0% for CV. For classification error and AUC, which cannot explode the way log-loss can, the difference between fixed and reshuffled holdout was small and not significant after Holm correction. Testing this explanation directly (with bounded losses, more learners and the paper's own benchmark data) is the next step.

### Learners and optimisers

- **k-nearest neighbours overtuned most** (any overtuning in 71% of runs, mean 0.108), gradient boosting least often (48%, mean 0.011). Elastic-net logistic regression rarely improved much over its default, so its few losses look large in relative terms (39% of runs ended worse than the default).
- **Bayesian optimisation overtuned more often but less badly than random search** (same seeds, log-loss): any overtuning in 77–87% of runs vs 40–75%, but mean overtuning 0.028 vs 0.039 with holdout and 0.039 vs 0.098 with reshuffled holdout (similar with CV). This matches the paper's finding for HEBO and SMAC3.

## Reproduce

```bash
pip install numpy scipy scikit-learn pandas matplotlib joblib
python test_overtuning.py        # unit checks of the trajectory metrics
python run_study.py --quick      # 1-minute smoke test
python run_study.py              # full study, about 1 hour on 2 CPU cores
python analyze.py                # tables and figures in results/
```

Files: `overtuning.py` (search spaces, resampling, optimisers, metrics), `run_study.py`, `analyze.py`, `test_overtuning.py`; raw per-evaluation logs are in `results/raw/`.

## Limitations and next steps

- Five tasks, two of them real. Next: the OpenML-CC18 suite and the published reshuffling and YAHPO Gym benchmark data, to compare with the paper's numbers directly.
- Only random search and one simple Bayesian optimiser; next: SMAC3 or HEBO, and multi-fidelity (Hyperband).
- Test loss uses a refit on the full training set; ensembling the fold models instead is a common alternative worth comparing.
- Model the odds and size of overtuning with a mixed-effects model (dataset as random effect), as the paper does, instead of only descriptive tables and paired tests.

## References

- L. Schneider, B. Bischl, M. Feurer. Overtuning in Hyperparameter Optimization. *AutoML 2025*, PMLR 293. [arXiv:2506.19540](https://arxiv.org/abs/2506.19540)
- T. Nagler, L. Schneider, B. Bischl, M. Feurer. Reshuffling Resampling Splits Can Improve Generalization of Hyperparameter Optimization. *NeurIPS 2024*. [arXiv:2405.15393](https://arxiv.org/abs/2405.15393)
