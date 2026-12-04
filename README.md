# causal-budget

`causal-budget` computes, for linear Gaussian structural equation models with equal error variances, the exact
Kullback-Leibler separation between the data law and the laws under which a causal claim fails: that i is an
ancestor of j (`causal_budget.separation.K_anc`), that the edge between i and j points from i to j (`causal_budget.claims.K_dir`),
both by a dynamic programme over predecessor sets, and that the total effect of i on j is nonzero
(`causal_budget.claims.K_tau`, a feasible projection that gives an upper bound). `causal_budget.sim` adds the sequential
generalized likelihood ratio rule on a doubling grid with exact Wishart increments, the importance samplers used to
estimate small tail probabilities, and the minimum directed edge cut between two vertices.

Each figure and table is reproduced from the repository root (times on one laptop with 8 cores):
`python3 scripts/run_sim.py fig1`, `fig1_shared`, `fig2`, `fig2_shared` and `table1` write the raw draws (about
2 h 15 min in all), then `python3 scripts/analyse.py` writes Figures 1 and 2 and Tables 1 and 2 (a few minutes).
Figure 1(b) and Table S1 use the tail-law runs `python3 scripts/tails_ancestry.py` (about 12 min),
`python3 scripts/tails_claims.py` (about 50 min) and `python3 scripts/tails_exploratory.py` (about 9 min), then
`python3 scripts/table_other_graphs.py`. Table 2 needs the network structures:
`sh scripts/download_bnlearn.sh bnlearn`, `python3 scripts/bench_structures.py bnlearn`, `python3 scripts/bench_cuts.py`
(about 1 min; the files come from the bnlearn repository and are not redistributed). The check of the total-effect
projection against a multi-start optimiser is `python3 scripts/check_keff_f4.py 20 > results/keff_f4_check.txt`
(about 20 min). Outputs go to `raw/`, `results/`, `figures/` and `tables/`. Tests: `python3 -m pytest tests`.

Requirements: Python 3.10 or later with the packages in `requirements.txt`; R for converting the four Gaussian
networks (`scripts/rds2txt.R`). Runs use several processes; set a memory cap of about 8 GB for the longer ones.

In the article, `tables/table1_test.tex` is Table 2 and `tables/table2_benchmark_cuts.tex` is Table 1.
Figure 1 (the running example and the budget law) is `python3 scripts/make_fig_mechanism.py` (seconds; no simulation).
