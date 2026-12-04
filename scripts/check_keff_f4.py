# Usage: python3 scripts/check_keff_f4.py 20  (about 20 minutes; run under a memory cap). Output: redirect to results/keff_f4_check.txt
# K_eff projection (Gauss-Newton inside each order) against multi-start SLSQP on F_4 with the direct edge (d = 6).
import sys, itertools, numpy as np
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from causal_budget.separation import sigma_from, condvars
from causal_budget.claims import K_tau, Ktau_order_slsqp, total_effect, K_anc
d, i, j = 6, 0, 5
edges = [(0, a) for a in range(1, 5)] + [(a, 5) for a in range(1, 5)] + [(0, 5)]
rng = np.random.default_rng(20261204)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 20
M = np.zeros((N, d, d))
for (u, v) in edges:
    M[:, v, u] = rng.normal(size=N)
# place 3/4 of the draws near tau = 0 by solving for the direct weight
near = np.arange(N) < (4 * N) // 5
tau_rest = sum(M[:, 5, a] * M[:, a, 0] for a in range(1, 5))
M[near, 5, 0] = -tau_rest[near] + rng.normal(scale=10 ** rng.uniform(-4, -1, N))[near]
S = sigma_from(M)
Kgn = K_tau(M, i, j, keep=1.0)
cv = condvars(S)
worst = 0.0; rows = []
for n in range(N):
    best = min(K_anc(M[n:n+1], i, j)[0], d / 2 * np.log1p(total_effect(M[n:n+1], i, j)[0] ** 2 * S[n, i, i] / d))
    for p in itertools.permutations(range(d)):
        if p.index(i) > p.index(j):
            continue
        ex, mask = 0.0, 0
        for k in p:
            ex += cv[(k, mask)][n] - 1.0; mask |= 1 << k
        if d / 2 * np.log1p(ex / d) >= best:
            continue  # the constrained value is at least the unconstrained one
        v = Ktau_order_slsqp(S[n], p, i, j, starts=6, rng=np.random.default_rng(n))
        if np.isfinite(v):
            best = min(best, d / 2 * np.log1p(v / d))
    rel = (Kgn[n] - best) / best
    rows.append((Kgn[n], best, rel)); worst = max(worst, rel)
    print(n, 'routine %.6e  slsqp %.6e  rel %.2e' % (Kgn[n], best, rel), flush=True)
rows = np.array(rows)
print('draws', N, 'K range', rows[:, 1].min(), rows[:, 1].max())
print('max relative excess of the routine over SLSQP:', worst, ' min (routine below SLSQP):', rows[:, 2].min())
print('draws with K < 1e-2:', int((rows[:, 1] < 1e-2).sum()), 'max rel excess there:', rows[rows[:, 1] < 1e-2, 2].max() if (rows[:, 1] < 1e-2).any() else None)
