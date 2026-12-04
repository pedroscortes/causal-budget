"""Simulations behind Figures 1 and 2 and Table 1.

  python3 scripts/run_sim.py fig1     separations of three claims on F_4 + edge, same weight draws
  python3 scripts/run_sim.py fig2     stopping-time tails of the grid rule on F_2, F_4, F_5, F_8
  python3 scripts/run_sim.py table1   false stops, mean stopping time against the bounds, quantile budgets
  python3 scripts/run_sim.py fig1_shared, fig2_shared   the same with the shared-scale cut sampler (used for the plotted rows)

Run under: systemd-run --user --scope -p MemoryMax=8G python3 scripts/run_sim.py <part>
CAUSAL_BUDGET_QUICK=1 runs a short timing run (small sizes, separate seeds) and prints wall times only.
Writes raw/<part>.npz (fig1, fig2) or results/table1_raw.json. Analysis and figures: analyse.py.
"""
import os
import sys
import json
import time
import numpy as np
from multiprocessing import Pool

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from causal_budget.sim import (fan, build, sigma_from, K_anc, project_anc, run_grid_rule, draw_is,  # noqa: E402
                     grid_times, beta_grid, ALPHA)
from causal_budget.claims import K_dir, K_tau  # noqa: E402

PILOT = os.environ.get('CAUSAL_BUDGET_QUICK') == '1'
WORKERS = int(os.environ.get('CAUSAL_BUDGET_WORKERS', 16))
OUT = os.path.join(HERE, 'results')
RAW = os.path.join(HERE, 'raw')        # large per-draw outputs, regenerable from the seeds; not committed
SEED0 = 90_000 if PILOT else 0          # quick-run seeds are disjoint from the main seeds

# ---------------------------------------------------------------- Figure 1(a)
FIG1_N = 2_000_000
FIG1_PART = 20_000
FIG1_N_SHARED = 1_000_000               # shared-scale sampler


def fig1_job(args):
    n, seed, groups = args
    d, i, j, E = fan(4, direct=True)
    rng = np.random.default_rng(seed)
    w, lw = draw_is(rng, n, d, i, j, E, groups)
    M = build(E, d, w)
    with np.errstate(all='ignore'):
        Ka = K_anc(M, i, j)
        Kd = K_dir(M, i, j)
        Kt = K_tau(M, i, j, keep=1e-4)
    keep = (Ka < 1e-4) | (Kd < 1e-4) | ~np.isfinite(Kt) | (Kt < 1e-4)
    return n, Ka[keep], Kd[keep], Kt[keep], lw[keep]


def fig1(shared=False):
    N = 20_000 if PILOT else (FIG1_N_SHARED if shared else FIG1_N)
    part = 2_000 if PILOT else FIG1_PART
    groups = ['cuts_shared' if shared else 'cuts', 'edge', 'hyper']
    seed = SEED0 + (75_000 if shared else 70_000)
    jobs = [(min(part, N - s), seed + s // part, groups) for s in range(0, N, part)]
    with Pool(WORKERS) as pool:
        parts = pool.map(fig1_job, jobs)
    Ka, Kd, Kt, lw = (np.concatenate([p[q] for p in parts]) for q in range(1, 5))
    return dict(N=np.array(N), K_anc=Ka, K_dir=Kd, K_tau=np.nan_to_num(Kt, nan=-1.0), logw=lw)


# ---------------------------------------------------------------- Figure 2
FANS2 = (2, 4, 5, 8)
FIG2_N = {2: 1_000_000, 4: 1_000_000, 5: 1_000_000, 8: 500_000}
FIG2_PART = {2: 20_000, 4: 20_000, 5: 10_000, 8: 2_000}
FANS2_SHARED = (5, 8)                   # shared-scale sampler
FIG2_N_SHARED = {5: 500_000, 8: 500_000}
EPS_LO, EPS_HI = 1e-8, 1e-4          # fit set: grid times with EPS_LO <= beta_r / t_r <= EPS_HI


def fit_set(d, Rmax=60):
    t = grid_times(d, Rmax)
    b = beta_grid(d, Rmax)
    r = np.flatnonzero((b / t >= EPS_LO) & (b / t <= EPS_HI))
    return r


def fig2_job(args):
    k, n, seed, groups = args
    d, i, j, E = fan(k)
    R = int(fit_set(d).max())
    rng = np.random.default_rng(seed)
    w, lw = draw_is(rng, n, d, i, j, E, groups)
    S = sigma_from(build(E, d, w))
    tau, nnan = run_grid_rule(rng, S, i, j, R, chunk=2000 if d >= 9 else 4000)
    return k, n, tau, lw, nnan


def fig2(shared=False):
    jobs = []
    for k in (FANS2_SHARED if shared else FANS2):
        N = (4_000 if k == 8 else 10_000) if PILOT else (FIG2_N_SHARED[k] if shared else FIG2_N[k])
        part = (FIG2_PART[k] // 5) if PILOT else FIG2_PART[k]
        seed = SEED0 + (76_000 if shared else 71_000) + 1000 * k
        groups = ['cuts_shared' if shared else 'cuts']
        jobs += [(k, min(part, N - s), seed + s // part, groups) for s in range(0, N, part)]
    jobs.sort(key=lambda x: -x[0])          # longest first
    t0 = time.time()
    res = {}
    with Pool(WORKERS) as pool:
        for k, n, tau, lw, nnan in pool.imap_unordered(fig2_job, jobs):
            e = res.setdefault(k, [0, [], [], 0])
            e[0] += n; e[1].append(tau); e[2].append(lw); e[3] += nnan
            if PILOT:
                print(f'  fan {k}: part done at {time.time() - t0:.0f}s', flush=True)
    out = {}
    for k, (N, tau, lw, nnan) in res.items():
        out[f'N_{k}'] = np.array(N)
        out[f'nan_{k}'] = np.array(nnan)
        out[f'tau_{k}'] = np.concatenate(tau)
        out[f'logw_{k}'] = np.concatenate(lw)
    return out


# ---------------------------------------------------------------- Table 1
FANS1 = (1, 2, 4, 5, 8)
N0, R0 = 2_000, 24                       # false stops: weight draws, last grid index
K_TARGETS = (1e-2, 1e-4, 1e-6)
NW_K, REPS_K, R_K = 10, 200, 44          # mean stopping time: weights per target, replicates, cap
NQ, REPS_Q, R_Q = 4_000, 10, 41          # quantile budgets: weights, replicates, cap


def rescale_to(w, E, d, i, j, target):
    """Multiply the weights of the edges leaving i (a minimum cut of every fan) by lambda, with
    lambda found by bisection on log lambda so that K_anc = target. None if no bracket."""
    out_i = [n for n, (a, b) in enumerate(E) if a == i]

    def logK(loglam):
        v = w.copy(); v[out_i] *= np.exp(loglam)
        return np.log(max(K_anc(build(E, d, v[None]), i, j)[0], 1e-300)) - np.log(target)
    lo, hi = -25.0, 5.0
    if not (logK(lo) < 0 < logK(hi)):
        return None
    for _ in range(80):
        mid = (lo + hi) / 2
        if logK(mid) < 0:
            lo = mid
        else:
            hi = mid
    v = w.copy(); v[out_i] *= np.exp((lo + hi) / 2)
    return v


def table1_false(k):
    d, i, j, E = fan(k)
    rng = np.random.default_rng(SEED0 + 72_000 + k)
    n0 = 200 if PILOT else N0
    w = rng.standard_normal((n0, len(E)))
    Q, _ = project_anc(sigma_from(build(E, d, w)), i, j)
    tau, nnan = run_grid_rule(rng, Q, i, j, R0, chunk=2000)
    return dict(k=k, n=n0, T=float(grid_times(d, R0)[-1]), stops=int(np.isfinite(tau).sum()), nan=nnan,
                stop_times=tau[np.isfinite(tau)].tolist())


def table1_mean(args):
    k, ti = args
    d, i, j, E = fan(k)
    target = K_TARGETS[ti]
    rng = np.random.default_rng(SEED0 + 73_000 + 100 * k + ti)
    nw = 2 if PILOT else NW_K
    reps = 20 if PILOT else REPS_K
    rows, skipped = [], 0
    while len(rows) < nw:
        v = rescale_to(rng.standard_normal(len(E)), E, d, i, j, target)
        if v is None:
            skipped += 1
            continue
        S = sigma_from(build(E, d, v[None]))
        K = float(K_anc(build(E, d, v[None]), i, j)[0])
        tau, nnan = run_grid_rule(rng, np.repeat(S, reps, 0), i, j, R_K, chunk=2000)
        rows.append(dict(K=K, mean_tau=float(np.mean(tau)), censored=int((~np.isfinite(tau)).sum()),
                         reps=reps, nan=nnan))
    return dict(k=k, target=target, rows=rows, skipped=skipped)


def table1_quant(k):
    d, i, j, E = fan(k)
    rng = np.random.default_rng(SEED0 + 74_000 + k)
    nq = 400 if PILOT else NQ
    reps = REPS_Q
    w = rng.standard_normal((nq, len(E)))
    M = build(E, d, w)
    K = K_anc(M, i, j)
    S = np.repeat(sigma_from(M), reps, 0)
    tau, nnan = run_grid_rule(rng, S, i, j, R_Q, chunk=2000)
    tau = tau.reshape(nq, reps)
    return dict(k=k, n=nq, reps=reps, T=float(grid_times(d, R_Q)[-1]), K=K.tolist(),
                mean_tau=tau.mean(1).tolist(), censored=int((~np.isfinite(tau)).sum()), nan=nnan)


def t1_dispatch(job):
    kind, arg = job
    if kind == 'false':
        return kind, table1_false(arg)
    if kind == 'mean':
        return kind, table1_mean(arg)
    return kind, table1_quant(arg)


def table1():
    jobs = ([('false', k) for k in FANS1] + [('mean', (k, ti)) for k in FANS1 for ti in range(3)]
            + [('quant', k) for k in FANS1])
    out = dict(false=[], mean=[], quant=[])
    t0 = time.time()
    with Pool(WORKERS) as pool:
        for kind, r in pool.imap_unordered(t1_dispatch, jobs):
            out[kind].append(r)
            if PILOT:
                print(f'  {kind} k={r["k"]}: done at {time.time() - t0:.0f}s', flush=True)
    return out


# ---------------------------------------------------------------- main
def main():
    part = sys.argv[1]
    t0 = time.time()
    res = dict(fig1=fig1, fig2=fig2, table1=table1, fig1_shared=lambda: fig1(True),
               fig2_shared=lambda: fig2(True))[part]()
    print(f'{part}: {"quick " if PILOT else ""}wall time {time.time() - t0:.0f}s', flush=True)
    if PILOT:
        return
    secs = time.time() - t0
    if part == 'table1':
        os.makedirs(OUT, exist_ok=True)
        with open(os.path.join(OUT, 'table1_raw.json'), 'w') as f:
            json.dump(dict(seconds=secs, alpha=ALPHA, data=res), f)
    else:
        os.makedirs(RAW, exist_ok=True)
        np.savez_compressed(os.path.join(RAW, f'{part}.npz'), seconds=np.array(secs), **res)


if __name__ == '__main__':
    main()
