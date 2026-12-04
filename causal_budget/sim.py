"""Shared code for the simulations.

Uses the exact separations of causal_budget.separation (K_anc, condvars, minimum cuts) and
causal_budget.claims (K_dir, K_tau). Adds:
  - K_anc_S: the ancestry separation of an arbitrary covariance S (no det S = 1 normalisation),
    the statistic of the GLR rule, with an optional argmin order;
  - project_anc: the KL projection of N(0, Sigma) onto H_anc (a law on the boundary of H_anc);
  - run_grid_rule: the dyadic-grid GLR rule, with exact Wishart increments;
  - the cut-mixture importance sampler (p/q <= 5) of the tail-law runs.
"""
import os
import sys
import itertools
import numpy as np
from scipy.special import multigammaln

from .separation import (sigma_from, condvars, K_anc, min_cut, minimum_cuts,  # noqa: E402
                      GAMMA, LOG2PI, _logg)

ALPHA = 0.05
KAPPA0 = 1 / (16 * np.e)


# ---------------------------------------------------------------- graphs
def fan(k, direct=False):
    """F_k: i = 0, middle vertices 1..k, j = k + 1; paths 0 -> a -> k+1; optional edge 0 -> k+1."""
    j = k + 1
    edges = [(0, a) for a in range(1, k + 1)] + [(a, j) for a in range(1, k + 1)]
    if direct:
        edges.append((0, j))
    return k + 2, 0, j, edges


def build(edges, d, w):
    M = np.zeros((w.shape[0], d, d))
    for n, (a, b) in enumerate(edges):
        M[:, b, a] = w[:, n]
    return M


# ---------------------------------------------------------------- constants of the rule
def log_M(d):
    """log M_d = sup_{t >= 2d} log M_t ; the supremum is attained at t = 2d."""
    ts = np.unique(np.concatenate([np.arange(2 * d, 4000), np.logspace(np.log10(4000), 12, 4000)]))
    v = ts * d / 4 * (np.log(ts) - 1) + multigammaln(ts / 4, d) - multigammaln(ts / 2, d)
    return float(v.max())


def grid_times(d, R):
    return 2 * d * 2.0 ** np.arange(R + 1)


def beta_grid(d, R, alpha=ALPHA):
    r = np.arange(R + 1)
    return 2 * (log_M(d) + np.log((r + 1) * (r + 2) / alpha))


def kl_bern(alpha=ALPHA):
    return (1 - 2 * alpha) * np.log((1 - alpha) / alpha)


def bound_grid(K, d, alpha=ALPHA):
    """Explicit upper bound on E[tau] from the proof of the doubling-grid bound (K <= kappa_0)."""
    e = np.e
    lM = log_M(d)
    return (18 * e * d ** 2 + 32 * e ** 2 * (lM + np.log(1 / alpha)) + 72 * e ** 3 * d ** 2
            + 64 * e ** 2 * (2.2 + np.log(np.log(1 / K))) + 144 * e ** 3 * d) / K


# ---------------------------------------------------------------- the statistic
def K_anc_S(S, i, j, return_order=False):
    """Separation of N(0, S) from H_anc (equal variances, common variance free), any S > 0.

    K(S) = (d/2) log(min_{p: j before i} sum_k r_k(p)/d) - (1/2) log det S. S is first scaled to
    det 1 (K is scale invariant), then the dynamic programme of separation.K_anc runs on it."""
    N, d, _ = S.shape
    sgn, ld = np.linalg.slogdet(S)
    S1 = S * np.exp(-ld / d)[:, None, None]
    cv = condvars(S1)
    full = (1 << d) - 1
    f = {0: np.zeros(N)}
    arg = {} if return_order else None
    for size in range(d):
        layer = [m for m in f if bin(m).count('1') == size]
        for Sm in layer:
            for k in range(d):
                if Sm >> k & 1 or (k == i and not (Sm >> j & 1)):
                    continue
                val = f[Sm] + (cv[(k, Sm)] - 1.0)
                T = Sm | (1 << k)
                if T not in f:
                    f[T] = val
                    if return_order:
                        arg[T] = np.full(N, k, np.int16)
                else:
                    better = val < f[T]
                    f[T] = np.where(better, val, f[T])
                    if return_order:
                        arg[T] = np.where(better, k, arg[T])
        for m in layer:
            if size > 0:
                del f[m]
    K = d / 2 * np.log1p(f[full] / d)
    if not return_order:
        return K
    orders = np.empty((N, d), int)
    mask = np.full(N, full)
    for pos in range(d - 1, -1, -1):
        k = np.array([arg[m][n] for n, m in enumerate(mask)])
        orders[:, pos] = k
        mask = mask & ~(1 << k)
    return K, orders


def project_anc(Sigma, i, j):
    """KL projection of N(0, Sigma) onto H_anc: s L_p L_p^T with p the argmin order, L_p from the
    population regressions in order p and s the mean residual variance. Returns (Q, K)."""
    K, orders = K_anc_S(Sigma, i, j, return_order=True)
    N, d, _ = Sigma.shape
    Q = np.empty_like(Sigma)
    for n in range(N):
        p = orders[n]
        Sp = Sigma[n][np.ix_(p, p)]
        B = np.zeros((d, d)); r = np.empty(d)
        r[0] = Sp[0, 0]
        for k in range(1, d):
            b = np.linalg.solve(Sp[:k, :k], Sp[:k, k])
            B[k, :k] = b
            r[k] = Sp[k, k] - b @ Sp[:k, k]
        Lp = np.linalg.inv(np.eye(d) - B)
        Qp = r.mean() * Lp @ Lp.T
        inv = np.argsort(p)
        Q[n] = Qp[np.ix_(inv, inv)]
    return Q, K


# ---------------------------------------------------------------- exact Wishart increments
def wishart(rng, chol, df):
    """W ~ Wishart_d(df, Sigma) for each row, Sigma = chol chol^T (Bartlett decomposition)."""
    N, d, _ = chol.shape
    A = np.zeros((N, d, d))
    for a in range(d):
        A[:, a, a] = np.sqrt(rng.chisquare(df - a, N))
        A[:, a, :a] = rng.standard_normal((N, a))
    LA = chol @ A
    return LA @ np.transpose(LA, (0, 2, 1))


def run_grid_rule(rng, Sigma, i, j, R, alpha=ALPHA, chunk=4000):
    """Dyadic-grid GLR rule for 'i is an ancestor of j' evaluate at t_r = 2d 2^r,
    stop at the first r with t_r K(Sigma-hat_{t_r}) >= beta_r. Returns tau (np.inf if not stopped
    by t_R) and the number of evaluations whose statistic was not finite (counted as no stop).
    Sigma-hat_t = W_t / t with W_t a sum of independent Wishart increments."""
    N, d, _ = Sigma.shape
    t = grid_times(d, R)
    beta = beta_grid(d, R, alpha)
    tau = np.full(N, np.inf)
    nnan = 0
    chol = np.linalg.cholesky(Sigma)
    W = wishart(rng, chol, t[0])
    active = np.arange(N)
    for r in range(R + 1):
        if r > 0:
            W[active] += wishart(rng, chol[active], t[r] - t[r - 1])
        stat = np.empty(active.size)
        for s in range(0, active.size, chunk):
            idx = active[s:s + chunk]
            with np.errstate(all='ignore'):
                stat[s:s + chunk] = t[r] * K_anc_S(W[idx] / t[r], i, j)
        nnan += int(np.isnan(stat).sum())
        stop = stat >= beta[r]
        tau[active[stop]] = t[r]
        active = active[~stop]
        if active.size == 0:
            break
    return tau, nnan


# ---------------------------------------------------------------- importance sampling
TAUS_C = np.logspace(-5.5, -1, 10)    # scale mixture on cut edges
TAUS_H = np.logspace(-7, -1, 13)      # offset from the hypersurface tau = 0
TAUS_S = np.logspace(-5.5, -1, 19)    # one scale shared by all edges of a cut


def logmix_shared(x, taus):
    """log of the mean over taus of prod_e N(x_e; 0, tau^2), x of shape (n, c)."""
    a = (-0.5 * (x[..., None] / taus) ** 2 - np.log(taus) - 0.5 * LOG2PI).sum(-2)
    mx = a.max(-1)
    return mx + np.log(np.exp(a - mx[..., None]).mean(-1))


def logmix(x, taus):
    a = -0.5 * (x[..., None] / taus) ** 2 - np.log(taus) - 0.5 * LOG2PI
    mx = a.max(-1)
    return mx + np.log(np.exp(a - mx[..., None]).mean(-1))


def path_edges(edges, i, j):
    def reach(src, es):
        seen = {src}; st = [src]
        while st:
            a = st.pop()
            for (x, y) in es:
                if x == a and y not in seen:
                    seen.add(y); st.append(y)
        return seen
    fwd = reach(i, edges)
    rev = reach(j, [(b, a) for (a, b) in edges])
    return [n for n, e in enumerate(edges) if e[0] in fwd and e[1] in rev]


def hyper_ab(edges, d, i, j, w, e):
    """tau(w) = a w_e + b with a, b functions of the other weights (edge e = u -> v)."""
    w0 = w.copy(); w0[:, e] = 0.0
    L0 = np.linalg.inv(np.eye(d)[None] - build(edges, d, w0))
    u, v = edges[e]
    return L0[:, u, i] * L0[:, j, v], L0[:, j, i]


def draw_is(rng, n, d, i, j, edges, groups):
    """q = 0.2 p + 0.2 g^m + 0.6 sum over groups (equal shares) of the mean over the group's
    components; p = N(0,1)^m, g = density (GAMMA/2)|w|^(GAMMA-1) on [-1,1]. Groups:
    'cuts' (one component per minimum i-j cut: N(0, tau^2) mixture on its edges, p elsewhere),
    'cuts_shared' (as 'cuts', with one scale for all edges of the cut drawn from TAUS_S),
    'edge' (the singleton {i -> j}), 'hyper' (one component per edge e on an i-j path:
    w_e = -b/a + offset). Returns w (n, m) and log p/q (<= log 5)."""
    m = len(edges)
    eidx = {e: k for k, e in enumerate(edges)}
    comps = []
    for g in groups:
        if g == 'cuts':
            cs = [('cut', [eidx[e] for e in C]) for C in minimum_cuts(edges, d, i, j)]
        elif g == 'cuts_shared':
            cs = [('shared', [eidx[e] for e in C]) for C in minimum_cuts(edges, d, i, j)]
        elif g == 'edge':
            cs = [('cut', [eidx[(i, j)]])]
        elif g == 'hyper':
            cs = [('hyp', e) for e in path_edges(edges, i, j)]
        comps.append(cs)
    probs = [0.2, 0.2]
    flat = []
    for cs in comps:
        for c in cs:
            flat.append(c); probs.append(0.6 / len(groups) / len(cs))
    probs = np.array(probs)
    comp = rng.choice(len(probs), size=n, p=probs)
    w = rng.standard_normal((n, m))
    sel = comp == 1
    u = rng.random((sel.sum(), m)); sg = np.where(rng.random((sel.sum(), m)) < .5, -1., 1.)
    w[sel] = sg * u ** (1 / GAMMA)
    for c, (kind, C) in enumerate(flat):
        s = np.flatnonzero(comp == c + 2)
        if s.size == 0:
            continue
        if kind == 'cut':
            tau = TAUS_C[rng.integers(0, TAUS_C.size, (s.size, len(C)))]
            w[np.ix_(s, C)] = tau * rng.standard_normal((s.size, len(C)))
        elif kind == 'shared':
            tau = TAUS_S[rng.integers(0, TAUS_S.size, (s.size, 1))]
            w[np.ix_(s, C)] = tau * rng.standard_normal((s.size, len(C)))
        else:
            a, b = hyper_ab(edges, d, i, j, w[s], C)
            off = TAUS_H[rng.integers(0, TAUS_H.size, s.size)] * rng.standard_normal(s.size)
            with np.errstate(divide='ignore', invalid='ignore'):
                w[s, C] = np.where(np.abs(a) > 0, -b / a, 0.0) + off
    lp = -0.5 * w ** 2 - 0.5 * LOG2PI
    terms = [np.full(n, np.log(0.2)), np.log(0.2) + (_logg(w) - lp).sum(1)]
    lh = logmix(w, TAUS_C) - lp
    for c, (kind, C) in enumerate(flat):
        lpr = np.log(probs[c + 2])
        if kind == 'cut':
            terms.append(lpr + lh[:, C].sum(1))
        elif kind == 'shared':
            terms.append(lpr + logmix_shared(w[:, C], TAUS_S) - lp[:, C].sum(1))
        else:
            a, b = hyper_ab(edges, d, i, j, w, C)
            with np.errstate(divide='ignore', invalid='ignore'):
                off = np.where(np.abs(a) > 0, w[:, C] + b / a, np.inf)
            fin = np.isfinite(off)
            lq = np.where(fin, logmix(np.where(fin, off, 0.0), TAUS_H), -np.inf)
            terms.append(lpr + lq - lp[:, C])
    T = np.stack(terms, 1)
    mx = T.max(1)
    return w, -(mx + np.log(np.exp(T - mx[:, None]).sum(1)))


# ---------------------------------------------------------------- estimates
def tail_and_ess(x, wt, N, grid):
    """P-hat(x < g) and ESS of the weights on {x < g} for each g in grid."""
    P = np.array([wt[x < g].sum() / N for g in grid])
    ess = np.array([wt[x < g].sum() ** 2 / max((wt[x < g] ** 2).sum(), 1e-300) for g in grid])
    return P, ess


def poisson_boot(x, wt, N, grid, rng, B=400, upper=False):
    """Poisson bootstrap replicates of P(x < g) (or P(x > g) if upper) on the grid, shape (B, len)."""
    sel = (x > grid.min()) if upper else (x < grid.max())
    xs, ws = x[sel], wt[sel]
    out = np.empty((B, grid.size))
    for b in range(B):
        wb = rng.poisson(1.0, xs.size) * ws
        out[b] = [(wb[xs > g] if upper else wb[xs < g]).sum() / N for g in grid]
    return out
