"""Exact separations for the edge-direction and total-effect claims.

Conventions as in causal_budget.separation: X = M X + e, M[child, parent], e ~ N(0, I), the common noise
variance free in every rival model. Sigma = L L^T has det 1.

K_dir(M, i, j): claim "the edge between i and j points i -> j". Rival set: equal-variance
laws on DAGs without the edge i -> j (reversed or absent). It is the union over all orders p
of the order-p complete-DAG models with the coefficient of X_i in row j set to 0 (for j
before i that coefficient does not exist). The KL projection keeps regressions row by row,
so K_dir = (d/2) log(min_p sum_k r'_k(p) / d), r'_k = Var(X_k | pred_p(k)) for k != j and
r'_j = Var(X_j | pred_p(j) minus i). Dynamic programme over predecessor sets.

K_tau(M, i, j): claim "the total effect of i on j is nonzero". Rival set: equal-variance laws
whose (unique) coefficient matrix has total effect L_ji = 0. Orders with j before i give the
ancestry separation (separation.K_anc). For an order p with i before j the projection is
  min_B  sum_k r_k(p) + sum_k (B_k - B*_k)^T Sigma_{P_k P_k} (B_k - B*_k)  s.t.  Lambda(B)_ji = 0,
solved by a Gauss-Newton projection; every iterate is made exactly feasible by moving the
direct coefficient B_ji (Lambda_ji is affine in B_ji with slope 1), so each reported value is
the value of a feasible rival: the computed K_tau is an upper bound, exact when the
projection finds the global minimiser (checked against multi-start SLSQP in scripts/check_keff_f4.py).
"""
import itertools
import numpy as np
from .separation import sigma_from, condvars, K_anc


def topo_orders(edges, d):
    out = []
    for p in itertools.permutations(range(d)):
        pos = {v: n for n, v in enumerate(p)}
        if all(pos[a] < pos[b] for a, b in edges):
            out.append(p)
    return out


def K_dir(M, i, j, return_parts=False):
    N, d, _ = M.shape
    S = sigma_from(M)
    cv = condvars(S)
    f = {0: np.zeros(N)}
    for size in range(d):
        for Smask in [m for m in list(f) if bin(m).count('1') == size]:
            for k in range(d):
                if Smask >> k & 1:
                    continue
                key = Smask & ~(1 << i) if k == j else Smask
                val = f[Smask] + (cv[(k, key)] - 1.0)
                T = Smask | (1 << k)
                f[T] = val if T not in f else np.minimum(f[T], val)
            if size > 0:
                del f[Smask]
    ex = f[(1 << d) - 1]
    return d / 2 * np.log1p(ex / d)


def K_dir_mp(Mrow, i, j, dps=60):
    """Full enumeration of orders in mpmath (check of K_dir)."""
    import mpmath as mp
    mp.mp.dps = dps
    d = Mrow.shape[0]
    L = (mp.eye(d) - mp.matrix(Mrow.tolist())) ** -1
    S = L * L.T
    best = None
    for p in itertools.permutations(range(d)):
        tot = mp.mpf(0)
        for a, k in enumerate(p):
            P = list(p[:a])
            if k == j and i in P:
                P.remove(i)
            if P:
                SP = mp.matrix([[S[u, v] for v in P] for u in P])
                sk = mp.matrix([S[u, k] for u in P])
                r = S[k, k] - (sk.T * (SP ** -1) * sk)[0]
            else:
                r = S[k, k]
            tot += r
        val = d / mp.mpf(2) * mp.log(tot / d)
        best = val if best is None else min(best, val)
    return float(best)


def total_effect(M, i, j):
    d = M.shape[-1]
    L = np.linalg.inv(np.eye(d)[None] - M)
    return L[:, j, i]


def _order_fit(S, p):
    """Permuted covariance, regression rows B* (lower triangular) and r_k in order p."""
    Sp = S[:, p][:, :, p]
    N, d, _ = Sp.shape
    Bs = np.zeros((N, d, d))
    r = np.empty((N, d))
    Sinv = [None] * d
    r[:, 0] = Sp[:, 0, 0]
    for k in range(1, d):
        Sinv[k] = np.linalg.inv(Sp[:, :k, :k])
        Bs[:, k, :k] = np.einsum('nab,nb->na', Sinv[k], Sp[:, :k, k])
        r[:, k] = Sp[:, k, k] - np.einsum('na,na->n', Bs[:, k, :k], Sp[:, :k, k])
    return Sp, Bs, r, Sinv


def Ktau_order(S, p, i, j, iters=60):
    """Constrained projection value F_p - d (>= sum_k (r_k - 1)) for an order p with i before j.

    Returns ex = min feasible sum_k r_k + ||B - B*||_W^2 - d over the iterates, and g_p
    (the order-p total effect Lambda(B*)_ji)."""
    p = list(p)
    ii, jj = p.index(i), p.index(j)
    assert ii < jj
    Sp, Bs, r, Sinv = _order_fit(S, p)
    N, d, _ = Sp.shape
    I = np.eye(d)[None]
    base = r.sum(1) - d

    def value(B):
        dB = B - Bs
        v = np.zeros(N)
        for k in range(1, d):
            v += np.einsum('na,nab,nb->n', dB[:, k, :k], Sp[:, :k, :k], dB[:, k, :k])
        return v

    def make_feasible(B):
        Lam = np.linalg.inv(I - B)
        B = B.copy()
        B[:, jj, ii] -= Lam[:, jj, ii]
        return B

    Lam0 = np.linalg.inv(I - Bs)
    gp = Lam0[:, jj, ii].copy()
    B = Bs.copy()
    best = np.full(N, np.inf)
    rows = range(ii + 1, jj + 1)
    for t in range(iters):
        Bf = make_feasible(B)
        best = np.minimum(best, value(Bf))
        Lam = np.linalg.inv(I - B)
        g = Lam[:, jj, ii]
        G = np.zeros((N, d, d))
        U = np.zeros((N, d, d))
        for k in rows:
            G[:, k, ii:k] = Lam[:, jj, k][:, None] * Lam[:, ii:k, ii]
            U[:, k, :k] = np.einsum('nab,nb->na', Sinv[k], G[:, k, :k])
        den = (G * U).sum((1, 2))
        lin = g + (G * (Bs - B)).sum((1, 2))
        mu = np.where(den > 0, lin / np.where(den > 0, den, 1.0), 0.0)
        Bn = Bs - U * mu[:, None, None]
        if np.max(np.abs(Bn - B)) < 1e-15:
            B = Bn
            break
        B = Bn
    best = np.minimum(best, value(make_feasible(B)))
    return base + best, gp, base


def K_tau(M, i, j, keep=1e-4, return_ub=False):
    """Separation for 'total effect of i on j is nonzero'. Values >= keep are only upper-bounded
    approximately (orders whose unconstrained value already exceeds keep are skipped)."""
    N, d, _ = M.shape
    S = sigma_from(M)
    Ka = K_anc(M, i, j)
    tau = total_effect(M, i, j)
    # direct-edge rival in any order with i before j: B* of a topological order shifted by -tau
    Vi = S[:, i, i]
    ub = d / 2 * np.log1p(tau ** 2 * Vi / d)
    K = np.minimum(Ka, ub)
    fail = np.zeros(N, bool)
    cv = condvars(S)
    for p in itertools.permutations(range(d)):
        if p.index(i) > p.index(j):
            continue
        # unconstrained order-p value from the conditional variances
        ex = np.zeros(N)
        mask = 0
        for k in p:
            ex += cv[(k, mask)] - 1.0
            mask |= 1 << k
        Kp = d / 2 * np.log1p(ex / d)
        sel = np.flatnonzero(Kp < np.minimum(K, keep))
        if sel.size == 0:
            continue
        exc, _, _ = Ktau_order(S[sel], p, i, j)
        bad = ~np.isfinite(exc) | (exc < -1e-9)
        fail[sel[bad]] = True
        with np.errstate(invalid='ignore'):
            K[sel] = np.fmin(K[sel], np.where(bad, np.nan, d / 2 * np.log1p(exc / d)))
    # numerical failure (ill-conditioned Sigma): flagged as NaN for the caller to count
    K[fail | ~np.isfinite(K) | (K < -1e-9)] = np.nan
    return K


def Ktau_order_slsqp(Srow, p, i, j, starts=20, rng=None):
    """Multi-start SLSQP check of the constrained projection for one sample and order."""
    from scipy.optimize import minimize
    rng = np.random.default_rng(0) if rng is None else rng
    p = list(p)
    ii, jj = p.index(i), p.index(j)
    Sp, Bs, r, Sinv = _order_fit(Srow[None], p)
    Sp, Bs, r = Sp[0], Bs[0], r[0]
    d = Sp.shape[0]
    idx = [(k, m) for k in range(d) for m in range(k)]

    def unpack(x):
        B = np.zeros((d, d))
        for n, (k, m) in enumerate(idx):
            B[k, m] = x[n]
        return B

    def obj(x):
        dB = unpack(x) - Bs
        return sum(dB[k, :k] @ Sp[:k, :k] @ dB[k, :k] for k in range(1, d))

    def con(x):
        return np.linalg.inv(np.eye(d) - unpack(x))[jj, ii]

    x0 = np.array([Bs[k, m] for (k, m) in idx])
    best = np.inf
    for s in range(starts):
        xs = x0 if s == 0 else x0 + rng.normal(0, 0.5 * (1 + np.abs(x0)), x0.size) * (s % 2 + 0.2)
        res = minimize(obj, xs, constraints=[{'type': 'eq', 'fun': con}], method='SLSQP',
                       options=dict(ftol=1e-16, maxiter=500))
        if res.success and abs(con(res.x)) < 1e-10:
            best = min(best, res.fun)
    return r.sum() - d + best
