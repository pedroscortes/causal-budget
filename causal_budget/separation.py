"""Exact separation K for the claim 'i is an ancestor of j' in a Gaussian linear SEM.

Model: X = M X + e, M[child, parent], e ~ N(0, D). The rival set is the union over
topological orders with j before i of the complete Gaussian DAG models with that order
and the same noise model. The KL projection of N(0, Sigma) onto the order-p model keeps
the population regression coefficients; the residual variances are
r_k(p) = Var(X_k | X_{pred_p(k)}).

  equal variances, common sigma^2 free:  K = (d/2) log( min_p sum_k r_k(p) / d )
  known noise variances D:               K = (1/2) min_p sum_k (r_k(p)/D_k - 1)

The minimum over orders is a dynamic programme over predecessor sets (r_k depends on the
set only), with the constraint that i enters only after j.
"""
import numpy as np
import itertools


def sigma_from(M, D=None):
    N, d, _ = M.shape
    L = np.linalg.inv(np.eye(d)[None] - M)
    if D is None:
        return L @ np.transpose(L, (0, 2, 1))
    return (L * D[:, None, :]) @ np.transpose(L, (0, 2, 1))


def condvars(S):
    """cv[(k, mask_without_k)] = Var(X_k | X_mask) for every subset, batched."""
    N, d, _ = S.shape
    cv = {}
    for T in range(1, 1 << d):
        idx = [a for a in range(d) if T >> a & 1]
        if len(idx) == 1:
            k = idx[0]
            cv[(k, 0)] = S[:, k, k].copy()
            continue
        St = S[:, idx][:, :, idx]
        P = np.linalg.inv(St)
        dg = np.diagonal(P, axis1=1, axis2=2)
        for pos, k in enumerate(idx):
            cv[(k, T & ~(1 << k))] = 1.0 / dg[:, pos]
    return cv


def K_anc(M, i, j, D=None):
    """D=None: equal variances (sigma^2 free). D (N,d) array: known noise variances."""
    N, d, _ = M.shape
    S = sigma_from(M, D)
    cv = condvars(S)
    scale = np.ones((N, d)) if D is None else D
    full = (1 << d) - 1
    f = {0: np.zeros(N)}
    for size in range(d):
        for Smask in [m for m in range(1 << d) if bin(m).count('1') == size]:
            if Smask not in f:
                continue
            for k in range(d):
                if Smask >> k & 1:
                    continue
                if k == i and not (Smask >> j & 1):
                    continue
                val = f[Smask] + (cv[(k, Smask)] / scale[:, k] - 1.0)
                T = Smask | (1 << k)
                f[T] = val if T not in f else np.minimum(f[T], val)
        for m in [m for m in f if bin(m).count('1') == size]:
            if size > 0:
                del f[m]
    ex = f[full]
    if D is None:
        return d / 2 * np.log1p(ex / d)
    return 0.5 * ex


def K_anc_mp(Mrow, i, j, Drow=None, dps=60):
    """High-precision check: full enumeration of orders in mpmath."""
    import mpmath as mp
    mp.mp.dps = dps
    d = Mrow.shape[0]
    Mm = mp.matrix(Mrow.tolist())
    L = (mp.eye(d) - Mm) ** -1
    Dm = mp.diag([1] * d) if Drow is None else mp.diag([mp.mpf(x) for x in Drow])
    S = L * Dm * L.T
    best = None
    for p in itertools.permutations(range(d)):
        if p.index(j) > p.index(i):
            continue
        Sp = mp.matrix(d, d)
        for a in range(d):
            for b in range(d):
                Sp[a, b] = S[p[a], p[b]]
        C = mp.cholesky(Sp)
        r = [C[a, a] ** 2 for a in range(d)]
        if Drow is None:
            val = d / mp.mpf(2) * mp.log(sum(r) / d)
        else:
            val = mp.mpf(1) / 2 * sum(r[a] / mp.mpf(Drow[p[a]]) - 1 for a in range(d))
        best = val if best is None else min(best, val)
    return float(best)


# ---------- graph utilities ----------

def paths_count(edges, d, i, j):
    adj = {a: [b for (x, b) in edges if x == a] for a in range(d)}
    memo = {}

    def n(a):
        if a == j:
            return 1
        if a not in memo:
            memo[a] = sum(n(b) for b in adj[a])
        return memo[a]
    return n(i)


def min_cut(edges, d, i, j):
    """Directed i->j min edge cut = max number of edge-disjoint directed paths."""
    cap = {}
    for (a, b) in edges:
        cap[(a, b)] = cap.get((a, b), 0) + 1
    flow = 0
    while True:
        prev = {i: None}
        q = [i]
        while q and j not in prev:
            a = q.pop(0)
            for (x, y), cval in cap.items():
                if x == a and cval > 0 and y not in prev:
                    prev[y] = (x, y)
                    q.append(y)
        if j not in prev:
            return flow
        y = j
        while prev[y] is not None:
            x, _ = prev[y]
            cap[(x, y)] -= 1
            cap[(y, x)] = cap.get((y, x), 0) + 1
            y = x
        flow += 1


def minimal_cuts(edges, d, i, j):
    """All inclusion-minimal directed i->j edge cuts among edges on i->j paths."""
    # edges on some i->j path
    def reach(src, es):
        seen = {src}
        st = [src]
        while st:
            a = st.pop()
            for (x, y) in es:
                if x == a and y not in seen:
                    seen.add(y)
                    st.append(y)
        return seen
    fwd = reach(i, edges)
    rev = reach(j, [(b, a) for (a, b) in edges])
    pe = [e for e in edges if e[0] in fwd and e[1] in rev]
    cuts = []
    for r in range(1, len(pe) + 1):
        for C in itertools.combinations(pe, r):
            if any(set(c) <= set(C) for c in cuts):
                continue
            rest = [e for e in edges if e not in C]
            if j not in reach(i, rest):
                cuts.append(C)
    return cuts


# ---------- importance sampling of edge weights ----------
GAMMA = 0.3  # heavy component density (gamma/2)|w|^(gamma-1) on [-1,1]


def draw_weights(rng, shape, IS=True):
    z = rng.standard_normal(shape)
    if not IS:
        return z, np.zeros(shape[:-1] if len(shape) > 1 else ())
    heavy = rng.random(shape) < 0.5
    u = rng.random(shape)
    sg = np.where(rng.random(shape) < 0.5, -1.0, 1.0)
    w = np.where(heavy, sg * u ** (1 / GAMMA), z)
    phi = np.exp(-w ** 2 / 2) / np.sqrt(2 * np.pi)
    h = np.where(np.abs(w) <= 1, GAMMA / 2 * np.abs(w) ** (GAMMA - 1), 0.0)
    logr = np.log(phi) - np.log(0.5 * phi + 0.5 * h)
    return w, logr.sum(-1)


# ---------- cut-mixture importance sampling (bounded weights, p/q <= 5) ----------
# q = 0.2 N(0,1)^m + 0.2 g^m + 0.6 * mean over minimum cuts C of [h on C, N(0,1) off C],
# h = equal mixture of N(0, tau^2) over TAUS. The two defensive components keep q > 0
# wherever p > 0, so the estimator is unbiased whatever the cut structure.
TAUS = np.array([0.002, 0.005, 0.01, 0.02, 0.05, 0.1])
LOG2PI = np.log(2 * np.pi)


def _logphi(w):
    return -0.5 * w ** 2 - 0.5 * LOG2PI


def _logh(w):
    a = -0.5 * (w[..., None] / TAUS) ** 2 - np.log(TAUS) - 0.5 * LOG2PI
    mx = a.max(-1)
    return mx + np.log(np.exp(a - mx[..., None]).mean(-1))


def _logg(w):
    aw = np.abs(w)
    with np.errstate(divide='ignore'):
        return np.where(aw <= 1, np.log(GAMMA / 2) + (GAMMA - 1) * np.log(aw), -np.inf)


def draw_cutmix(rng, n, m, cuts):
    """cuts: list of index lists (edges of each minimum cut). Returns w (n,m), log p/q (n,)."""
    k = len(cuts)
    probs = np.array([0.2, 0.2] + [0.6 / k] * k)
    comp = rng.choice(k + 2, size=n, p=probs)
    w = rng.standard_normal((n, m))
    sel = comp == 1
    u = rng.random((sel.sum(), m)); sg = np.where(rng.random((sel.sum(), m)) < .5, -1., 1.)
    w[sel] = sg * u ** (1 / GAMMA)
    for c, C in enumerate(cuts):
        sel = np.flatnonzero(comp == c + 2)
        tau = TAUS[rng.integers(0, TAUS.size, (sel.size, len(C)))]
        w[np.ix_(sel, C)] = tau * rng.standard_normal((sel.size, len(C)))
    lphi = _logphi(w)
    terms = [np.full(n, np.log(0.2)),
             np.log(0.2) + (_logg(w) - lphi).sum(1)]
    lh = _logh(w) - lphi
    for C in cuts:
        terms.append(np.log(0.6 / k) + lh[:, C].sum(1))
    T = np.stack(terms, 1)
    mx = T.max(1)
    lq_over_p = mx + np.log(np.exp(T - mx[:, None]).sum(1))
    return w, -lq_over_p


def minimum_cuts(edges, d, i, j):
    """All directed i->j edge cuts of minimum size (subsets of edges on i->j paths)."""
    c = min_cut(edges, d, i, j)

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
    pe = [e for e in edges if e[0] in fwd and e[1] in rev]
    return [C for C in itertools.combinations(pe, c)
            if j not in reach(i, [e for e in edges if e not in C])]
