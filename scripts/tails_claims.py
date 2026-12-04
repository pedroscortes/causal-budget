"""Tail laws of the edge-direction and total-effect separations.

K_dir for the claim "the edge between i and j points i -> j".
K_tau for the claim "the total effect of i on j is nonzero".
Importance sampling with two defensive components (p/q <= 5), whole-grid ESS rule,
exponent slopes with a fixed log power, log-factor check.

Run: systemd-run --user --scope -p MemoryMax=8G python3 scripts/tails_claims.py
CAUSAL_BUDGET_QUICK=1 runs a short timing run (small N per family) and prints timings only.
"""
import sys, os, time, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from multiprocessing import Pool
from causal_budget.separation import K_anc, min_cut, minimum_cuts, GAMMA, LOG2PI, _logg
from causal_budget.claims import K_dir, K_tau

EPS_P = np.logspace(-8, -4, 9)        # primary exponent range
EPS_S = np.logspace(-10, -6, 9)       # secondary exponent range
EPS_L = np.logspace(-10, -4, 13)      # log-factor grid
ESS_MIN = 100                         # whole-grid adequacy threshold (every grid point)
BOOT = 400
TAUS_C = np.logspace(-5.5, -1, 10)    # scale mixture on cut edges
TAUS_H = np.logspace(-7, -1, 13)      # scale mixture for the offset from the hypersurface tau = 0
LAPLACE_B = 1 / np.sqrt(2)

E = lambda s: [tuple(map(int, e.split('>'))) for e in s.split()]
CPL = lambda d: [(a, b) for a in range(d) for b in range(a + 1, d)]
# name: (claim, d, i, j, edges, base, predicted exponent, predicted log power m)
FAMILIES = {
    'dir confounded edge d3':   ('dir', 3, 0, 2, E('0>2 1>0 1>2'), 'normal', 0.25, 0),
    'dir triangle d3':          ('dir', 3, 0, 2, E('0>1 1>2 0>2'), 'normal', 0.50, 0),
    'dir triangle d3 Laplace':  ('dir', 3, 0, 2, E('0>1 1>2 0>2'), 'laplace', 0.50, 0),
    'dir complete d4 (0,3)':    ('dir', 4, 0, 3, CPL(4), 'normal', 0.50, 0),
    'dir chain plus d5 (2,3)':  ('dir', 5, 2, 3, E('0>1 1>2 2>3 3>4 0>3 1>4'), 'normal', 0.25, 0),
    'dir complete d5 (1,3)':    ('dir', 5, 1, 3, CPL(5), 'normal', 0.50, 0),
    'dir complete d6 (2,3)':    ('dir', 6, 2, 3, CPL(6), 'normal', 0.25, 0),
    'dir complete d6 (0,5)':    ('dir', 6, 0, 5, CPL(6), 'normal', 0.50, 0),
    'tau chain d3':             ('tau', 3, 0, 2, E('0>1 1>2'), 'normal', 0.25, 0),
    'tau confounded chain d4 Laplace': ('tau', 4, 0, 2, E('3>0 3>2 0>1 1>2'), 'laplace', 0.25, 0),
    'tau triangle d3':          ('tau', 3, 0, 2, E('0>1 1>2 0>2'), 'normal', 0.50, 0),
    'tau complete d4 (0,3)':    ('tau', 4, 0, 3, CPL(4), 'normal', 0.50, 0),
    'tau diamond d4':           ('tau', 4, 0, 3, E('0>1 0>2 1>3 2>3'), 'normal', 0.50, 0),
    'tau bowtie d5':            ('tau', 5, 0, 4, E('0>1 0>2 1>2 2>3 2>4 3>4'), 'normal', 0.50, 1),
}
NDRAW = {'dir': 4_000_000, 'tau': 4_000_000}
PART = 50_000


def logbase(w, base):
    if base == 'normal':
        return -0.5 * w ** 2 - 0.5 * LOG2PI
    return -np.abs(w) / LAPLACE_B - np.log(2 * LAPLACE_B)


def drawbase(rng, shape, base):
    if base == 'normal':
        return rng.standard_normal(shape)
    return rng.laplace(0.0, LAPLACE_B, shape)


def logmix(x, taus):
    a = -0.5 * (x[..., None] / taus) ** 2 - np.log(taus) - 0.5 * LOG2PI
    mx = a.max(-1)
    return mx + np.log(np.exp(a - mx[..., None]).mean(-1))


def build(edges, d, w):
    M = np.zeros((w.shape[0], d, d))
    for n, (a, b) in enumerate(edges):
        M[:, b, a] = w[:, n]
    return M


def path_edges(edges, d, i, j):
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


def draw(rng, n, fam):
    """q = 0.2 p + 0.2 g^m + 0.6 mean over structural components; returns w, log p/q."""
    claim, d, i, j, edges, base = fam[:6]
    m = len(edges)
    eidx = {e: k for k, e in enumerate(edges)}
    cuts = [[eidx[e] for e in C] for C in minimum_cuts(edges, d, i, j)]
    hyp = []
    if claim == 'dir':
        if [eidx[(i, j)]] not in cuts:
            cuts.append([eidx[(i, j)]])
    else:
        hyp = path_edges(edges, d, i, j)
    K = len(cuts) + len(hyp)
    comp = rng.choice(K + 2, size=n, p=np.array([0.2, 0.2] + [0.6 / K] * K))
    w = drawbase(rng, (n, m), base)
    sel = comp == 1
    u = rng.random((sel.sum(), m)); sg = np.where(rng.random((sel.sum(), m)) < .5, -1., 1.)
    w[sel] = sg * u ** (1 / GAMMA)
    for c, C in enumerate(cuts):
        s = np.flatnonzero(comp == c + 2)
        tau = TAUS_C[rng.integers(0, TAUS_C.size, (s.size, len(C)))]
        w[np.ix_(s, C)] = tau * rng.standard_normal((s.size, len(C)))
    for h, e in enumerate(hyp):
        s = np.flatnonzero(comp == len(cuts) + h + 2)
        if s.size == 0:
            continue
        a, b = hyper_ab(edges, d, i, j, w[s], e)
        off = TAUS_H[rng.integers(0, TAUS_H.size, s.size)] * rng.standard_normal(s.size)
        with np.errstate(divide='ignore', invalid='ignore'):
            w[s, e] = np.where(np.abs(a) > 0, -b / a, 0.0) + off
    lp = logbase(w, base)
    terms = [np.full(n, np.log(0.2)), np.log(0.2) + (_logg(w) - lp).sum(1)]
    lh = logmix(w, TAUS_C) - lp
    for C in cuts:
        terms.append(np.log(0.6 / K) + lh[:, C].sum(1))
    for e in hyp:
        a, b = hyper_ab(edges, d, i, j, w, e)
        with np.errstate(divide='ignore', invalid='ignore'):
            off = np.where(np.abs(a) > 0, w[:, e] + b / a, np.inf)
        lq = np.where(np.isfinite(off), logmix(np.where(np.isfinite(off), off, 0.0), TAUS_H), -np.inf)
        terms.append(np.log(0.6 / K) + lq - lp[:, e])
    T = np.stack(terms, 1)
    mx = T.max(1)
    return w, -(mx + np.log(np.exp(T - mx[:, None]).sum(1)))


def run(args):
    name, N, seed = args
    fam = FAMILIES[name]
    claim, d, i, j, edges = fam[:5]
    rng = np.random.default_rng(seed)
    Ks, lws = [], []
    nfail, wfail = 0, 0.0
    chunk = 10_000 if claim == 'tau' else 50_000
    for start in range(0, N, chunk):
        n = min(chunk, N - start)
        w, lw = draw(rng, n, fam)
        M = build(edges, d, w)
        with np.errstate(all='ignore'):
            K = K_dir(M, i, j) if claim == 'dir' else K_tau(M, i, j, keep=1e-4)
        bad = ~np.isfinite(K) | (K < -1e-9)
        nfail += int(bad.sum()); wfail += float(np.exp(lw[bad]).sum())
        keep = ~bad & (K < 1e-4)
        Ks.append(K[keep]); lws.append(lw[keep])
    return name, N, np.concatenate(Ks), np.concatenate(lws), nfail, wfail


def estimates(x, wt, N, eps):
    P = np.array([wt[x < e].sum() / N for e in eps])
    ess = np.array([wt[x < e].sum() ** 2 / max((wt[x < e] ** 2).sum(), 1e-300) for e in eps])
    return P, ess


def boot_cum(x, wt, N, eps, rng):
    sub = x < eps.max()
    xs, ws = x[sub], wt[sub]
    o = np.argsort(xs); xs, ws = xs[o], ws[o]
    pos = np.searchsorted(xs, eps)
    out = np.empty((BOOT, eps.size))
    for b in range(BOOT):
        cs = np.concatenate([[0], np.cumsum(rng.poisson(1.0, xs.size) * ws)])
        out[b] = cs[pos] / N
    return out


def slope(eps, P, m):
    return np.polyfit(np.log(eps), np.log(P) - m * np.log(np.log(1 / eps)), 1)[0]


def logfit(eps, P, a):
    """y = log P - a log eps; model A: c0 + c1 eps^(1/4); model B: A + m log log(1/eps)."""
    y = np.log(P) - a * np.log(eps)
    XA = np.stack([np.ones_like(eps), eps ** 0.25], 1)
    XB = np.column_stack([XA, np.log(np.log(1 / eps))])
    cA = np.linalg.lstsq(XA, y, rcond=None)[0]
    cB = np.linalg.lstsq(XB, y, rcond=None)[0]
    return cB[2], float(((XA @ cA - y) ** 2).sum()), float(((XB @ cB - y) ** 2).sum())


def analyse(x, wt, N, a_pred, m_pred, rng, fail_mass=0.0):
    res = {}
    for key, eps in (('primary', EPS_P), ('secondary', EPS_S)):
        P, ess = estimates(x, wt, N, eps)
        if np.any(P <= 0):
            res[key] = dict(ok=False, ess=ess.tolist()); continue
        bs = boot_cum(x, wt, N, eps, rng)
        bs = bs[(bs > 0).all(1)]
        sl = np.array([slope(eps, b, m_pred) for b in bs])
        a = slope(eps, P, m_pred)
        a0 = slope(eps, P, 0)
        res[key] = dict(a=float(a), a_plain=float(a0), lo=float(np.percentile(sl, 2.5)),
                        hi=float(np.percentile(sl, 97.5)), ess=ess.tolist(), P=P.tolist(),
                        ok=bool(ess.min() >= ESS_MIN and fail_mass <= 0.01 * P[0]),
                        pass_=bool(abs(a - a_pred) <= 0.05))
    P, ess = estimates(x, wt, N, EPS_L)
    if np.all(P > 0):
        m, rA, rB = logfit(EPS_L, P, a_pred)
        bs = boot_cum(x, wt, N, EPS_L, rng)
        bs = bs[(bs > 0).all(1)]
        ms = np.array([logfit(EPS_L, b, a_pred)[0] for b in bs])
        lo, hi = float(np.percentile(ms, 2.5)), float(np.percentile(ms, 97.5))
        if m_pred == 0:
            verdict = 'integer log factor excluded' if hi < 1 else 'not excluded'
            ok2 = hi < 1
        else:
            ok2 = lo > 0 and 0.5 <= m <= 1.5
            verdict = 'log factor detected, m near 1' if ok2 else 'prediction m = 1 not met'
        res['log'] = dict(m=float(m), lo=lo, hi=hi, rssA=rA, rssB=rB, ess=ess.tolist(),
                          ok=bool(ess.min() >= ESS_MIN and fail_mass <= 0.01 * P[0]),
                          pass_=bool(ok2), verdict=verdict)
    else:
        res['log'] = dict(ok=False, ess=ess.tolist())
    return res


def main():
    t0 = time.time()
    pilot = os.environ.get('CAUSAL_BUDGET_QUICK') == '1'
    jobs = []
    for k, (name, fam) in enumerate(FAMILIES.items()):
        N = 20_000 if pilot else NDRAW[fam[0]]
        part = N if pilot else PART
        for s in range(0, N, part):
            jobs.append((name, min(part, N - s), (40_000 if pilot else 60_000) + 1000 * k + s // part))
    tj = {}
    with Pool(int(os.environ.get('CAUSAL_BUDGET_WORKERS', 12))) as pool:
        parts = []
        for r in pool.imap_unordered(run, jobs):
            parts.append(r)
            tj[r[0]] = time.time() - t0
            if pilot:
                print(f'  {r[0]}: kept {r[2].size}, failures {r[4]} (weight {r[5]:.1e})', flush=True)
    print(f'sampling done {time.time() - t0:.0f}s', flush=True)
    if pilot:
        for name in FAMILIES:
            print(f'  {name}: finished by {tj[name]:.0f}s')
        return
    merged = {}
    for name, N, K, lw, nf, wf in parts:
        e = merged.setdefault(name, [0, [], [], 0, 0.0])
        e[0] += N; e[1].append(K); e[2].append(lw); e[3] += nf; e[4] += wf
    rng = np.random.default_rng(20261204)
    rows = []
    for name, fam in FAMILIES.items():
        claim, d, i, j, edges, base, a_pred, m_pred = fam
        N, K, lw, nfail, wfail = merged[name]
        K, lw = np.concatenate(K), np.concatenate(lw)
        c = min_cut(edges, d, i, j)
        r = analyse(K, np.exp(lw), N, a_pred, m_pred, rng, wfail / N)
        rows.append(dict(name=name, claim=claim, c=c, a_pred=a_pred, m_pred=m_pred, N=N,
                         numerical_failures=nfail, failure_weight_over_N=wfail / N, **r))
        pr, se, lg = r['primary'], r['secondary'], r['log']

        def f(q):
            if 'a' not in q:
                return 'n/a'
            return (f"{q['a']:.3f} [{q['lo']:.3f},{q['hi']:.3f}] (plain slope {q['a_plain']:.3f}) "
                    f"minESS={min(q['ess']):.0f} {'PASS' if q['pass_'] else 'FAIL'}"
                    f"{'' if q['ok'] else ' (ESS<100 somewhere: not counted)'}")
        lgs = ('n/a' if 'm' not in lg else
               f"m={lg['m']:.2f} [{lg['lo']:.2f},{lg['hi']:.2f}] RSS A/B={lg['rssA']:.2e}/{lg['rssB']:.2e} "
               f"minESS={min(lg['ess']):.0f} {lg['verdict']}{'' if lg['ok'] else ' (not counted)'}")
        print(f"{name:32s} c={c} pred={a_pred:.2f} m_pred={m_pred} N={N:.1e} base={base}\n"
              f"    primary {f(pr)}\n    secondary {f(se)}\n    log check {lgs}\n"
              f"    ESS primary grid: {[int(v) for v in pr['ess']]}\n"
              f"    numerical failures: {nfail} draws, summed weight / N = {wfail / N:.2e}", flush=True)
    json.dump(dict(rows=rows, seconds=time.time() - t0), open(os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results', 'tails_claims.json'), 'w'),
        indent=1, default=float)
    print(f'total {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
