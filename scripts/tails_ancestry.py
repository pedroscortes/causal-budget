"""Tail law of the ancestry separation on a list of graph families.

Estimates P(K < eps) by importance sampling (cut mixture with two defensive components,
p/q <= 5), fits the exponent on fixed grids, reports effective sample sizes
per grid point, and runs a log-factor check. Only rows meeting the ESS
threshold enter the decision.

Run: systemd-run --user --scope -p MemoryMax=8G python3 scripts/tails_ancestry.py
CAUSAL_BUDGET_QUICK=1 runs a short timing run (20000 draws per family) and prints timings only.
"""
import sys, os, time, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from multiprocessing import Pool
from causal_budget.separation import K_anc, min_cut, minimum_cuts, paths_count, TAUS, GAMMA, LOG2PI, _logh, _logg

EPS_P = np.logspace(-8, -4, 9)        # primary exponent range
EPS_S = np.logspace(-10, -6, 9)       # secondary exponent range
EPS_L = np.logspace(-10, -4, 13)      # log-factor check grid
ESS_MIN = 100                         # adequacy threshold at the smallest eps of a grid
BOOT = 400
PART = 100_000

E = lambda s: [tuple(map(int, e.split('>'))) for e in s.split()]
FAMILIES = {
    # name: (d, i, j, edges, base density)
    'chain d5':                 (5, 0, 4, E('0>1 1>2 2>3 3>4'), 'normal'),
    'bottleneck fan d6':        (6, 0, 5, E('0>1 0>2 1>2 1>3 2>3 3>4 4>5'), 'normal'),
    'ladder d6':                (6, 0, 5, E('0>1 0>2 1>3 2>4 3>5 4>5 1>4 2>3'), 'normal'),
    'confounded three paths d6': (6, 0, 4, E('0>1 0>2 0>3 1>4 2>4 3>4 1>2 5>0 5>4 5>2'), 'normal'),
    'four paths cross d7':      (7, 0, 6, E('0>1 0>2 0>3 0>4 1>6 2>6 3>6 4>6 1>2 3>4 5>0 5>6'),
                                 'normal'),
    'five paths d7':            (7, 0, 6, E('0>1 0>2 0>3 0>4 0>5 1>6 2>6 3>6 4>6 5>6'), 'normal'),
    'complete d7':              (7, 0, 6, [(a, b) for a in range(7) for b in range(a + 1, 7)],
                                 'normal'),
    'diamond d4 Laplace':       (4, 0, 3, E('0>1 0>2 1>3 2>3'), 'laplace'),
    'complete d5 Laplace':      (5, 0, 4, [(a, b) for a in range(5) for b in range(a + 1, 5)],
                                 'laplace'),
}
LAPLACE_B = 1 / np.sqrt(2)            # unit-variance Laplace


def logbase(w, base):
    if base == 'normal':
        return -0.5 * w ** 2 - 0.5 * LOG2PI
    return -np.abs(w) / LAPLACE_B - np.log(2 * LAPLACE_B)


def drawbase(rng, shape, base):
    if base == 'normal':
        return rng.standard_normal(shape)
    return rng.laplace(0.0, LAPLACE_B, shape)


def draw_cutmix_base(rng, n, m, cuts, base):
    """q = 0.2 p + 0.2 g^m + 0.6 mean_C [h on C, p off C]; returns w and log p/q (<= log 5)."""
    k = len(cuts)
    comp = rng.choice(k + 2, size=n, p=np.array([0.2, 0.2] + [0.6 / k] * k))
    w = drawbase(rng, (n, m), base)
    sel = comp == 1
    u = rng.random((sel.sum(), m)); sg = np.where(rng.random((sel.sum(), m)) < .5, -1., 1.)
    w[sel] = sg * u ** (1 / GAMMA)
    for c, C in enumerate(cuts):
        sel = np.flatnonzero(comp == c + 2)
        tau = TAUS[rng.integers(0, TAUS.size, (sel.size, len(C)))]
        w[np.ix_(sel, C)] = tau * rng.standard_normal((sel.size, len(C)))
    lp = logbase(w, base)
    terms = [np.full(n, np.log(0.2)), np.log(0.2) + (_logg(w) - lp).sum(1)]
    lh = _logh(w) - lp
    for C in cuts:
        terms.append(np.log(0.6 / k) + lh[:, C].sum(1))
    T = np.stack(terms, 1)
    mx = T.max(1)
    return w, -(mx + np.log(np.exp(T - mx[:, None]).sum(1)))


def chunk_for(d):
    return 100_000 if d <= 5 else (50_000 if d == 6 else 20_000)


def run_fixed(args):
    name, N, seed = args
    d, i, j, edges, base = FAMILIES[name]
    rng = np.random.default_rng(seed)
    eidx = {e: n for n, e in enumerate(edges)}
    mc = [[eidx[e] for e in C] for C in minimum_cuts(edges, d, i, j)]
    Ks, lws = [], []
    for start in range(0, N, chunk_for(d)):
        n = min(chunk_for(d), N - start)
        w, lw = draw_cutmix_base(rng, n, len(edges), mc, base)
        M = np.zeros((n, d, d))
        for e, (a, b) in enumerate(edges):
            M[:, b, a] = w[:, e]
        K = K_anc(M, i, j)
        keep = K < 1e-4
        Ks.append(K[keep]); lws.append(lw[keep])
    return name, N, np.concatenate(Ks), np.concatenate(lws)


def run_er(args):
    d, N, seed, cmin = args
    rng = np.random.default_rng(seed)
    tri = [(a, b) for a in range(d) for b in range(a + 1, d)]
    cache, cutcache = {}, {}
    Ks, lws, cs = [], [], []
    done, counts = 0, np.zeros(d, int)
    while done < N:
        n = chunk_for(d)
        masks = rng.random((n, len(tri))) < 0.5
        codes = masks @ (1 << np.arange(len(tri)))
        c = np.empty(n, int)
        for u in np.unique(codes):
            if u not in cache:
                cache[u] = min_cut([tri[t] for t in range(len(tri)) if u >> t & 1], d, 0, d - 1)
            c[codes == u] = cache[u]
        ok = c >= cmin
        c, codes = c[ok], codes[ok]
        m = ok.sum()
        w = np.zeros((m, len(tri))); lw = np.zeros(m)
        for u in np.unique(codes):
            if u not in cutcache:
                es = [tri[t] for t in range(len(tri)) if u >> t & 1]
                pos = [t for t in range(len(tri)) if u >> t & 1]
                cutcache[u] = (pos, [[pos.index(tri.index(e)) for e in C]
                                     for C in minimum_cuts(es, d, 0, d - 1)])
            pos, mc = cutcache[u]
            g = np.flatnonzero(codes == u)
            wg, lg = draw_cutmix_base(rng, g.size, len(pos), mc, 'normal')
            w[np.ix_(g, pos)] = wg; lw[g] = lg
        M = np.zeros((m, d, d))
        for t, (a, b) in enumerate(tri):
            M[:, b, a] = w[:, t]
        K = K_anc(M, 0, d - 1)
        keep = K < 1e-4
        Ks.append(K[keep]); lws.append(lw[keep]); cs.append(c[keep])
        done += m
        counts += np.bincount(c, minlength=d)
    return d, cmin, done, counts, np.concatenate(Ks), np.concatenate(lws), np.concatenate(cs)


def estimates(x, wt, N, eps):
    P = np.array([wt[x < e].sum() / N for e in eps])
    ess = np.array([wt[x < e].sum() ** 2 / max((wt[x < e] ** 2).sum(), 1e-300) for e in eps])
    return P, ess


def boot_cum(x, wt, N, eps, rng):
    """Poisson-bootstrap replicates of P(x < eps) on the grid, shape (BOOT, len(eps))."""
    sub = x < eps.max()
    xs, ws = x[sub], wt[sub]
    o = np.argsort(xs); xs, ws = xs[o], ws[o]
    pos = np.searchsorted(xs, eps)
    out = np.empty((BOOT, eps.size))
    for b in range(BOOT):
        cs = np.concatenate([[0], np.cumsum(rng.poisson(1.0, xs.size) * ws)])
        out[b] = cs[pos] / N
    return out


def slope(eps, P):
    return np.polyfit(np.log(eps), np.log(P), 1)[0]


def logfit(eps, P, c):
    """y = log P - (c/4) log eps; A: a + b eps^(1/4); B: A + m log log(1/eps)."""
    y = np.log(P) - c / 4 * np.log(eps)
    XA = np.stack([np.ones_like(eps), eps ** 0.25], 1)
    XB = np.column_stack([XA, np.log(np.log(1 / eps))])
    cA, rA = np.linalg.lstsq(XA, y, rcond=None)[:2]
    cB, rB = np.linalg.lstsq(XB, y, rcond=None)[:2]
    rssA = float(((XA @ cA - y) ** 2).sum()); rssB = float(((XB @ cB - y) ** 2).sum())
    return cB[2], rssA, rssB


def analyse(x, wt, N, c, rng):
    res = {}
    for key, eps in (('primary', EPS_P), ('secondary', EPS_S)):
        P, ess = estimates(x, wt, N, eps)
        if np.any(P <= 0):
            res[key] = dict(ok=False, ess=ess.tolist()); continue
        bs = boot_cum(x, wt, N, eps, rng)
        bs = bs[(bs > 0).all(1)]
        sl = np.array([slope(eps, b) for b in bs])
        a = slope(eps, P)
        res[key] = dict(a=float(a), lo=float(np.percentile(sl, 2.5)),
                        hi=float(np.percentile(sl, 97.5)), ess=ess.tolist(), P=P.tolist(),
                        ok=bool(ess[0] >= ESS_MIN), pass_=bool(abs(a - c / 4) <= 0.05))
    P, ess = estimates(x, wt, N, EPS_L)
    if np.all(P > 0):
        m, rssA, rssB = logfit(EPS_L, P, c)
        bs = boot_cum(x, wt, N, EPS_L, rng)
        bs = bs[(bs > 0).all(1)]
        ms = np.array([logfit(EPS_L, b, c)[0] for b in bs])
        y = np.log(P) - c / 4 * np.log(EPS_L)
        res['log'] = dict(m=float(m), lo=float(np.percentile(ms, 2.5)),
                          hi=float(np.percentile(ms, 97.5)), rssA=rssA, rssB=rssB,
                          ratio=(P / EPS_L ** (c / 4)).tolist(), ess=ess.tolist(),
                          ok=bool(ess[0] >= ESS_MIN))
    else:
        res['log'] = dict(ok=False, ess=ess.tolist())
    return res


def main():
    t0 = time.time()
    pilot = os.environ.get('CAUSAL_BUDGET_QUICK') == '1'
    NBASE = 20_000 if pilot else 1_000_000
    specs = []
    for name, (d, i, j, edges, base) in FAMILIES.items():
        c = min_cut(edges, d, i, j)
        specs.append((name, NBASE * (2 if c >= 4 else 1)))
    jobs = []
    for k, (name, N) in enumerate(specs):
        part = PART if not pilot else N
        for s in range(0, N, part):
            jobs.append((name, min(part, N - s), 30_000 + 1000 * k + s // part))
    nER = 20_000 if pilot else 250_000
    erjobs = [(6, nER, 31_000 + q, 1) for q in range(4)] + [(6, nER, 31_100 + q, 3) for q in range(4)]
    with Pool(int(os.environ.get('CAUSAL_BUDGET_WORKERS', 12))) as pool:
        er_async = pool.map_async(run_er, erjobs)
        parts = pool.map(run_fixed, jobs)
        erparts = er_async.get()
    print(f'sampling done {time.time() - t0:.0f}s', flush=True)
    if pilot:
        return
    merged = {}
    for name, N, K, lw in parts:
        e = merged.setdefault(name, [0, [], []])
        e[0] += N; e[1].append(K); e[2].append(lw)
    rng = np.random.default_rng(20261203)
    rows = []

    def report(label, c, N, K, lw, extra=''):
        r = analyse(K, np.exp(lw), N, c, rng)
        rows.append(dict(name=label, c=c, N=N, **{k: v for k, v in r.items()}))
        pr, se, lg = r['primary'], r['secondary'], r['log']

        def f(q):
            if 'a' not in q:
                return 'n/a'
            return (f"{q['a']:.3f} [{q['lo']:.3f},{q['hi']:.3f}] ESS@min={q['ess'][0]:.0f} "
                    f"{'PASS' if q['pass_'] else 'FAIL'}{'' if q['ok'] else ' (ESS<100: not counted)'}")
        lgs = ('n/a' if 'm' not in lg else
               f"m={lg['m']:.2f} [{lg['lo']:.2f},{lg['hi']:.2f}] RSS A/B={lg['rssA']:.2e}/{lg['rssB']:.2e} "
               f"ESS@1e-10={lg['ess'][0]:.0f}{'' if lg['ok'] else ' (not counted)'}")
        print(f"{label:28s} c={c} c/4={c/4:.2f} N={N:.1e} {extra}\n    primary {f(pr)}\n"
              f"    secondary {f(se)}\n    log check {lgs}\n"
              f"    ESS on log grid: {[int(v) for v in lg['ess']]}", flush=True)

    for name, (N, K, lw) in merged.items():
        d, i, j, edges, base = FAMILIES[name]
        c = min_cut(edges, d, i, j)
        report(name, c, N, np.concatenate(K), np.concatenate(lw),
               f'paths={paths_count(edges, d, i, j)} base={base} mincuts={len(minimum_cuts(edges, d, i, j))}')
    ermerge = {}
    for d, cmin, Nd, counts, K, lw, cs in erparts:
        e = ermerge.setdefault((d, cmin), [0, np.zeros(d, int), [], [], []])
        e[0] += Nd; e[1] += counts; e[2].append(K); e[3].append(lw); e[4].append(cs)
    for (d, cmin), (Nd, counts, K, lw, cs) in sorted(ermerge.items()):
        K, lw, cs = map(np.concatenate, (K, lw, cs))
        for c in range(cmin, d):
            sel = cs == c
            if sel.sum() < 10:
                continue
            report(f'ER d{d} (c>={cmin} run) c={c}', c, int(Nd), K[sel], lw[sel],
                   f'graphs with this c: {counts[c]}')
    json.dump(dict(rows=rows, seconds=time.time() - t0), open(os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results', 'tails_ancestry.json'), 'w'),
        indent=1, default=float)
    print(f'total {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
