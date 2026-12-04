"""Exploratory simulation: tail law of the separation K for the claim 'i is an ancestor of j'.

Fits the exponent a in P(K < eps) ~ eps^a by log-log regression on a fixed eps grid,
with Poisson-bootstrap 95% intervals, and compares a with c/4 (c = minimum directed
i->j edge cut), c/2 and (number of i->j paths)/4. Edge weights N(0,1); probabilities are
estimated by importance sampling (each weight drawn from a defensive mixture of N(0,1)
and a density with mass concentrated near zero, identical for every edge), cross-checked
by plain Monte Carlo on three families.

Run: systemd-run --user --scope -p MemoryMax=8G python3 scripts/tails_exploratory.py
"""
import sys, os, time, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from multiprocessing import Pool
from causal_budget.separation import (K_anc, K_anc_mp, draw_weights, draw_cutmix, min_cut, minimum_cuts, paths_count,
                      minimal_cuts)

EPS = np.logspace(-8, -4, 9)          # primary fit range for P(K < eps)
EPS_LO = np.logspace(-10, -6, 9)      # secondary range (robustness)
PART = 250_000                        # samples per worker job
CHUNK = 100_000
B = 400

E = lambda s: [tuple(map(int, e.split('>'))) for e in s.split()]
FAMILIES = {
    # name: (d, i, j, edges)
    'chain d4':            (4, 0, 3, E('0>1 1>2 2>3')),
    'chain d6':            (6, 0, 5, E('0>1 1>2 2>3 3>4 4>5')),
    'bottleneck d6':       (6, 0, 5, E('0>1 1>2 1>3 1>4 2>5 3>5 4>5')),
    'confounded chain d4': (4, 0, 3, E('2>0 2>1 2>3 0>1 1>3')),
    'diamond d4':          (4, 0, 3, E('0>1 0>2 1>3 2>3')),
    'chain+direct d4':     (4, 0, 3, E('0>1 1>2 2>3 0>3')),
    'confounded c2 d5':    (5, 0, 4, E('3>0 3>4 0>1 1>4 0>2 2>4 3>1')),
    'complete d4':         (4, 0, 3, E('0>1 0>2 0>3 1>2 1>3 2>3')),
    'three paths d5':      (5, 0, 4, E('0>1 0>2 0>3 1>4 2>4 3>4 1>2 2>3')),
    'complete d5':         (5, 0, 4, [(a, b) for a in range(5) for b in range(a + 1, 5)]),
    'four paths d6':       (6, 0, 5, E('0>1 0>2 0>3 0>4 1>5 2>5 3>5 4>5')),
    'complete d6':         (6, 0, 5, [(a, b) for a in range(6) for b in range(a + 1, 6)]),
}
UNEQUAL = ['chain d4', 'diamond d4', 'complete d4', 'four paths d6']
PLAIN = ['chain d4', 'diamond d4', 'complete d4']


def run_fixed(args):
    name, N, seed, IS, unequal = args   # IS: 'cutmix', 'generic' or 'plain'
    d, i, j, edges = FAMILIES[name]
    rng = np.random.default_rng(seed)
    cuts = minimal_cuts(edges, d, i, j)
    eidx = {e: n for n, e in enumerate(edges)}
    cmin = min(len(C) for C in cuts)
    mincuts = [[eidx[e] for e in C] for C in cuts if len(C) == cmin]
    out = {k: [] for k in ('K', 'lw', 'beta', 's')}
    for start in range(0, N, CHUNK):
        n = min(CHUNK, N - start)
        if IS == 'cutmix':
            w, lw = draw_cutmix(rng, n, len(edges), mincuts)
        else:
            w, lw = draw_weights(rng, (n, len(edges)), IS == 'generic')
        M = np.zeros((n, d, d))
        for e, (a, b) in enumerate(edges):
            M[:, b, a] = w[:, e]
        D = np.exp(rng.uniform(np.log(.25), np.log(4), (n, d))) if unequal else None
        K = K_anc(M, i, j, D)
        beta = np.linalg.inv(np.eye(d)[None] - M)[:, j, i]
        s = np.min([(w[:, [eidx[e] for e in C]] ** 2).sum(1) for C in cuts], axis=0)
        keep = (K < 1e-4) | (beta ** 4 < 1e-4) | (s ** 2 < 1e-4)
        for k, v in (('K', K), ('lw', lw), ('beta', beta), ('s', s)):
            out[k].append(v[keep])
    return name, IS, unequal, N, {k: np.concatenate(v) for k, v in out.items()}


def run_er(args):
    d, N, seed, cmin = args
    rng = np.random.default_rng(seed)
    tri = [(a, b) for a in range(d) for b in range(a + 1, d)]
    cache = {}
    cutcache = {}
    Ks, lws, cs = [], [], []
    done = 0
    out_counts = np.zeros(d, int)
    while done < N:
        n = CHUNK
        masks = rng.random((n, len(tri))) < 0.5
        codes = masks @ (1 << np.arange(len(tri)))
        c = np.empty(n, int)
        for u in np.unique(codes):
            if u not in cache:
                es = [tri[t] for t in range(len(tri)) if u >> t & 1]
                cache[u] = min_cut(es, d, 0, d - 1)
            c[codes == u] = cache[u]
        ok = c >= cmin
        masks, c, codes = masks[ok], c[ok], codes[ok]
        m = ok.sum()
        w = np.zeros((m, len(tri)))
        lw = np.zeros(m)
        for u in np.unique(codes):
            if u not in cutcache:
                es = [tri[t] for t in range(len(tri)) if u >> t & 1]
                cs_ = minimum_cuts(es, d, 0, d - 1)
                pos = [t for t in range(len(tri)) if u >> t & 1]
                cutcache[u] = (pos, [[pos.index(tri.index(e)) for e in C] for C in cs_])
            pos, mc = cutcache[u]
            g = np.flatnonzero(codes == u)
            wg, lg = draw_cutmix(rng, g.size, len(pos), mc)
            w[np.ix_(g, pos)] = wg
            lw[g] = lg
        M = np.zeros((m, d, d))
        for t, (a, b) in enumerate(tri):
            M[:, b, a] = w[:, t]
        K = K_anc(M, 0, d - 1)
        keep = K < 1e-4
        Ks.append(K[keep]); lws.append(lw[keep]); cs.append(c[keep])
        done += m
        out_counts += np.bincount(c, minlength=d)
    return d, done, out_counts, np.concatenate(Ks), np.concatenate(lws), np.concatenate(cs)


def draw_lw_present(w, masks):
    from causal_budget.separation import GAMMA
    phi = np.exp(-w ** 2 / 2) / np.sqrt(2 * np.pi)
    aw = np.where(masks, np.abs(w), 0.5)
    h = np.where(aw <= 1, GAMMA / 2 * aw ** (GAMMA - 1), 0.0)
    lr = np.log(phi) - np.log(0.5 * phi + 0.5 * h)
    return (lr * masks).sum(1)


def fit(x, lw, N, eps, rng, minev=30):
    """Slope of log P(x < eps) vs log eps; Poisson bootstrap interval."""
    wt = np.exp(lw)
    P = np.array([wt[x < e].sum() / N for e in eps])
    ev = np.array([(x < e).sum() for e in eps])
    use = ev >= minev
    if use.sum() < 3:
        return None
    le, lp = np.log(eps[use]), np.log(P[use])
    a = np.polyfit(le, lp, 1)[0]
    sub = x < eps[use].max()
    xs, ws = x[sub], wt[sub]
    order = np.argsort(xs)
    xs, ws = xs[order], ws[order]
    pos = np.searchsorted(xs, eps[use])
    bs = []
    for _ in range(B):
        pw = rng.poisson(1.0, xs.size) * ws
        cs = np.concatenate([[0], np.cumsum(pw)])[pos]
        if np.any(cs <= 0):
            continue
        bs.append(np.polyfit(le, np.log(cs / N), 1)[0])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    ess = (ws[:pos[0]].sum() ** 2 / max((ws[:pos[0]] ** 2).sum(), 1e-300))
    return dict(a=a, lo=lo, hi=hi, P=P.tolist(), ev=ev.tolist(), eps_used=eps[use].tolist(),
                ess_low=float(ess))


def main():
    t0 = time.time()
    nn = int(os.environ.get('CAUSAL_BUDGET_N', 1_000_000))
    specs = []   # (name, N, IS, unequal)
    for name in FAMILIES:
        c = min_cut(FAMILIES[name][3], *FAMILIES[name][:3])
        specs.append((name, nn * (2 if c >= 4 else 1), 'cutmix', False))
        specs.append((name, nn // 2, 'generic', False))
    for name in UNEQUAL:
        specs.append((name, nn // 2, 'cutmix', True))
    for name in PLAIN:
        specs.append((name, nn * 3, 'plain', False))
    jobs = []
    for k, (name, N, IS, uneq) in enumerate(specs):
        for part in range(0, N, PART):
            jobs.append((name, min(PART, N - part), 1000 * k + part // PART, IS, uneq))
    erjobs = [(5, nn // 4, 7000 + q, 1) for q in range(4)] + \
             [(6, nn // 4, 7100 + q, 1) for q in range(4)] + \
             [(6, nn // 4, 7200 + q, 3) for q in range(4)]
    with Pool(int(os.environ.get('CAUSAL_BUDGET_WORKERS', 10))) as pool:
        er_async = pool.map_async(run_er, erjobs)
        parts = pool.map(run_fixed, jobs)
        erparts = er_async.get()
    print(f'sampling done {time.time() - t0:.0f}s', flush=True)
    merged = {}
    for name, IS, uneq, N, o in parts:
        key = (name, IS, uneq)
        if key not in merged:
            merged[key] = [0, {k: [] for k in o}]
        merged[key][0] += N
        for k in o:
            merged[key][1][k].append(o[k])
    res = [(k[0], k[1], k[2], v[0], {q: np.concatenate(a) for q, a in v[1].items()})
           for k, v in merged.items()]
    rng = np.random.default_rng(9)
    table = []

    def judge(f, c):
        return None if f is None else not (f['lo'] - 0.05 <= c / 4 <= f['hi'] + 0.05)

    def fmt(f):
        return 'n/a' if f is None else f"{f['a']:.3f} [{f['lo']:.3f},{f['hi']:.3f}]"

    for name, IS, uneq, N, o in res:
        d, i, j, edges = FAMILIES[name]
        c = min_cut(edges, d, i, j)
        npaths = paths_count(edges, d, i, j)
        lw = o['lw']
        fK = fit(o['K'], lw, N, EPS, rng)
        fK2 = fit(o['K'], lw, N, EPS_LO, rng)
        fB = fit(o['beta'] ** 4, lw, N, EPS, rng)
        fS = fit(o['s'] ** 2, lw, N, EPS, rng)
        tail = (o['K'] < 1e-6) & (o['K'] > 0)
        wt = np.exp(lw[tail])

        def wq(v, q):
            idx = np.argsort(v); cw = np.cumsum(wt[idx]) / wt.sum()
            return [round(float(v[idx][min(np.searchsorted(cw, qq), v.size - 1)]), 2) for qq in q]
        ok = tail.sum() > 20
        rs = wq(np.log10(o['K'][tail] / o['s'][tail] ** 2), [.01, .5, .99]) if ok else None
        rb = wq(np.log10(o['K'][tail] / o['beta'][tail] ** 4), [.01, .5, .99]) if ok else None
        bt = o['beta'] ** 4 < 1e-6
        wb = np.exp(lw[bt])
        frac = float(wb[o['K'][bt] < 1e-4].sum() / wb.sum()) if bt.sum() else None
        row = dict(name=name, IS=IS, unequal=uneq, N=N, d=d, c=c, paths=npaths,
                   K=fK, K_lo=fK2, beta4=fB, s2=fS, logKs2=rs, logKb4=rb,
                   frac_beta_small_K_small=frac, kill=judge(fK, c), kill_lo=judge(fK2, c))
        table.append(row)
        print(f"{name:20s} {IS:7s} uneq={uneq:d} N={N:.1e} c={c} paths={npaths:2d} "
              f"a={fmt(fK)} lo-range a={fmt(fK2)} c/4={c/4:.2f} kill={row['kill']}/{row['kill_lo']} "
              f"| beta4 a={fmt(fB)} s2 a={fmt(fS)} | log10 K/s2 {rs} | log10 K/b4 {rb} "
              f"| P(K<1e-4|b4<1e-6)={frac if frac is None else round(frac, 4)} "
              f"| ev={fK['ev'] if fK else None} ess={fK['ess_low'] if fK else 0:.0f}", flush=True)
    ermerge = {}
    for d, Nd, counts, K, lw, cs in erparts:
        cmin = 1 if counts[1:3].sum() > 0 else 3
        key = (d, cmin)
        if key not in ermerge:
            ermerge[key] = [0, np.zeros(d, int), [], [], []]
        e = ermerge[key]
        e[0] += Nd; e[1] += counts; e[2].append(K); e[3].append(lw); e[4].append(cs)
    for (d, cmin), (Nd, counts, K, lw, cs) in sorted(ermerge.items()):
        K, lw, cs = map(np.concatenate, (K, lw, cs))
        for c in range(max(cmin, 1), d):
            sel = cs == c
            f = fit(K[sel], lw[sel], Nd, EPS, rng)
            f2 = fit(K[sel], lw[sel], Nd, EPS_LO, rng)
            row = dict(name=f'ER p=0.5 d{d} (c>={cmin} run)', c=c, N=int(Nd),
                       n_graph_c=int(counts[c]), K=f, K_lo=f2, kill=judge(f, c), kill_lo=judge(f2, c))
            print(f"ER d{d} run c>={cmin}: c={c} n={counts[c]} a={fmt(f)} lo-range a={fmt(f2)} "
                  f"c/4={c/4:.2f} kill={row['kill']}/{row['kill_lo']} ev={f['ev'] if f else None}", flush=True)
            table.append(row)
        if cmin == 1:
            f = fit(K, lw, Nd, EPS, rng)
            print(f"ER d{d} mixture a={fmt(f)} (min c = 1 -> 0.25)")
            table.append(dict(name=f'ER p=0.5 d{d} mixture', K=f))
    # numerical validation of tail values against 60-digit arithmetic
    val = []
    vr = np.random.default_rng(3)
    for name in ['complete d6', 'four paths d6', 'chain d6', 'complete d5', 'diamond d4']:
        d, i, j, edges = FAMILIES[name]
        w, _ = draw_weights(vr, (50_000, len(edges)), True)
        M = np.zeros((w.shape[0], d, d))
        for e, (a, b) in enumerate(edges):
            M[:, b, a] = w[:, e]
        K = K_anc(M, i, j)
        for lo in np.logspace(-11, -4, 15):
            idx = np.flatnonzero((K > lo) & (K < lo * 10 ** 0.5))[:2]
            for n in idx:
                kmp = K_anc_mp(M[n], i, j)
                val.append((name, float(K[n]), kmp, abs(K[n] - kmp) / kmp))
    rel = np.array([v[3] for v in val])
    print(f'validation: {len(val)} tail samples, max rel err {rel.max():.2e}, '
          f'min K checked {min(v[2] for v in val):.2e}')
    json.dump(dict(table=table, validation=[list(v) for v in val], eps=EPS.tolist(),
                   seconds=time.time() - t0),
              open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results',
                                'tails_exploratory.json'), 'w'),
              indent=1, default=float)
    print(f'total {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
