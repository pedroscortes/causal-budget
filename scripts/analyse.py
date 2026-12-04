"""Estimates, decision rules, figures and tables.

Reads raw/fig1.npz, raw/fig2.npz, results/table1_raw.json, results/bench_cuts.json and the
ancestry tail-law results (results/tails_ancestry.json). Writes
results/summary.json, figures/fig1_tails.pdf, figures/fig2_stopping.pdf, tables/table1_test.tex,
tables/table2_benchmark_cuts.tex.
"""
import os
import sys
import json
import numpy as np
from scipy.stats import beta as beta_dist

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from causal_budget.sim import grid_times, beta_grid, kl_bern, bound_grid, poisson_boot, tail_and_ess, ALPHA  # noqa

RAW, RES = os.path.join(HERE, 'raw'), os.path.join(HERE, 'results')
FIG, TAB = os.path.join(HERE, 'figures'), os.path.join(HERE, 'tables')
S1 = os.path.join(HERE, 'results', 'tails_ancestry.json')
BOOT_SEED = 20261205
ESS_MIN = 100
EPS_P = np.logspace(-8, -4, 9)           # Figure 1(a) fit grid
EPS_PLOT = np.logspace(-10, -4, 25)      # Figure 1(a) plotted grid
TOL_K, TOL_TAU = 0.05, 0.10
FANS2 = (2, 4, 5, 8)
FANS1 = (1, 2, 4, 5, 8)

# colours (dataviz reference palette): ancestry blue, direction orange, total effect aqua;
# fans on the ordinal blue ramp (more paths, darker), ramp steps 250, 400, 550, 700
C_ANC, C_DIR, C_TAU = '#2a78d6', '#eb6834', '#1baf7a'
C_FAN = {2: '#86b6ef', 4: '#3987e5', 5: '#1c5cab', 8: '#0d366b'}
INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'


def ols_slope(x, y):
    return float(np.polyfit(x, y, 1)[0])


# ---------------------------------------------------------------- Figure 1(a)
def analyse_fig1(rng, fname='fig1.npz'):
    z = np.load(os.path.join(RAW, fname))
    N = int(z['N']); wt = np.exp(z['logw'])
    fail = z['K_tau'] < 0
    out = {}
    for name, key, pred in (('ancestry', 'K_anc', 1.25), ('direction', 'K_dir', 0.5),
                            ('total effect', 'K_tau', 0.5)):
        x = z[key].copy()
        if key == 'K_tau':
            x[fail] = np.inf
        P, ess = tail_and_ess(x, wt, N, EPS_P)
        bs = poisson_boot(x, wt, N, EPS_P, rng)
        bs = bs[(bs > 0).all(1)]
        sl = np.array([ols_slope(np.log(EPS_P), np.log(b)) for b in bs])
        a = ols_slope(np.log(EPS_P), np.log(P))
        fw = float(wt[fail].sum() / N) if key == 'K_tau' else 0.0
        counted = bool(ess.min() >= ESS_MIN and fw <= 0.01 * P[0])
        Pp, essp = tail_and_ess(x, wt, N, EPS_PLOT)
        out[name] = dict(pred=pred, slope=a, lo=float(np.percentile(sl, 2.5)),
                         hi=float(np.percentile(sl, 97.5)), min_ess=float(ess.min()), counted=counted,
                         passed=bool(counted and abs(a - pred) <= TOL_K), fail_weight=fw,
                         n_fail=int(fail.sum()) if key == 'K_tau' else 0,
                         P_plot=Pp.tolist(), ess_plot=essp.tolist(), P_fit=P.tolist())
    out['N'] = N
    return out


# ---------------------------------------------------------------- Figure 1(b): ancestry slopes against the cut
def analyse_s1():
    rows = json.load(open(S1))['rows']
    pts = []
    for r in rows:
        if 'Laplace' in r['name']:
            base = 'Laplace'
        else:
            base = 'Gaussian'
        for grid in ('primary', 'secondary'):
            g = r[grid]
            if 'a' in g and min(g['ess']) >= ESS_MIN:
                pts.append(dict(name=r['name'], c=r['c'], grid=grid, slope=g['a'], lo=g['lo'], hi=g['hi'],
                                base=base, passed=bool(abs(g['a'] - r['c'] / 4) <= TOL_K)))
                break
    return pts


# ---------------------------------------------------------------- Figure 2
def analyse_fig2(rng, fname='fig2.npz', fans=FANS2):
    z = np.load(os.path.join(RAW, fname))
    out = {}
    for k in fans:
        d = k + 2
        N = int(z[f'N_{k}']); tau = z[f'tau_{k}']; wt = np.exp(z[f'logw_{k}'])
        t_all = grid_times(d, 60); b_all = beta_grid(d, 60)
        fit_r = np.flatnonzero((b_all / t_all >= 1e-8) & (b_all / t_all <= 1e-4))
        R = int(fit_r.max())
        t, b = t_all[:R + 1], b_all[:R + 1]
        P = np.array([wt[tau > s].sum() / N for s in t])
        ess = np.array([wt[tau > s].sum() ** 2 / max((wt[tau > s] ** 2).sum(), 1e-300) for s in t])
        capped = np.array([(wt * np.minimum(tau, s)).sum() / N for s in t])
        x = np.log(t[fit_r] / b[fit_r])
        a = ols_slope(x, np.log(P[fit_r]))
        a_plain = ols_slope(np.log(t[fit_r]), np.log(P[fit_r]))
        bs = poisson_boot(tau, wt, N, t[fit_r], rng, upper=True)
        bs = bs[(bs > 0).all(1)]
        sl = np.array([ols_slope(x, np.log(q)) for q in bs])
        counted = bool(ess[fit_r].min() >= ESS_MIN)
        out[str(k)] = dict(c=k, d=d, N=N, pred=-k / 4, slope=a, slope_plain=a_plain,
                           lo=float(np.percentile(sl, 2.5)), hi=float(np.percentile(sl, 97.5)),
                           min_ess=float(ess[fit_r].min()), counted=counted,
                           passed=bool(counted and abs(a + k / 4) <= TOL_TAU), nan_evals=int(z[f'nan_{k}']),
                           t=t.tolist(), beta=b.tolist(), fit_r=fit_r.tolist(), P=P.tolist(),
                           ess=ess.tolist(), capped=capped.tolist())
    return out


def dichotomy(f):
    out = dict(F5_below=bool(f['5']['hi'] < -1), F8_below=bool(f['8']['hi'] < -1),
               F2_above=bool(f['2']['lo'] > -1))
    out['passed'] = all(out.values())
    return out


# ---------------------------------------------------------------- Table 1
def analyse_table1(rng):
    raw = json.load(open(os.path.join(RES, 'table1_raw.json')))['data']
    kl = kl_bern()
    out = {}
    for k in FANS1:
        d = k + 2
        fs = [r for r in raw['false'] if r['k'] == k][0]
        x, n = fs['stops'], fs['n']
        cp_hi = float(beta_dist.ppf(0.975, x + 1, n - x)) if x < n else 1.0
        ms = [r for r in raw['mean'] if r['k'] == k]
        Ks = np.array([row['K'] for m in ms for row in m['rows']])
        Et = np.array([row['mean_tau'] for m in ms for row in m['rows']])
        cens = sum(row['censored'] for m in ms for row in m['rows'])
        lower = Ks * Et / kl
        upper = Et / bound_grid(Ks, d)
        q = [r for r in raw['quant'] if r['k'] == k][0]
        mt = np.array(q['mean_tau'])
        q90 = float(np.quantile(mt, 0.90, method='inverted_cdf'))
        q99 = float(np.quantile(mt, 0.99, method='inverted_cdf'))
        bsr = []
        for _ in range(1000):
            s = mt[rng.integers(0, mt.size, mt.size)]
            bsr.append(np.log10(np.quantile(s, 0.99, method='inverted_cdf')
                                / np.quantile(s, 0.90, method='inverted_cdf')))
        lr = float(np.log10(q99 / q90))
        cens_w = int(np.sum(~np.isfinite(mt)))
        out[str(k)] = dict(
            c=k, d=d,
            false_stops=x, false_n=n, false_T=fs['T'], false_cp_hi=cp_hi,
            false_passed=bool(cp_hi <= ALPHA), false_nan=fs['nan'],
            KEtau_min=float((Ks * Et).min()), KEtau_max=float((Ks * Et).max()),
            KEtau_by_target={str(m['target']): [float(row['K'] * row['mean_tau']) for row in m['rows']]
                             for m in ms},
            lower_ratio_min=float(lower.min()), upper_ratio_max=float(upper.max()),
            mean_censored=int(cens), mean_skipped=int(sum(m['skipped'] for m in ms)),
            mean_passed=bool(lower.min() >= 1 and upper.max() <= 1 and cens == 0),
            q90=q90, q99=q99, log10_ratio=lr, log10_ratio_lo=float(np.percentile(bsr, 2.5)),
            log10_ratio_hi=float(np.percentile(bsr, 97.5)), log10_pred=4 / k,
            quant_censored_w=cens_w, quant_n=int(mt.size), quant_T=q['T'],
            quant_passed=bool(2 / k <= lr <= 6 / k and cens_w < 0.01 * mt.size))
    return out


# ---------------------------------------------------------------- benchmark cuts
DEMO = {'sachs': (11, 22, [12, 9, 1, 0, 0]), 'asia': (8, 18, [17, 1, 0, 0, 0]),
        'child': (20, 64, [57, 7, 0, 0, 0]), 'insurance': (27, 168, [99, 63, 6, 0, 0]),
        'alarm': (37, 223, [215, 8, 0, 0, 0]), 'hepar2': (70, 635, [568, 66, 1, 0, 0]),
        'andes': (223, 9658, [9403, 226, 26, 2, 1]), 'ecoli70': (46, 203, [171, 27, 5, 0, 0]),
        'arth150': (107, 418, [352, 48, 11, 6, 1])}


def bucket(counts):
    c = {int(a): v for a, v in counts.items()}
    return [c.get(1, 0), c.get(2, 0), c.get(3, 0), c.get(4, 0), sum(v for a, v in c.items() if a >= 5)]


def analyse_bench():
    rows = json.load(open(os.path.join(RES, 'bench_cuts.json')))
    ok = True
    for r in rows:
        b = bucket(r['counts'])
        r['buckets'] = b
        if r['name'] in DEMO:
            ok &= DEMO[r['name']] == (r['d'], r['pairs'], b)
        else:
            ok &= b[4] == 0
    tot = sum(r['pairs'] for r in rows)
    return dict(rows=rows, total_pairs=tot, c1=sum(r['buckets'][0] for r in rows),
                c5=sum(r['buckets'][4] for r in rows), reproduced=bool(ok))


# ---------------------------------------------------------------- figures
def setup_mpl():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        'font.family': 'serif', 'font.serif': ['STIXGeneral', 'DejaVu Serif'], 'mathtext.fontset': 'stix',
        'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9, 'legend.fontsize': 8,
        'xtick.labelsize': 8, 'ytick.labelsize': 8, 'axes.edgecolor': INK2, 'axes.labelcolor': INK,
        'xtick.color': INK2, 'ytick.color': INK2, 'axes.linewidth': 0.6, 'lines.linewidth': 1.6,
        'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42,
        'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.5, 'axes.axisbelow': True,
        'legend.frameon': False})
    return plt


def fig1_plot(f1, s1):
    plt = setup_mpl()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.3, 2.75), gridspec_kw=dict(wspace=0.34))
    ax.axvspan(EPS_P[0], EPS_P[-1], color='#f1f0ec', lw=0, zorder=0)
    labels = {'ancestry': ('$i$ is an ancestor of $j$', C_ANC, 'o'),
              'direction': ('the edge points $i \\to j$', C_DIR, 's'),
              'total effect': ('the total effect is nonzero', C_TAU, '^')}
    for name, (lab, col, mk) in labels.items():
        r = f1[name]
        P = np.array(r['P_plot']); ess = np.array(r['ess_plot'])
        good = (P > 0) & (ess >= ESS_MIN)
        ax.loglog(EPS_PLOT[good], P[good], color=col, marker=mk, ms=3.2, lw=1.4,
                  label=f'{lab}: slope {r["slope"]:.2f} (theory {r["pred"]:g})')
        # reference slope through the fitted value at eps = 1e-6
        Pm = np.exp(np.interp(np.log(1e-6), np.log(EPS_P), np.log(r['P_fit'])))
        xx = np.array([1e-10, 1e-4])
        ax.loglog(xx, Pm * (xx / 1e-6) ** r['pred'], color=col, lw=0.8, ls=(0, (3, 2)), zorder=1)
    ax.set_xlabel('$\\varepsilon$')
    ax.set_ylabel('$P(K < \\varepsilon)$')
    ax.set_xlim(1e-10, 1e-4)
    ax.set_title('(a) Fan $F_4$ with the edge $i \\to j$ ($c = 5$)', loc='left')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.24), ncol=1, handlelength=2.2)
    cs = np.arange(1, 7)
    bx.fill_between([0.6, 6.4], [0.6 / 4 - TOL_K, 6.4 / 4 - TOL_K], [0.6 / 4 + TOL_K, 6.4 / 4 + TOL_K],
                    color='#f1f0ec', lw=0)
    bx.plot([0.6, 6.4], [0.15, 1.6], color=INK2, lw=0.8, ls=(0, (3, 2)), label='$c/4$')
    by_c = {}
    for p in s1:
        by_c.setdefault(p['c'], []).append(p)
    for c, ps in by_c.items():
        off = np.linspace(-0.18, 0.18, len(ps)) if len(ps) > 1 else [0.0]
        for o, p in zip(off, ps):
            filled = p['grid'] == 'primary'
            mk = 'D' if p['base'] == 'Laplace' else 'o'
            bx.errorbar(c + o, p['slope'], yerr=[[p['slope'] - p['lo']], [p['hi'] - p['slope']]],
                        fmt=mk, ms=3.6, color=C_ANC, mfc=C_ANC if filled else 'white', mew=1.0,
                        elinewidth=0.8, capsize=0)
    bx.set_xticks(cs)
    bx.set_xlabel('minimum edge cut $c$')
    bx.set_ylabel('fitted exponent of $P(K < \\varepsilon)$')
    bx.set_title('(b) Ancestry exponent against the cut', loc='left')
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=INK2, lw=0.8, ls=(0, (3, 2))),
         Line2D([], [], color=C_ANC, marker='o', ls='', ms=3.6),
         Line2D([], [], color=C_ANC, marker='D', ls='', ms=3.6),
         Line2D([], [], color=C_ANC, marker='o', ls='', ms=3.6, mfc='white')]
    bx.legend(h, ['$c/4$ (band $\\pm 0.05$)', 'Gaussian weights', 'Laplace weights',
                  'fit on $\\varepsilon \\in [10^{-10}, 10^{-6}]$'],
              loc='upper center', bbox_to_anchor=(0.5, -0.24), ncol=2, handlelength=1.6, columnspacing=1.0)
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, 'fig1_tails.pdf'), bbox_inches='tight')
    plt.close(fig)


def fig2_plot(f2):
    plt = setup_mpl()
    fig, ax = plt.subplots(figsize=(6.3, 3.9))
    lo = min(f2[str(k)]['t'][f2[str(k)]['fit_r'][0]] for k in FANS2)
    hi = max(f2[str(k)]['t'][f2[str(k)]['fit_r'][-1]] for k in FANS2)
    ax.axvspan(lo, hi, color='#f1f0ec', lw=0, zorder=0)
    for k in FANS2:
        r = f2[str(k)]
        t = np.array(r['t']); P = np.array(r['P']); ess = np.array(r['ess'])
        good = (P > 0) & (ess >= ESS_MIN)
        ax.loglog(t[good], P[good], color=C_FAN[k], marker='o', ms=3.0, lw=1.4,
                  label=f'$F_{{{k}}}$ ($c = {k}$): slope ${r["slope"]:.2f}$ (theory $-{k}/4$)')
    r4 = f2['4']
    t0 = r4['t'][r4['fit_r'][0]]; P0 = r4['P'][r4['fit_r'][0]]
    xx = np.array([1e2, 1e11])
    ax.loglog(xx, P0 * (xx / t0) ** -1.0, color=INK2, lw=0.9, ls=(0, (3, 2)),
              label='slope $-1$: steeper tails have finite average cost')
    ymin = min(min(p for p, e in zip(f2[str(k)]['P'], f2[str(k)]['ess']) if p > 0 and e >= ESS_MIN)
               for k in FANS2)
    ax.set_xlim(1e1, 1e10)
    ax.set_ylim(10 ** np.floor(np.log10(ymin) - 0.5), 3)
    ax.set_xlabel('number of observations $T$')
    ax.set_ylabel('$P(\\tau > T)$')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.17), ncol=2, handlelength=2.0, columnspacing=1.2)
    ins = ax.inset_axes([0.09, 0.13, 0.34, 0.33])
    for k in FANS2:
        r = f2[str(k)]
        ins.loglog(r['t'], r['capped'], color=C_FAN[k], lw=1.2)
    ins.set_xlim(1e1, 1e10)
    ins.set_xticks([1e2, 1e5, 1e8])
    ins.set_title('capped average $E[\\min(\\tau, T)]$ against $T$', fontsize=8, loc='left', pad=3)
    ins.tick_params(labelsize=7)
    ins.grid(True, color=GRID, lw=0.4)
    ins.set_facecolor('white')
    fig.savefig(os.path.join(FIG, 'fig2_stopping.pdf'), bbox_inches='tight')
    plt.close(fig)


# ---------------------------------------------------------------- tables
def sci(x):
    e = int(np.floor(np.log10(x)))
    m = x / 10 ** e
    if e < 4:
        return f'{x:.3g}' if x < 1000 else f'{x:,.0f}'.replace(',', '\\,')
    return f'${m:.2g} \\times 10^{{{e}}}$'.replace('.0 ', ' ')


def table1_tex(t1):
    kl = kl_bern()
    lines = [r'\begin{tabular}{rrrrrrr}', r'\toprule',
             r'$c$ & false stops & $K\,E_w[\tau]$ & $E_w[\tau]/\text{bound}$ & 90\% budget & 99\% budget & ratio (theory) \\',
             r'\midrule']
    for k in FANS1:
        r = t1[str(k)]
        lines.append(f"{k} & {r['false_stops']}/{r['false_n']} & {r['KEtau_min']:.0f}--{r['KEtau_max']:.0f} & "
                     f"{sci(r['upper_ratio_max'])} & {sci(r['q90'])} & {sci(r['q99'])} & "
                     f"{sci(10 ** r['log10_ratio'])} ({sci(10 ** r['log10_pred'])}) \\\\")
    lines += [r'\bottomrule', r'\end{tabular}']
    note = (f'% kl(1 - alpha, alpha) = {kl:.3g} at alpha = {ALPHA}; generated by sim/analyse.py\n')
    os.makedirs(TAB, exist_ok=True)
    open(os.path.join(TAB, 'table1_test.tex'), 'w').write(note + '\n'.join(lines) + '\n')


NAMES = {'sachs': 'Sachs', 'asia': 'ASIA', 'child': 'CHILD', 'insurance': 'INSURANCE', 'alarm': 'ALARM',
         'win95pts': 'WIN95PTS', 'hepar2': 'HEPAR2', 'andes': 'ANDES', 'ecoli70': 'ECOLI70',
         'magic-niab': 'MAGIC-NIAB', 'magic-irri': 'MAGIC-IRRI', 'arth150': 'ARTH150'}


def table2_tex(b):
    lines = [r'\begin{tabular}{lrrrrrrr}', r'\toprule',
             r'Network & $d$ & ancestral pairs & $c = 1$ & $c = 2$ & $c = 3$ & $c = 4$ & $c \geq 5$ \\',
             r'\midrule']
    for r in b['rows']:
        lines.append(f"{NAMES[r['name']]} & {r['d']} & {r['pairs']:,} & ".replace(',', '\\,')
                     + ' & '.join(f'{v:,}'.replace(',', '\\,') for v in r['buckets']) + r' \\')
    tb = [sum(r['buckets'][q] for r in b['rows']) for q in range(5)]
    lines += [r'\midrule', f"Total & & {b['total_pairs']:,} & ".replace(',', '\\,')
              + ' & '.join(f'{v:,}'.replace(',', '\\,') for v in tb) + r' \\', r'\bottomrule', r'\end{tabular}']
    open(os.path.join(TAB, 'table2_benchmark_cuts.tex'), 'w').write(
        '% generated by sim/analyse.py from sim/results/bench_cuts.json\n' + '\n'.join(lines) + '\n')


def main():
    rng = np.random.default_rng(BOOT_SEED)
    f1 = analyse_fig1(rng)
    s1 = analyse_s1()
    f2 = analyse_fig2(rng)
    f2['dichotomy'] = dichotomy(f2)
    t1 = analyse_table1(rng)
    b = analyse_bench()
    shared = os.path.exists(os.path.join(RAW, 'fig1_shared.npz'))
    if shared:     # shared-scale sampler runs
        f1a = analyse_fig1(rng, 'fig1_shared.npz')
        f2a = analyse_fig2(rng, 'fig2_shared.npz', (5, 8))
        f2_fig = {**{k: f2[k] for k in ('2', '4')}, **f2a}
        f2a['dichotomy'] = dichotomy(f2_fig)
    else:
        f1a, f2a, f2_fig = f1, None, f2
    fig1_plot(f1a, s1)
    fig2_plot(f2_fig)
    table1_tex(t1)
    table2_tex(b)
    def slim(f):
        return {k: ({q: v for q, v in r.items() if q not in ('P_plot', 'ess_plot')} if isinstance(r, dict) else r)
                for k, r in f.items()}
    json.dump(dict(fig1a=slim(f1), fig1a_shared=slim(f1a) if shared else None, fig1b=s1, fig2=f2, fig2_shared=f2a,
                   table1=t1, bench=b), open(os.path.join(RES, 'summary.json'), 'w'), indent=1, default=float)
    for lab, f in (('per-edge scales', f1), ('shared scale', f1a if shared else None)):
        if f is None:
            continue
        print(f'Figure 1(a), {lab}:')
        for name in ('ancestry', 'direction', 'total effect'):
            r = f[name]
            print(f"  {name:13s} slope {r['slope']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}] theory {r['pred']} "
                  f"minESS {r['min_ess']:.0f} counted {r['counted']} PASS {r['passed']}")
        print(f"  K_tau failures: {f['total effect']['n_fail']} (weight/N {f['total effect']['fail_weight']:.1e},"
              f" P at 1e-8 {f['total effect']['P_fit'][0]:.1e})")
    print('Figure 1(b): ' + ', '.join(f"{p['name']} c={p['c']} {p['grid']} {p['slope']:.3f}"
                                                   f" {'PASS' if p['passed'] else 'FAIL'}" for p in s1))
    print('Figure 2:')
    for k in FANS2:
        r = f2[str(k)]
        print(f"  F_{k}: slope {r['slope']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}] (plain {r['slope_plain']:.3f}) "
              f"theory {r['pred']:.2f} minESS {r['min_ess']:.0f} counted {r['counted']} PASS {r['passed']} "
              f"nan evals {r['nan_evals']}")
    print(f"  dichotomy rule: {f2['dichotomy']}")
    if shared:
        print('Figure 2, shared-scale sampler:')
        for k in (5, 8):
            r = f2a[str(k)]
            print(f"  F_{k}: slope {r['slope']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}] (plain {r['slope_plain']:.3f}) "
                  f"theory {r['pred']:.2f} minESS {r['min_ess']:.0f} counted {r['counted']} PASS {r['passed']} "
                  f"nan evals {r['nan_evals']}")
        print(f"  dichotomy rule (F_2 per-edge, F_5 and F_8 shared-scale): {f2a['dichotomy']}")
    print('Table 1:')
    for k in FANS1:
        r = t1[str(k)]
        print(f"  c={k}: false {r['false_stops']}/{r['false_n']} (CP hi {r['false_cp_hi']:.4f}) PASS {r['false_passed']}; "
              f"K E tau {r['KEtau_min']:.1f}-{r['KEtau_max']:.1f}, min ratio to lower {r['lower_ratio_min']:.1f}, "
              f"max ratio to bound {r['upper_ratio_max']:.2e}, censored {r['mean_censored']} PASS {r['mean_passed']}; "
              f"Q90 {r['q90']:.3g} Q99 {r['q99']:.3g} log10 ratio {r['log10_ratio']:.2f} "
              f"[{r['log10_ratio_lo']:.2f}, {r['log10_ratio_hi']:.2f}] theory {r['log10_pred']:.2f} "
              f"censored w {r['quant_censored_w']} PASS {r['quant_passed']}")
    print(f"Benchmark: reproduced {b['reproduced']}; pairs {b['total_pairs']}, c=1 {b['c1']}, c>=5 {b['c5']}")


if __name__ == '__main__':
    main()
