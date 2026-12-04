"""Figure 1 of the article: the running example and the budget law.

(a) Three graphs from i to j: F_4^+ (four paths i -> m_a -> j and the edge i -> j) with a minimum cut of five edges
    highlighted; the diamond (two paths, no vertex on every path); the bowtie (two triangles sharing the vertex v, which
    lies on every path). (b) The budget that covers a share 1 - delta of the weights, proportional to delta^(-4/c),
    normalised to one at delta = 0.1, for c = 1, ..., 5.

Usage: python3 scripts/make_fig_mechanism.py [output.pdf]   (default figures/fig_mechanism.pdf)
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'
C_CUT = '#2a78d6'
RAMP = {1: '#9ec5f4', 2: '#5598e7', 3: '#2a78d6', 4: '#1c5cab', 5: '#0d366b'}

plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['STIXGeneral', 'DejaVu Serif'], 'mathtext.fontset': 'stix',
    'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9, 'legend.fontsize': 8,
    'xtick.labelsize': 8, 'ytick.labelsize': 8, 'axes.edgecolor': INK2, 'axes.labelcolor': INK,
    'xtick.color': INK2, 'ytick.color': INK2, 'axes.linewidth': 0.6, 'lines.linewidth': 1.6,
    'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42,
})


def draw_graph(ax, pos, edges, cut=(), labels=None, title='', note=''):
    for (u, v, rad) in edges:
        col = C_CUT if (u, v) in cut else INK2
        lw = 1.6 if (u, v) in cut else 0.9
        ax.add_patch(FancyArrowPatch(pos[u], pos[v], arrowstyle='-|>', mutation_scale=7, color=col, lw=lw,
                                     shrinkA=7, shrinkB=7, connectionstyle=f'arc3,rad={rad}', zorder=1))
    for n, (x, y) in pos.items():
        ax.scatter([x], [y], s=95, color='white', edgecolor=INK, lw=0.8, zorder=2)
        ax.text(x, y, (labels or {}).get(n, n), ha='center', va='center', fontsize=7.5, zorder=3)
    ax.set_title(title, fontsize=9, pad=2)
    ax.text(0.5, -0.04, note, transform=ax.transAxes, ha='center', va='top', fontsize=8, color=INK)
    ax.set_xlim(-0.25, 2.25)
    ax.set_ylim(-1.75, 1.75)
    ax.set_aspect('equal')
    ax.axis('off')


def main(out):
    fig = plt.figure(figsize=(6.3, 2.35))
    gs = fig.add_gridspec(1, 3, wspace=0.08, left=0.01, right=0.6, bottom=0.2, top=0.88)

    # F_4^+: i at (0,0), j at (2,0), m_1..m_4 at x = 1
    ys = [1.35, 0.45, -0.45, -1.35]
    pos = {'i': (0, 0), 'j': (2, 0)}
    pos.update({f'm{a}': (1, y) for a, y in enumerate(ys, 1)})
    edges = [('i', f'm{a}', 0) for a in range(1, 5)] + [(f'm{a}', 'j', 0) for a in range(1, 5)] + [('i', 'j', 0)]
    cut = {(f'm{a}', 'j') for a in range(1, 5)} | {('i', 'j')}
    lab = {'i': '$i$', 'j': '$j$', **{f'm{a}': f'$m_{a}$' for a in range(1, 5)}}
    draw_graph(fig.add_subplot(gs[0]), pos, edges, cut, lab, title='$F_4^+$, $c=5$',
               note='ancestry: $\\varepsilon^{5/4}$')

    # diamond: i -> a -> j, i -> b -> j
    pos = {'i': (0, 0), 'a': (1, 0.9), 'b': (1, -0.9), 'j': (2, 0)}
    edges = [('i', 'a', 0), ('i', 'b', 0), ('a', 'j', 0), ('b', 'j', 0)]
    draw_graph(fig.add_subplot(gs[1]), pos, edges, (), {'i': '$i$', 'a': '', 'b': '', 'j': '$j$'},
               title='diamond, $c=2$', note='total effect: $\\varepsilon^{1/2}$')

    # bowtie: two triangles sharing v
    pos = {'i': (0, 0), 'u': (0.5, 0.9), 'v': (1, 0), 'w': (1.5, 0.9), 'j': (2, 0)}
    edges = [('i', 'u', 0), ('u', 'v', 0), ('i', 'v', 0), ('v', 'w', 0), ('w', 'j', 0), ('v', 'j', 0)]
    draw_graph(fig.add_subplot(gs[2]), pos, edges, (), {'i': '$i$', 'u': '', 'v': '$v$', 'w': '', 'j': '$j$'},
               title='bowtie, $c=2$', note='total effect: $\\varepsilon^{1/2}\\log(1/\\varepsilon)$')

    # budget curves
    ax = fig.add_axes([0.71, 0.2, 0.2, 0.68])
    delta = np.logspace(-1, -3, 200)
    for c in range(1, 6):
        n = (delta / 0.1) ** (-4.0 / c)
        ls = (0, (3, 2)) if c == 4 else '-'
        ax.loglog(delta, n, color=RAMP[c], lw=1.6, ls=ls)
        nudge = {4: 1.7, 5: 0.6}.get(c, 1.0)
        ax.text(delta[-1] * 0.85, n[-1] * nudge, f'$c={c}$', ha='left', va='center', fontsize=8, color=INK)
    ax.set_xlim(0.1, 1e-3)
    ax.set_xlabel('uncovered share $\\delta$ of weights')
    ax.set_ylabel('budget (1 at $\\delta=0.1$)')
    ax.grid(True, color=GRID, lw=0.5, which='major')
    ax.set_axisbelow(True)
    ax.set_title('budget $\\propto\\delta^{-4/c}$', fontsize=9, pad=2)
    fig.text(0.005, 0.95, '(a)', fontsize=9)
    fig.text(0.63, 0.95, '(b)', fontsize=9)
    os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
    fig.savefig(out)
    print('wrote', out)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join('figures', 'fig_mechanism.pdf'))
