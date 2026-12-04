"""Extract the DAG structures (edge lists only) of twelve bnlearn networks into bnlearn_structures.json.

Source: bnlearn.com/bnrepository (pages CC BY-SA 3.0, Marco Scutari); each network cites its source
publication. Discrete networks are BIF files; the Gaussian ones are converted from the R objects by
rds2txt.R. Usage: python3 scripts/bench_structures.py <folder written by scripts/download_bnlearn.sh>.
Only the arcs are kept; no parameters or data.
"""
import sys
import os
import gzip
import re
import json

DISCRETE = ['sachs', 'asia', 'child', 'insurance', 'alarm', 'win95pts', 'hepar2', 'andes']
GAUSSIAN = ['ecoli70', 'magic-niab', 'magic-irri', 'arth150']


def bif(path):
    nodes, edges = [], []
    txt = gzip.open(path, 'rt').read()
    for m in re.finditer(r'variable\s+([^\s{]+)', txt):
        nodes.append(m.group(1))
    for m in re.finditer(r'probability\s*\(\s*([^|)]+?)\s*(?:\|\s*([^)]*))?\)', txt):
        ch = m.group(1).strip()
        if m.group(2):
            edges += [(p.strip(), ch) for p in m.group(2).split(',')]
    return nodes, edges


def tsv(path):
    nodes, edges = [], []
    for line in open(path):
        f = line.rstrip('\n').split('\t')
        if f[0] == 'NODE':
            nodes.append(f[1])
        else:
            edges.append((f[1], f[2]))
    return nodes, edges


def main():
    src = sys.argv[1]
    out = {}
    for n in DISCRETE:
        out[n] = dict(zip(('nodes', 'edges'), bif(os.path.join(src, f'{n}.bif.gz'))))
    for n in GAUSSIAN:
        out[n] = dict(zip(('nodes', 'edges'), tsv(os.path.join(src, f'{n}.edges.tsv'))))
    res = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')
    os.makedirs(res, exist_ok=True)
    json.dump(out, open(os.path.join(res, 'bnlearn_structures.json'), 'w'))


if __name__ == '__main__':
    main()
