"""Minimum directed i-j edge cut for every ancestral pair of twelve bnlearn networks .

Reads results/bnlearn_structures.json (edge lists only, from bench_structures.py), writes results/bench_cuts.json.
"""
import os
import json
import collections
import networkx as nx
from networkx.algorithms.connectivity import local_edge_connectivity

HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ORDER = ['sachs', 'asia', 'child', 'insurance', 'alarm', 'win95pts', 'hepar2', 'andes',
         'ecoli70', 'magic-niab', 'magic-irri', 'arth150']


def main():
    nets = json.load(open(os.path.join(HERE, 'results', 'bnlearn_structures.json')))
    rows = []
    for name in ORDER:
        G = nx.DiGraph()
        G.add_nodes_from(nets[name]['nodes'])
        G.add_edges_from(map(tuple, nets[name]['edges']))
        assert nx.is_directed_acyclic_graph(G)
        H = nx.DiGraph(); H.add_nodes_from(G); H.add_edges_from(G.edges, capacity=1)
        cnt = collections.Counter()
        for i in G:
            for j in nx.descendants(G, i):
                cnt[local_edge_connectivity(H, i, j)] += 1
        rows.append(dict(name=name, d=G.number_of_nodes(), arcs=G.number_of_edges(),
                         pairs=sum(cnt.values()), counts={str(c): v for c, v in sorted(cnt.items())}))
        print(name, rows[-1]['d'], rows[-1]['pairs'], dict(sorted(cnt.items())), flush=True)
    os.makedirs(os.path.join(HERE, 'results'), exist_ok=True)
    json.dump(rows, open(os.path.join(HERE, 'results', 'bench_cuts.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
