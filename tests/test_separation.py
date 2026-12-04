"""Quick checks of the exact separations (run: python3 -m pytest tests, under a minute)."""
import itertools
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from causal_budget.separation import K_anc, sigma_from  # noqa: E402
from causal_budget.claims import K_dir  # noqa: E402


def _resvar(S, k, preds):
    if not preds:
        return S[k, k]
    P = list(preds)
    return S[k, k] - S[k, P] @ np.linalg.solve(S[np.ix_(P, P)], S[P, k])


def _brute(S, i, j, drop=None):
    """Minimum over orders of the equal-variance projection: d/2 log(min_p sum_k r_k(p) / d)."""
    d = S.shape[0]
    best = np.inf
    for p in itertools.permutations(range(d)):
        if drop is None and p.index(i) < p.index(j):
            continue
        tot = 0.0
        for pos, k in enumerate(p):
            preds = set(p[:pos])
            if drop is not None and k == drop[1]:
                preds.discard(drop[0])
            tot += _resvar(S, k, preds)
        best = min(best, tot)
    return d / 2 * np.log(best / d)


def test_two_nodes_closed_form():
    w = np.array([0.3, 1.0, 2.5])
    M = np.zeros((3, 2, 2))
    M[:, 1, 0] = w
    expected = np.log((1 + w ** 2 + 1 / (1 + w ** 2)) / 2)
    assert np.allclose(K_anc(M, 0, 1), expected, rtol=1e-10)


def test_ancestry_dp_matches_enumeration():
    rng = np.random.default_rng(0)
    edges = [(0, 1), (0, 2), (1, 3), (2, 3), (1, 2)]
    M = np.zeros((20, 4, 4))
    for a, b in edges:
        M[:, b, a] = rng.normal(size=20)
    S = sigma_from(M)
    got = K_anc(M, 0, 3)
    want = np.array([_brute(S[n], 0, 3) for n in range(20)])
    assert np.allclose(got, want, rtol=1e-9, atol=1e-12)


def test_direction_dp_matches_enumeration():
    rng = np.random.default_rng(1)
    edges = [(0, 1), (1, 2), (0, 2), (2, 3)]
    M = np.zeros((20, 4, 4))
    for a, b in edges:
        M[:, b, a] = rng.normal(size=20)
    S = sigma_from(M)
    got = K_dir(M, 0, 2)
    want = np.array([_brute(S[n], 0, 2, drop=(0, 2)) for n in range(20)])
    assert np.allclose(got, want, rtol=1e-9, atol=1e-12)
