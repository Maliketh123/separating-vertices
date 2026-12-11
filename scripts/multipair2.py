"""Multi-pair walk-avoidance separation (fast version).

N_X(s,t,L) = number of length-L s->t walks entering no vertex of X,
  entered vertices being w1..wL.  Computed by zeroing row+col of each x in X.

Single-pair relation on V-prime = V minus {s,t}:
    u ~_{s,t,L} v  iff  N_u = N_v = N_{u,v}
Joint relation: intersection over all (s,t,L) with s,t outside {u,v}.
"""
from itertools import combinations
import sys
import networkx as nx
import numpy as np


def counts_for(A, s, avoid, Lmax):
    """Return array C[L][t] = # length-L s->t walks avoiding `avoid`, L=0..Lmax."""
    n = A.shape[0]
    B = A.copy()
    for x in avoid:
        B[x, :] = 0
        B[:, x] = 0
    out = np.zeros((Lmax + 1, n), dtype=np.int64)
    vec = np.zeros(n, dtype=np.int64)
    vec[s] = 1
    out[0] = vec
    for L in range(1, Lmax + 1):
        vec = vec @ B
        out[L] = vec
    return out


def analyse(G, Lmax=None):
    verts = sorted(G.nodes())
    n = len(verts)
    idx = {v: i for i, v in enumerate(verts)}
    A = np.zeros((n, n), dtype=np.int64)
    for a, b in G.edges():
        A[idx[a], idx[b]] = 1
        A[idx[b], idx[a]] = 1
    if Lmax is None:
        Lmax = 2 * n + 2

    # cache: (s, frozenset(avoid)) -> C[L][t]
    cache = {}

    def C(s, avoid):
        key = (s, frozenset(avoid))
        if key not in cache:
            cache[key] = counts_for(A, s, avoid, Lmax)
        return cache[key]

    unsep = set(combinations(range(n), 2))
    witness = {}
    for (u, v) in sorted(unsep):
        separated = False
        for s in range(n):
            if s in (u, v):
                continue
            Cu, Cv, Cuv = C(s, (u,)), C(s, (v,)), C(s, (u, v))
            for t in range(n):
                if t in (u, v) or t == s:
                    continue
                for L in range(1, Lmax + 1):
                    if not (Cu[L][t] == Cv[L][t] == Cuv[L][t]):
                        witness[(u, v)] = (s, t, L)
                        separated = True
                        break
                if separated:
                    break
            if separated:
                break
        if separated:
            unsep.discard((u, v))
    return verts, unsep, witness


def min_pairs_needed(G, Lmax=None):
    """Smallest number of (s,t) pairs (lengths free) separating every pair of
    vertices that is separable at all.  Exact, by brute force over subsets."""
    verts = sorted(G.nodes())
    n = len(verts)
    idx = {v: i for i, v in enumerate(verts)}
    A = np.zeros((n, n), dtype=np.int64)
    for a, b in G.edges():
        A[idx[a], idx[b]] = 1
        A[idx[b], idx[a]] = 1
    if Lmax is None:
        Lmax = 2 * n + 2
    cache = {}

    def C(s, avoid):
        key = (s, frozenset(avoid))
        if key not in cache:
            cache[key] = counts_for(A, s, avoid, Lmax)
        return cache[key]

    pairs = [(s, t) for s in range(n) for t in range(n) if s != t]
    # which vertex-pairs does each (s,t) separate (over all L)?
    sep_by = {}
    for (s, t) in pairs:
        got = set()
        for (u, v) in combinations(range(n), 2):
            if u in (s, t) or v in (s, t):
                continue
            Cu, Cv, Cuv = C(s, (u,)), C(s, (v,)), C(s, (u, v))
            if any(not (Cu[L][t] == Cv[L][t] == Cuv[L][t]) for L in range(1, Lmax + 1)):
                got.add((u, v))
        sep_by[(s, t)] = got
    universe = set().union(*sep_by.values()) if sep_by else set()
    for k in range(1, len(pairs) + 1):
        for combo in combinations(pairs, k):
            cov = set().union(*(sep_by[p] for p in combo))
            if universe <= cov:
                return k, combo, universe
    return None, None, universe


def main():
    nmax = int(sys.argv[1]) if len(sys.argv) > 1 else 7
    atlas = nx.graph_atlas_g()
    bad, counts = [], {}
    for G in atlas:
        n = G.number_of_nodes()
        if n < 4 or n > nmax or not nx.is_connected(G):
            continue
        counts[n] = counts.get(n, 0) + 1
        _, unsep, _ = analyse(G)
        if unsep:
            bad.append((n, sorted(G.edges()), sorted(unsep)))
    print("connected graphs tested by order:", dict(sorted(counts.items())))
    print("with a permanently unseparated pair:", len(bad))
    for n, edges, unsep in bad[:60]:
        print(f"  n={n} unsep={unsep} edges={edges}")


if __name__ == "__main__":
    main()
