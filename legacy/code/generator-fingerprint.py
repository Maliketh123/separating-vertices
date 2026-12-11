"""Pin down the paper's random-graph generator using the walks column.

Table 1 reports, for the three seeded random graphs, both the chosen length L
and the number of length-L walks from s to t.  The walk count is a far sharper
fingerprint than L_cov, so if some implementation of "add distinct vertex pairs,
sampled uniformly" reproduces all three walk counts, that implementation is the
paper's, and the L column of Table 1 is then confirmed directly.

Targets from Table 1:
    Random n=16   seed 1   m=32   L=6   walks ~ 5.9e2
    Random n=24   seed 2   m=48   L=8   walks ~ 2.2e3
    Dense  n=16   seed 3   m=80   L=4   walks ~ 5.7e2
"""
import itertools
import random
import networkx as nx
import numpy as np

TARGETS = [("Random n=16", 16, 32, 1, 6, 5.9e2),
           ("Random n=24", 24, 48, 2, 8, 2.2e3),
           ("Dense n=16",  16, 80, 3, 4, 5.7e2)]


def base(n):
    G = nx.Graph()
    G.add_nodes_from(range(n))
    nx.add_path(G, range(n))
    return G


def lcov(G, n):
    ds = nx.single_source_shortest_path_length(G, 0)
    dt = nx.single_source_shortest_path_length(G, n - 1)
    return max(ds[v] + dt[v] for v in G if v not in (0, n - 1))


def walks(G, n, L):
    A = nx.to_numpy_array(G, nodelist=range(n), dtype=object)
    v = np.zeros(n, dtype=object); v[0] = 1
    for _ in range(L):
        v = v @ A
    return int(v[n - 1])


# ---- candidate generators -------------------------------------------------
def g_randrange(n, m, seed):
    r = random.Random(seed); G = base(n)
    while G.number_of_edges() < m:
        u, v = r.randrange(n), r.randrange(n)
        if u != v:
            G.add_edge(u, v)
    return G


def g_randrange_newonly(n, m, seed):
    r = random.Random(seed); G = base(n)
    while G.number_of_edges() < m:
        u, v = r.randrange(n), r.randrange(n)
        if u != v and not G.has_edge(u, v):
            G.add_edge(u, v)
    return G


def g_sample2(n, m, seed):
    r = random.Random(seed); G = base(n)
    while G.number_of_edges() < m:
        u, v = r.sample(range(n), 2)
        G.add_edge(u, v)
    return G


def g_sample2_newonly(n, m, seed):
    r = random.Random(seed); G = base(n)
    while G.number_of_edges() < m:
        u, v = r.sample(range(n), 2)
        if not G.has_edge(u, v):
            G.add_edge(u, v)
    return G


def g_choice_pairs(n, m, seed):
    r = random.Random(seed); G = base(n)
    pairs = list(itertools.combinations(range(n), 2))
    while G.number_of_edges() < m:
        u, v = r.choice(pairs)
        G.add_edge(u, v)
    return G


def g_choice_nonedges(n, m, seed):
    r = random.Random(seed); G = base(n)
    while G.number_of_edges() < m:
        cand = [p for p in itertools.combinations(range(n), 2) if not G.has_edge(*p)]
        G.add_edge(*r.choice(cand))
    return G


def g_sample_block(n, m, seed):
    r = random.Random(seed); G = base(n)
    cand = [p for p in itertools.combinations(range(n), 2) if not G.has_edge(*p)]
    G.add_edges_from(r.sample(cand, m - G.number_of_edges()))
    return G


def g_shuffle(n, m, seed):
    r = random.Random(seed); G = base(n)
    cand = [p for p in itertools.combinations(range(n), 2) if not G.has_edge(*p)]
    r.shuffle(cand)
    G.add_edges_from(cand[:m - G.number_of_edges()])
    return G


def g_np_integers(n, m, seed):
    rng = np.random.default_rng(seed); G = base(n)
    while G.number_of_edges() < m:
        u, v = int(rng.integers(n)), int(rng.integers(n))
        if u != v:
            G.add_edge(u, v)
    return G


def g_np_choice2(n, m, seed):
    rng = np.random.default_rng(seed); G = base(n)
    while G.number_of_edges() < m:
        u, v = (int(x) for x in rng.choice(n, 2, replace=False))
        G.add_edge(u, v)
    return G


def g_np_legacy(n, m, seed):
    rs = np.random.RandomState(seed); G = base(n)
    while G.number_of_edges() < m:
        u, v = int(rs.randint(n)), int(rs.randint(n))
        if u != v:
            G.add_edge(u, v)
    return G


def g_np_legacy_choice(n, m, seed):
    rs = np.random.RandomState(seed); G = base(n)
    while G.number_of_edges() < m:
        u, v = (int(x) for x in rs.choice(n, 2, replace=False))
        G.add_edge(u, v)
    return G


GENS = [(f.__name__, f) for f in [
    g_randrange, g_randrange_newonly, g_sample2, g_sample2_newonly,
    g_choice_pairs, g_choice_nonedges, g_sample_block, g_shuffle,
    g_np_integers, g_np_choice2, g_np_legacy, g_np_legacy_choice]]


def close(x, target):
    """Does x round to the printed two-significant-figure value?"""
    if target >= 1000:
        return abs(x - target) < 50
    return abs(x - target) < 5


def main():
    print(f"{'generator':<24}" + "".join(f"{t[0]:>16}" for t in TARGETS) + "   score")
    best = []
    for name, fn in GENS:
        cells, score = [], 0
        for label, n, m, seed, L, W in TARGETS:
            G = fn(n, m, seed)
            lc, w = lcov(G, n), walks(G, n, L)
            hitL, hitW = (lc == L), close(w, W)
            score += hitL + hitW
            cells.append(f"{lc}/{w:.0f}{'*' if hitL else ''}{'!' if hitW else ''}")
        print(f"{name:<24}" + "".join(f"{c:>16}" for c in cells) + f"   {score}/6")
        best.append((score, name, fn))
    best.sort(reverse=True, key=lambda t: t[0])
    print("\n* = L_cov matches Table 1's L;  ! = walk count matches Table 1's walks")
    print(f"best: {best[0][1]} with {best[0][0]}/6")


if __name__ == "__main__":
    main()
