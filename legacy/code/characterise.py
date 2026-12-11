"""Test the claimed exact characterisation of separating pairs, and how much
slack there is in the 3-pair result.

CLAIM (characterisation).  For u != v, let A = component of u in G - v and
B = component of v in G - u.  Then (s,t), s != t, s,t not in {u,v}, separates
u and v if and only if  {s,t} is a subset of A \\ {u}  or  {s,t} is a subset of
B \\ {v}.
"""
from itertools import combinations
import random
import networkx as nx
import numpy as np
from multipair2 import counts_for


def separating_pairs_bruteforce(G, Lmax=None):
    verts = sorted(G.nodes())
    n = len(verts)
    A = nx.to_numpy_array(G, nodelist=verts, dtype=np.int64)
    if Lmax is None:
        Lmax = 2 * n + 4
    cache = {}

    def C(s, avoid):
        key = (s, frozenset(avoid))
        if key not in cache:
            cache[key] = counts_for(A, s, avoid, Lmax)
        return cache[key]

    out = {}
    for (u, v) in combinations(range(n), 2):
        got = set()
        for s in range(n):
            if s in (u, v):
                continue
            Cu, Cv, Cuv = C(s, (u,)), C(s, (v,)), C(s, (u, v))
            for t in range(n):
                if t in (u, v) or t == s:
                    continue
                if any(not (Cu[L][t] == Cv[L][t] == Cuv[L][t])
                       for L in range(1, Lmax + 1)):
                    got.add(frozenset((s, t)))
        out[(u, v)] = got
    return out


def separating_pairs_predicted(G):
    verts = sorted(G.nodes())
    n = len(verts)
    out = {}
    for (u, v) in combinations(range(n), 2):
        Hv = G.subgraph([x for x in range(n) if x != v])
        Hu = G.subgraph([x for x in range(n) if x != u])
        Acomp = nx.node_connected_component(Hv, u) if Hv.has_node(u) else {u}
        Bcomp = nx.node_connected_component(Hu, v) if Hu.has_node(v) else {v}
        Amin = set(Acomp) - {u}
        Bmin = set(Bcomp) - {v}
        got = set()
        for (s, t) in combinations(range(n), 2):
            if s in (u, v) or t in (u, v):
                continue
            if {s, t} <= Amin or {s, t} <= Bmin:
                got.add(frozenset((s, t)))
        out[(u, v)] = got
    return out


def all_disjoint_triples_work(G):
    """Of all pairwise-disjoint triples of pairs, how many separate everything?"""
    n = G.number_of_nodes()
    pred = separating_pairs_predicted(G)
    universe = [(u, v) for (u, v) in pred if pred[(u, v)]]
    pairs = [frozenset(p) for p in combinations(range(n), 2)]
    ok = tot = 0
    for tri in combinations(pairs, 3):
        a, b, c = tri
        if a & b or a & c or b & c:
            continue
        tot += 1
        if all(any(p in pred[uv] for p in tri) for uv in universe):
            ok += 1
    return ok, tot


def main():
    mismatch = 0
    tested = 0
    for G in nx.graph_atlas_g():
        n = G.number_of_nodes()
        if n < 4 or n > 7 or not nx.is_connected(G):
            continue
        G = nx.convert_node_labels_to_integers(G)
        tested += 1
        bf = separating_pairs_bruteforce(G)
        pr = separating_pairs_predicted(G)
        if bf != pr:
            mismatch += 1
            if mismatch <= 3:
                print("MISMATCH on", sorted(G.edges()))
                for k in bf:
                    if bf[k] != pr[k]:
                        print("   u,v =", k, "brute:", sorted(map(sorted, bf[k])),
                              "pred:", sorted(map(sorted, pr[k])))
    print(f"characterisation checked on {tested} connected graphs (n=4..7): "
          f"{mismatch} mismatches")

    # also on trees and random graphs
    mism2 = t2 = 0
    for n in range(4, 10):
        for T in nx.nonisomorphic_trees(n):
            T = nx.convert_node_labels_to_integers(T)
            t2 += 1
            if separating_pairs_bruteforce(T) != separating_pairs_predicted(T):
                mism2 += 1
    rng = random.Random(3)
    for n in range(8, 12):
        for _ in range(15):
            G = nx.gnp_random_graph(n, rng.choice([0.2, 0.3, 0.5]),
                                    seed=rng.randrange(10**6))
            if not nx.is_connected(G):
                continue
            t2 += 1
            if separating_pairs_bruteforce(G) != separating_pairs_predicted(G):
                mism2 += 1
    print(f"characterisation checked on {t2} further graphs (trees n<=9, random "
          f"n=8..11): {mism2} mismatches")

    print("\nhow many pairwise-disjoint triples separate everything:")
    rows = []
    for G, name in [(nx.path_graph(8), "P8"), (nx.path_graph(12), "P12"),
                    (nx.cycle_graph(8), "C8"), (nx.star_graph(7), "K1,7"),
                    (nx.complete_graph(7), "K7"),
                    (nx.convert_node_labels_to_integers(nx.grid_2d_graph(3, 3)), "grid 3x3"),
                    (nx.balanced_tree(2, 3), "bin tree d3"),
                    (nx.lollipop_graph(4, 4), "lollipop 4,4"),
                    (nx.barbell_graph(3, 3), "barbell 3,3")]:
        G = nx.convert_node_labels_to_integers(G)
        ok, tot = all_disjoint_triples_work(G)
        rows.append((name, G.number_of_nodes(), ok, tot))
    for name, n, ok, tot in rows:
        print(f"  {name:14s} n={n:2d}  {ok}/{tot} disjoint triples work"
              f"{'   (ALL)' if ok == tot else ''}")


if __name__ == "__main__":
    main()
