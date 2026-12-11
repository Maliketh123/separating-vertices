"""Wider sweep: trees, structured families, random graphs; and how many pairs suffice."""
import random
from itertools import combinations
import networkx as nx
from multipair2 import analyse, min_pairs_needed


def check(G, name):
    _, unsep, _ = analyse(G)
    return (name, sorted(unsep)) if unsep else None


def main():
    failures = []

    # 1. all non-isomorphic trees up to 11 vertices
    ntrees = 0
    for n in range(4, 12):
        for i, T in enumerate(nx.nonisomorphic_trees(n)):
            ntrees += 1
            r = check(T, f"tree n={n} #{i} edges={sorted(T.edges())}")
            if r:
                failures.append(r)
    print(f"trees tested: {ntrees}")

    # 2. structured families
    fam = []
    for n in range(4, 15):
        fam.append((nx.path_graph(n), f"path P{n}"))
        fam.append((nx.cycle_graph(n), f"cycle C{n}"))
        fam.append((nx.star_graph(n - 1), f"star K1,{n-1}"))
        fam.append((nx.complete_graph(n), f"complete K{n}"))
        fam.append((nx.wheel_graph(n), f"wheel W{n}"))
    for a in range(2, 7):
        for b in range(2, 7):
            fam.append((nx.complete_bipartite_graph(a, b), f"K{a},{b}"))
    for m in range(2, 6):
        for n in range(2, 6):
            fam.append((nx.grid_2d_graph(m, n), f"grid {m}x{n}"))
    for m in range(3, 6):
        for b in range(1, 5):
            fam.append((nx.barbell_graph(m, b), f"barbell {m},{b}"))
            fam.append((nx.lollipop_graph(m, b), f"lollipop {m},{b}"))
    for G, name in fam:
        G = nx.convert_node_labels_to_integers(G)
        if G.number_of_nodes() < 4 or not nx.is_connected(G):
            continue
        r = check(G, name)
        if r:
            failures.append(r)
    print(f"structured families tested: {len(fam)}")

    # 3. random connected graphs
    rnd = 0
    rng = random.Random(7)
    for n in range(8, 15):
        for p in (0.2, 0.3, 0.5, 0.8):
            for seed in range(12):
                G = nx.gnp_random_graph(n, p, seed=rng.randrange(10**6))
                if not nx.is_connected(G):
                    continue
                rnd += 1
                r = check(G, f"gnp n={n} p={p} edges={sorted(G.edges())}")
                if r:
                    failures.append(r)
    print(f"random graphs tested: {rnd}")

    print(f"\nFAILURES (permanently unseparated pairs): {len(failures)}")
    for name, unsep in failures[:30]:
        print(f"  {name}  unsep={unsep}")

    # 4. how many (s,t) pairs are needed, small graphs
    print("\nminimum number of (s,t) pairs that separate everything separable:")
    hist = {}
    atlas = nx.graph_atlas_g()
    for G in atlas:
        n = G.number_of_nodes()
        if n < 4 or n > 6 or not nx.is_connected(G):
            continue
        k, _, _ = min_pairs_needed(G)
        hist[(n, k)] = hist.get((n, k), 0) + 1
    for (n, k) in sorted(hist):
        print(f"  n={n}: {k} pair(s) suffice for {hist[(n,k)]} graphs")


if __name__ == "__main__":
    main()
