"""Check: if u or v is not a cut vertex, EVERY pair disjoint from {u,v} separates.

Reason: if v is not a cut vertex then G-v is connected, so the component of u
in G-v is all of V minus v, and A minus u is V minus {u,v}, which contains every
admissible pair.  So the only vertex pairs any disjoint pair can fail on are
pairs of cut vertices.
"""
from itertools import combinations
import random
import networkx as nx
from characterise import separating_pairs_bruteforce, separating_pairs_predicted


def check(G):
    n = G.number_of_nodes()
    cuts = set(nx.articulation_points(G))
    sep = separating_pairs_bruteforce(G)
    bad_easy = []          # u or v non-cut, yet some disjoint pair fails
    hard_pairs = 0
    for (u, v) in combinations(range(n), 2):
        admissible = {frozenset(p) for p in combinations(range(n), 2)
                      if u not in p and v not in p}
        fails = admissible - sep[(u, v)]
        if u not in cuts or v not in cuts:
            if fails:
                bad_easy.append((u, v, sorted(map(sorted, fails))))
        else:
            hard_pairs += 1
    return bad_easy, hard_pairs


def main():
    bad = 0
    tested = 0
    hard_total = 0
    for G in nx.graph_atlas_g():
        n = G.number_of_nodes()
        if n < 4 or n > 7 or not nx.is_connected(G):
            continue
        G = nx.convert_node_labels_to_integers(G)
        tested += 1
        be, hp = check(G)
        hard_total += hp
        if be:
            bad += 1
            if bad <= 3:
                print("COUNTEREXAMPLE", sorted(G.edges()), be[:2])
    print(f"connected graphs n=4..7: {tested}; counterexamples: {bad}; "
          f"cut-vertex pairs encountered: {hard_total}")

    rng = random.Random(17)
    tested2 = bad2 = hard2 = 0
    for n in range(4, 10):
        for T in nx.nonisomorphic_trees(n):
            T = nx.convert_node_labels_to_integers(T)
            tested2 += 1
            be, hp = check(T)
            hard2 += hp
            if be:
                bad2 += 1
    for n in range(8, 12):
        for _ in range(10):
            G = nx.gnp_random_graph(n, rng.choice([0.2, 0.3, 0.5]),
                                    seed=rng.randrange(10**6))
            if not nx.is_connected(G):
                continue
            tested2 += 1
            be, hp = check(G)
            hard2 += hp
            if be:
                bad2 += 1
    print(f"trees n<=9 and random n=8..11: {tested2}; counterexamples: {bad2}; "
          f"cut-vertex pairs encountered: {hard2}")


if __name__ == "__main__":
    main()
