"""Check the Edge Lemma and finish the 3-pair theorem.

EDGE LEMMA.  If {s,t} is an EDGE of a connected G and u, v are distinct
vertices with {u,v} disjoint from {s,t}, then (s,t) separates u and v.

Proof idea: s,t adjacent means they lie in the same component of G-v, so v
separates s from u iff it separates t from u.  If the pair failed we would need
v to separate s from u AND u to separate s from v.  Take a simple s-u path: it
must meet v, and its initial segment to v is an s-v path, so it must meet u --
but u is the far endpoint of a simple path and is visited only once.
Contradiction.  Hence one of A, B contains both s and t.

Consequence: any matching of size 3 gives three pairs that separate everything.
Remaining case: graphs whose matching number is at most 2.
"""
from itertools import combinations
import random
import networkx as nx
from characterise import separating_pairs_bruteforce, separating_pairs_predicted


def edge_lemma_holds(G):
    n = G.number_of_nodes()
    sep = separating_pairs_bruteforce(G)
    for (s, t) in G.edges():
        for (u, v) in combinations(range(n), 2):
            if u in (s, t) or v in (s, t):
                continue
            if frozenset((s, t)) not in sep[(u, v)]:
                return False, (s, t, u, v)
    return True, None


def three_cover_exists(G):
    """Is there a set of 3 pairwise-disjoint pairs separating every separable
    vertex pair?  Uses the verified characterisation."""
    n = G.number_of_nodes()
    pred = separating_pairs_predicted(G)
    universe = [uv for uv in pred if pred[uv]]
    pairs = [frozenset(p) for p in combinations(range(n), 2)]
    for tri in combinations(pairs, 3):
        a, b, c = tri
        if a & b or a & c or b & c:
            continue
        if all(any(p in pred[uv] for p in tri) for uv in universe):
            return True, tri
    return False, None


def main():
    # 1. Edge Lemma, exhaustive and sampled
    bad = []
    tested = 0
    for G in nx.graph_atlas_g():
        n = G.number_of_nodes()
        if n < 4 or n > 7 or not nx.is_connected(G):
            continue
        G = nx.convert_node_labels_to_integers(G)
        tested += 1
        ok, w = edge_lemma_holds(G)
        if not ok:
            bad.append((sorted(G.edges()), w))
    print(f"Edge Lemma: {tested} connected graphs n=4..7, counterexamples: {len(bad)}")
    for e, w in bad[:5]:
        print("   ", e, w)

    bad2 = t2 = 0
    for n in range(4, 10):
        for T in nx.nonisomorphic_trees(n):
            T = nx.convert_node_labels_to_integers(T)
            t2 += 1
            if not edge_lemma_holds(T)[0]:
                bad2 += 1
    rng = random.Random(5)
    for n in range(8, 13):
        for _ in range(12):
            G = nx.gnp_random_graph(n, rng.choice([0.2, 0.35, 0.6]),
                                    seed=rng.randrange(10**6))
            if not nx.is_connected(G):
                continue
            t2 += 1
            if not edge_lemma_holds(G)[0]:
                bad2 += 1
    print(f"Edge Lemma: {t2} further graphs (trees n<=9, random n=8..12), "
          f"counterexamples: {bad2}")

    # 2. the leftover case: matching number <= 2
    print("\nGraphs with matching number <= 2 (the case the Edge Lemma misses):")
    small_nu = []
    for G in nx.graph_atlas_g():
        n = G.number_of_nodes()
        if n < 6 or n > 7 or not nx.is_connected(G):
            continue
        G = nx.convert_node_labels_to_integers(G)
        if len(nx.max_weight_matching(G)) <= 2:
            small_nu.append(G)
    print(f"  exhaustive n=6,7: {len(small_nu)} such graphs")
    fails = 0
    for G in small_nu:
        ok, _ = three_cover_exists(G)
        if not ok:
            fails += 1
            print("   NO 3-COVER:", sorted(G.edges()))
    print(f"  of these, without a 3-cover: {fails}")

    fam = []
    for m in range(5, 16):
        fam.append((nx.star_graph(m), f"star K1,{m}"))
    for a in range(2, 8):
        for b in range(2, 8):
            T = nx.Graph()
            T.add_edge("a", "b")
            for i in range(a):
                T.add_edge("a", f"x{i}")
            for i in range(b):
                T.add_edge("b", f"y{i}")
            fam.append((T, f"double star {a},{b}"))
    for m in range(2, 9):
        fam.append((nx.complete_bipartite_graph(2, m), f"K2,{m}"))
    for p1 in range(1, 5):
        for p2 in range(0, 5):
            T = nx.Graph([(0, 1), (1, 2), (0, 2)])
            for i in range(p1):
                T.add_edge(0, f"p{i}")
            for i in range(p2):
                T.add_edge(1, f"q{i}")
            fam.append((T, f"triangle+pendants {p1},{p2}"))
    nu2 = 0
    bad3 = 0
    for G, name in fam:
        G = nx.convert_node_labels_to_integers(G)
        if G.number_of_nodes() < 6 or not nx.is_connected(G):
            continue
        if len(nx.max_weight_matching(G)) > 2:
            continue
        nu2 += 1
        ok, tri = three_cover_exists(G)
        if not ok:
            bad3 += 1
            print(f"   NO 3-COVER: {name}")
    print(f"  structured families with matching number <= 2: {nu2} tested, "
          f"without a 3-cover: {bad3}")


if __name__ == "__main__":
    main()
