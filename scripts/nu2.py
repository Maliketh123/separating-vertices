"""Exhaustive search over connected graphs with matching number 2.

Such a graph has a maximum matching {a1b1, a2b2}; writing S for its four
endpoints, V \\ S is independent and every vertex outside S attaches only to S.
So the graph is determined by

  * which of the four cross edges a1a2, a1b2, b1a2, b1b2 are present
    (a1b1 and a2b2 are always present), and
  * the multiset of neighbourhoods in S used by the vertices outside S.

Multiplicities are capped: two vertices outside S with the same neighbourhood
already force whatever a third would.  We check every such graph for a family of
three pairwise disjoint pairs that resolves it.
"""
from itertools import combinations, product
import networkx as nx
from characterise import separating_pairs_predicted


S = ['a1', 'b1', 'a2', 'b2']
CROSS = [('a1', 'a2'), ('a1', 'b2'), ('b1', 'a2'), ('b1', 'b2')]
TYPES = [t for r in range(1, 5) for t in combinations(S, r)]   # 15 non-empty


def build(cross_mask, counts):
    G = nx.Graph()
    G.add_nodes_from(S)
    G.add_edge('a1', 'b1')
    G.add_edge('a2', 'b2')
    for bit, e in zip(cross_mask, CROSS):
        if bit:
            G.add_edge(*e)
    k = 0
    for t, c in zip(TYPES, counts):
        for _ in range(c):
            name = f'z{k}'
            k += 1
            G.add_node(name)
            for s in t:
                G.add_edge(name, s)
    return G


def three_cover(G):
    n = G.number_of_nodes()
    H = nx.convert_node_labels_to_integers(G)
    pred = separating_pairs_predicted(H)
    universe = [uv for uv in pred if pred[uv]]
    pairs = [frozenset(p) for p in combinations(range(n), 2)]
    for tri in combinations(pairs, 3):
        a, b, c = tri
        if a & b or a & c or b & c:
            continue
        if all(any(p in pred[uv] for p in tri) for uv in universe):
            return tri
    return None


def main():
    tested = 0
    failures = []
    bycount = {}
    for cross_mask in product([0, 1], repeat=4):
        for counts in product([0, 1, 2], repeat=len(TYPES)):
            tot = sum(counts)
            if tot < 2 or tot > 4:           # n = 4 + tot, so n = 6..8
                continue
            G = build(cross_mask, counts)
            if not nx.is_connected(G):
                continue
            if len(nx.max_weight_matching(G)) != 2:
                continue
            tested += 1
            n = G.number_of_nodes()
            bycount[n] = bycount.get(n, 0) + 1
            if three_cover(G) is None:
                failures.append((cross_mask, counts, sorted(G.edges())))
    print(f"connected graphs with matching number 2, n = 6..8: {tested}")
    print("  by order:", dict(sorted(bycount.items())))
    print(f"  without a resolving family of three: {len(failures)}")
    for f in failures[:10]:
        print("   ", f[2])


if __name__ == "__main__":
    main()
