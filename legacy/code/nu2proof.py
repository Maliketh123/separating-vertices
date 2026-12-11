"""Test the proof for matching number 2.

Argument.  Let M = {a1b1, a2b2} be a maximum matching, S its four endpoints,
I = V \\ S (independent, every vertex attached to S).  Take the two matching
edges as two of the pairs: by the edge lemma they cover every vertex pair that
misses one of them, so only the four cross pairs {u,v} with u in {a1,b1} and
v in {a2,b2} are left.

For such a cross pair, write A for the component of u in G - v.  Both a1 and b1
lie in A, since the edge a1b1 survives the deletion of v.  So any z in I with a
neighbour in {a1,b1} lies in A as well.  Writing I1 for the vertices of I with a
neighbour in {a1,b1} and I2 for those with a neighbour in {a2,b2}, every vertex
of I lies in I1 or I2, and:

   if |I1| >= 2, any two of them form a pair inside A \\ {u} for ALL four
   cross pairs at once; likewise |I2| >= 2 puts a pair inside B \\ {v}.

Since I = I1 ∪ I2, failure needs |I1| <= 1 and |I2| <= 1, hence |I| <= 2 and
n <= 6.  So for n >= 7 the triple {a1,b1}, {a2,b2}, {two vertices of I1 or I2}
always resolves the graph.

This script checks that claim directly.
"""
from itertools import combinations, product
import networkx as nx
from characterise import separating_pairs_predicted
from nu2 import build, TYPES, CROSS, S, three_cover


def triple_from_proof(G):
    """The triple the argument prescribes, or None if n <= 6 blocks it."""
    I = [v for v in G.nodes() if v not in S]
    I1 = [z for z in I if set(G[z]) & {'a1', 'b1'}]
    I2 = [z for z in I if set(G[z]) & {'a2', 'b2'}]
    pick = I1[:2] if len(I1) >= 2 else (I2[:2] if len(I2) >= 2 else None)
    if pick is None:
        return None
    return [{'a1', 'b1'}, {'a2', 'b2'}, set(pick)]


def works(G, triple):
    nodes = sorted(G.nodes())
    idx = {v: i for i, v in enumerate(nodes)}
    H = nx.relabel_nodes(G, idx)
    pred = separating_pairs_predicted(H)
    tri = [frozenset(idx[v] for v in p) for p in triple]
    return all(any(p in pred[uv] for p in tri)
               for uv in pred if pred[uv])


def main():
    checked = failed = skipped = 0
    for cross_mask in product([0, 1], repeat=4):
        for counts in product([0, 1, 2], repeat=len(TYPES)):
            tot = sum(counts)
            if tot < 2 or tot > 4:
                continue
            G = build(cross_mask, counts)
            if not nx.is_connected(G) or len(nx.max_weight_matching(G)) != 2:
                continue
            tri = triple_from_proof(G)
            if tri is None:
                skipped += 1
                continue
            checked += 1
            if not works(G, tri):
                failed += 1
                print("PRESCRIBED TRIPLE FAILS", sorted(G.edges()), tri)
    print(f"graphs where the argument prescribes a triple: {checked}; "
          f"failures: {failed}")
    print(f"graphs it does not cover (|I1| and |I2| both at most 1): {skipped}")

    # the leftover family, by the argument necessarily n = 6
    orders = {}
    leftover_fail = 0
    for cross_mask in product([0, 1], repeat=4):
        for counts in product([0, 1, 2], repeat=len(TYPES)):
            tot = sum(counts)
            if tot < 2 or tot > 4:
                continue
            G = build(cross_mask, counts)
            if not nx.is_connected(G) or len(nx.max_weight_matching(G)) != 2:
                continue
            if triple_from_proof(G) is not None:
                continue
            orders[G.number_of_nodes()] = orders.get(G.number_of_nodes(), 0) + 1
            if three_cover(G) is None:
                leftover_fail += 1
    print("  leftover graphs by order:", dict(sorted(orders.items())),
          "| without any resolving triple:", leftover_fail)


if __name__ == "__main__":
    main()
