"""
Remark 9 of the note: every connected graph on six vertices admits a resolving
family of three pairwise disjoint endpoint pairs.

Self-contained. Separation is decided by direct walk counting, not by the
characterisation in Theorem 2, so this is an independent check of the claim
rather than a restatement of it.
"""
import itertools
import networkx as nx
import numpy as np

LMAX = 16


def walk_counts(G, nodes, s, t, avoid):
    keep = [x for x in nodes if x not in avoid]
    if s not in keep or t not in keep:
        return [0] * (LMAX + 1)
    idx = {x: i for i, x in enumerate(keep)}
    A = np.zeros((len(keep), len(keep)), dtype=object)
    for a, b in G.edges():
        if a in idx and b in idx:
            A[idx[a]][idx[b]] = 1
            A[idx[b]][idx[a]] = 1
    out = [0] * (LMAX + 1)
    P = np.identity(len(keep), dtype=object)
    for L in range(1, LMAX + 1):
        P = P @ A
        out[L] = P[idx[s]][idx[t]]
    return out


def separates(G, nodes, p, u, v):
    """Does endpoint pair p separate u from v at some length <= LMAX?"""
    s, t = p
    if u in p or v in p:
        return False
    cu = walk_counts(G, nodes, s, t, {u})
    cv = walk_counts(G, nodes, s, t, {v})
    cb = walk_counts(G, nodes, s, t, {u, v})
    return any(not (cu[L] == cv[L] == cb[L]) for L in range(1, LMAX + 1))


def analyse(G):
    nodes = list(G.nodes())
    pairs = [frozenset(p) for p in itertools.combinations(nodes, 2)]
    sep = {}
    for vp in pairs:
        u, v = tuple(vp)
        who = [p for p in pairs if separates(G, nodes, tuple(p), u, v)]
        if who:
            sep[vp] = set(who)
    return pairs, sep


def resolving_disjoint_triple(G):
    pairs, sep = analyse(G)
    for triple in itertools.combinations(pairs, 3):
        a, b, c = triple
        if a & b or a & c or b & c:
            continue
        if all(sep[vp] & set(triple) for vp in sep):
            return triple
    return None


def main():
    total = 0
    failures = []
    for G in nx.graph_atlas_g():
        if G.number_of_nodes() != 6 or not nx.is_connected(G):
            continue
        total += 1
        if resolving_disjoint_triple(G) is None:
            failures.append(sorted(G.edges()))
    print(f"connected graphs on 6 vertices: {total}")
    print(f"without a resolving disjoint triple: {len(failures)}")
    for f in failures:
        print("  ", f)


if __name__ == "__main__":
    main()
