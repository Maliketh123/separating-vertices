"""
Test the conjectured formula for the smallest length at which an endpoint pair
separates two vertices.

Claim: if p={s,t} is admissible for {u,v} and separates them at all, then the
smallest such length is

    min( d_A(s,u) + d_A(u,t) ,  d_B(s,v) + d_B(v,t) )

where A is the component of u in G-v and B the component of v in G-u, and a
term is omitted when s,t do not both lie in that set minus its centre vertex.

Brute force: count s-t walks of length L avoiding each set, find the least L
where the three counts are not all equal.
"""
import itertools
import networkx as nx
import numpy as np

LMAX = 24


def walk_counts(G, nodes, s, t, avoid):
    """Number of s-t walks of each length 1..LMAX avoiding every vertex in `avoid`."""
    keep = [x for x in nodes if x not in avoid]
    if s not in keep or t not in keep:
        return [0] * (LMAX + 1)
    idx = {x: i for i, x in enumerate(keep)}
    n = len(keep)
    A = np.zeros((n, n), dtype=object)
    for a, b in G.edges():
        if a in idx and b in idx:
            A[idx[a]][idx[b]] = 1
            A[idx[b]][idx[a]] = 1
    out = [0] * (LMAX + 1)
    P = np.identity(n, dtype=object)
    for L in range(1, LMAX + 1):
        P = P @ A
        out[L] = P[idx[s]][idx[t]]
    return out


def brute_min_length(G, nodes, s, t, u, v):
    cu = walk_counts(G, nodes, s, t, {u})
    cv = walk_counts(G, nodes, s, t, {v})
    cb = walk_counts(G, nodes, s, t, {u, v})
    for L in range(1, LMAX + 1):
        if not (cu[L] == cv[L] == cb[L]):
            return L
    return None


def formula_min_length(G, s, t, u, v):
    cands = []
    Gv = G.copy()
    Gv.remove_node(v)
    if u in Gv:
        A = nx.node_connected_component(Gv, u)
        if s in A and t in A and s != u and t != u:
            sub = Gv.subgraph(A)
            cands.append(nx.shortest_path_length(sub, s, u)
                         + nx.shortest_path_length(sub, u, t))
    Gu = G.copy()
    Gu.remove_node(u)
    if v in Gu:
        B = nx.node_connected_component(Gu, v)
        if s in B and t in B and s != v and t != v:
            sub = Gu.subgraph(B)
            cands.append(nx.shortest_path_length(sub, s, v)
                         + nx.shortest_path_length(sub, v, t))
    return min(cands) if cands else None


def main():
    checked = 0
    mismatches = []
    for n in (4, 5, 6):
        for G in nx.graph_atlas_g():
            if G.number_of_nodes() != n or not nx.is_connected(G):
                continue
            nodes = list(G.nodes())
            for u, v in itertools.combinations(nodes, 2):
                rest = [x for x in nodes if x not in (u, v)]
                for s, t in itertools.combinations(rest, 2):
                    b = brute_min_length(G, nodes, s, t, u, v)
                    f = formula_min_length(G, s, t, u, v)
                    checked += 1
                    if b != f:
                        mismatches.append((n, sorted(G.edges()), u, v, s, t, b, f))
    print(f"cases checked: {checked}")
    print(f"mismatches:    {len(mismatches)}")
    for m in mismatches[:10]:
        print("  n=%d edges=%s u=%s v=%s s=%s t=%s brute=%s formula=%s" % m)


if __name__ == "__main__":
    main()
