#!/usr/bin/env python3
"""Does the visit-multiplicity profile refine the walk-avoidance classes?

For a graph G, endpoints s,t and walk length L, and each candidate v not in {s,t}:

  c_m(v) = # s-t walks of length L visiting v exactly m times (endpoints counted)
  W_v    = the SET of s-t walks of length L that avoid v

The paper's classes are defined by W_v: two candidates it cannot tell apart are
two with W_u = W_v, because their residuals then coincide identically.  The
question is whether the profile (c_0, c_1, c_2, ...) separates some of those.

c_0(v) = |W_v| is the paper's residual count, so the profile's extra content is
c_1, c_2, ... .  Three partitions of the candidates are compared:

  P_set   by W_v              the paper's ceiling
  P_c0    by c_0 alone        coarser than P_set
  P_prof  by the whole profile

and every collision P_prof leaves is classified as automorphic (no invariant can
split it) or genuine (a real failure).
"""
import sys, itertools
from collections import defaultdict
import networkx as nx

MAXWALKS = 300000


# ----------------------------------------------------------------- walks
def st_walks(G, s, t, L):
    """Every s-t walk of length L, as a tuple of L+1 vertices."""
    out = []
    stack = [(s,)]
    while stack:
        w = stack.pop()
        if len(w) == L + 1:
            if w[-1] == t:
                out.append(w)
            continue
        for u in G[w[-1]]:
            stack.append(w + (u,))
        if len(out) > MAXWALKS:
            return None
    return out


def Lcov(G, s, t):
    ds = nx.single_source_shortest_path_length(G, s)
    dt = nx.single_source_shortest_path_length(G, t)
    if len(ds) < G.number_of_nodes() or len(dt) < G.number_of_nodes():
        return None
    return max(ds[v] + dt[v] for v in G)


def pick_L(G, s, t, tries=6):
    """Smallest L >= Lcov with 0 < c_0(v) < N for every candidate, as the paper
    requires (coverage and survival), checked on exact counts."""
    base = Lcov(G, s, t)
    if base is None:
        return None, None
    cands = [v for v in G if v not in (s, t)]
    for L in range(max(base, 2), base + tries):
        W = st_walks(G, s, t, L)
        if not W:
            continue
        N = len(W)
        ok = True
        for v in cands:
            c0 = sum(1 for w in W if v not in w)
            if not (0 < c0 < N):
                ok = False
                break
        if ok:
            return L, W
    return None, None


def profiles(G, s, t, L, W):
    """(profile dict, avoidance-bitmask dict) over candidates."""
    cands = [v for v in G if v not in (s, t)]
    prof, avoid = {}, {}
    for v in cands:
        cnt = defaultdict(int)
        mask = 0
        for i, w in enumerate(W):
            m = w.count(v)
            cnt[m] += 1
            if m == 0:
                mask |= (1 << i)
        prof[v] = tuple(cnt[m] for m in range(L + 2))
        avoid[v] = mask
    return prof, avoid


def dp_profile(G, s, t, L, v):
    """c_m(v) by dynamic programming, independent of the enumeration."""
    nodes = list(G)
    idx = {u: i for i, u in enumerate(nodes)}
    n = len(nodes)
    # state[(u, j)] = number of partial walks at u having visited v j times
    cur = defaultdict(int)
    cur[(idx[s], 1 if s == v else 0)] = 1
    for _ in range(L):
        nxt = defaultdict(int)
        for (u, j), c in cur.items():
            for w in G[nodes[u]]:
                jj = j + (1 if w == v else 0)
                nxt[(idx[w], jj)] += c
        cur = nxt
    out = defaultdict(int)
    for (u, j), c in cur.items():
        if nodes[u] == t:
            out[j] += c
    return tuple(out[m] for m in range(L + 2))


# ------------------------------------------------------------ partitions
def partition(cands, key):
    g = defaultdict(list)
    for v in cands:
        g[key[v]].append(v)
    return [tuple(sorted(b)) for b in g.values() if len(b) > 1]


def auto_orbits(G, s, t):
    """Orbits of the candidates under automorphisms fixing s and t pointwise."""
    GM = nx.algorithms.isomorphism.GraphMatcher(G, G)
    par = {v: v for v in G}

    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            par[ra] = rb

    k = 0
    for m in GM.isomorphisms_iter():
        if m[s] != s or m[t] != t:
            continue
        for a, b in m.items():
            union(a, b)
        k += 1
        if k > 20000:
            break
    orb = defaultdict(set)
    for v in G:
        orb[find(v)].add(v)
    same = {}
    for blk in orb.values():
        for v in blk:
            same[v] = frozenset(blk)
    return same


# ----------------------------------------------------------------- cases
def families(seed):
    import random
    rng = random.Random(seed)
    out = []
    for n in (8, 9, 10, 11, 12):
        p = rng.uniform(0.25, 0.5)
        G = nx.gnp_random_graph(n, p, seed=rng.randrange(1 << 30))
        if nx.is_connected(G):
            out.append(("G(%d,%.2f)" % (n, p), G))
    for n, d in ((10, 3), (12, 3), (12, 4), (14, 3), (14, 4), (16, 3)):
        try:
            G = nx.random_regular_graph(d, n, seed=rng.randrange(1 << 30))
            if nx.is_connected(G):
                out.append(("%d-regular n=%d" % (d, n), G))
        except Exception:
            pass
    for n in (8, 10, 12):
        G = nx.barabasi_albert_graph(n, 2, seed=rng.randrange(1 << 30))
        out.append(("BA n=%d" % n, G))
    out.append(("paper example", nx.Graph([(0, 1), (0, 2), (1, 3), (2, 3), (1, 2)])))
    out.append(("path P6", nx.path_graph(6)))
    out.append(("C8", nx.cycle_graph(8)))
    out.append(("K4,4 minus edge", nx.complete_bipartite_graph(4, 4)))
    return out


def main():
    seeds = range(int(sys.argv[1]) if len(sys.argv) > 1 else 12)
    tot = dict(cases=0, setcoll=0, split=0, auto=0, genuine=0,
               prof_finer=0, dpchecks=0, dpfail=0, c0_coarser=0)
    examples = []
    for sd in seeds:
        for name, G in families(sd):
            nodes = list(G)
            pairs = list(itertools.combinations(nodes, 2))
            if len(pairs) > 14:
                import random
                pairs = random.Random(sd).sample(pairs, 14)
            for s, t in pairs:
                if s == t:
                    continue
                L, W = pick_L(G, s, t)
                if L is None:
                    continue
                cands = [v for v in G if v not in (s, t)]
                if len(cands) < 2:
                    continue
                prof, avoid = profiles(G, s, t, L, W)
                # independent check of the profile on one candidate
                v0 = cands[0]
                tot['dpchecks'] += 1
                if dp_profile(G, s, t, L, v0) != prof[v0]:
                    tot['dpfail'] += 1
                Pset = partition(cands, avoid)
                Pc0 = partition(cands, {v: prof[v][0] for v in cands})
                Pprof = partition(cands, prof)
                tot['cases'] += 1
                if sum(len(b) for b in Pc0) > sum(len(b) for b in Pset):
                    tot['c0_coarser'] += 1
                if not Pset:
                    continue
                orb = auto_orbits(G, s, t)
                profkey = {v: prof[v] for v in cands}
                finer = False
                for blk in Pset:
                    for a, b in itertools.combinations(blk, 2):
                        tot['setcoll'] += 1
                        if profkey[a] != profkey[b]:
                            tot['split'] += 1
                            finer = True
                            if len(examples) < 6:
                                examples.append((name, s, t, L, a, b,
                                                 prof[a], prof[b]))
                        elif b in orb[a]:
                            tot['auto'] += 1
                        else:
                            tot['genuine'] += 1
                if finer:
                    tot['prof_finer'] += 1
    print("=" * 94)
    print(" profile vs walk-avoidance classes")
    print("=" * 94)
    print("  (s,t,L) cases examined                     %6d" % tot['cases'])
    print("  profile cross-checked against DP           %6d, mismatches %d"
          % (tot['dpchecks'], tot['dpfail']))
    print("  cases where c_0 alone is coarser than W_v  %6d" % tot['c0_coarser'])
    print()
    print("  candidate pairs the paper's classes merge   %6d" % tot['setcoll'])
    print("    split by the profile                     %6d" % tot['split'])
    print("    unsplit, related by an automorphism      %6d  (no invariant can)"
          % tot['auto'])
    print("    unsplit, NOT automorphic                 %6d  <-- genuine failures"
          % tot['genuine'])
    print()
    print("  cases where the profile strictly refines   %6d / %d"
          % (tot['prof_finer'], tot['cases']))
    if examples:
        print("\n  examples of a split:")
        for nm, s, t, L, a, b, pa, pb in examples:
            print("   %-18s s=%d t=%d L=%d | v=%d %s" % (nm, s, t, L, a, pa))
            print("   %-18s                | v=%d %s" % ("", b, pb))


if __name__ == "__main__":
    main()
