#!/usr/bin/env python3
"""Why the profile fails to refine, and whether a longer walk fixes it.

Adds to the first test:
  - automorphisms allowed to swap s and t, not only fix them pointwise
  - a structural classification of each unsplit pair (true twins? same degree?)
  - the smallest L' >= L at which the profile does split the pair, if any
  - the joint profile of the PAIR, which is what sweeping two phases reads
"""
import sys, itertools
from collections import defaultdict
import networkx as nx

MAXWALKS = 400000


def st_walks(G, s, t, L):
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
    base = Lcov(G, s, t)
    if base is None:
        return None, None
    cands = [v for v in G if v not in (s, t)]
    for L in range(max(base, 2), base + tries):
        W = st_walks(G, s, t, L)
        if not W:
            continue
        N = len(W)
        if all(0 < sum(1 for w in W if v not in w) < N for v in cands):
            return L, W
    return None, None


def prof_of(W, v, L):
    c = defaultdict(int)
    for w in W:
        c[w.count(v)] += 1
    return tuple(c[m] for m in range(L + 2))


def avoid_mask(W, v):
    m = 0
    for i, w in enumerate(W):
        if v not in w:
            m |= (1 << i)
    return m


def joint_prof(W, a, b, L):
    c = defaultdict(int)
    for w in W:
        c[(w.count(a), w.count(b))] += 1
    return tuple(sorted(c.items()))


def auto_same(G, s, t, cap=50000):
    """Union candidates related by an automorphism that fixes {s,t} as a set."""
    GM = nx.algorithms.isomorphism.GraphMatcher(G, G)
    par = {v: v for v in G}

    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a

    k = 0
    for m in GM.isomorphisms_iter():
        if {m[s], m[t]} != {s, t}:
            continue
        for a, b in m.items():
            ra, rb = find(a), find(b)
            if ra != rb:
                par[ra] = rb
        k += 1
        if k > cap:
            break
    blk = defaultdict(set)
    for v in G:
        blk[find(v)].add(v)
    same = {}
    for b in blk.values():
        for v in b:
            same[v] = frozenset(b)
    return same


def families(seed):
    import random
    rng = random.Random(seed)
    out = []
    for n in (8, 9, 10, 11, 12):
        p = rng.uniform(0.25, 0.5)
        G = nx.gnp_random_graph(n, p, seed=rng.randrange(1 << 30))
        if nx.is_connected(G):
            out.append(("G(n,p)", G))
    for n, d in ((10, 3), (12, 3), (12, 4), (14, 3), (14, 4), (16, 3)):
        try:
            G = nx.random_regular_graph(d, n, seed=rng.randrange(1 << 30))
            if nx.is_connected(G):
                out.append(("%d-regular" % d, G))
        except Exception:
            pass
    for n in (8, 10, 12):
        out.append(("BA", nx.barabasi_albert_graph(n, 2, seed=rng.randrange(1 << 30))))
    out.append(("paper ex", nx.Graph([(0, 1), (0, 2), (1, 3), (2, 3), (1, 2)])))
    out.append(("C8", nx.cycle_graph(8)))
    out.append(("K4,4", nx.complete_bipartite_graph(4, 4)))
    # a corridor: two routes, one carrying two vertices in series
    out.append(("corridor", nx.Graph([(0, 1), (1, 2), (2, 3), (0, 4), (4, 3),
                                      (1, 5), (5, 2)])))
    return out


def main():
    seeds = range(int(sys.argv[1]) if len(sys.argv) > 1 else 8)
    stat = dict(cases=0, coll=0, split=0, auto=0, gen=0)
    bycls = defaultdict(int)
    byfam = defaultdict(lambda: [0, 0])
    longerL = defaultdict(int)
    jointsplit = [0, 0]
    for sd in seeds:
        for fam, G in families(sd):
            if not nx.is_connected(G):
                continue
            nodes = list(G)
            pairs = list(itertools.combinations(nodes, 2))
            if len(pairs) > 12:
                import random
                pairs = random.Random(sd * 7 + 1).sample(pairs, 12)
            for s, t in pairs:
                L, W = pick_L(G, s, t)
                if L is None:
                    continue
                cands = [v for v in G if v not in (s, t)]
                if len(cands) < 2:
                    continue
                stat['cases'] += 1
                av = {v: avoid_mask(W, v) for v in cands}
                pf = {v: prof_of(W, v, L) for v in cands}
                groups = defaultdict(list)
                for v in cands:
                    groups[av[v]].append(v)
                colls = [b for b in groups.values() if len(b) > 1]
                if not colls:
                    continue
                same = auto_same(G, s, t)
                for blk in colls:
                    for a, b in itertools.combinations(blk, 2):
                        stat['coll'] += 1
                        byfam[fam][0] += 1
                        if pf[a] != pf[b]:
                            stat['split'] += 1
                            byfam[fam][1] += 1
                            continue
                        if b in same[a]:
                            stat['auto'] += 1
                            continue
                        stat['gen'] += 1
                        # structure of the unsplit, non-automorphic pair
                        Na, Nb = set(G[a]) - {b}, set(G[b]) - {a}
                        if Na == Nb and G.degree(a) == G.degree(b):
                            bycls['twins (same neighbourhood)'] += 1
                        elif G.degree(a) == G.degree(b):
                            bycls['same degree, not twins'] += 1
                        else:
                            bycls['different degree'] += 1
                        # does a longer walk split them?
                        got = None
                        for L2 in range(L + 1, L + 7):
                            W2 = st_walks(G, s, t, L2)
                            if not W2:
                                break
                            if prof_of(W2, a, L2) != prof_of(W2, b, L2):
                                got = L2
                                break
                        longerL['L+%d' % (got - L) if got else 'never (to L+6)'] += 1
                        # does the JOINT profile of the pair split them?
                        ja = joint_prof(W, a, b, L)
                        jb = joint_prof(W, b, a, L)
                        jointsplit[0] += 1
                        if ja != jb:
                            jointsplit[1] += 1

    print("=" * 92)
    print(" where the profile fails, and what fixes it")
    print("=" * 92)
    print("  (s,t,L) cases                                %6d" % stat['cases'])
    print("  pairs merged by the walk-avoidance classes   %6d" % stat['coll'])
    print("    split by the single-vertex profile         %6d" % stat['split'])
    print("    unsplit, automorphic (unsplittable)        %6d" % stat['auto'])
    print("    unsplit, non-automorphic                   %6d" % stat['gen'])
    print("\n  structure of the unsplit non-automorphic pairs:")
    for k, v in sorted(bycls.items(), key=lambda x: -x[1]):
        print("    %-34s %6d" % (k, v))
    print("\n  smallest longer walk length that splits them:")
    for k, v in sorted(longerL.items(), key=lambda x: (x[0] == 'never (to L+6)', x[0])):
        print("    %-34s %6d" % (k, v))
    print("\n  joint profile of the pair (two phases swept):")
    print("    pairs tested %d, asymmetric (would split) %d"
          % (jointsplit[0], jointsplit[1]))
    print("\n  split rate by family (merged / split):")
    for k, (m, s_) in sorted(byfam.items()):
        print("    %-14s %5d merged, %4d split" % (k, m, s_))


if __name__ == "__main__":
    main()
