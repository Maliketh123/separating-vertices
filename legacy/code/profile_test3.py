#!/usr/bin/env python3
"""The decisive control.

The profile splits 79% of the stubborn pairs once the walk is one step longer.
But the paper's own classes might split them at that length too, with no phase
sweep at all.  If so the finding is "use a longer walk" and the profile is
irrelevant.

For every pair the paper's classes merge at its chosen L, this reports at each
length L' >= L which of the two readings separates it:

  W_v   the avoidance SET  -- the paper's reading, no sweep
  c_0   the avoidance COUNT -- what the residual amplitude actually gives
  prof  the full multiplicity profile -- the phase sweep

The question is whether 'prof splits, W does not' ever happens at a common L'.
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


def readings(W, v, L):
    mask = 0
    c = defaultdict(int)
    for i, w in enumerate(W):
        m = w.count(v)
        c[m] += 1
        if m == 0:
            mask |= (1 << i)
    prof = tuple(c[m] for m in range(L + 2))
    return mask, prof[0], prof


def auto_same(G, s, t, cap=50000):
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
    out = {}
    for b in blk.values():
        for v in b:
            out[v] = frozenset(b)
    return out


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
    out.append(("C8", nx.cycle_graph(8)))
    out.append(("corridor", nx.Graph([(0, 1), (1, 2), (2, 3), (0, 4), (4, 3),
                                      (1, 5), (5, 2)])))
    return out


def main():
    seeds = range(int(sys.argv[1]) if len(sys.argv) > 1 else 8)
    DL = 4
    tab = {d: defaultdict(int) for d in range(DL + 1)}
    tested = 0
    strict_examples = []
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
                r0 = {v: readings(W, v, L) for v in cands}
                groups = defaultdict(list)
                for v in cands:
                    groups[r0[v][0]].append(v)
                colls = [b for b in groups.values() if len(b) > 1]
                if not colls:
                    continue
                same = auto_same(G, s, t)
                # the stubborn pairs: merged by W at L and not automorphic
                stub = []
                for blk in colls:
                    for a, b in itertools.combinations(blk, 2):
                        if b not in same[a]:
                            stub.append((a, b))
                if not stub:
                    continue
                cache = {L: W}
                for d in range(DL + 1):
                    L2 = L + d
                    if L2 not in cache:
                        cache[L2] = st_walks(G, s, t, L2)
                    W2 = cache[L2]
                    if not W2:
                        continue
                    for a, b in stub:
                        ma, c0a, pa = readings(W2, a, L2)
                        mb, c0b, pb = readings(W2, b, L2)
                        wsplit = (ma != mb)
                        csplit = (c0a != c0b)
                        psplit = (pa != pb)
                        tab[d]['n'] += 1
                        tab[d]['W'] += wsplit
                        tab[d]['c0'] += csplit
                        tab[d]['prof'] += psplit
                        if psplit and not wsplit:
                            tab[d]['prof_only_vs_W'] += 1
                            if len(strict_examples) < 5:
                                strict_examples.append((fam, s, t, L2, a, b, pa, pb))
                        if psplit and not csplit:
                            tab[d]['prof_only_vs_c0'] += 1
                        if wsplit and not psplit:
                            tab[d]['W_only'] += 1
                tested += len(stub)

    print("=" * 96)
    print(" stubborn pairs (merged by the avoidance SET at the paper's L, not")
    print(" automorphic): which reading separates them, at each walk length")
    print("=" * 96)
    print("  stubborn pairs followed: %d" % tested)
    print()
    print("   length |  pairs | split by W | split by c_0 | split by profile |"
          " prof but not W | prof but not c_0 | W but not prof")
    for d in range(DL + 1):
        r = tab[d]
        if not r['n']:
            continue
        print("    L+%d   | %6d | %10d | %12d | %16d | %14d | %16d | %14d"
              % (d, r['n'], r['W'], r['c0'], r['prof'],
                 r['prof_only_vs_W'], r['prof_only_vs_c0'], r['W_only']))
    print()
    print("  'prof but not W' is the only column that would justify the sweep.")
    if strict_examples:
        print("\n  examples where the profile splits but the avoidance set does not:")
        for fam, s, t, L2, a, b, pa, pb in strict_examples:
            print("   %-12s s=%d t=%d L=%d  v=%d %s" % (fam, s, t, L2, a, pa))
            print("   %-12s                 v=%d %s" % ("", b, pb))
    else:
        print("\n  no such case occurred.")


if __name__ == "__main__":
    main()
