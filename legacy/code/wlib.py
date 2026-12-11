"""Audit of the walk length, the null, and the resolution classes.

Exact integer walk counts (Python ints, no overflow) give:
    N_K  = number of s-t walks of length L avoiding the vertex set K
Theorem 1:  R(K) == 0 identically  <=>  N_K == 0
Theorem 2:  R(u) == R(v) identically  <=>  N_u == N_v == N_{uv}
Both are exact combinatorial tests, so the resolution classes can be computed
without any numerical design at all; the design is then checked against them.
"""
import sys, json
sys.path.insert(0, '/home/claude/bitrad')
import numpy as np
from fsum2 import (path, cycle, ladder, grid, tree, star, complete, randg,
                   barbell, adjacency, transfer, walk_sum, design, residual,
                   bfs, dist)

# ---------- exact integer walk counting ----------
def adj_list(n, edges, block=()):
    b = set(block)
    g = [[] for _ in range(n)]
    for a, c in edges:
        if a in b or c in b: continue
        g[a].append(c); g[c].append(a)
    return g

def nwalks(n, edges, s, t, L, block=()):
    """exact number of s-t walks of length L with all of `block` deleted"""
    if s in block or t in block: return 0
    g = adj_list(n, edges, block)
    v = [0]*n; v[s] = 1
    for _ in range(L):
        w = [0]*n
        for u in range(n):
            if v[u]:
                for x in g[u]: w[x] += v[u]
        v = w
    return v[t]

def dist_without(n, edges, s, t, v):
    """d_{G-v}(s,t), or None if disconnected"""
    g = adj_list(n, edges, (v,))
    d = [-1]*n; d[s] = 0; q = [s]
    while q:
        nq = []
        for u in q:
            for x in g[u]:
                if d[x] < 0: d[x] = d[u]+1; nq.append(x)
        q = nq
    return None if d[t] < 0 else d[t]

def cutverts(n, edges, s, t, cand):
    return [v for v in cand if dist_without(n, edges, s, t, v) is None]

def Lcover(n, edges, s, t):
    A = adjacency(n, edges)
    ds, dt = bfs(A, s), bfs(A, t)
    r = [v for v in range(n) if ds[v] >= 0 and dt[v] >= 0]
    return max(ds[v]+dt[v] for v in r)

def classes(n, edges, s, t, L, cand):
    """exact resolution classes by the N_u = N_v = N_uv test"""
    N = {v: nwalks(n, edges, s, t, L, (v,)) for v in cand}
    par = {v: v for v in cand}
    def find(a):
        while par[a] != a: a = par[a]
        return a
    for i, u in enumerate(cand):
        for v in cand[i+1:]:
            if N[u] != N[v]: continue
            if N[u] == nwalks(n, edges, s, t, L, (u, v)):
                ru, rv = find(u), find(v)
                if ru != rv: par[ru] = rv
    return N, len({find(v) for v in cand})

def pickL(n, edges, s, t, cand, lo=None, hi=40):
    """smallest L >= Lcover at which (i) walks exist, (ii) at least two walks so
    cancellation is arithmetically possible, (iii) the unresolvable set is no
    larger than the set of s-t cut vertices."""
    cuts = set(cutverts(n, edges, s, t, cand))
    lo = Lcover(n, edges, s, t) if lo is None else lo
    for L in range(lo, hi+1):
        W = nwalks(n, edges, s, t, L)
        if W < 2: continue
        dead = {v for v in cand if nwalks(n, edges, s, t, L, (v,)) == 0}
        if dead == cuts: return L, W, cuts, dead
    return None, None, cuts, None

