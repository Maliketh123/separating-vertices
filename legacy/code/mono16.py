#!/usr/bin/env python3
import sys
sys.path.insert(0, '/home/claude/bitrad')
from collections import defaultdict
from fsum2 import (path, cycle, ladder, grid, tree, star, complete, randg,
                   barbell)
from wlib import pickL, cutverts
CAP = 700000
def mono(n, edges, s, t, L):
    g=[[] for _ in range(n)]
    for a,b in edges: g[a].append(b); g[b].append(a)
    c=defaultdict(int); st=[(s,0,())]
    while st:
        u,d,m=st.pop()
        if d==L:
            if u==t:
                c[tuple(sorted(m))]+=1
                if sum(c.values())>CAP: return None
            continue
        for w in g[u]: st.append((w,d+1,m+(w,)))
    return c
F=[("Path 8",path(8)),("Path 12",path(12)),("Cycle C10",cycle(10)),
   ("Ladder k=5",ladder(5)),("Ladder k=8",ladder(8)),("Grid 3x4",grid(3,4)),
   ("Grid 4x4",grid(4,4)),("Tree depth 3",tree(3)),("Barbell k=4",barbell(4)),
   ("Barbell k=5",barbell(5)),("Complete K6",complete(6)),
   ("Complete K8",complete(8)),("Star 10",star(10)),
   ("Random n=16",randg(16,32,1)),("Random n=24",randg(24,48,2)),
   ("Dense n=16",randg(16,80,3))]
dist=0; rat=[]
print("  graph           L  walks  monomials  c_max  c_max/N  cand cuts classes-check")
for nm,(n,e) in F:
    s,t=0,n-1
    cand=[v for v in range(n) if v not in (s,t)]
    L,Nw,_,_=pickL(n,e,s,t,cand)
    c=mono(n,e,s,t,L)
    cs=sorted(c.values(),reverse=True); N=sum(cs)
    cuts=len(cutverts(n,e,s,t,cand))
    exp=len(cand)-cuts+(1 if cuts else 0)
    if len(cs)==N: dist+=1
    rat.append(cs[0]/N)
    print("  %-15s %2d %6d %10d %6d %8.4f %5d %4d  %d"
          % (nm,L,N,len(cs),cs[0],cs[0]/N,len(cand),cuts,exp))
print("\n  families where every walk carries a distinct monomial: %d of %d" % (dist,len(F)))
print("  c_max/N ranges %.4f to %.4f" % (min(rat),max(rat)))
