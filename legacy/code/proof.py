"""Problem 2: is the ceiling exactly the incidence-class count?

Two candidate equivalences:
  chi_u = chi_v        same SET of walks avoided        (combinatorial)
  P_uv == 0            R(u)-R(v) vanishes identically   (algebraic, exact)
chi equal => P == 0.  The converse can fail if monomials cancel.  Check which
one the measured ceiling actually follows.
"""
import sys, itertools; sys.path.insert(0,'/home/claude/bitrad')
import numpy as np
from fsum2 import *

def walks(adj, s, t, L):
    out=[]
    def go(v, acc):
        if len(acc)-1==L:
            if v==t: out.append(tuple(acc))
            return
        for u in adj[v]: go(u, acc+[u])
    go(s,[s]); return out

def chi_classes(n, edges, s, t, L):
    adj={v:[] for v in range(n)}
    for a,b in edges: adj[a].append(b); adj[b].append(a)
    W=walks(adj,s,t,L); nodes=[v for v in range(n) if v not in (s,t)]
    sig={}
    for v in nodes:
        sig.setdefault(frozenset(i for i,w in enumerate(W) if v in w),[]).append(v)
    return len(sig), len(W), nodes

def alg_classes(A, s, t, L, nodes, probes=6, seed=5):
    rg=np.random.default_rng(seed); sig={}
    for v in nodes:
        key=tuple(np.round(residual(A,rg2,L,s,t,v),9)
                  for rg2 in [rg.uniform(0,2*np.pi,A.shape[0]) for _ in range(probes)])
        sig.setdefault(key,[]).append(v)
    return len(sig)

print("%-14s %4s %4s %7s %8s %8s %8s %s"%("graph","n","L","walks","chi-cls","alg-cls","acc","agree"))
for nm,(n,e) in [("path 8",path(8)),("cycle C8",cycle(8)),("ladder k=4",ladder(4)),
                 ("ladder k=5",ladder(5)),("grid 3x3",grid(3,3)),("grid 3x4",grid(3,4)),
                 ("tree d=2 b=2",tree(2,2)),("barbell k=4",barbell(4)),
                 ("complete K6",complete(6)),("random n=10",randg(10,18,7))]:
    A=adjacency(n,e); s,t=0,n-1; L=L_cover(A,s,t)
    if L is None or L>9: print("%-14s  skipped (L=%s)"%(nm,L)); continue
    cc,W,nodes=chi_classes(n,e,s,t,L)
    ac=alg_classes(A,s,t,L,nodes)
    tot,gap,th,R=design(A,L,s,t,nodes,seed=0,restarts=4)
    hit=sum(nodes[localise(R,residual(A,th,L,s,t,k))]==k for k in nodes)
    acc=hit/len(nodes)
    agree = "acc=alg" if abs(acc-ac/len(nodes))<1e-9 else "MISMATCH"
    if cc!=ac: agree += " ; chi!=alg"
    print("%-14s %4d %4d %7d %8d %8d %7.0f%% %s"%(nm,n,L,W,cc,ac,100*acc,agree))
