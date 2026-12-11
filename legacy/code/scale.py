import sys; sys.path.insert(0,'/home/claude/bitrad')
import numpy as np
from fsum import *

def good_L(A,s,t,target):
    """smallest L >= target with a nonzero walk count (handles bipartite parity)"""
    for L in range(target, target+4):
        if abs(walk_sum(A.astype(complex),L,s,t)) > 1e-9: return L
    return target

def run(nm, n, edges, s, t, Ltarget, seed=0):
    A=adjacency(n,edges); L=good_L(A,s,t,Ltarget)
    nodes=[v for v in range(n) if v not in (s,t)]
    th,tot,gap = design(A,L,s,t,nodes,seed=seed,iters=3000)
    vals=np.array([residual(A,th,L,s,t,k) for k in nodes])
    hit=sum(nodes[int(np.argmin(np.abs(vals-residual(A,th,L,s,t,k))))]==k for k in nodes)
    W = abs(walk_sum(np.abs(transfer(A,th*0)),L,s,t))          # number of walks
    scale = float(np.max(np.abs(vals)))                        # typical |R|
    g = float(np.min(np.abs(vals[:,None]-vals[None,:])+np.eye(len(vals))*1e9))
    return dict(nm=nm,n=n,L=L,W=W,tot=tot,gap=g,scale=scale,
                rel=g/max(scale,1e-18), acc=hit/len(nodes))

rows=[]
for k in range(4,9):                       # ladders of growing size
    n,e = ladder(k); rows.append(run("ladder k=%d"%k, n, e, 0, 2*k-2, 2*k-1))
for c in range(3,7):                       # grids
    n,e = grid(3,c); rows.append(run("grid 3x%d"%c, n, e, 0, n-1, 3+c))
for n in (10,12,14,16):                    # random
    nn,e = randg(n, 2*n, n); rows.append(run("random n=%d"%n, nn, e, 0, n-1, 7))

print("%-13s %3s %3s %12s %9s %9s %10s %10s %6s"%
      ("graph","n","L","walks","|total|","min gap","max |R|","gap/|R|","acc"))
for r in rows:
    print("%-13s %3d %3d %12.3g %9.2e %9.3f %10.3g %10.2e %5.0f%%"%
          (r["nm"],r["n"],r["L"],r["W"],r["tot"],r["gap"],r["scale"],r["rel"],100*r["acc"]))
