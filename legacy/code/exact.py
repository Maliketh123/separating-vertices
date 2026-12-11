import sys; sys.path.insert(0,'/home/claude/bitrad')
import numpy as np
from scipy.optimize import minimize
from fsum import *
from scale import good_L

def design_exact(A,L,s,t,nodes,seed=0,gap=0.3,lam=30.0):
    """|total|^2 is smooth in theta -- use a real optimiser, not hill-climbing."""
    n=A.shape[0]; rg=np.random.default_rng(seed)
    def obj(th):
        tot=walk_sum(transfer(A,th),L,s,t)
        R=np.array([residual(A,th,L,s,t,k) for k in nodes])
        d=np.abs(R[:,None]-R[None,:])+np.eye(len(R))*1e9
        pen=np.sum(np.maximum(0.0,gap-d.min(axis=1))**2)
        return abs(tot)**2 + lam*pen
    best=None
    for trial in range(6):
        th0=rg.uniform(0,2*np.pi,n)
        r=minimize(obj,th0,method='Nelder-Mead',
                   options=dict(maxiter=20000,maxfev=20000,xatol=1e-12,fatol=1e-16))
        if best is None or r.fun<best.fun: best=r
    th=best.x
    tot=abs(walk_sum(transfer(A,th),L,s,t))
    R=np.array([residual(A,th,L,s,t,k) for k in nodes])
    d=np.abs(R[:,None]-R[None,:])+np.eye(len(R))*1e9
    return th,tot,float(d.min()),R

print("%-13s %3s %3s %11s %11s %10s %10s %6s"%
      ("graph","n","L","|total| old","|total| new","min gap","gap/|R|","acc"))
for nm,(n,e),Lt in [("grid 3x4",grid(3,4),7),("grid 3x6",grid(3,6),9),
                    ("grid 3x8",grid(3,8),11),("ladder k=6",ladder(6),11),
                    ("random n=16",randg(16,32,16),7),("random n=20",randg(20,40,20),7)]:
    s,t=0,n-1
    A=adjacency(n,e); L=good_L(A,s,t,Lt)
    nodes=[v for v in range(n) if v not in (s,t)]
    th_o,tot_o,_=design(A,L,s,t,nodes,seed=0,iters=2000)
    th,tot,gap,R=design_exact(A,L,s,t,nodes,seed=0)
    hit=sum(nodes[int(np.argmin(np.abs(R-R[i])))]==k for i,k in enumerate(nodes))
    print("%-13s %3d %3d %11.2e %11.2e %10.3f %10.2e %5.0f%%"%
          (nm,n,L,tot_o,tot,gap,gap/max(abs(R).max(),1e-18),100*hit/len(nodes)))
