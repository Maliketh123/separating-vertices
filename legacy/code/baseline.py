"""Problem 3: what does this beat, and when?"""
import sys, time; sys.path.insert(0,'/home/claude/bitrad')
import numpy as np
from fsum2 import *

print("One residual read vs scanning the nodes one at a time.")
print("The method wins per query when   c_test / c_arith  >  2|E|L / n")
print()
print("%-14s %4s %5s %4s %12s %12s %14s"%("graph","n","|E|","L","1 query (ms)","design (s)","c_test/c_arith"))
for nm,(n,e) in [("grid 3x4",grid(3,4)),("grid 3x8",grid(3,8)),("grid 3x16",grid(3,16)),
                 ("ladder k=8",ladder(8)),("random n=40",randg(40,80,40)),
                 ("random n=80",randg(80,160,80)),("random n=150",randg(150,300,150))]:
    A=adjacency(n,e); s,t=0,n-1; L=L_cover(A,s,t)
    nodes=[v for v in range(n) if v not in (s,t)]
    t0=time.time(); tot,gap,th,R=design(A,L,s,t,nodes,seed=0,restarts=3); td=time.time()-t0
    t0=time.time()
    for _ in range(50): residual(A,th,L,s,t,nodes[0])
    tq=(time.time()-t0)/50*1000
    cross = 2*len(e)*L/n
    print("%-14s %4d %5d %4d %12.3f %12.2f %14.1f"%(nm,n,len(e),L,tq,td,cross))

print()
print("Amortisation: the design and the lookup table are paid once per graph.")
print("%-14s %4s %12s %12s %10s"%("graph","n","design (s)","table (s)","queries to amortise"))
for nm,(n,e) in [("grid 3x8",grid(3,8)),("random n=80",randg(80,160,80))]:
    A=adjacency(n,e); s,t=0,n-1; L=L_cover(A,s,t)
    nodes=[v for v in range(n) if v not in (s,t)]
    t0=time.time(); tot,gap,th,R=design(A,L,s,t,nodes,seed=0,restarts=3); td=time.time()-t0
    t0=time.time(); tab=[residual(A,th,L,s,t,k) for k in nodes]; tt=time.time()-t0
    t0=time.time()
    for _ in range(50): residual(A,th,L,s,t,nodes[0])
    tq=(time.time()-t0)/50
    print("%-14s %4d %12.3f %12.3f %10.0f"%(nm,n,td,tt,(td+tt)/max(tq,1e-12)))
