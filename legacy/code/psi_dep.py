#!/usr/bin/env python3
"""Does the residual read after deleting v depend on v's own weight at all?"""
import sys
sys.path.insert(0, '/home/claude/bitrad')
import numpy as np
from fsum2 import (cycle, grid, tree, randg, adjacency, residual, walk_sum,
                   transfer)
from wlib import pickL

rng = np.random.default_rng(3)
print("  graph        v | R(v) at theta_v = 0, pi/3, pi, 1.7  | max spread"
      "  | dT/dtheta_v")
for name, (n, edges) in (("Cycle C10", cycle(10)), ("Grid 3x4", grid(3, 4)),
                         ("Tree d3", tree(3)), ("Random16", randg(16, 32, 1))):
    s, t = 0, n - 1
    cand = [v for v in range(n) if v not in (s, t)]
    L, _, _, _ = pickL(n, edges, s, t, cand)
    A = adjacency(n, edges)
    th = rng.uniform(0, 2*np.pi, n)
    for v in cand[:3]:
        vals = []
        for x in (0.0, np.pi/3, np.pi, 1.7):
            th2 = th.copy(); th2[v] = x
            vals.append(residual(A, th2, L, s, t, [v]))
        spread = max(abs(a-b) for a in vals for b in vals)
        # for contrast: does the FULL sum T depend on theta_v?
        t1 = abs(walk_sum(transfer(A, th), L, s, t))
        th3 = th.copy(); th3[v] += 0.9
        t2 = abs(walk_sum(transfer(A, th3), L, s, t))
        print("  %-12s %2d | %s | %.2e | %.3e"
              % (name, v, "  ".join("%7.3f" % abs(z) for z in vals),
                 spread, abs(t2-t1)))
