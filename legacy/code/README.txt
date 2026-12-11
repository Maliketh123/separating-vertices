Supplementary material for
"Identifying Vertices from a Null in a Weighted Walk Sum"
Nikhil Acharya

Environment
-----------
Python 3.13, NumPy 2.5, SciPy 1.18, mpmath 1.4 (for the high-precision check),
NetworkX (for the enumerations of Section 4.7), 64-bit Linux, Intel Xeon at
2.80 GHz with two cores.  Run any script with

    PYTHONPATH=. python3 <script>.py


Part A.  The construction and the measurements (Sections 3 and 4.1-4.6)
-----------------------------------------------------------------------
fsum2.py      graph families, the transfer matrix, the walk sum, the analytic
              Jacobian of Eq. (6), the residual, and the seeded L-BFGS-B design.
wlib.py       exact integer walk counts N_K, s-t cut vertices, L_cov, and the
              length rule of Section 3.3.
verify.py     the length audit: L_cov against the chosen L, the single-walk
              obstruction on paths, and the theta(3,8) parity example.

final.py      Tables 1 and 2.                       -> final1.json,  final.log
final2.py     noise, length sensitivity, cost, the  -> final2.json, final2.log
              diamond example, theta(3,8), and the
              bipartite sufficiency check.
final3.py     the 150-vertex run, the diamond at    -> final3.log
              L = 3, and the cospectral comparisons
              of Section 2.
check_rev.py  Tables 1 and 2 under the between-     -> rev1.json, rev.log
              class acceptance rule, with the
              coverage check, plus the two examples
              of Section 4.1.
starts.py     eight starts per configuration.       -> starts.json, starts.log
starts2.py    Table 4, including the absolute and   -> starts2.json, starts2.log
              normalised pass counts and the rank
              of the first start.
stats.py      restart statistics and the unfiltered -> stats.json, stats.log
              first-null accuracy of Section 4.2.
extra.py      the 50-digit recomputation of every   -> extra.json, extra.log
              null, absolute gaps and their
              denominators, per-graph noise
              (Table 5), a Nelder-Mead baseline,
              and one reading against the whole
              candidate table.
hp.py, hp2.py the high-precision checks at the      -> hp.json, hp2.json,
              larger sizes.                            hp.log, hp2.log
large.py,     the runs beyond 150 vertices that     -> large.json, large2.json,
large2.py     form the lower block of Table 4.         large.log, large2.log
profile_test.py, profile_test2.py, profile_test3.py
              separation margins against the double-precision floor
              (Table 3) and the partition-intersection check.
rerun_paper.py  re-runs the reported configurations end to end.
gapbound.py, verify_bound.py, mono16.py, bigclasses.py, psi_dep.py
              the supporting checks behind Corollary 3 and Remark 4.
audit_fsum_new.py  cross-checks the reported figures against the stored JSON.

baseline.py, exact.py, proof.py, scale.py, sidon.py, stress.py,
tests.py, tests2.py, tests3.py
              development checks kept for completeness, with logs t12.log,
              t2.log, t3.log, sidon.log.


Part B.  Separation by a family of readings (Section 4.7)
---------------------------------------------------------
These use NetworkX and exact integer walk counts, at lengths up to 2n + 4
unless noted.

multipair2.py   the resolution result: every connected graph on four to seven
                vertices, with the path on four vertices the only one carrying
                a pair that no reading separates.
sweep.py        the same over trees to eleven vertices, 120 structured graphs
                to fourteen, and 248 random graphs to fourteen; also the
                minimum number of pairs at small orders.
howmany.py      the minimum number of pairs, exhaustively at seven vertices and
                by sampling to twelve, plus the structured families.
characterise.py Theorem 11 against direct evaluation of Eq. (8), and how many
                pairwise-disjoint triples resolve each graph.
edgelemma.py    Lemma 14, and the three-cover check on graphs whose largest
                matching has at most two edges.
cutvertex.py    Corollary 12: when either vertex is not a cut vertex, every
                admissible pair separates, so only pairs of cut vertices can
                resist a reading.
nu2.py          all 644 connected graphs on six to eight vertices whose largest
                matching has exactly two edges.
nu2proof.py     the third pair prescribed by the last case of Theorem 16, over
                that whole family.


Part C.  Checks on the manuscript itself
----------------------------------------
table-audit.py          extracts the tables from the LaTeX source and tests
                        every numerical claim in the prose against them:
                        accuracy as classes over candidates, the |T| range, the
                        margin bounds, the pass counts of Table 4, the row and
                        configuration totals, and the n^-1.4 fit.
generator-fingerprint.py  recovers the random-graph generator from the walks
                        column of Table 1 and confirms L_cov for the three
                        seeded graphs.


Repeat runs
-----------
rev.repro.log and final2.repro.log are second executions of check_rev.py and
final2.py in fresh processes.  Every table entry, noise accuracy and length
sensitivity figure is identical; only the wall-clock timings differ.
rev1.orig.json is the first run, kept for that comparison.


Graphs
------
Built in fsum2.py: path(n), cycle(n), ladder(k), grid(r,c), tree(depth,branch),
star(n), complete(n), barbell(k), randg(n,m,seed).  randg starts from the path
0-1-...-(n-1) and adds distinct pairs drawn uniformly until the edge count is m.
s and t are the first and last vertices throughout.


Seeds
-----
Random graphs: seed = n, except the three smaller ones in Table 1, which use
seeds 1, 2 and 3 (randg(16,32,1), randg(24,48,2), randg(16,80,3)).
Starting phases: numpy default_rng(0) in every design call.
Noise trials: numpy default_rng(0), 200 trials per candidate per level.


Optimiser
---------
L-BFGS-B on |T|^2 with the analytic Jacobian; maxiter 4000, ftol 1e-18,
gtol 1e-14; starting phases uniform on [0, 2*pi).  A solve is accepted when
|T| < 1e-10 and, when at least two walk-avoidance classes exist, the smallest
absolute distance between residuals of different classes exceeds 1e-3.  Up to
eight restarts for Table 1 and four for Table 2.  In the reported runs every
graph was accepted on its first attempt.
