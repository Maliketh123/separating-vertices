# Separating vertices by counts of avoiding walks

Code and papers for work on when counts of walks avoiding a vertex distinguish
that vertex from another.

Fix two endpoints `s`, `t` in a connected graph and a length `L`. For a vertex
`u`, count the `s`–`t` walks of length `L` that never enter `u`. The reading at
`s, t` tells `u` and `v` apart exactly when the counts for avoiding `u`, for
avoiding `v`, and for avoiding both are not all equal.

Author: Nikhil Acharya, Department of Mathematics and Computing, National
Institute of Technology Hamirpur.

Published record: [hexagon:2612.01239v1](https://hexagonmath.org/abs/2612.01239v1)

## Layout

```
paper/     the note: statements, proofs, figures
scripts/   verification for every computational claim in the note
legacy/    an earlier, longer manuscript and its code (see below)
```

## The note

`paper/note.pdf` and `paper/note.tex`. Seven pages. Main results:

| Result | Statement |
|---|---|
| Lemma 1 | A reading separates `u` from `v` at length `L` exactly when some length-`L` walk between the endpoints enters one of them and not the other. |
| Theorem 2 | A pair separates `u` from `v` exactly when it lies in `A \ {u}` or `B \ {v}`, where `A` is the component of `u` in `G−v` and `B` the component of `v` in `G−u`. |
| Proposition 3 | The least separating length is `min( d_A(s,u)+d_A(u,t), d_B(s,v)+d_B(v,t) )`. |
| Corollary 4 | If either vertex is not a cut vertex, every admissible pair separates them. |
| Theorem 5 | The path on four vertices with its interior pair is the only connected graph and pair no reading separates. |
| Lemma 6 | An edge separates every two vertices lying off it. |
| Proposition 7 | No two endpoint pairs resolve a connected graph on `n ≥ 4` vertices. |
| Theorem 8 | Three pairwise disjoint pairs resolve every connected graph on `n ≥ 6` vertices. |

## Verification

Every script decides separation by counting walks directly — zeroing the rows
and columns of the deleted vertices and taking powers of the adjacency matrix —
rather than by applying Theorem 2. So the checks are independent of the results
they test, not restatements of them.

| Script | Checks | Result |
|---|---|---|
| `characterise.py` | Theorem 2, against brute force; slack in the three-pair bound | no counterexample |
| `minlength.py` | Proposition 3, against brute force on every connected graph of order 4, 5, 6 | 10,746 cases, 0 mismatches |
| `cutvertex.py` | Corollary 4 | 1,111 graphs, 0 counterexamples, 845 cut-vertex pairs encountered |
| `edgelemma.py` | Lemma 6, and the three-cover property when the matching number is at most 2 | 0 counterexamples |
| `sixvertex.py` | Remark 9: the case `n = 6` of Theorem 8 | 112 connected graphs, 0 without a resolving disjoint triple |
| `nu2.py` | exhaustive sweep of connected graphs with matching number 2 | every graph resolved |
| `nu2proof.py` | the triple prescribed in the last case of Theorem 8 | 604 graphs covered, 0 failures; 40 uncovered, all of order 6, all resolvable |
| `multipair2.py` | the separation relation and minimum pair counts (library used by the others) | — |
| `howmany.py` | minimum number of pairs needed, exhaustive at `n = 7` | — |
| `sweep.py` | trees, structured families, random graphs | — |

Run any of them directly:

```
pip install networkx numpy
python3 scripts/sixvertex.py
```

`sixvertex.py` takes a few minutes. The rest are faster.

## legacy/

`legacy/walk-sum-long.pdf` is an earlier and longer manuscript. It places the
same combinatorial results inside a weighted walk-sum construction: each vertex
carries a unit-modulus complex weight, the phases are tuned numerically so the
total amplitude between the endpoints vanishes, and deleting a vertex leaves the
amplitude of the walks that avoid it.

That framing does not hold up. The transfer matrix is not unitary, so the
construction is not a quantum walk and the amplitude is not a measurable
quantity. The combinatorial results do not depend on any of it, which is why
they are stated on their own in `paper/`.

`legacy/code/` holds the scripts and logs behind the longer manuscript's tables.

## Reproducibility note

A large language model assisted with literature searches, with drafting and
editing prose, and with writing and running the scripts here. The proofs in
`paper/` were written by the author, who takes responsibility for the
statements, proofs and conclusions.

## License

MIT for the code. The papers are the author's own work; please cite rather than
redistribute.
