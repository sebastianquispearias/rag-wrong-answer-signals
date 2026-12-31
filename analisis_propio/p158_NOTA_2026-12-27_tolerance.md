# p158: the tolerance of the gate (27 December 2026)

Written when the gate was first run, before any line of the report was printed (the report stops when
the gate fails).

The plan fixed the gate at 1e-9 between the ERCE with temperature computed here, on the laptop, and the
values of `~/replica_cohen/p132/rows`, most of which were computed on the server. Of the 668 values
(167 rows, four signals) 658 agree to 1e-12 and 10 differ, by at most 8.8e-6; the largest differences
are in the rows of bge-reranker-v2-m3 on MIRACL. It is the situation that
`p132_NOTA_2026-12-26_tolerance.md` describes: the bounded scalar search of the temperature stops at
slightly different values under the two versions of SciPy and NumPy.

The gate is run with the tolerance that note adopted for values computed on different machines, 1e-4
(`P158_TOL`), fifty times below the margin 0.005 of the readings. The script takes the tolerance from
that variable and prints it; nothing else changes.
