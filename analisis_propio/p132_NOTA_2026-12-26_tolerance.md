# p132: the tolerance of the gate on the server (26 December 2026)

Written when the first 30 rows computed on the server were compared with the stored values, before any
result of the search without ceiling was read from them.

The note of 25 December fixed the gate at 1e-9: the search as published, repeated by the new script, must
give the values stored in `out/p103_summary.csv` and `out/p107_summary.csv`. The stored values were computed
on the laptop (SciPy 1.16.3, NumPy 2.1.3). The server container has SciPy 1.18.1 and NumPy 2.5.5, and on
its first 30 rows 12 differ from the stored values by more than 1e-9; the largest difference is 1.7e-5 (an
end of a bootstrap interval), the others at most 3.4e-6. The bounded scalar search stops at slightly
different temperatures under the two versions.

What is done:

- The exact gate, at 1e-9, is run on the laptop for the 37 rows with at most 25,000 pairs (SciDocs and
  MIRACL), with the same script and the same input files (`P132_DIR=~/replica_cohen/p132_local`). On the
  first 21 of them the largest difference with the stored values is 9.9e-17. This shows that the copy of
  the loop in `p132` is the computation that produced the published numbers.
- For the rows computed on the server the gate is run with a tolerance of 1e-4 (`P132_TOL=1e-4`). The
  quantity of interest is a change of the ERCE of at least the margin 0.005, fifty times that tolerance; a
  row whose value with the search as published differs from the stored one by more than 1e-4 stops the
  report as before.
- For the 37 small rows the report uses the values computed on the laptop.

Nothing else of the plan changes.
