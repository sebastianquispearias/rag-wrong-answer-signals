# p159b: amendment before any verdict of the judge on these answers was brought or read (28 December 2026, 15:20)

The judge started on the 5,620 answers at 15:08 on the server; its output file has not been copied or opened.

## 1. Which questions fit the combinations and the cuts

Point 2 of `p159b_NOTA_2026-12-28.md` noticed that the questions with the dense and the hybrid first stage are the old
questions of `p110` (checked now: 2,929 distinct texts of PopQA are the same in the two pools). Fitting on those same
questions with their BM25 passages and evaluating on them with other passages is not an evaluation on questions unseen by
the fit. The main analysis is therefore changed:

- MAIN: everything is fitted on the OTHER 3,000 questions of the collection (those of `p143`, BM25 first stage, label of
  the judge of `p157`) and evaluated on the 3,000 questions with the dense or hybrid first stage. In PopQA 126 texts are
  shared by the two sets (`out/p160_report.txt`); in TriviaQA none. The report says so.
- SECONDARY, reported next to it: the version of the first note (fitted on the same questions with BM25).

The readings 1 to 5 of `p159_NOTA_2026-12-27.md` are given for the main analysis.

## 2. One more reading, fixed now: the filter that keeps the scores in the second cut

`out/p157b_report.txt` found, after the pre-specified filter had failed, that "score filter, then score + confidence" was
useful in 8 of 8 PopQA conditions. That was not planned. It is planned here, on answers whose verdicts do not exist on this
machine yet:

6. In PopQA with the hybrid first stage, the policy "score filter, then score + confidence" (strong signals, target 0.30) is
   useful in at least 3 of the 4 conditions, with the criterion of `p143`: calls avoided at least 0.10, correct answers at
   least 0.93 of those of the reference "score + confidence", and some answer delivered. The same count is reported for the
   dense first stage and for TriviaQA without a prediction.

If it is useful in fewer than 3 of 4, the article reports the policy as not confirmed.
