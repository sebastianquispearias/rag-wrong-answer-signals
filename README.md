# Re-Ranker Uncertainty Adds Little Beyond Retrieval Scores and Reader Probabilities in Retrieval-Augmented Question Answering

Code, analysis plans and outputs of the article. Every number of the article is listed in
`analisis_propio/article_b_claims.json` with the output file and the exact lines that back it.

## Check

```
python analisis_propio/verify_article_b_claims.py check
```

prints one line per claim and ends with `ALL BACKED`.

## Layout

| Path | Content |
|---|---|
| `GUIDE.md` | The article in five lines, its findings with their files, the words it uses, and the scripts that matter. |
| `analisis_propio/pNN_*.py` | Scripts, numbered in the order they were written. They include the ones that build the pools of passages, run the re-rankers, the readers and the judge, and extract the signals. |
| `analisis_propio/pNN_NOTA_*.md` | The plan of each analysis, written and dated before it ran. |
| `analisis_propio/out/` | Outputs that back the claims. |
| `analisis_propio/annotation_p136/`, `annotation_p163/` | The answers annotated by a person and the labels. |

The folder keeps its original name because the scripts use it as a path.

## Rerun

```
pip install -r requirements.txt
python analisis_propio/p157_confirmation_with_the_judge.py table     # the confirmation table, from the stored rows of the 16 conditions
python analisis_propio/p157_confirmation_with_the_judge.py all 8     # refits the 16 conditions from the stored signals and verdicts
python analisis_propio/p158_reference_calibrators.py run 8          # the calibration rows, from the stored pairs
```

These commands need the data described below.

## Data

The pools of passages, the generated answers, the verdicts of the judge, the matrices of signals and the model
checkpoints are not in this repository. The scripts read them from `~/replica_cohen/`. Without them the analyses cannot
be rerun, but every output that backs a claim of the article is here, and the check above verifies each of them.

## Article

The source of the article is added to this repository when the article is published.

## Licence

MIT, see `LICENSE`.
