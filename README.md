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
| `analisis_propio/pNN_*.py` | Analysis scripts, numbered in the order they were written. |
| `analisis_propio/pNN_NOTA_*.md` | The plan of each analysis, written and dated before it ran. |
| `analisis_propio/out/` | Outputs that back the claims. |
| `analisis_propio/annotation_p136/`, `annotation_p163/` | The answers annotated by a person and the labels. |

The folder keeps its original name because the scripts use it as a path.

## Data

The pools of passages, the generated answers, the verdicts of the judge and the model checkpoints are not in this
repository. The scripts read them from `~/replica_cohen/`. Without them the analyses cannot be rerun, but every output
that backs a claim of the article is here.

## Article

The source of the article is added to this repository when the article is published.

## Licence

MIT, see `LICENSE`.
