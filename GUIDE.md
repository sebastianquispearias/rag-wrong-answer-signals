# Guide to article B

This page is the entry point for a person or an AI assistant that has just cloned the repository and wants
to understand, check or explain article B. Every number quoted here comes from a file named next to it.

## 1. The article in five lines

A retrieval-augmented question answering system retrieves passages (BM25), re-ranks them (a cross-encoder
re-ranker), and gives the best ones to a language model, the reader, which writes the answer. The article
asks which signal tells when that answer should not be delivered. It compares three families of signals:
the uncertainty of the re-ranker, which costs many extra passes; the scores of retrieval; and the token
probabilities of the reader. The last two are produced anyway.

## 2. What it finds

| Finding | Number | Output file |
|---|---|---|
| With the same recalibration on both sides, the calibration gap of re-ranker uncertainty almost disappears | median difference from +0.0904 to +0.0021 | `analisis_propio/out/p111_report.txt` |
| Dropout dispersion gives no qualifying gain over a strong control on new questions | gain in 0 of 16 conditions | `analisis_propio/out/p157_report.txt` |
| It costs 1.75 to 9.73 times the re-ranking | | `analisis_propio/out/p131b_cost_log.txt` |
| Several reader signals together beat the usual single one | +0.0206 and +0.0535 AUROC | `analisis_propio/out/p157_report.txt` |
| On PopQA the retrieval signals add to the reader | +0.0849 AUROC, 8 of 8 conditions | `analisis_propio/out/p157_report.txt` |
| A certified delivery rule keeps the error target of 0.30 | 16 of 16 conditions | `analisis_propio/out/p157_report.txt` |
| A rule calibrated with BM25 does not carry over to a dense retriever | error up to 0.4752 | `analisis_propio/out/p159b_report.txt` |

Four readings fixed in advance failed and are reported in the article (its Table 10). One further pass that asks the reader whether its answer is true adds to the reader set in four of four conditions, and the lexical agreement of ten sampled answers gives no qualifying gain (`analisis_propio/out/p168b_report.txt`, `p168d_report.txt`, `p168e_report.txt`; Table 9 of the article).

## 3. Where things are

| What | Where |
|---|---|
| Every number with its file and quoted lines | `analisis_propio/article_b_claims.json` |
| Plan written before each analysis | `analisis_propio/pNN_NOTA_<date>.md` |
| Script and output of each analysis | `analisis_propio/pNN_*.py`, `analisis_propio/out/pNN_*` |

## 4. How to check it

```
python analisis_propio/verify_article_b_claims.py check
```

prints one line per claim and ends with `ALL BACKED` when every quoted line is in its committed output
file.

Rerunning an analysis needs the data in `~/replica_cohen/`, which are not in Git.

## 5. Words used in the article

| Word | Meaning |
|---|---|
| condition | one collection, one re-ranker, one reader and one number of delivered passages (5 or 10) |
| exploratory questions | the first samples, on which the analyses were designed |
| new questions | 3,000 questions per collection (TriviaQA, PopQA) retrieved after the plan was fixed |
| dispersion | standard deviation of the score of one passage over stochastic passes |
| strong control | scores, score-list statistics, BM25 features and lengths, with no dispersion |
| reader set | five token-probability summaries of the answer and its number of tokens |
| judge | a language model that decides whether an answer matches the reference answers |
| certified rule | a delivery cut chosen with Learn then Test so that the error stays within a target |
| higher, equivalent | labels of a difference: interval excludes zero and gain of at least 0.01, or interval within 0.01 |

## 6. Which scripts matter

The numbering follows the order of writing, not importance. For article B the central ones are `p97`
(dispersion predicted from the mean), `p111`, `p132`, `p158`, `p158b` (calibration), `p135`, `p139`, `p140`
(strong sets), `p134` (certified rule), `p146` (judge) and `p147` (analyses with the judge), `p143` and
`p157` (confirmation on new questions), `p159b` and `p159c` (other retrievers), `p162b` (removing the
evidence), `p163c` (human labels on delivered answers), `p166b` (three judges). Scripts below `p97` belong
to article A.

## 7. What is still open

The reader Gemma-4, whose answers are long sentences (`p145`). The article does not use it. The evidential re-ranker of
`p141` did not meet its two acceptance criteria and enters the article only in the exploratory detection analysis of `p141i`.

## 8. Rules

Two rules matter most: quote a number only from its output file, and
never edit a plan or a script that was already run; a change is a new dated note and a new script.

## 9. Learning the work with an assistant

Useful requests, in this order:

1. "Explain the pipeline of article B with one real question from the output files."
2. "Take claim S8 of article_b_claims.json, open its output file and show me the lines that back it."
3. "Explain the strong control and why a comparison without it would favour any added signal."
4. "Explain how the certified rule chooses its cut, with the numbers of one condition."
5. "List what the article could not confirm and where it says so."
