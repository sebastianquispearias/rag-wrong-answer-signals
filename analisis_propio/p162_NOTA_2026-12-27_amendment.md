# p162: two details fixed when the scripts were written (27 December 2026, before any generation)

1. Natural Questions is left out. Its flag "the passage contains an answer" is the relevance judgment of
   the collection, not the presence of the reference string, so "the passage with the answer" is not the
   same object as in PopQA and TriviaQA, whose flag is the one of `p110_pools.py` (the normalized passage
   contains a normalized reference answer as whole words). The intervention runs on PopQA and TriviaQA.
2. The replacement passage is taken from ranks 6 to 10 of the same question (the plan of `p98` keeps ten
   passages per question with their texts): the best-ranked of them that does not contain a reference
   answer. Questions without such a passage are left out. In the control, the passage replaced is the
   last in rank among the four delivered ones that do not contain the answer.

The reader signals are read from the generation itself with the code of `p164`, both versions.
