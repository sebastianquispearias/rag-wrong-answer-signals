# p163: amendment to the sampling unit (27 December 2026, before any human label exists)

The note of this morning fixed the unit as a distinct triple (question, references, answer) delivered in
at least one condition. When the sample was drawn the script printed the share of answers that the judge
calls wrong in that population: 0.4213 in TriviaQA and 0.3668 in PopQA, against 0.20 to 0.25 inside each
condition (rows of `p157`). The reason is the unit, not the data: a correct answer is usually the same
string in the eight conditions of a collection and counts once, while wrong answers differ between
conditions and count several times. An error measured on distinct answers is therefore not the error
among what a condition delivers, which is the quantity of reading 1.

Only the verdicts of the judge were seen; no item was shown to the annotator and no human label exists.

Change: the unit is a delivered record, that is, one answer delivered in one condition. 100 records per
collection are drawn uniformly without replacement from all the delivered records of its eight conditions
(seed 163). A triple drawn more than once is shown once to the annotator and counted as many times as it
was drawn. The readings of the note stay as they are, computed over the drawn records. The estimate is
then the error among the delivered answers, averaged over the eight conditions of a collection in
proportion to what each delivers.

The first sample (`annotation_p163/` as written by `p163_delivered_answers_sample.py`) is replaced by the
one of `p163b_delivered_records_sample.py`; it was never opened for annotation.

Note on the page (same day, before any label): the page is the template of `p136` with the storage key and
the file name changed to `p163`, the sentence "the first 100 are enough" replaced by "all of them are
needed", and the sentence about the passages removed, because this sample shows no passages (an empty list
is added to each item so that the template works). These three edits were applied to the written page
after `p163b_delivered_records_sample.py` ran; running that script again rewrites the page without them.
