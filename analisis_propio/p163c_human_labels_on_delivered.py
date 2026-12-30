"""The readings of ``p163`` with the human labels on the delivered answers (plan: ``p163_NOTA_2026-12-27.md`` and ``p163c_NOTA_2026-12-28.md``).

Usage: python p163c_human_labels_on_delivered.py

Reads the key of the sample and the exported labels, and prints, per collection, the error among the delivered records with
the human label and with the judge, their agreement, and the records accepted by the judge that the annotator rejects. A
record is an answer delivered in one condition, so an answer counts as many times as it was drawn. The same is printed
without the answers about which the annotator asked.
"""
import json
import pathlib

from scipy.stats import beta

HERE = pathlib.Path(__file__).parent / "annotation_p163"
ASKED, TARGET = {5, 97, 123, 176}, 0.30
upper = lambda w, n: 1.0 if w >= n else float(beta.ppf(0.95, w + 1, n - w))


def readings(items, labels, skip):
    """Prints the three readings of the plan over the records of ``items`` whose id is not in ``skip``."""
    for data in ("triviaqa", "popqa"):
        rows = [(i, labels[str(i["id"])]["correct"]) for i in items if i["data"] == data and i["id"] not in skip]
        drawn = sum(i["times_drawn"] for i, _ in rows); apart = sum(i["times_drawn"] for i, c in rows if c == "undecided")
        used = [(i["times_drawn"], c == "no", i["wrong_by_judge"]) for i, c in rows if c in ("yes", "no")]; n = sum(t for t, _, _ in used)
        human, judge = sum(t for t, h, _ in used if h), sum(t for t, _, j in used if j); agree = sum(t for t, h, j in used if h == j)
        accepted = sum(t for t, _, j in used if not j); rejected = sum(t for t, h, j in used if h and not j)
        bound = upper(human, n)
        print(f"{data}: {len(rows)} answers, {drawn} records; cannot decide {apart}; used {n}")
        print(f"  1. wrong by the annotator {human} of {n} = {human / n:.4f}; upper bound at 95 % {bound:.4f}; at most {TARGET}: {'YES' if bound <= TARGET else 'NO'}")
        print(f"  2. wrong by the judge {judge} of {n} = {judge / n:.4f}; agreement {agree} of {n} = {agree / n:.4f}")
        print(f"  3. accepted by the judge {accepted}; of them rejected by the annotator {rejected} = {rejected / accepted:.4f}; upper bound at 95 % {upper(rejected, accepted):.4f}")
        print(f"     rejected by the judge {n - accepted}; of them accepted by the annotator {sum(t for t, h, j in used if j and not h)}")


def main():
    key = json.load(open(HERE / "key.json")); labels = json.load(open(HERE / "p163_etiquetas_autor.json"))["labels"]
    missing = [i["id"] for i in key["items"] if labels.get(str(i["id"]), {}).get("correct") not in ("yes", "no", "undecided")]
    print(f"answers {len(key['items'])}, without a label {len(missing)}; records drawn {sum(i['times_drawn'] for i in key['items'])}\n")
    if missing:
        return
    print("== all the answers =="); readings(key["items"], labels, set())
    print(f"\n== without the {len(ASKED)} answers about which the annotator asked (ids {sorted(ASKED)}) =="); readings(key["items"], labels, ASKED)


if __name__ == "__main__":
    main()
