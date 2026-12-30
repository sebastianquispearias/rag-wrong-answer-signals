"""Readings 2 and 3 of ``p166_NOTA_2026-12-28.md``: agreement between judges and the error among delivered answers per judge.

Usage: python p166b_three_judges.py

Reads the verdicts of the judge of ``p146`` (gemma) and of the two judges of ``p166`` (phi4, qwen14) on the 300 answers of
``p136`` and on the 198 answers of ``p163``, and the human labels of ``p163``. A judge whose file is missing is left out, and a
judge whose next token is one of the four words in less than 0.99 of the answers is reported and not used. Reading 1 for the
sample of ``p136`` is printed by ``p146_validation.py`` with the file of each judge.
"""
import itertools
import json
import pathlib

HERE = pathlib.Path(__file__).parent
H = pathlib.Path.home() / "replica_cohen"
FILES = {"p136": {"gemma": H / "p146" / "judge_p136.jsonl", "phi4": H / "p146" / "judge_p136_phi4.jsonl", "qwen14": H / "p146" / "judge_p136_qwen14.jsonl"},
         "p163": {"phi4": H / "p163" / "judge_phi4.jsonl", "qwen14": H / "p163" / "judge_qwen14.jsonl"}}


def read(path):
    """Verdicts of a judge by answer id, or None when the file is missing or fails the gate of the four words."""
    if not path.exists():
        return None
    r = [json.loads(l) for l in open(path)]; share = sum(x["in_words"] for x in r) / len(r)
    print(f"  {path.name}: {len(r)} answers, correct {sum(x['correct'] for x in r) / len(r):.4f}, next token among the four words {share:.4f}{'' if share >= 0.99 else '  <-- not used'}")
    return {int(x["id"]): bool(x["correct"]) for x in r} if share >= 0.99 else None


def main():
    print("== the 300 answers of p136: agreement between judges ==")
    J = {n: v for n, v in ((n, read(f)) for n, f in FILES["p136"].items()) if v}
    for a, b in itertools.combinations(J, 2):
        ids = sorted(set(J[a]) & set(J[b])); print(f"  {a} and {b}: agree in {sum(J[a][i] == J[b][i] for i in ids)} of {len(ids)} = {sum(J[a][i] == J[b][i] for i in ids) / len(ids):.4f}")
    print("\n== the 198 answers of p163 (delivered records): each judge against the annotator ==")
    key = json.load(open(HERE / "annotation_p163" / "key.json"))["items"]; lab = json.load(open(HERE / "annotation_p163" / "p163_etiquetas_autor.json"))["labels"]
    J = {"gemma": {i["id"]: not i["wrong_by_judge"] for i in key}}; J.update({n: v for n, v in ((n, read(f)) for n, f in FILES["p163"].items()) if v})
    for data in ("triviaqa", "popqa"):
        rows = [(i["id"], i["times_drawn"], lab[str(i["id"])]["correct"] == "yes") for i in key if i["data"] == data and lab[str(i["id"])]["correct"] in ("yes", "no")]; n = sum(t for _, t, _ in rows)
        print(f"  {data}: {n} records used; wrong by the annotator {sum(t for _, t, h in rows if not h) / n:.4f}")
        for name, v in J.items():
            print(f"    {name:7s} wrong {sum(t for i, t, _ in rows if not v[i]) / n:.4f}; agreement with the annotator {sum(t for i, t, h in rows if v[i] == h) / n:.4f} ({'at least' if sum(t for i, t, h in rows if v[i] == h) / n >= 0.90 else 'below'} 0.90)")
        for a, b in itertools.combinations(J, 2):
            print(f"    {a} and {b} agree in {sum(t for i, t, _ in rows if J[a][i] == J[b][i]) / n:.4f}")


if __name__ == "__main__":
    main()
