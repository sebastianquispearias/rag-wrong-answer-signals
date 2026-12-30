"""Sample of delivered records for human annotation, with the unit of ``p163_NOTA_2026-12-27_amendment.md``.

Uses ``delivered`` of ``p163_delivered_answers_sample.py`` (already checked against the rows of ``p157``) and draws
records, one answer delivered in one condition, instead of distinct answers.

Usage: python p163b_delivered_records_sample.py
"""
import json
import sys
from collections import Counter

import numpy as np

import p163_delivered_answers_sample as P

C, J, OUT, SEED, PER = P.C, P.J, P.OUT, P.SEED, P.PER

if __name__ == "__main__":
    records = {d: [] for d in C.DATA}; unit = {}
    for rr in C.RERANKERS:
        for reader in C.READERS:
            for data in C.DATA:
                for k in C.DEPTHS:
                    zn, rows = P.delivered(rr, reader, data, k); keys = list(J.keys(rr, reader, data + "2", k, zn["qid"]))
                    for i in rows:
                        h, q, g, a = keys[i]; records[data].append(h)
                        unit[h] = {"question": q, "gold": list(g), "answer": a, "data": data, "wrong_by_judge": bool(zn["y"][i]), "wrong_by_exact_match": bool(zn["y_exact_match"][i])}
    rng = np.random.default_rng(SEED); drawn = Counter()
    for data in C.DATA:
        R = records[data]; pick = [R[i] for i in rng.choice(len(R), PER, replace=False)]; drawn.update(pick)
        print(f"{data}: {len(R)} delivered records in 8 conditions, wrong by the judge {np.mean([unit[h]['wrong_by_judge'] for h in R]):.4f}; in the {PER} drawn: {np.mean([unit[h]['wrong_by_judge'] for h in pick]):.4f}; distinct answers among them {len(set(pick))}")
    hs = [h for h in drawn]; order = rng.permutation(len(hs)); items, key = [], []
    for n, i in enumerate(order):
        h = hs[i]; u = unit[h]; items.append({"question": u["question"], "gold": u["gold"], "answer": u["answer"], "id": n + 1})
        key.append({"id": n + 1, "hash": h, "data": u["data"], "times_drawn": drawn[h], "wrong_by_judge": u["wrong_by_judge"], "wrong_by_exact_match": u["wrong_by_exact_match"]})
    OUT.mkdir(exist_ok=True); json.dump(items, open(OUT / "items.json", "w"), indent=1, ensure_ascii=False)
    json.dump({"unit": "delivered record", "records": {d: len(records[d]) for d in C.DATA}, "policy": P.POLICY, "seed": SEED, "drawn_per_collection": PER, "items": key}, open(OUT / "key.json", "w"), indent=1)
    page = (P.HERE / "p136_page_template.html").read_text().replace("/*ITEMS*/[]", json.dumps(items, ensure_ascii=False).replace("</", "<\\/"))
    for a, b in (('"p136_labels"', '"p163_labels"'), ('"p136_etiquetas_"', '"p163_etiquetas_"'), ("(p136)", "(p163)"), ("muestra p136", "muestra p163, respuestas entregadas por la regla")):
        assert a in page, a; page = page.replace(a, b)
    (OUT / "anotar.html").write_text(page); print(f"{sum(drawn.values())} records drawn, {len(items)} distinct items to annotate, written to {OUT}")
