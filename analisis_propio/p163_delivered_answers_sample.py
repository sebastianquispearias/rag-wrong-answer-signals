"""Sample of the answers that the certified rule delivers, for human annotation (plan: ``p163_NOTA_2026-12-27.md``).

The delivered answers of the policy "reference: score + confidence" on the new questions are rebuilt with the
steps of ``p143_confirmation.run`` and checked against the rows of ``p157``.  Writes, in ``annotation_p163/``,
``items.json`` (what the annotator sees), ``key.json`` (hidden: collection, verdict of the judge, exact match,
conditions that deliver the answer) and ``anotar.html``.  It changes no label.

Usage: python p163_delivered_answers_sample.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.argv = sys.argv[:1] + ["table"]
import p157_confirmation_with_the_judge as P157  # noqa: E402
C, J = P157.C, P157.J
P134, A = C.P134, C.A
HERE = Path(__file__).resolve().parent; OUT = HERE / "annotation_p163"; SEED, PER, POLICY = 163, 100, P134.POLICIES[1]


def delivered(rr, reader, data, k):
    """Rows of the new questions that the policy delivers, with the steps of ``p143_confirmation.run`` for the strong signals."""
    zo, zn = C.pair(rr, reader, data, k); no, nn = len(zo["y"]), len(zn["y"]); yall = np.concatenate([zo["y"], zn["y"]]).astype(float)
    both = lambda name: np.vstack([np.asarray(zo[name], float).reshape(no, -1), np.asarray(zn[name], float).reshape(nn, -1)])
    S, R = both("score"), both("conf"); perm = np.random.default_rng(C.SEED).permutation(no); fit, cal = perm[:int(0.57 * no)], perm[int(0.57 * no):]; test = no + np.arange(nn)
    risk = A.combination(S, yall, fit)[0]; combo = -A.combination(np.column_stack([S, R]), yall, fit)[0]; cuts = np.quantile(combo[fit], 1 - P134.SHARES)
    c = P134.choose(*P134.counts(risk, combo, yall, cal, np.array([np.inf]), cuts), C.TARGET, P134.DELTA / len(P134.SHARES))
    rows = np.flatnonzero(combo[test] >= cuts[c[1]]) if c else np.array([], int)
    return zn, rows


if __name__ == "__main__":
    pool = {d: {} for d in C.DATA}; ok = True
    for rr in C.RERANKERS:
        for reader in C.READERS:
            for data in C.DATA:
                for k in C.DEPTHS:
                    zn, rows = delivered(rr, reader, data, k); wrong = int(zn["y"][rows].sum())
                    stored = next(r for r in json.load(open(P157.W / "rows" / f"rows_{rr}_{reader}_{data}_k{k}.json"))["rows"] if r["kind"] == "decision" and r["signals"] == "strong" and r["name"] == POLICY)
                    same = (len(rows), wrong) == (stored["delivered"], stored["wrong"]); ok &= same
                    print(f"{rr} {reader} {data} k{k}: delivered {len(rows)}, wrong by the judge {wrong}; rows of p157 {stored['delivered']}, {stored['wrong']}: {'equal' if same else 'DIFFERENT'}", flush=True)
                    keys = list(J.keys(rr, reader, data + "2", k, zn["qid"]))
                    for i in rows:
                        h, q, g, a = keys[i]; u = pool[data].setdefault(h, {"question": q, "gold": list(g), "answer": a, "wrong_by_judge": bool(zn["y"][i]), "wrong_by_exact_match": bool(zn["y_exact_match"][i]), "delivered_in": []})
                        u["delivered_in"].append(f"{rr} {reader} k{k}")
    print("GATE PASSED" if ok else "GATE FAILED")
    if not ok:
        sys.exit(1)
    rng = np.random.default_rng(SEED); items, key = [], []
    for data in C.DATA:
        hs = sorted(pool[data]); pick = [hs[i] for i in rng.choice(len(hs), PER, replace=False)]
        print(f"{data}: {len(hs)} distinct delivered answers, wrong by the judge {np.mean([pool[data][h]['wrong_by_judge'] for h in hs]):.4f}; in the sample of {PER}: {np.mean([pool[data][h]['wrong_by_judge'] for h in pick]):.4f}")
        for h in pick:
            u = pool[data][h]; items.append({"question": u["question"], "gold": u["gold"], "answer": u["answer"]}); key.append({"hash": h, "data": data, **{a: u[a] for a in ("wrong_by_judge", "wrong_by_exact_match", "delivered_in")}})
    order = rng.permutation(len(items)); items = [dict(items[i], id=n + 1) for n, i in enumerate(order)]; key = [dict(key[i], id=n + 1) for n, i in enumerate(order)]
    OUT.mkdir(exist_ok=True); json.dump(items, open(OUT / "items.json", "w"), indent=1, ensure_ascii=False)
    json.dump({"population": {d: len(pool[d]) for d in C.DATA}, "policy": POLICY, "seed": SEED, "items": key}, open(OUT / "key.json", "w"), indent=1)
    page = (HERE / "p136_page_template.html").read_text().replace("/*ITEMS*/[]", json.dumps(items, ensure_ascii=False).replace("</", "<\\/"))
    for a, b in (('"p136_labels"', '"p163_labels"'), ('"p136_etiquetas_"', '"p163_etiquetas_"'), ("(p136)", "(p163)"), ("muestra p136", "muestra p163, respuestas entregadas por la regla")):
        assert a in page, a; page = page.replace(a, b)
    (OUT / "anotar.html").write_text(page); print(f"sample: {len(items)} items written to {OUT}")
