"""Skip the reader call from the signals of the re-ranker, then deliver or withhold with the reader confidence (plan: ``p126_NOTA_2026-12-24.md``).

Usage: python p126_whole_decision.py <re-ranker> <reader> <collection> <depth>
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p114_abstention_three_groups as A  # noqa: E402
import p114_features as F  # noqa: E402

SPLITS, SEED, TARGET, LOSS = 100, 126, 0.30, 0.05
SKIPS, SHARES = np.arange(0, 11) / 20, np.arange(1, 21) / 20


def best_cut(conf, wrong, idx, need=0.0):
    """Among the questions ``idx`` sent to the reader: the confidence cut that delivers the most correct answers with error at most the target."""
    if len(idx) == 0:
        return None, 0.0
    order = idx[np.argsort(-conf[idx], kind="stable")]; w = np.cumsum(wrong[order]); best, good = None, 0.0
    for share in SHARES:
        m = max(1, int(round(share * len(idx)))); g = m - w[m - 1]
        if w[m - 1] / m <= TARGET and g >= good:
            best, good = conf[order[m - 1]], g
    return best, good


def apply(risk, conf, wrong, idx, s_cut, c_cut):
    sent = idx if s_cut is None else idx[risk[idx] < s_cut]
    delivered = sent[conf[sent] >= c_cut] if c_cut is not None else sent[:0]
    return 1 - len(sent) / len(idx), float((1 - wrong[delivered]).sum()), (float(wrong[delivered].mean()) if len(delivered) else np.nan), len(delivered)


def main(rr, reader, data, k):
    z = F.load(rr, reader, data, int(k)); y = z["y"].astype(float); conf = z["conf"]; S = z["score"]; X = {"score": S}
    if "public" in z["sources"]:
        mu, sd, hat = z["public/mu"], z["public/sigma"], z["public/hat"]
        X["score + mean"] = np.column_stack([S, mu]); X["score + mean + sigma"] = np.column_stack([S, mu, sd]); X["score + mean + predicted sigma"] = np.column_stack([S, mu, hat])
    rng = np.random.default_rng(SEED); n = len(y); a, b = int(0.4 * n), int(0.7 * n); acc = {m: [] for m in X}; ref = []
    for _ in range(SPLITS):
        perm = rng.permutation(n); fit, cal, test = perm[:a], perm[a:b], perm[b:]
        c0, good0 = best_cut(conf, y, cal); r = apply(np.zeros(n), conf, y, test, None, c0); ref.append((r[1], r[2], r[3] / len(test)))
        for name, M in X.items():
            risk, _ = A.combination(M, y, fit); order = cal[np.argsort(-risk[cal], kind="stable")]; chosen = (None, c0)
            for s in SKIPS[1:]:
                m = int(round(s * len(cal))); cut = risk[order[m - 1]]; sent = cal[risk[cal] < cut]; c, good = best_cut(conf, y, sent)
                if c is not None and good0 > 0 and good >= (1 - LOSS) * good0:
                    chosen = (cut, c)
            r = apply(risk, conf, y, test, *chosen); acc[name].append((r[0], r[1], r[2]))
    ref = np.array(ref); active = ref[:, 0] > 0
    print(f"{data}, {rr}, first {k} passages, reader {reader}: {n} questions, wrong {y.mean():.4f}; target error {TARGET}, admitted loss of delivered correct answers {LOSS}; {SPLITS} splits")
    print(f"  reference (always call the reader): delivers answers to {ref[:, 2].mean():.4f} of the questions, error among the delivered {np.nanmean(ref[:, 1]):.4f}; splits in which it delivers something {active.mean():.2f}")
    for name in X:
        r = np.array(acc[name]); rel = r[active, 1] / ref[active, 0] if active.any() else np.array([np.nan])
        line = f"  filter {name:32s} calls avoided {r[:, 0].mean():.4f} | correct answers delivered, relative to the reference {np.mean(rel):.4f} | error among the delivered {np.nanmean(r[:, 2]):.4f}"
        if name == "score + mean + sigma":
            for other in ("score + mean", "score + mean + predicted sigma"):
                d = r[:, 0] - np.array(acc[other])[:, 0]; line += f" | minus '{other}': {d.mean():+.4f} [{np.percentile(d, 2.5):+.4f}; {np.percentile(d, 97.5):+.4f}]"
        print(line)


if __name__ == "__main__":
    main(*sys.argv[1:5])
