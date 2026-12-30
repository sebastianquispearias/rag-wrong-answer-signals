"""Checks that every statement listed for article B is still backed by the output file it quotes.

``article_b_claims.json`` holds, per statement, the output file, the script that writes it and one or more
fragments quoted from that file.  For each statement the check is: the output file exists and is the committed
version; the script exists; every fragment is in the file (runs of spaces collapsed on both sides); and neither
the script nor any local module it imports names the folders received from the co-author, because article B
rests only on computations made here (decision of 27 December 2026).  Two helper modules name that folder for
their own main program and are imported only for their functions; they are listed in ``FUNCTIONS_ONLY``.  ``gates``
also runs the gate command of the statements that have one.  ``table`` writes the statements as a Markdown table.

Usage: python verify_article_b_claims.py check | gates | table
"""
import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CLAIMS = json.load(open(HERE / "article_b_claims.json"))
flat = lambda s: re.sub(r"\s+", " ", s)
RECEIVED = ("bc-rag-cohen-repro", "recibidos_beatriz")
FUNCTIONS_ONLY = {"p1_erce_holm.py": "erce, build_pairs, p_det, p_mc; the folder is read only by its main and analyse",
                  "p2_sigma_information.py": "auroc; the folder is read only by its main"}


def modules(script, seen=None):
    """The script and, recursively, the local modules it imports."""
    seen = set() if seen is None else seen
    if script in seen or not (HERE / script).exists():
        return seen
    seen.add(script)
    for name in re.findall(r"^\s*(?:import|from)\s+(\w+)", (HERE / script).read_text(), flags=re.M):
        modules(name + ".py", seen)
    return seen


def received(script):
    return sorted(m for m in modules(script) if m not in FUNCTIONS_ONLY and any(r in (HERE / m).read_text() for r in RECEIVED))


def one(c, gates):
    problems = []; path = HERE / c["file"]
    if not path.exists():
        return ["output file missing"]
    text = flat(path.read_text())
    if subprocess.run(["git", "ls-files", "--error-unmatch", c["file"]], cwd=HERE, capture_output=True).returncode:
        problems.append("output file not in git")
    elif subprocess.run(["git", "diff", "--quiet", "HEAD", "--", c["file"]], cwd=HERE).returncode:
        problems.append("output file differs from the committed version")
    if not (HERE / c["script"]).exists():
        problems.append(f"script {c['script']} missing")
    problems += [f"fragment not found: {q[:70]}" for q in c["quotes"] if flat(q) not in text]
    problems += [f"reads the material received from the co-author through {m}" for m in received(c["script"])]
    if gates and "gate" in c:
        r = subprocess.run(c["gate"].format(py=sys.executable + " -W ignore"), shell=True, cwd=HERE, capture_output=True, text=True)
        if "GATE PASSED" not in r.stdout:
            problems.append("gate did not pass: " + (r.stdout.strip().splitlines() or r.stderr.strip().splitlines() or ["no output"])[-1][:120])
    return problems


def check(gates=False):
    bad = 0
    for c in CLAIMS:
        problems = one(c, gates); bad += bool(problems)
        print(f"{'FAIL' if problems else 'ok  '} {c['id']:4s} {c['file']:34s} {len(c['quotes'])} fragments" + (", gate run" if gates and 'gate' in c else "") + ("" if not problems else " | " + "; ".join(problems)))
    print(f"\n{len(CLAIMS)} statements, {sum(len(c['quotes']) for c in CLAIMS)} fragments; with a problem: {bad}")
    print("ALL BACKED" if bad == 0 else "NOT ALL BACKED"); sys.exit(1 if bad else 0)


def table():
    lines = ["# Article B: each statement, its output file and its script", "",
             "Written by `analisis_propio/verify_article_b_claims.py table` from `article_b_claims.json`; checked with `check` (fragments present in the committed files) and `gates`.", "",
             "| Id | Part | Statement | Status | Output file | Script |", "|---|---|---|---|---|---|"]
    lines += [f"| {c['id']} | {c['part']} | {c['statement']} | {c['status']} | `{c['file']}` | `{c['script']}` |" for c in CLAIMS]
    (HERE.parent / "articulo_b" / "CLAIMS_TO_FILES.md").write_text("\n".join(lines) + "\n"); print(f"wrote articulo_b/CLAIMS_TO_FILES.md, {len(CLAIMS)} statements")


if __name__ == "__main__":
    {"check": check, "gates": lambda: check(True), "table": table}[sys.argv[1]]()
