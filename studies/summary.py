"""Tables and verdicts from results/*.json, written to results/summary.md. python studies/summary.py [all]

Main tables use the requests marked by sound_requests.py; "all" uses every request and writes results/summary_all.md."""
import json
import re
import sys
from pathlib import Path
import numpy as np
from common import KINDS, load_results, ratio

FAM, GEN = ("ellipses", "struts"), [k for v in KINDS.values() for k in v]
NICE = dict(feedback="generator", feedback_disc="generator + discriminator", general="general generator",
            general_disc="general generator + discriminator")
out, SOUND = [], "all" not in sys.argv


load = lambda s: load_results(s, SOUND)


def seeds(d, make):
    """Entries of all seeds of one kind of generator."""
    return lambda kind: [d[k] for s in range(3) if (k := make(f"{kind}_{s}")) in d]


def table(head, rows):
    out.append("| " + " | ".join(head) + " |\n|" + "---|" * len(head))
    out.extend("| " + " | ".join(map(str, r)) + " |" for r in rows)
    out.append("")


def cell(entries, f, digits=3):
    v = [f(e) for e in entries]
    s = f"{np.mean(v):.{digits}f}"
    return s if len(v) < 2 else s + f" ({min(v):.{digits}f}-{max(v):.{digits}f})"


med = lambda e: float(np.median(e["error"]))


def compare(entries, base):
    """Ratio to a baseline; with several seeds the errors of each request are averaged over the seeds first (geometric mean)."""
    e = np.exp(np.mean([np.log(np.maximum(q["error"], 1e-4)) for q in entries], 0))
    r = ratio(e, np.maximum(base["error"], 1e-4))
    return f"{r[0]:.2f} ({r[1]:.2f}-{r[2]:.2f})"


d = load("s1")
if d:
    out.append("## S1 diversity: 16 candidates per request, connected cells\n")
    for calls in (9, 17):
        rows, avg = [], lambda k: lambda e: np.mean(e[k])
        for n in ("library + optimisation", "foam + optimisation", *GEN):
            g = {f: [d[f"{n}|{f}|{calls}"]] if n not in GEN and f"{n}|{f}|{calls}" in d else seeds(d, lambda k: f"{k}|{f}|{calls}")(n) for f in FAM}
            if g["struts"]:
                rows.append([NICE.get(n, n)] + [cell(g[f], q, z) for f in FAM for q, z in ((avg("valid"), 1), (avg("distinct"), 1), (lambda e: np.mean(np.array(e["distinct"]) > 0) * 100, 0))])
        out.append(f"{calls} calls per candidate:\n")
        if calls == 9 and any(k.startswith("3 px") for k in d):
            for n in ("library + optimisation", "feedback_disc"):
                g = {f: [v for k, v in d.items() if k.startswith("3 px, " + n) and k.endswith(f"|{f}|9")] for f in FAM}
                rows.append(["3-pixel rule: " + NICE.get(n, n)] + [cell(g[f], q, z) for f in FAM for q, z in ((avg("valid"), 1), (avg("distinct"), 1), (lambda e: np.mean(np.array(e["distinct"]) > 0) * 100, 0))])
        table(["method"] + [f"{f}, {q}" for f in FAM for q in ("valid of 16", "clearly different", "requests served, %")], rows)
d = load("s2")
if d:
    out.append("## S2 geometry\n")
    for rule in dict.fromkeys(k.split("|")[0] for k in d):
        for calls in (9, 17):
            rows = []
            for n in ("library + optimisation", "library + optimisation, perimeter", "foam + optimisation", *GEN):
                g = {f: seeds(d, lambda k: f"{rule}|{k}|{f}|{calls}")(n) if n in GEN else [d[k] for k in [f"{rule}|{n}|{f}|{calls}"] if k in d] for f in FAM}
                if not g["struts"]:
                    continue
                base = {f: d[f"{rule}|library + optimisation|{f}|{calls}"] for f in FAM}
                rows.append([NICE.get(n, n)] + [v for f in FAM for v in (cell(g[f], med), compare(g[f], base[f]), *(cell(g[f], lambda e: 100 * np.mean(e[q]), 1).split(" ")[0]
                             for q in ("loose", "thin", "enclosed")))])
            out.append(f"Rule: {rule}. {calls} calls:\n")
            table(["method"] + [f"{f}, {q}" for f in FAM for q in ("error", "ratio to library + optimisation", "loose %", "thin %", "enclosed pores %")], rows)
d = load("s3")
if d:
    out.append("## S3 other constraints, connected cells\n")
    for calls in (9, 17):
        rows = []
        for case in dict.fromkeys(k.split("|")[0] for k in d):
            for f in FAM:
                b = [d[f"{case}|{n}|{f}|{calls}"] for n in ("library + optimisation", "foam + optimisation")]
                g = [seeds(d, lambda k: f"{case}|{k}|{f}|{calls}")(n) for n in GEN]
                rows.append([case, f, *(cell([q], med) for q in b), *((cell(q, med) + (f", ratio {compare(q, b[0])}" if med(b[0]) > 1e-3 else "")) if q else "" for q in g)])
        out.append(f"{calls} calls:\n")
        table(["request", "family", "library + optimisation", "foam + optimisation", *(NICE[n] for n in GEN)], rows)
d = load("s5")
if d:
    out.append("## S5 start of the optimisation, connected cells\n")
    names = list(dict.fromkeys(re.sub(r"_\d", "", k.split("|")[0]) for k in d))
    rows = []
    for n in names:
        row = [n]
        for f in FAM:
            for total in (17, 33, 65):
                g = [v for k, v in d.items() if re.sub(r"_\d", "", k.split("|")[0]) == n and k.split("|")[1:] == [f, str(total)]]
                base = ("3 px, " if n.startswith("3 px") else "") + f"library|{f}|{total}"
                row.append(f"{cell(g, med)}; {compare(g, d[base])}" if g else "")
        rows.append(row)
    table(["start"] + [f"{f}, {t} calls: error; ratio to library start" for f in FAM for t in (17, 33, 65)], rows)
b, t = ([json.loads(p.read_text()) for p in sorted(Path("results").glob(f"s4_{k}_*.json"))] for k in ("build", "train"))
if t:
    out.append(f"## S4 databases of 32,768 solver calls, {len(t)} seeds\n")
    num = lambda q, z=3: f"{np.mean(q):.{z}f}" + (f" ({min(q):.{z}f}-{max(q):.{z}f})" if len(q) > 1 else "")
    table(["database", "bins occupied", *(f"distance to {f}" for f in FAM), *(f"surrogate error, {f.replace('_', ' ')}" for f in t[0]["random"])],
          [[k, num([q[k]["bins"] for q in b], 0) if k in b[0] else "", *(num([q[k]["gap_" + f] for q in b]) if k in b[0] else "" for f in FAM),
            *(num([q[k][f] for q in t]) for f in t[0]["random"])] for k in t[0]])
Path("results/summary.md" if SOUND else "results/summary_all.md").write_text("\n".join(out), newline="\n")
print("\n".join(out))
