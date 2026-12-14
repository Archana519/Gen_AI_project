"""Side-by-side comparison of two models (two runs directories).

    python -m mascg.compare_models --a results/local --b results/qwen3b \
        --paper paper --names "Qwen2.5-Coder-1.5B,Qwen2.5-Coder-3B"

Writes ``table_models.tex`` with rows ``System & pass@1_A & tokens_A & pass@1_B & tokens_B``.
Within each directory only tasks completed by every system present in that
directory are used (the counts are printed and written to the macros file).
"""
from __future__ import annotations

import argparse
import json
import os

from . import analyze
from .analyze import ALL_KNOWN, LABEL, detect_systems, load


def stats(runs: str, systems: list[str] | None = None) -> tuple[dict, int, list[str]]:
    present = detect_systems(runs)
    systems = [s for s in (systems or present) if s in present]
    recs, meta = load(runs, systems)
    n = len({r["task_id"] for r in recs})
    out = {}
    for s in systems:
        x = [r for r in recs if r["system"] == s]
        if x:
            out[s] = {"pass": 100 * sum(r["passed"] for r in x) / len(x),
                      "tokens": sum(r["tokens"] for r in x) / len(x), "n": len(x)}
    return out, n, systems


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="results/local")
    ap.add_argument("--b", default="results/qwen3b")
    ap.add_argument("--names", default="Model A,Model B")
    ap.add_argument("--paper", default="paper")
    ap.add_argument("--systems", default=None, help="restrict to these systems")
    ap.add_argument("--out", default="table_models.tex")
    a = ap.parse_args()
    sel = a.systems.split(",") if a.systems else None
    sa, na, sysa = stats(a.a, sel)
    sb, nb, sysb = stats(a.b, sel)
    print(f"{a.a}: {na} tasks complete for all of {sysa}")
    print(f"{a.b}: {nb} tasks complete for all of {sysb}")
    names = a.names.split(",")
    rows = []
    for s in ALL_KNOWN:
        if s not in sa and s not in sb:
            continue
        cell = lambda d: (f"{d[s]['pass']:.1f} & {d[s]['tokens']:.0f}" if s in d else "-- & --")
        rows.append(f"{LABEL[s]} & {cell(sa)} & {cell(sb)} \\\\")
        print(f"{s:<14}", cell(sa).replace("&", "|"), "||", cell(sb).replace("&", "|"))
    os.makedirs(a.paper, exist_ok=True)
    open(os.path.join(a.paper, a.out), "w").write("\n".join(rows) + "\n")
    with open(os.path.join(a.paper, os.path.splitext(a.out)[0] + "_macros.tex"), "w") as f:
        f.write(f"\\newcommand{{\\NModelsA}}{{{na}}}\n\\newcommand{{\\NModelsB}}{{{nb}}}\n"
                f"\\newcommand{{\\ModelAName}}{{{names[0]}}}\n"
                f"\\newcommand{{\\ModelBName}}{{{names[1] if len(names) > 1 else ''}}}\n")


if __name__ == "__main__":
    main()
