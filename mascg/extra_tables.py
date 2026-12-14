"""Tables/macros for the extended study: model scale (1.5B vs 3B on shared tasks),
ablations (on the same first-40 tasks) and SWE-bench Lite subset.

    python -m mascg.extra_tables --paper paper
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from math import comb

import numpy as np

MAIN, QB, ABL = "results/local", "results/qwen3b", "results/ablation"
SWE_MODEL = "qwen2.5-coder-3b-instruct-q4_k_m"
NAME = {"single": "Single", "multi": "PCT", "multi_rag": "PCT+RAG", "router": "Router",
        "multi_noplan": "PCT w/o Planner", "multi_notest": "PCT w/o Tester",
        "multi_rag_k1": "PCT+RAG, $k{=}1$", "multi_rag_k3": "PCT+RAG, $k{=}3$"}
MAC = {"single": "Single", "multi": "Multi", "multi_rag": "MultiRag", "router": "Router",
       "multi_noplan": "NoPlan", "multi_notest": "NoTest", "multi_rag_k1": "RagKone",
       "multi_rag_k3": "RagKthree"}


def runs(d):
    return [json.loads(l) for l in open(os.path.join(d, "runs.jsonl"))]


def by_task(rs):
    out = {}
    for r in rs:
        out.setdefault(r["system"], {})[r["task_id"]] = r
    return out


def mcnemar(a, b):
    n01 = sum(x and not y for x, y in zip(a, b))
    n10 = sum(y and not x for x, y in zip(a, b))
    n = n01 + n10
    if n == 0:
        return n01, n10, 1.0
    k = min(n01, n10)
    return n01, n10, min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def ci(vals, seed=0, n=10000):
    v = np.array(vals, dtype=float)
    idx = np.random.default_rng(seed).integers(0, len(v), (n, len(v)))
    m = v[idx].mean(1) * 100
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


def fp(p):
    if p < 0.001:
        m, e = f"{p:.1e}".split("e")
        return f"{m}\\times 10^{{{int(e)}}}"
    return f"{p:.3f}"


def mean(xs):
    return sum(xs) / len(xs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper", default="paper")
    a = ap.parse_args()
    mac = []
    main_t, qb_t = by_task(runs(MAIN)), by_task(runs(QB))
    sys4 = ["single", "multi", "multi_rag", "router"]
    common = sorted(set.intersection(*[set(qb_t[s]) for s in sys4]) &
                    set.intersection(*[set(main_t[s]) for s in sys4]))
    nhe = sum(t.startswith("HumanEval") for t in common)
    mac += [f"\\newcommand{{\\NCommon}}{{{len(common)}}}",
            f"\\newcommand{{\\NCommonHE}}{{{nhe}}}",
            f"\\newcommand{{\\NCommonMBPP}}{{{len(common) - nhe}}}"]
    # ---- model scale table
    rows = []
    for s in sys4:
        cells = []
        for tag, T in (("Sm", main_t), ("Lg", qb_t)):
            ok = [T[s][t]["passed"] for t in common]
            tok = mean([T[s][t]["tokens"] for t in common])
            lo, hi = ci(ok)
            p = 100 * mean(ok)
            cells.append(f"{p:.1f} & [{lo:.1f}, {hi:.1f}] & {tok:.0f}")
            mac += [f"\\newcommand{{\\{tag}{MAC[s]}Pass}}{{{p:.1f}}}",
                    f"\\newcommand{{\\{tag}{MAC[s]}Tokens}}{{{tok:.0f}}}",
                    f"\\newcommand{{\\{tag}{MAC[s]}Lat}}{{{mean([T[s][t]['llm_seconds'] for t in common]):.1f}}}"]
        rows.append(f"{NAME[s]} & " + " & ".join(cells) + " \\\\")
    open(os.path.join(a.paper, "table_models.tex"), "w").write("\n".join(rows) + "\n")
    # McNemar within the 3B model
    rows = []
    for x, y, key in (("single", "multi", "SingleMulti"), ("multi", "multi_rag", "MultiRag"),
                      ("single", "router", "SingleRouter"), ("multi_rag", "router", "RagRouter")):
        n01, n10, p = mcnemar([qb_t[x][t]["passed"] for t in common],
                              [qb_t[y][t]["passed"] for t in common])
        rows.append(f"{NAME[x]} vs {NAME[y]} & {n01} & {n10} & ${fp(p)}$ \\\\")
        mac.append(f"\\newcommand{{\\LgP{key}}}{{{fp(p)}}}")
    open(os.path.join(a.paper, "table_mcnemar_3b.tex"), "w").write("\n".join(rows) + "\n")
    # ---- ablations (1.5B, same first-40 tasks as main run)
    if os.path.exists(os.path.join(ABL, "runs.jsonl")):
        ab_t = by_task(runs(ABL))
        abl = [s for s in ("multi_noplan", "multi_notest", "multi_rag_k1", "multi_rag_k3") if s in ab_t]
        tasks = sorted(set.intersection(*[set(ab_t[s]) for s in abl]))
        mac.append(f"\\newcommand{{\\NAbl}}{{{len(tasks)}}}")
        rows = []
        for s, src, ref in (("single", main_t, None), ("multi", main_t, None),
                            ("multi_noplan", ab_t, "multi"), ("multi_notest", ab_t, "multi"),
                            ("multi_rag", main_t, None), ("multi_rag_k1", ab_t, "multi_rag"),
                            ("multi_rag_k3", ab_t, "multi_rag")):
            if s not in src:
                continue
            ok = [src[s][t]["passed"] for t in tasks]
            p = 100 * mean(ok)
            tok = mean([src[s][t]["tokens"] for t in tasks])
            if ref:
                n01, n10, pv = mcnemar([main_t[ref][t]["passed"] for t in tasks], ok)
                cmp = f"{NAME[ref]}: {n01}/{n10}, $p={fp(pv)}$"
                mac.append(f"\\newcommand{{\\AblP{MAC[s]}}}{{{fp(pv)}}}")
            else:
                cmp = "--"
            rows.append(f"{NAME[s]} & {p:.1f} & {tok:.0f} & {cmp} \\\\")
            mac += [f"\\newcommand{{\\Abl{MAC[s]}Pass}}{{{p:.1f}}}",
                    f"\\newcommand{{\\Abl{MAC[s]}Tokens}}{{{tok:.0f}}}"]
        open(os.path.join(a.paper, "table_ablation.tex"), "w").write("\n".join(rows) + "\n")
    # ---- SWE-bench Lite subset
    ids = json.load(open("data/swe_subset.json"))["instance_ids"]
    mac.append(f"\\newcommand{{\\NSwe}}{{{len(ids)}}}")

    def resolved(run):
        r = {}
        for f in glob.glob(f"logs/run_evaluation/{run}/*/*/report.json"):
            r.update({k: v["resolved"] for k, v in json.load(open(f)).items()})
        return r
    gold = resolved("gold_all")
    solvable = [i for i in ids if gold.get(i)]
    mac.append(f"\\newcommand{{\\NSweGold}}{{{len(solvable)}}}")
    rows = []
    for s in ("single", "multi", "router"):
        lg = [json.loads(l) for l in open(f"results/swe/{SWE_MODEL}/{s}/log.jsonl")]
        lg = [x for x in lg if x["instance_id"] in ids]
        res = resolved(f"{SWE_MODEL}_{s}")
        nres = sum(res.get(i, False) for i in ids)
        app = sum(bool(x["applied"] and x["compiled"]) for x in lg)
        tok = mean([x["tokens"] for x in lg])
        rows.append(f"{NAME[s]} & {nres}/{len(ids)} & {app}/{len(ids)} & {tok:.0f} & "
                    f"{mean([x['calls'] for x in lg]):.1f} & {mean([x['llm_seconds'] for x in lg]):.0f} & "
                    f"{sum(bool(x['escalated']) for x in lg) if s == 'router' else '--'} \\\\")
        mac += [f"\\newcommand{{\\Swe{MAC[s]}Resolved}}{{{nres}}}",
                f"\\newcommand{{\\Swe{MAC[s]}Applied}}{{{app}}}",
                f"\\newcommand{{\\Swe{MAC[s]}Tokens}}{{{tok:.0f}}}",
                f"\\newcommand{{\\Swe{MAC[s]}Over}}{{{sum(x['tokens'] > 8000 for x in lg)}}}"]
    open(os.path.join(a.paper, "table_swe.tex"), "w").write("\n".join(rows) + "\n")
    # ---- validated subset (every gold patch resolves), function-level edits, 3B single agent
    vids = json.load(open("data/swe_subset_validated.json"))["instance_ids"]
    lg = [json.loads(l) for l in open(f"results/swe/{SWE_MODEL}/single_func/log.jsonl")]
    lg = [x for x in lg if x["instance_id"] in vids]
    res = resolved(f"{SWE_MODEL}_single_funcv")
    mac += [f"\\newcommand{{\\NSweV}}{{{len(vids)}}}",
            f"\\newcommand{{\\SweVRuns}}{{{len(lg)}}}",
            f"\\newcommand{{\\SweVEvaluated}}{{{len(res)}}}",
            f"\\newcommand{{\\SweVResolved}}{{{sum(res.get(i, False) for i in vids)}}}",
            f"\\newcommand{{\\SweVApplied}}{{{sum(bool(x['applied'] and x['compiled']) for x in lg)}}}",
            f"\\newcommand{{\\SweVTokens}}{{{mean([x['tokens'] for x in lg]):.0f}}}"]
    open(os.path.join(a.paper, "extra_macros.tex"), "w").write("\n".join(mac) + "\n")
    print("\n".join(mac))


if __name__ == "__main__":
    main()
