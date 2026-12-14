"""Turn runs.jsonl files into tables, figures and LaTeX macros for the paper.

    python -m mascg.analyze --runs results/local --paper paper

Budget replay: a candidate counts at budget b if the LLM call that produced it
started with fewer than b tokens spent. The system's answer at b is its first
candidate that passed the visible tests, otherwise its last candidate.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SYSTEMS = ["single", "multi", "multi_rag", "router"]   # active systems; set in main()
ALL_KNOWN = ["single", "multi", "multi_rag", "router",
             "multi_noplan", "multi_notest", "multi_rag_k1", "multi_rag_k3"]
LABEL = {"single": "Single agent (self-repair)", "multi": "Planner--Coder--Tester (PCT)",
         "multi_rag": "PCT + RAG memory", "router": "Cost-aware router",
         "multi_noplan": "PCT w/o Planner", "multi_notest": "PCT w/o Tester",
         "multi_rag_k1": "PCT + RAG ($k{=}1$)", "multi_rag_k3": "PCT + RAG ($k{=}3$)"}
SHORT = {"single": "Single", "multi": "PCT", "multi_rag": "PCT+RAG", "router": "Router",
         "multi_noplan": "noPlan", "multi_notest": "noTest",
         "multi_rag_k1": "RAG k1", "multi_rag_k3": "RAG k3"}
COLOR = {"single": "#4C72B0", "multi": "#DD8452", "multi_rag": "#55A868", "router": "#C44E52",
         "multi_noplan": "#8172B3", "multi_notest": "#937860", "multi_rag_k1": "#64B5CD",
         "multi_rag_k3": "#DA8BC3"}
BUDGETS = [500, 1000, 1500, 2000, 3000, 4000]
# USD per 1M tokens (input, output); public list prices, used to estimate API cost
PRICES = {"Gemini 2.0 Flash": (0.10, 0.40), "GPT-4o-mini": (0.15, 0.60)}


def load(runs_dir: str, systems: list[str] | None = None) -> tuple[list[dict], dict]:
    """Records of tasks completed by every system in ``systems`` (default: SYSTEMS)."""
    systems = SYSTEMS if systems is None else systems
    recs, meta = [], {}
    for p in sorted(glob.glob(os.path.join(runs_dir, "**", "runs.jsonl"), recursive=True)):
        recs += [json.loads(l) for l in open(p)]
        m = os.path.join(os.path.dirname(p), "meta.json")
        if os.path.exists(m):
            meta = json.load(open(m))
    by_task = defaultdict(dict)
    for r in recs:
        by_task[r["task_id"]][r["system"]] = r
    complete = {t for t, d in by_task.items() if all(s in d for s in systems)}
    return [r for r in recs if r["task_id"] in complete], meta


def detect_systems(runs_dir: str) -> list[str]:
    """Known systems of runs_dir (from meta.json and runs.jsonl), main order first."""
    seen = set()
    for m in glob.glob(os.path.join(runs_dir, "**", "meta.json"), recursive=True):
        seen |= set(json.load(open(m)).get("systems", []))   # systems the run was started with
    for p in glob.glob(os.path.join(runs_dir, "**", "runs.jsonl"), recursive=True):
        for l in open(p):
            if l.strip():
                seen.add(json.loads(l)["system"])
    return [s for s in ALL_KNOWN if s in seen]


def bootstrap_ci(per_task: list[list[float]], n_boot: int = 10000, seed: int = 0):
    """95% percentile bootstrap CI of the mean over tasks.

    per_task[i] is a list of values (one per statistic) for task i; resampling is
    over tasks, shared by all statistics. Returns [(point, lo, hi), ...] in %."""
    rng = random.Random(seed)
    n = len(per_task)
    k = len(per_task[0])
    boots = [[] for _ in range(k)]
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        for j in range(k):
            boots[j].append(100 * sum(per_task[i][j] for i in idx) / n)
    out = []
    lo_i, hi_i = int(0.025 * n_boot), int(0.975 * n_boot) - 1
    for j in range(k):
        b = sorted(boots[j])
        out.append((100 * sum(r[j] for r in per_task) / n, b[lo_i], b[hi_i]))
    return out


def at_budget(r: dict, b: int) -> tuple[bool, int]:
    """(hidden pass, tokens spent) for record r had the budget been b."""
    cands = [c for c in r["candidates"] if c["start_tokens"] < b]
    started = [c for c in r["calls"] if c["cumulative"] - c["prompt"] - c["completion"] < b]
    spent = started[-1]["cumulative"] if started else 0
    if not cands:
        return False, spent
    ok = next((c for c in cands if c["visible_pass"]), None)
    if ok:
        return ok["hidden_pass"], ok["end_tokens"]
    return cands[-1]["hidden_pass"], spent


def mcnemar(a: list[bool], b: list[bool]) -> tuple[int, int, float]:
    """Exact two-sided McNemar test on paired outcomes."""
    n01 = sum(1 for x, y in zip(a, b) if x and not y)
    n10 = sum(1 for x, y in zip(a, b) if y and not x)
    n = n01 + n10
    if n == 0:
        return n01, n10, 1.0
    k = min(n01, n10)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return n01, n10, min(1.0, 2 * p)


def summarise(recs: list[dict], max_budget: int) -> dict:
    out = {}
    groups = {"HumanEval": [r for r in recs if r["benchmark"] == "HumanEval"],
              "MBPP": [r for r in recs if r["benchmark"] == "MBPP"], "All": recs}
    for g, rs in groups.items():
        for s in SYSTEMS:
            x = [r for r in rs if r["system"] == s]
            if not x:
                continue
            d = {"n": len(x)}
            for b in BUDGETS + [max_budget]:
                res = [at_budget(r, b) for r in x]
                d[f"pass@{b}"] = 100 * sum(p for p, _ in res) / len(x)
                d[f"tokens@{b}"] = sum(t for _, t in res) / len(x)
            d["pass"] = 100 * sum(r["passed"] for r in x) / len(x)
            d["tokens"] = sum(r["tokens"] for r in x) / len(x)
            d["prompt_tokens"] = sum(r["prompt_tokens"] for r in x) / len(x)
            d["completion_tokens"] = sum(r["completion_tokens"] for r in x) / len(x)
            d["calls"] = sum(r["n_calls"] for r in x) / len(x)
            d["latency"] = sum(r["llm_seconds"] for r in x) / len(x)
            d["wall"] = sum(r["wall_seconds"] for r in x) / len(x)
            d["passed_n"] = sum(r["passed"] for r in x)
            d["over_budget_n"] = sum(r["tokens"] > BUDGET_CFG for r in x)
            d["max_tokens"] = max(r["tokens"] for r in x)
            lat = sorted(r["llm_seconds"] for r in x)
            d["p95_latency"] = lat[min(len(lat) - 1, int(0.95 * len(lat)))]
            d["first_try"] = 100 * sum(bool(r["candidates"]) and r["candidates"][0]["hidden_pass"]
                                       for r in x) / len(x)
            d["escalation"] = 100 * sum(r["escalated"] for r in x) / len(x)
            for name, (pin, pout) in PRICES.items():
                d[f"cost1k_{name}"] = 1000 * (d["prompt_tokens"] * pin
                                              + d["completion_tokens"] * pout) / 1e6
            roles = defaultdict(float)
            for r in x:
                for c in r["calls"]:
                    roles[c["role"]] += c["prompt"] + c["completion"]
            d["role_tokens"] = {k: v / len(x) for k, v in roles.items()}
            out[f"{g}/{s}"] = d
    return out


BUDGET_CFG = 4000  # overwritten from meta.json in main()


def fmt_p(p: float) -> str:
    """p-value for use inside math mode; very small values in scientific notation."""
    if p < 0.001:
        m, e = f"{p:.1e}".split("e")
        return f"{m}\\times 10^{{{int(e)}}}"
    return f"{p:.3f}"


def _key(s):  # LaTeX macro names cannot contain digits or underscores
    words = [w for w in s.replace("@", " ").replace("_", " ").split() if not w.isdigit()]
    words = [{"k1": "kone", "k3": "kthree"}.get(w, w) for w in words]  # RAG ablations
    return "".join(w.capitalize() for w in words)


def tex_macros(summ: dict, tests: dict, meta: dict, n_tasks: dict, prefix: str = "") -> str:
    key = _key
    P = prefix
    lines = [f"\\newcommand{{\\{P}NHE}}{{{n_tasks['HumanEval']}}}",
             f"\\newcommand{{\\{P}NMBPP}}{{{n_tasks['MBPP']}}}",
             f"\\newcommand{{\\{P}NTasks}}{{{n_tasks['HumanEval'] + n_tasks['MBPP']}}}",
             f"\\newcommand{{\\{P}MaxBudget}}{{{meta.get('budget', '')}}}"]
    for gk, d in summ.items():
        g, s = gk.split("/")
        for m in ("pass", "tokens", "calls", "latency", "wall", "escalation", "first_try"):
            lines.append(f"\\newcommand{{\\{P}{key(g)}{key(s)}{key(m)}}}{{{d[m]:.2f}}}")
        for m in ("passed_n", "over_budget_n", "max_tokens"):
            lines.append(f"\\newcommand{{\\{P}{key(g)}{key(s)}{key(m)}}}{{{d[m]}}}")
        for b in BUDGETS:
            w = {500: "Half", 1000: "One", 1500: "OneHalf", 2000: "Two",
                 3000: "Three", 4000: "Four"}[b]
            lines.append(f"\\newcommand{{\\{P}{key(g)}{key(s)}Pass{w}k}}{{{d[f'pass@{b}']:.2f}}}")
    for name, (n01, n10, p) in tests.items():
        lines.append(f"\\newcommand{{\\{P}P{key(name)}}}{{{fmt_p(p)}}}")
    return "\n".join(lines) + "\n"


def bootstrap_all(recs: list[dict], tests: dict, n_boot: int = 10000, seed: int = 0) -> dict:
    """Bootstrap CIs (over tasks) for per-system pass@1 and the paired differences."""
    import numpy as np
    by = {s: {r["task_id"]: r["passed"] for r in recs if r["system"] == s} for s in SYSTEMS}
    tasks = sorted(by[SYSTEMS[0]])
    n = len(tasks)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))   # shared resamples -> paired differences
    vec = {s: np.array([by[s][t] for t in tasks], dtype=float) for s in SYSTEMS}

    def ci(v):
        m = 100 * v[idx].mean(axis=1)
        lo, hi = np.percentile(m, [2.5, 97.5])
        return {"point": float(100 * v.mean()), "lo": float(lo), "hi": float(hi)}
    out = {"n_boot": n_boot, "seed": seed, "n_tasks": n,
           "pass": {s: ci(vec[s]) for s in SYSTEMS}, "diff": {}}
    for name in tests:
        x, y = name.split(" vs ")
        a, b = KEYSYS[x], KEYSYS[y]
        out["diff"][name] = {"a": a, "b": b, **ci(vec[b] - vec[a])}   # pass@1(b) - pass@1(a)
    return out


KEYSYS = {"single": "single", "multi": "multi", "multirag": "multi_rag", "router": "router"}


def ci_macros(boot: dict, key, prefix: str = "") -> list[str]:
    P = prefix
    lines = []
    for s, d in boot["pass"].items():
        lines.append(f"\\newcommand{{\\{P}CI{key(s)}Lo}}{{{d['lo']:.1f}}}")
        lines.append(f"\\newcommand{{\\{P}CI{key(s)}Hi}}{{{d['hi']:.1f}}}")
    for name, d in boot["diff"].items():
        k = key(name.replace(" vs ", " vs_"))
        lines.append(f"\\newcommand{{\\{P}CIDiff{k}Lo}}{{{d['lo']:.1f}}}")
        lines.append(f"\\newcommand{{\\{P}CIDiff{k}Hi}}{{{d['hi']:.1f}}}")
    return lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results/local")
    ap.add_argument("--paper", default="paper")
    ap.add_argument("--systems", default=None,
                    help="comma list of systems to analyse (default: all known systems "
                         "found in --runs, or the four main ones if all are present)")
    ap.add_argument("--prefix", default="", help="letters-only prefix for LaTeX macro names")
    ap.add_argument("--tables-suffix", default="",
                    help="suffix for output file names, e.g. _qwen3b -> table_main_qwen3b.tex")
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--n-boot", type=int, default=10000)
    a = ap.parse_args()
    global SYSTEMS
    present = detect_systems(a.runs)
    if a.systems:
        SYSTEMS = a.systems.split(",")
    elif all(s in present for s in ("single", "multi", "multi_rag", "router")):
        SYSTEMS = ["single", "multi", "multi_rag", "router"]
    else:
        SYSTEMS = present
    SYSTEMS = [s for s in SYSTEMS if s in present]
    if not SYSTEMS:
        raise SystemExit(f"no known systems found in {a.runs}")
    recs, meta = load(a.runs, SYSTEMS)
    if not recs:
        raise SystemExit("no task is complete for all of: " + ",".join(SYSTEMS))
    sfx = a.tables_suffix
    print(f"systems: {SYSTEMS}")
    global BUDGET_CFG
    BUDGET_CFG = int(meta.get("budget", BUDGET_CFG))
    maxb = meta.get("budget", 4000)
    os.makedirs(a.paper, exist_ok=True)
    figdir = os.path.join(a.paper, "figures")
    if not a.no_figures:
        os.makedirs(figdir, exist_ok=True)
    summ = summarise(recs, maxb)
    n_tasks = {b: len({r["task_id"] for r in recs if r["benchmark"] == b})
               for b in ("HumanEval", "MBPP")}

    def outcomes(s):
        return [r["passed"] for r in sorted((r for r in recs if r["system"] == s),
                                            key=lambda r: r["task_id"])]
    tests = {"single vs multi": mcnemar(outcomes("single"), outcomes("multi")),
             "multi vs multirag": mcnemar(outcomes("multi"), outcomes("multi_rag")),
             "single vs router": mcnemar(outcomes("single"), outcomes("router")),
             "multirag vs router": mcnemar(outcomes("multi_rag"), outcomes("router"))}
    tests = {k: v for k, v in tests.items()
             if all(KEYSYS[x] in SYSTEMS for x in k.split(" vs "))}
    boot = bootstrap_all(recs, tests, a.n_boot)

    json.dump({"meta": meta, "n_tasks": n_tasks, "summary": summ,
               "mcnemar": {k: {"a_only": v[0], "b_only": v[1], "p": v[2]}
                           for k, v in tests.items()},
               "bootstrap": boot},
              open(os.path.join(a.runs, "summary.json"), "w"), indent=1)
    macros = tex_macros(summ, tests, meta, n_tasks, a.prefix)
    macros += "\n".join(ci_macros(boot, _key, a.prefix)) + "\n"   # new lines only at the end
    open(os.path.join(a.paper, f"results_macros{sfx}.tex"), "w").write(macros)

    # ---------------------------------------------------------------- tables
    rows = []
    for s in SYSTEMS:
        h, m, al = summ[f"HumanEval/{s}"], summ[f"MBPP/{s}"], summ[f"All/{s}"]
        rows.append(f"{LABEL[s]} & {h['pass']:.1f} & {m['pass']:.1f} & {al['pass']:.2f} & "
                    f"{al['tokens']:.0f} & {al['calls']:.2f} & {al['latency']:.1f} & {al['wall']:.1f} & "
                    f"{al['cost1k_Gemini 2.0 Flash']:.3f} \\\\")
    open(os.path.join(a.paper, f"table_main{sfx}.tex"), "w").write("\n".join(rows) + "\n")

    rows = []
    for s in SYSTEMS:
        al = summ[f"All/{s}"]
        rows.append(f"{LABEL[s]} & " + " & ".join(f"{al[f'pass@{b}']:.2f}" for b in BUDGETS)
                    + " \\\\")
    open(os.path.join(a.paper, f"table_budget{sfx}.tex"), "w").write("\n".join(rows) + "\n")

    rows = []
    for name, (n01, n10, p) in tests.items():
        nm = {"single": "Single", "multi": "PCT", "multirag": "PCT+RAG", "router": "Router"}
        x, y = name.split(" vs ")
        rows.append(f"{nm[x]} vs {nm[y]} & "
                    f"{n01} & {n10} & ${fmt_p(p)}$ \\\\")
    open(os.path.join(a.paper, f"table_mcnemar{sfx}.tex"), "w").write("\n".join(rows) + "\n")

    rows = [f"{LABEL[s]} & {d['point']:.1f} & [{d['lo']:.1f}, {d['hi']:.1f}] \\\\"
            for s, d in boot["pass"].items()]
    open(os.path.join(a.paper, f"table_ci{sfx}.tex"), "w").write("\n".join(rows) + "\n")
    nm = {"single": "Single", "multi": "PCT", "multirag": "PCT+RAG", "router": "Router"}
    rows = []
    for name, d in boot["diff"].items():
        x, y = name.split(" vs ")
        rows.append(f"{nm[y]} $-$ {nm[x]} & {d['point']:+.1f} & [{d['lo']:+.1f}, {d['hi']:+.1f}] \\\\")
    open(os.path.join(a.paper, f"table_ci_diff{sfx}.tex"), "w").write("\n".join(rows) + "\n")

    # --------------------------------------------------------------- figures
    if not a.no_figures:
        plt.rcParams.update({"font.size": 9, "font.family": "serif"})
        fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
        for ax, g in zip(axes, ("HumanEval", "MBPP")):
            for s in SYSTEMS:
                d = summ[f"{g}/{s}"]
                ax.plot(BUDGETS, [d[f"pass@{b}"] for b in BUDGETS], marker="o", ms=3.5,
                        color=COLOR[s], label=LABEL[s])
            ax.set_title(g)
            ax.set_xlabel("Token budget per task")
            ax.grid(alpha=.3)
        axes[0].set_ylabel("pass@1 (%)")
        axes[1].legend(fontsize=7, loc="lower right")
        fig.tight_layout()
        fig.savefig(os.path.join(figdir, f"budget_curves{sfx}.pdf"))
        fig.savefig(os.path.join(figdir, f"budget_curves{sfx}.png"), dpi=200)

        fig, ax = plt.subplots(figsize=(3.4, 2.6))
        for s in SYSTEMS:
            d = summ[f"All/{s}"]
            ax.scatter(d["tokens"], d["pass"], s=45, color=COLOR[s], label=SHORT[s], zorder=3)
            off = {"single": (6, 3), "router": (6, -10), "multi": (6, 3), "multi_rag": (-10, 6)}.get(s, (6, 3))
            ax.annotate(SHORT[s], (d["tokens"], d["pass"]), textcoords="offset points",
                        xytext=off, fontsize=7, ha="right" if off[0] < 0 else "left")
        ax.set_xlabel("Mean tokens per task (prompt + completion)")
        ax.set_ylabel("pass@1 (%)")
        ax.grid(alpha=.3)
        fig.tight_layout()
        fig.savefig(os.path.join(figdir, f"cost_accuracy{sfx}.pdf"))
        fig.savefig(os.path.join(figdir, f"cost_accuracy{sfx}.png"), dpi=200)

        fig, ax = plt.subplots(figsize=(3.4, 2.6))
        role_order = ["agent", "planner", "coder", "tester"]
        rcol = {"agent": "#8172B3", "planner": "#DD8452", "coder": "#55A868", "tester": "#C44E52"}
        bottom = [0.0] * len(SYSTEMS)
        for role in role_order:
            vals = [summ[f"All/{s}"]["role_tokens"].get(role, 0) for s in SYSTEMS]
            ax.bar([SHORT[s] for s in SYSTEMS], vals, bottom=bottom, color=rcol[role],
                   label=role.capitalize() if role != "agent" else "Single agent")
            bottom = [b + v for b, v in zip(bottom, vals)]
        ax.set_ylabel("Mean tokens per task")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(figdir, f"role_tokens{sfx}.pdf"))
        fig.savefig(os.path.join(figdir, f"role_tokens{sfx}.png"), dpi=200)

    print(f"tasks: {n_tasks}  model: {meta.get('model')}")
    print(f"{'system':<12}{'HE':>7}{'MBPP':>7}{'All':>7}{'tok':>7}{'calls':>7}"
          f"{'lat(s)':>8}{'esc%':>6}")
    for s in SYSTEMS:
        h, m, al = summ[f"HumanEval/{s}"], summ[f"MBPP/{s}"], summ[f"All/{s}"]
        print(f"{s:<12}{h['pass']:7.1f}{m['pass']:7.1f}{al['pass']:7.1f}{al['tokens']:7.0f}"
              f"{al['calls']:7.2f}{al['latency']:8.1f}{al['escalation']:6.1f}")
    print("budget curve (All):")
    for s in SYSTEMS:
        print(f"  {s:<10}", " ".join(f"{summ[f'All/{s}'][f'pass@{b}']:5.1f}" for b in BUDGETS))
    for k, v in tests.items():
        print(f"McNemar {k}: {v}")
    for s_, d in boot["pass"].items():
        print(f"bootstrap pass@1 {s_:<14} {d['point']:.1f}  [{d['lo']:.1f}, {d['hi']:.1f}]")
    for k, d in boot["diff"].items():
        print(f"bootstrap diff {k:<20} {d['point']:+.1f}  [{d['lo']:+.1f}, {d['hi']:+.1f}]")


if __name__ == "__main__":
    main()
