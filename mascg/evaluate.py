"""Run the benchmark: every system on every task at one (maximum) token budget.

Each generated candidate is scored against the hidden tests and stored with
the token count at which it was produced. Because each system's behaviour
before it reaches a budget ``b`` does not depend on the overall limit, one run
at ``--budget B`` lets ``analyze.py`` replay the outcome at every b <= B
(budget-matched comparison without re-running the models).

Usage:
    python -m mascg.evaluate --n 60 --budget 6000                # local CPU model
    MASCG_API_KEY=... python -m mascg.evaluate --backend openai \
        --model gemini-2.0-flash --n 60 --out results/gemini
"""
from __future__ import annotations

import argparse
import json
import os
import time

from .agents import ABLATIONS, ALL_SYSTEMS, MEMORY_SYSTEMS, SYSTEMS, CodeTeam, hidden_pass
from .data import load_humaneval, load_mbpp, memory_corpus, sample
from .llm import LLM
from .memory import SharedMemory


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="local", choices=["local", "openai"])
    ap.add_argument("--model", default=None)
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--benchmarks", default="HumanEval,MBPP")
    ap.add_argument("--n", type=int, default=60, help="tasks per benchmark (0 = all)")
    ap.add_argument("--budget", type=int, default=6000, help="max total tokens per task")
    ap.add_argument("--systems", default=",".join(SYSTEMS),
                    help="comma list from: " + ",".join(SYSTEMS + ABLATIONS))
    ap.add_argument("--out", default="results/local")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0, help="run only the first N interleaved tasks")
    ap.add_argument("--threads", type=int, default=None, help="CPU threads (local backend)")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    out_path = os.path.join(a.out, "runs.jsonl")
    done = set()
    if os.path.exists(out_path):
        for line in open(out_path):
            r = json.loads(line)
            done.add((r["system"], r["task_id"]))

    per_bench = []
    for b in a.benchmarks.split(","):
        pool = load_humaneval() if b == "HumanEval" else load_mbpp("test")
        per_bench.append(sample(pool, a.n, a.seed))
    # interleave benchmarks so that a partial run stays balanced
    tasks = [t for group in zip(*per_bench) for t in group]
    for group in per_bench:
        tasks += group[min(map(len, per_bench)):]
    if a.limit:
        tasks = tasks[:a.limit]

    llm = LLM(a.backend, a.model, a.base_url, threads=a.threads)
    seed_mem = SharedMemory(memory_corpus())
    systems = a.systems.split(",")
    bad = [s for s in systems if s not in ALL_SYSTEMS]
    if bad:
        ap.error(f"unknown systems {bad}; choose from {ALL_SYSTEMS}")
    # each system gets its own memory so experience never leaks between systems
    teams = {s: CodeTeam(llm, seed_mem.fork() if s in MEMORY_SYSTEMS else None)
             for s in systems}
    # replay experience already gathered in a resumed run
    if done:
        for line in open(out_path):
            r = json.loads(line)
            team = teams.get(r["system"])
            if team and team.memory is not None and r["visible_pass"]:
                team.memory.add([{"id": f"experience/{r['task_id']}", "problem": r["prompt"],
                                  "solution": r["answer"], "source": "experience"}])

    meta = {"backend": a.backend, "model": llm.model_name, "budget": a.budget,
            "n_per_benchmark": a.n, "seed": a.seed, "systems": systems,
            "n_tasks": len(tasks), "memory_seed_docs": len(seed_mem)}
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    print(meta, flush=True)

    t0 = time.time()
    with open(out_path, "a") as f:
        for i, task in enumerate(tasks):   # tasks outer loop: partial runs stay balanced
            for s in systems:
                if (s, task.task_id) in done:
                    continue
                t = time.time()
                r = teams[s].solve(s, task, a.budget)
                for c in r["candidates"]:
                    c["hidden_pass"] = hidden_pass(task, c["code"])
                rec = {"system": s, "task_id": task.task_id, "benchmark": task.benchmark,
                       "prompt": task.prompt, "answer": r["answer"],
                       "visible_pass": r["visible_pass"],
                       "passed": hidden_pass(task, r["answer"]),
                       "escalated": r["escalated"], "tokens": r["tokens"],
                       "prompt_tokens": r["prompt_tokens"],
                       "completion_tokens": r["completion_tokens"],
                       "n_calls": len(r["calls"]), "llm_seconds": round(r["llm_seconds"], 2),
                       "wall_seconds": round(time.time() - t, 2),
                       "candidates": r["candidates"], "calls": r["calls"]}
                f.write(json.dumps(rec) + "\n")
                f.flush()
                print(f"[{i + 1}/{len(tasks)}] {task.task_id:<14} {s:<10} "
                      f"pass={rec['passed']!s:<5} tok={rec['tokens']:<5} "
                      f"calls={rec['n_calls']} t={rec['wall_seconds']}s "
                      f"elapsed={(time.time() - t0) / 60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
