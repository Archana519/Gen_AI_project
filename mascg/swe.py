"""Agentless-style, CPU-friendly repository-level evaluation on SWE-bench Lite.

Pipeline per instance (no tools, no hidden tests):
  1. clone the repo at ``base_commit`` (cached under /root/swe_repos),
  2. localise: BM25 over the repo's .py files vs the issue text -> top-3 files, then
     BM25 over function/class chunks inside them -> a prompt-sized code context,
  3. a system proposes SEARCH/REPLACE edits, we apply them, py_compile the touched files,
  4. ``git diff`` is the ``model_patch`` (official predictions JSONL).

Systems (shared per-instance token Budget, same Budget class as the HumanEval/MBPP study):
  single  Coder edits; if the edit fails to apply / compile, self-repair with the error.
  multi   Planner (words) -> Coder (edit) -> Tester (diagnose apply/compile failure) -> Coder ...
  router  one cheap single attempt; if it fails to apply/compile escalate to multi.

The ONLY visible signal is: "edit applies cleanly and the touched files compile". No hidden
or repo tests are shown to / run by the agents (they would need the per-instance Docker env).

CLI:  python -m mascg.swe select | run | eval   (see docs/SWE_BENCH.md)
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import random
import re
import subprocess
import time
from pathlib import Path

from .llm import LLM, Budget, BudgetExceeded

ROOT = Path(__file__).resolve().parent.parent
REPO_CACHE = Path(os.environ.get("SWE_REPOS", "/root/swe_repos"))
SUBSET_PATH = ROOT / "data" / "swe_subset.json"
DATASET = "princeton-nlp/SWE-bench_Lite"
SYSTEMS = ["single", "multi", "router"]
REPO_ORDER = ["psf/requests", "pallets/flask", "mwaskom/seaborn", "pylint-dev/pylint",
              "pytest-dev/pytest", "sphinx-doc/sphinx"]
RULE = ("Candidates = SWE-bench Lite test instances from {repos} whose gold patch edits exactly "
        "one file and has <= 30 lines. Within each repo, candidates are shuffled with "
        "random.Random(42) (after sorting by instance_id); repos are then taken round-robin in the "
        "listed order until 20 instances are chosen.")

CAP_PLAN, CAP_EDIT, CAP_DIAG = 300, 700, 200
MAX_ROUNDS = 5
CTX_CHARS = 6000          # code context budget in the prompt (~1.8k tokens)

SYS_CODER = (
    "You are an expert Python programmer fixing a bug in a repository. Fix the issue by editing "
    "the provided code. Output ONLY SEARCH/REPLACE edits, no explanations. Format:\n"
    "<<<<<<< SEARCH <file path>\n<lines copied EXACTLY from the code>\n=======\n"
    "<the new lines>\n>>>>>>> REPLACE\n\n"
    "Example. Code:\n### app/util.py (lines 3-5)\ndef mean(xs):\n    return sum(xs) / len(xs)\n\n"
    "Edit:\n<<<<<<< SEARCH app/util.py\n    return sum(xs) / len(xs)\n=======\n"
    "    return sum(xs) / len(xs) if xs else 0.0\n>>>>>>> REPLACE\n\n"
    "Keep edits minimal, keep indentation, never edit tests.")
SYS_PLANNER = (
    "You are a senior software engineer. Do NOT write code. Given an issue and candidate code, "
    "say which file and function contains the bug, what is wrong, and the minimal change to "
    "make, in at most 5 short sentences.")
SYS_TESTER = (
    "You are a software tester. You get a proposed edit that failed to apply or compile, with "
    "the error. Explain in at most 3 short sentences what is wrong with the edit (e.g. SEARCH "
    "text not matching the file exactly, bad indentation, syntax) and how to fix it. Do NOT "
    "write the full edit.")


# ----------------------------------------------------------------------------- data
def load_lite():
    from datasets import load_dataset
    return load_dataset(DATASET, split="test")


def select_subset(n: int = 20, seed: int = 42) -> dict:
    ds = load_lite()
    per: dict[str, list] = {r: [] for r in REPO_ORDER}
    for r in ds:
        if r["repo"] in per and len(re.findall(r"^diff --git", r["patch"], re.M)) == 1 \
                and r["patch"].count("\n") <= 30:
            per[r["repo"]].append(r["instance_id"])
    rng = random.Random(seed)
    for k in per:
        per[k].sort()
        rng.shuffle(per[k])
    chosen = []
    while len(chosen) < n and any(per.values()):
        for k in REPO_ORDER:
            if per[k] and len(chosen) < n:
                chosen.append(per[k].pop(0))
    return {"rule": RULE.format(repos=", ".join(REPO_ORDER)), "seed": seed,
            "instance_ids": chosen}


def get_subset() -> list[str]:
    if not SUBSET_PATH.exists():
        SUBSET_PATH.parent.mkdir(exist_ok=True)
        SUBSET_PATH.write_text(json.dumps(select_subset(), indent=1))
    return json.loads(SUBSET_PATH.read_text())["instance_ids"]


def git(repo: Path, *args, check=True):
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=check)


def checkout(inst: dict) -> Path:
    """Shallow-fetch just ``base_commit`` into /root/swe_repos/<instance_id> (cached)."""
    d = REPO_CACHE / inst["instance_id"]
    if not (d / ".git").exists():
        d.mkdir(parents=True, exist_ok=True)
        git(d, "init", "-q")
        git(d, "remote", "add", "origin", f"https://github.com/{inst['repo']}.git")
        git(d, "fetch", "-q", "--depth", "1", "origin", inst["base_commit"])
        git(d, "checkout", "-q", "FETCH_HEAD")
    reset(d)
    return d


def reset(d: Path):
    git(d, "checkout", "-q", "--", ".")
    git(d, "clean", "-fdq")


# ------------------------------------------------------------------- localisation
def _tok(text: str) -> list[str]:
    out = []
    for w in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text):
        out.append(w.lower())
        parts = re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+", w.replace("_", " "))
        if len(parts) > 1:
            out += [p.lower() for p in parts]
    return out


def list_py_files(d: Path) -> list[str]:
    files = git(d, "ls-files", "*.py").stdout.split()
    bad = ("test", "doc", "example", "setup.py", "conftest", "benchmark", "script")
    return [f for f in files if not any(b in f.lower() for b in bad)]


def chunk_file(src: str) -> list[tuple[int, int, str]]:
    """Function / class-method level chunks as (start_line, end_line, text); 1-based inclusive."""
    lines = src.splitlines()
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return [(1, len(lines), src)]
    spans = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            spans.append((node.lineno, node.end_lineno))
    if not spans:
        return [(1, len(lines), src)]
    # drop the huge enclosing class if it only contains methods (methods are already chunks)
    return [(a, b, "\n".join(lines[a - 1:b])) for a, b in sorted(set(spans))]


def localize(d: Path, issue: str, top_files: int = 3, ctx_chars: int = CTX_CHARS):
    from rank_bm25 import BM25Okapi
    files = list_py_files(d)
    docs, keep = [], []
    for f in files:
        try:
            t = (d / f).read_text(errors="ignore")
        except OSError:
            continue
        docs.append(_tok(f.replace("/", " ") + " " + t))
        keep.append(f)
    q = _tok(issue)
    scores = BM25Okapi(docs).get_scores(q)
    ranked = sorted(zip(keep, scores), key=lambda x: -x[1])[:top_files]
    # chunk-level ranking across the top files
    chunks = []
    for f, s in ranked:
        for a, b, text in chunk_file((d / f).read_text(errors="ignore")):
            if len(text) < 6000:
                chunks.append((f, a, b, text))
    bm = BM25Okapi([_tok(t) for _, _, _, t in chunks])
    cs = bm.get_scores(q)
    order = sorted(range(len(chunks)), key=lambda i: -cs[i])
    ctx, used, picked = [], 0, []
    for i in order:
        f, a, b, t = chunks[i]
        if used + len(t) > ctx_chars:
            continue
        picked.append((f, a, b, t))
        used += len(t)
        if used > ctx_chars * 0.9:
            break
    picked.sort(key=lambda x: (x[0], x[1]))
    ctx = "\n\n".join(f"### {f} (lines {a}-{b})\n{t}" for f, a, b, t in picked)
    return [f for f, _ in ranked], ctx


# --------------------------------------------------------------------- edit format
EDIT_RE = re.compile(
    r"<{5,9}\s*SEARCH[ \t]*([^\n]*)\n(.*?)\n?={5,9}[ \t]*\n(.*?)\n?>{5,9}\s*REPLACE", re.S)


def parse_edits(text: str, default_file: str) -> list[tuple[str, str, str]]:
    text = re.sub(r"```[a-z]*\n?", "", text)
    out = []
    for m in EDIT_RE.finditer(text):
        path = m.group(1).strip().strip("`*:")
        if not path or path in ("<file path>", "path/to/file.py") or " " in path:
            path = default_file
        out.append((path, m.group(2), m.group(3)))
    return out


def _apply_one(src: str, search: str, rep: str) -> str | None:
    if search.strip() == "":
        return None
    if src.count(search) == 1:
        return src.replace(search, rep, 1)
    if src.count(search) > 1:
        return src.replace(search, rep, 1)
    # whitespace-tolerant: match by stripped lines, re-indent replacement by the indent delta
    sl = [l.strip() for l in search.strip("\n").split("\n")]
    lines = src.split("\n")
    for i in range(len(lines) - len(sl) + 1):
        if [l.strip() for l in lines[i:i + len(sl)]] == sl:
            old_ind = len(lines[i]) - len(lines[i].lstrip())
            first = search.strip("\n").split("\n")[0]
            new_ind = len(first) - len(first.lstrip())
            delta = old_ind - new_ind
            rl = rep.strip("\n").split("\n") if rep.strip("\n") else []
            if delta > 0:
                rl = [(" " * delta + l) if l.strip() else l for l in rl]
            elif delta < 0:
                rl = [l[min(-delta, len(l) - len(l.lstrip())):] for l in rl]
            return "\n".join(lines[:i] + rl + lines[i + len(sl):])
    return None


def apply_edits(d: Path, edits, allowed: set[str]):
    """Return (ok, error). Writes files; caller resets the repo on failure."""
    if not edits:
        return False, "no SEARCH/REPLACE block found in your answer"
    touched = set()
    for path, search, rep in edits:
        path = path.removeprefix("a/").removeprefix("b/")
        p = d / path
        if path not in allowed and not p.exists():
            return False, f"file {path!r} does not exist; use one of: {sorted(allowed)}"
        if not p.exists() or not path.endswith(".py"):
            return False, f"cannot edit {path!r}"
        src = p.read_text()
        new = _apply_one(src, search, rep)
        if new is None:
            return False, (f"SEARCH text not found in {path}. It must match the file exactly. "
                           f"First line searched: {search.strip().splitlines()[0][:100] if search.strip() else ''!r}")
        p.write_text(new)
        touched.add(path)
    for path in touched:
        r = subprocess.run(["python", "-m", "py_compile", path], cwd=d, capture_output=True, text=True)
        if r.returncode:
            return False, f"{path} does not compile: {r.stderr.strip()[-400:]}"
    return True, ""


# ------------------------------------------------------------------------- systems
class SweTeam:
    def __init__(self, llm: LLM):
        self.llm = llm

    def _ask(self, b: Budget, role: str, sys: str, user: str, cap: int):
        try:
            return self.llm.call(b, role, [{"role": "system", "content": sys},
                                           {"role": "user", "content": user}], cap)
        except BudgetExceeded:
            return None

    def _issue_block(self, issue, ctx):
        return (f"Issue:\n{issue[:2500]}\n\nRelevant code:\n{ctx}\n\n"
                "Write the SEARCH/REPLACE edit(s) that fix the issue, using the file paths "
                "shown in the ### headers above.")

    def edit_loop(self, d, b, issue, files, ctx, plan="", use_tester=False, max_rounds=MAX_ROUNDS):
        """Coder (+Tester) loop. Returns (applied, compiled, rounds, last_error)."""
        base = self._issue_block(issue, ctx)
        if plan:
            base += f"\n\nPlan from the architect:\n{plan}"
        prev, err, rounds = "", "", 0
        while rounds < max_rounds and b.remaining > 0:
            user = base
            if prev:
                user += (f"\n\nYour previous edit:\n{prev}\n\nIt failed: {err}\nOutput corrected "
                         f"SEARCH/REPLACE edit(s).")
            text = self._ask(b, "coder" if (plan or use_tester) else "agent", SYS_CODER, user, CAP_EDIT)
            if text is None:
                break
            rounds += 1
            reset(d)
            ok, e = apply_edits(d, parse_edits(text, files[0]), set(files))
            if ok and not git(d, "diff").stdout.strip():
                ok, e = False, "the edit did not change the file (REPLACE text identical to SEARCH text)"
            if ok:
                return True, True, rounds, ""
            reset(d)
            applied_fail = "compile" not in e
            prev, err = text[:1500], e
            if use_tester and b.remaining > 0:
                diag = self._ask(b, "tester", SYS_TESTER,
                                 f"Proposed edit:\n{prev}\n\nError:\n{e}\n\nRelevant code:\n{ctx[:2500]}",
                                 CAP_DIAG)
                if diag:
                    err = e + "\nDiagnosis: " + diag.strip()
        return False, False, rounds, err

    def single(self, d, b, issue, files, ctx):
        return self.edit_loop(d, b, issue, files, ctx)

    def multi(self, d, b, issue, files, ctx):
        plan = self._ask(b, "planner", SYS_PLANNER, self._issue_block(issue, ctx), CAP_PLAN) or ""
        return self.edit_loop(d, b, issue, files, ctx, plan=plan.strip(), use_tester=True)

    def router(self, d, b, issue, files, ctx):
        ok, comp, rounds, err = self.edit_loop(d, b, issue, files, ctx, max_rounds=1)
        if ok:
            return ok, comp, rounds, err, False
        ok, comp, r2, err = self.multi(d, b, issue, files, ctx)
        return ok, comp, rounds + r2, err, True

    def solve(self, system, d, issue, budget):
        b = Budget(budget)
        files, ctx = localize(d, issue)
        esc = False
        if system == "router":
            ok, comp, rounds, err, esc = self.router(d, b, issue, files, ctx)
        else:
            ok, comp, rounds, err = getattr(self, system)(d, b, issue, files, ctx)
        patch = git(d, "diff").stdout if ok else ""
        reset(d)
        return {"model_patch": patch, "applied": ok, "compiled": comp, "rounds": rounds,
                "escalated": esc, "files": files, "last_error": err, "tokens": b.used.total,
                "calls": len(b.calls), "call_log": b.calls, "llm_seconds": round(b.used.seconds, 2)}


# ---------------------------------------------------------------------------- CLI
def run(args):
    ds = {r["instance_id"]: r for r in load_lite()}
    ids = get_subset()[: args.n] if not args.ids else args.ids.split(",")
    model_name = Path(args.model).stem
    out = ROOT / "results" / "swe" / model_name / args.system
    out.mkdir(parents=True, exist_ok=True)
    pp, lp = out / "preds.jsonl", out / "log.jsonl"
    done = {json.loads(l)["instance_id"] for l in pp.open()} if pp.exists() else set()
    llm = LLM("local", model=args.model, threads=args.threads, n_ctx=8192)
    team = SweTeam(llm)
    for iid in ids:
        if iid in done:
            continue
        inst = ds[iid]
        t0 = time.time()
        d = checkout(inst)
        r = team.solve(args.system, d, inst["problem_statement"], args.budget)
        wall = time.time() - t0
        with pp.open("a") as f:
            f.write(json.dumps({"instance_id": iid, "model_name_or_path": f"{model_name}-{args.system}",
                                "model_patch": r["model_patch"]}) + "\n")
        log = {k: v for k, v in r.items() if k != "model_patch"}
        log.update(instance_id=iid, wall_seconds=round(wall, 1), patch_chars=len(r["model_patch"]))
        with lp.open("a") as f:
            f.write(json.dumps(log) + "\n")
        print(f"{iid}: applied={r['applied']} tokens={r['tokens']} calls={r['calls']} "
              f"llm={r['llm_seconds']}s wall={wall:.0f}s", flush=True)


def evaluate(args):
    ids = ",".join(args.ids.split(",")) if args.ids else None
    cmd = ["python", "-m", "swebench.harness.run_evaluation", "--dataset_name", DATASET,
           "--predictions_path", args.preds, "--max_workers", "1", "--run_id", args.run_id,
           "--cache_level", args.cache_level,
           "--clean", "True" if args.clean else "False", "--namespace", args.namespace]
    if ids:
        cmd += ["--instance_ids", *ids.split(",")]
    print(" ".join(cmd))
    subprocess.run(cmd, check=False)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("select")
    r = sub.add_parser("run")
    r.add_argument("--system", choices=SYSTEMS, required=True)
    r.add_argument("--model", default="/root/models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf")
    r.add_argument("--n", type=int, default=20)
    r.add_argument("--ids", default="")
    r.add_argument("--budget", type=int, default=8000)
    r.add_argument("--threads", type=int, default=4)
    e = sub.add_parser("eval")
    e.add_argument("--preds", required=True)
    e.add_argument("--run_id", required=True)
    e.add_argument("--ids", default="")
    e.add_argument("--cache_level", default="env", choices=["none", "base", "env", "instance"])
    e.add_argument("--namespace", default="none",
                   help="'none' = build images locally (Docker Hub prebuilt pulls were rate-limited "
                        "here); 'swebench' = pull prebuilt images")
    e.add_argument("--clean", action="store_true", help="remove images above cache_level afterwards")
    a = ap.parse_args()
    if a.cmd == "select":
        SUBSET_PATH.write_text(json.dumps(select_subset(), indent=1))
        print(SUBSET_PATH.read_text())
    elif a.cmd == "run":
        run(a)
    else:
        evaluate(a)


if __name__ == "__main__":
    main()
