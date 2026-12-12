"""HumanEval and MBPP loaders.

Each task carries two test sets:

* ``visible_tests`` - examples an agent may run while working (the doctest
  examples in a HumanEval docstring; the first assert of an MBPP task, which
  is also shown in the prompt, as in the standard MBPP protocol).
* ``hidden_tests``  - the official tests, used only to score pass@1.
"""
from __future__ import annotations

import ast
import json
import os
import random
import re
from dataclasses import dataclass

DATA_DIR = os.environ.get("MASCG_DATA", os.path.join(os.path.dirname(__file__), "..", "data"))


@dataclass
class Task:
    task_id: str
    benchmark: str
    prompt: str          # natural-language problem shown to agents
    entry_point: str
    header: str          # imports / signature context prepended to solutions
    visible_tests: str
    hidden_tests: str


def _read_jsonl(name: str) -> list[dict]:
    path = os.path.join(DATA_DIR, name)
    if not os.path.exists(path):
        download()
    with open(path) as f:
        return [json.loads(line) for line in f]


def download() -> None:
    """Fetch the datasets from the Hugging Face Hub into ``DATA_DIR``."""
    from datasets import load_dataset
    os.makedirs(DATA_DIR, exist_ok=True)
    load_dataset("openai/openai_humaneval", split="test").to_json(
        os.path.join(DATA_DIR, "humaneval.jsonl"))
    m = load_dataset("google-research-datasets/mbpp", "sanitized")
    for split in m:
        m[split].to_json(os.path.join(DATA_DIR, f"mbpp_{split}.jsonl"))


_DOCTEST = re.compile(r">>>\s*(.+?)\n\s*([^\n>][^\n]*)")
_ARROW = re.compile(r"^\s*(" r"[A-Za-z_]\w*\(.*\))\s*(?:==>|=>|->|➞|==|should return)\s*(.+?)\s*$", re.M)


def _humaneval_visible(prompt: str, entry: str) -> str:
    """Turn the examples written in a HumanEval docstring into asserts."""
    asserts = []
    for call, expected in _DOCTEST.findall(prompt):
        if entry in call:
            asserts.append((call.strip(), expected.strip()))
    if not asserts:
        for call, expected in _ARROW.findall(prompt):
            if call.startswith(entry):
                asserts.append((call.strip(), expected.strip().rstrip(".")))
    out = []
    for call, expected in asserts:
        try:  # keep only examples that parse as Python
            ast.parse(call)
            ast.parse(expected)
        except SyntaxError:
            continue
        msg = f"example {call} should return {expected}".replace('"', "'")
        out.append(f'assert {call} == {expected}, "{msg}"')
    return "\n".join(out)


def _consistent_examples(reference: str, asserts: str) -> str:
    """Keep only docstring examples that the reference solution satisfies.

    A few HumanEval docstrings contain typos (e.g. HumanEval/47, /76, /80,
    /148); feeding a wrong example to the Tester would penalise correct code.
    """
    from .sandbox import run_tests
    if not asserts:
        return ""
    return "\n".join(a for a in asserts.splitlines() if run_tests(reference, a, 5).passed)


def load_humaneval() -> list[Task]:
    cache = os.path.join(DATA_DIR, "humaneval_visible.json")
    visible = json.load(open(cache)) if os.path.exists(cache) else {}
    tasks = []
    for r in _read_jsonl("humaneval.jsonl"):
        header = "\n".join(l for l in r["prompt"].splitlines()
                           if l.startswith(("import ", "from ")))
        if r["task_id"] not in visible:
            visible[r["task_id"]] = _consistent_examples(
                r["prompt"] + r["canonical_solution"],
                _humaneval_visible(r["prompt"], r["entry_point"]))
        tasks.append(Task(
            task_id=r["task_id"], benchmark="HumanEval",
            prompt="Complete the following Python function.\n\n" + r["prompt"],
            entry_point=r["entry_point"], header=header,
            visible_tests=visible[r["task_id"]],
            hidden_tests=r["test"] + f"\ncheck({r['entry_point']})\n"))
    if not os.path.exists(cache):
        json.dump(visible, open(cache, "w"), indent=1)
    return tasks


def _mbpp_entry(test: str) -> str:
    m = re.search(r"assert\s+(?:not\s+)?(?:\(|math\.isclose\(|set\()*\s*([A-Za-z_]\w*)\(", test)
    return m.group(1) if m else ""


def load_mbpp(split: str = "test") -> list[Task]:
    tasks = []
    for r in _read_jsonl(f"mbpp_{split}.jsonl"):
        imports = "\n".join(r["test_imports"])
        first = r["test_list"][0]
        tasks.append(Task(
            task_id=f"MBPP/{r['task_id']}", benchmark="MBPP",
            prompt=(f"{r['prompt'].strip()}\nYour code should pass this test:\n{first}"),
            entry_point=_mbpp_entry(first), header=imports,
            visible_tests=imports + "\n" + first,
            hidden_tests=imports + "\n" + "\n".join(r["test_list"])))
    return tasks


def sample(tasks: list[Task], n: int | None, seed: int = 42) -> list[Task]:
    if not n or n >= len(tasks):
        return tasks
    rng = random.Random(seed)
    return sorted(rng.sample(tasks, n), key=lambda t: tasks.index(t))


def memory_corpus() -> list[dict]:
    """Solved examples for the RAG memory: MBPP train/validation/prompt splits.

    These splits are disjoint from the MBPP test split and from HumanEval, so
    retrieval cannot leak evaluation solutions.
    """
    docs = []
    for split in ("train", "validation", "prompt"):
        for r in _read_jsonl(f"mbpp_{split}.jsonl"):
            docs.append({"id": f"MBPP-{split}/{r['task_id']}", "problem": r["prompt"].strip(),
                         "solution": r["code"].strip(), "source": "seed"})
    return docs
