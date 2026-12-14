"""Single-agent and role-specialised multi-agent code generators (LangGraph).

Four systems, all sharing one token budget per task:

``single``     one agent: write code, run visible tests, self-repair from the
               error message (Self-Debugging/Reflexion-style baseline).
``multi``      Planner -> Coder -> Tester. The Tester executes the visible tests
               and, on failure, writes a diagnosis that the Coder uses to repair.
``multi_rag``  ``multi`` plus a Retriever node: Planner and Coder see the most
               similar solved problems from the shared FAISS memory.
``router``     cost-aware orchestration: one cheap single-agent attempt; only if
               it fails the visible tests is the task escalated to the
               RAG-augmented Planner-Coder-Tester team.
"""
from __future__ import annotations

from typing import Any, Callable, TypedDict

from langgraph.graph import END, StateGraph

from .data import Task
from .llm import LLM, Budget, BudgetExceeded
from .memory import SharedMemory, format_examples
from .sandbox import extract_code, run_tests

SYSTEMS = ["single", "multi", "multi_rag", "router"]
# ablation variants (not part of the four main systems)
#   multi_noplan  Coder -> Tester -> Coder ...        (no Planner)
#   multi_notest  Planner -> Coder -> Coder ...       (raw-error self-repair, no Tester)
#   multi_rag_k1 / multi_rag_k3   multi_rag retrieving k=1 / k=3 examples
ABLATIONS = ["multi_noplan", "multi_notest", "multi_rag_k1", "multi_rag_k3"]
ALL_SYSTEMS = SYSTEMS + ABLATIONS
RAG_K = {"multi_rag_k1": 1, "multi_rag_k3": 3}   # per-system override of CodeTeam.k
# systems that use a memory (own fork) and write verified solutions back to it
MEMORY_SYSTEMS = ("multi_rag", "multi_rag_k1", "multi_rag_k3", "router")

CAP_PLAN, CAP_CODE, CAP_DIAG = 256, 512, 200   # max completion tokens per role
MAX_ROUNDS = 6                                 # hard cap on generate/repair rounds

SYS_CODER = ("You are an expert Python programmer. Return one complete, self-contained "
             "Python solution (including the full function definition and any imports) "
             "in a single ```python code block. Do not include tests or example usage.")
SYS_PLANNER = ("You are a senior software architect. Do NOT write code. Write a short "
               "numbered plan (at most 6 steps) for solving the problem, then list the "
               "tricky edge cases. Be concise.")
SYS_TESTER = ("You are a software tester. You are given a Python solution and the output "
              "of a failing test. Explain in at most 4 short sentences the root cause and "
              "exactly what the programmer must change. Do NOT write the full code.")


class State(TypedDict, total=False):
    task: Task
    budget: Budget
    examples: str
    plan: str
    code: str
    feedback: str
    passed: bool
    rounds: int
    escalated: bool
    candidates: list
    events: list


def _program(task: Task, code: str) -> str:
    return (task.header + "\n" + code) if task.header else code


def _visible_check(task: Task, code: str):
    tests = task.visible_tests
    if not tests.strip() and task.entry_point:   # no examples: smoke test only
        tests = f"assert callable({task.entry_point}), 'function {task.entry_point} not defined'"
    return run_tests(_program(task, code), tests)


class CodeTeam:
    def __init__(self, llm: LLM, memory: SharedMemory | None = None,
                 learn: bool = True, k: int = 2):
        self.llm, self.memory, self.learn, self.k = llm, memory, learn, k
        self.graphs = {s: self._build(s) for s in ALL_SYSTEMS}

    # ------------------------------------------------------------------ nodes
    def _emit(self, s: State, role: str, content: str) -> list:
        return s.get("events", []) + [{"role": role, "content": content,
                                       "tokens": s["budget"].used.total}]

    def retrieve(self, s: State, k: int | None = None) -> State:
        if self.memory is None:
            return {}
        hits = self.memory.search(s["task"].prompt, self.k if k is None else k)
        ex = format_examples(hits)
        names = ", ".join(f"{h['id']} ({h['score']:.2f})" for h in hits) or "none"
        return {"examples": ex, "events": self._emit(s, "Retriever", f"Retrieved: {names}")}

    def plan(self, s: State) -> State:
        t = s["task"]
        user = t.prompt
        if s.get("examples"):
            user = s["examples"] + "\n\nNow plan the solution for this problem:\n" + t.prompt
        if s.get("feedback"):   # escalation from the router: the cheap attempt failed
            user += f"\n\nA previous attempt failed:\n{s['feedback']}"
        try:
            text = self.llm.call(s["budget"], "planner",
                                 [{"role": "system", "content": SYS_PLANNER},
                                  {"role": "user", "content": user}], CAP_PLAN)
        except BudgetExceeded:
            return {"plan": "", "events": self._emit(s, "Planner", "(budget exhausted)")}
        return {"plan": text, "events": self._emit(s, "Planner", text)}

    def code(self, s: State) -> State:
        t = s["task"]
        parts = []
        if s.get("examples"):
            parts.append(s["examples"])
        parts.append("Problem:\n" + t.prompt)
        if s.get("plan"):
            parts.append("Plan from the architect:\n" + s["plan"])
        if s.get("code") and s.get("feedback"):
            parts.append(f"Your previous solution:\n```python\n{s['code']}\n```\n"
                         f"Test feedback:\n{s['feedback']}\nFix the solution.")
        role = "coder" if s.get("plan") is not None or s.get("examples") else "agent"
        try:
            text = self.llm.call(s["budget"], role,
                                 [{"role": "system", "content": SYS_CODER},
                                  {"role": "user", "content": "\n\n".join(parts)}], CAP_CODE)
        except BudgetExceeded:
            return {"rounds": MAX_ROUNDS}
        code = extract_code(text)
        res = _visible_check(t, code)
        cand = {"code": code, "start_tokens": s["budget"].calls[-1]["cumulative"]
                - s["budget"].calls[-1]["prompt"] - s["budget"].calls[-1]["completion"],
                "end_tokens": s["budget"].used.total, "visible_pass": res.passed,
                "escalated": bool(s.get("escalated"))}
        return {"code": code, "passed": res.passed, "feedback": res.error,
                "rounds": s.get("rounds", 0) + 1,
                "candidates": s.get("candidates", []) + [cand],
                "events": self._emit(s, "Coder", f"```python\n{code}\n```\nVisible tests: "
                                     + ("PASS" if res.passed else "FAIL\n" + res.error))}

    def diagnose(self, s: State) -> State:
        """Tester: turn the raw test failure into an actionable diagnosis."""
        user = (f"Problem:\n{s['task'].prompt}\n\nSolution:\n```python\n{s['code']}\n```\n\n"
                f"Failing test output:\n{s['feedback']}")
        try:
            text = self.llm.call(s["budget"], "tester",
                                 [{"role": "system", "content": SYS_TESTER},
                                  {"role": "user", "content": user}], CAP_DIAG)
        except BudgetExceeded:
            return {"rounds": MAX_ROUNDS}
        return {"feedback": s["feedback"] + "\nDiagnosis: " + text.strip(),
                "events": self._emit(s, "Tester", text)}

    def escalate(self, s: State) -> State:
        return {"escalated": True,
                "events": self._emit(s, "Router", "Cheap attempt failed visible tests: "
                                     "escalating to the RAG-augmented Planner-Coder-Tester team.")}

    # ----------------------------------------------------------------- routing
    @staticmethod
    def _after_code(s: State) -> str:
        if s.get("passed") or s.get("rounds", 0) >= MAX_ROUNDS or s["budget"].remaining <= 0:
            return "done"
        return "repair"

    def _build(self, system: str):
        g = StateGraph(State)
        if system == "single":
            g.add_node("coder", self.code)
            g.set_entry_point("coder")
            g.add_conditional_edges("coder", self._after_code, {"done": END, "repair": "coder"})
        elif system == "multi_noplan":
            g.add_node("coder", self.code)
            g.add_node("tester", self.diagnose)
            g.set_entry_point("coder")
            g.add_conditional_edges("coder", self._after_code, {"done": END, "repair": "tester"})
            g.add_edge("tester", "coder")
        elif system == "multi_notest":
            g.add_node("planner", self.plan)
            g.add_node("coder", self.code)
            g.set_entry_point("planner")
            g.add_edge("planner", "coder")
            g.add_conditional_edges("coder", self._after_code, {"done": END, "repair": "coder"})
        elif system in ("multi", "multi_rag", "multi_rag_k1", "multi_rag_k3"):
            g.add_node("planner", self.plan)
            g.add_node("coder", self.code)
            g.add_node("tester", self.diagnose)
            if system != "multi":
                k = RAG_K.get(system)
                g.add_node("retriever", lambda s, k=k: self.retrieve(s, k))
                g.set_entry_point("retriever")
                g.add_edge("retriever", "planner")
            else:
                g.set_entry_point("planner")
            g.add_edge("planner", "coder")
            g.add_conditional_edges("coder", self._after_code, {"done": END, "repair": "tester"})
            g.add_edge("tester", "coder")
        elif system == "router":
            g.add_node("cheap", self.code)
            g.add_node("escalate", self.escalate)
            g.add_node("retriever", self.retrieve)
            g.add_node("planner", self.plan)
            g.add_node("coder", self.code)
            g.add_node("tester", self.diagnose)
            g.set_entry_point("cheap")
            g.add_conditional_edges("cheap", lambda s: "done" if s.get("passed")
                                    or s["budget"].remaining <= 0 else "escalate",
                                    {"done": END, "escalate": "escalate"})
            g.add_edge("escalate", "retriever")
            g.add_edge("retriever", "planner")
            g.add_edge("planner", "coder")
            g.add_conditional_edges("coder", self._after_code, {"done": END, "repair": "tester"})
            g.add_edge("tester", "coder")
        else:
            raise ValueError(system)
        return g.compile()

    # --------------------------------------------------------------------- run
    def solve(self, system: str, task: Task, budget: int,
              on_event: Callable[[dict], Any] | None = None) -> dict:
        b = Budget(budget)
        state: State = {"task": task, "budget": b, "rounds": 0, "candidates": [], "events": []}
        if system == "multi_noplan":
            state["plan"] = ""   # no Planner: only marks the Coder's role as "coder" in the logs
        seen = 0
        final = dict(state)
        for update in self.graphs[system].stream(state, {"recursion_limit": 60},
                                                 stream_mode="values"):
            final = update
            if on_event:
                for ev in update.get("events", [])[seen:]:
                    on_event(ev)
            seen = len(update.get("events", []))
        cands = final.get("candidates", [])
        answer = next((c for c in cands if c["visible_pass"]), cands[-1] if cands else None)
        if (self.learn and self.memory is not None and answer and answer["visible_pass"]
                and system in MEMORY_SYSTEMS):
            self.memory.add([{"id": f"experience/{task.task_id}", "problem": task.prompt,
                              "solution": answer["code"], "source": "experience"}])
        return {"answer": answer["code"] if answer else "", "candidates": cands,
                "visible_pass": bool(answer and answer["visible_pass"]),
                "escalated": bool(final.get("escalated")), "plan": final.get("plan", ""),
                "calls": b.calls, "prompt_tokens": b.used.prompt_tokens,
                "completion_tokens": b.used.completion_tokens, "tokens": b.used.total,
                "llm_seconds": b.used.seconds, "events": final.get("events", [])}


def hidden_pass(task: Task, code: str) -> bool:
    return bool(code) and run_tests(_program(task, code), task.hidden_tests, 15).passed
