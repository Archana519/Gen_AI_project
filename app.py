"""Streamlit demo: watch the Planner, Coder and Tester agents work live.

    streamlit run app.py
"""
from __future__ import annotations

import json
import os

import streamlit as st

from mascg.agents import SYSTEMS, CodeTeam, hidden_pass
from mascg.data import Task, load_humaneval, load_mbpp, memory_corpus
from mascg.llm import LLM
from mascg.memory import SharedMemory

st.set_page_config(page_title="Multi-Agent Code Generator", page_icon="🤖", layout="wide")

NAMES = {"router": "Cost-aware router (single first, escalate to team)",
         "multi_rag": "Planner–Coder–Tester + RAG memory",
         "multi": "Planner–Coder–Tester",
         "single": "Single agent with self-repair"}
ICONS = {"Planner": "🧭", "Coder": "💻", "Tester": "🧪", "Retriever": "📚", "Router": "🔀"}


@st.cache_resource(show_spinner="Loading model and RAG memory…")
def load_team(backend: str, model: str, base_url: str, api_key: str):
    if api_key:
        os.environ["MASCG_API_KEY"] = api_key
    llm = LLM(backend, model or None, base_url or None)
    return CodeTeam(llm, SharedMemory(memory_corpus()))


@st.cache_data
def benchmark_tasks():
    return {t.task_id: t for t in load_humaneval() + load_mbpp("test")}


with st.sidebar:
    st.header("⚙️ Settings")
    backend = st.selectbox("LLM backend", ["local", "openai"],
                           help="local = Qwen2.5-Coder-1.5B on CPU (no key). "
                                "openai = any OpenAI-compatible API: Gemini, Groq, Ollama.")
    model = base_url = api_key = ""
    if backend == "openai":
        base_url = st.text_input("Base URL",
                                 "https://generativelanguage.googleapis.com/v1beta/openai/")
        model = st.text_input("Model", "gemini-2.0-flash")
        api_key = st.text_input("API key", type="password")
    system = st.radio("System", SYSTEMS[::-1], format_func=NAMES.get)
    budget = st.slider("Token budget per task", 500, 8000, 4000, 500)
    st.caption("All agents share this budget: prompt + completion tokens.")

st.title("🤖 Role-Specialised Multi-Agent Code Generator")
st.markdown("**Planner → Coder → Tester** agents built with **LangGraph**, with a "
            "**FAISS RAG memory** of solved problems and **cost-aware routing**.")

tab_run, tab_results = st.tabs(["▶️ Solve a task", "📊 Benchmark results"])

with tab_run:
    tasks = benchmark_tasks()
    src = st.radio("Problem source", ["Benchmark task", "Write your own"], horizontal=True)
    if src == "Benchmark task":
        tid = st.selectbox("Task", list(tasks), index=list(tasks).index("HumanEval/0"))
        task = tasks[tid]
        st.code(task.prompt, language="python")
    else:
        desc = st.text_area("Describe the function", "Write a function `second_largest(nums)` "
                            "that returns the second largest distinct number in a list, "
                            "or None if it does not exist.")
        entry = st.text_input("Function name", "second_largest")
        tests = st.text_area("Example tests (asserts, used by the Tester)",
                             "assert second_largest([3, 1, 4, 4]) == 3\n"
                             "assert second_largest([5]) is None")
        task = Task("custom", "custom", desc, entry, "", tests, tests)

    if st.button("🚀 Run agents", type="primary"):
        team = load_team(backend, model, base_url, api_key)
        box = st.container()

        def show(ev):
            with box.chat_message(ev["role"], avatar=ICONS.get(ev["role"], "🤖")):
                st.markdown(f"**{ev['role']}** · {ev['tokens']} tokens used")
                st.markdown(ev["content"])

        with st.spinner("Agents are working…"):
            r = team.solve(system, task, budget, on_event=show)
        ok = hidden_pass(task, r["answer"])
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Hidden tests", "PASS ✅" if ok else "FAIL ❌")
        c2.metric("Tokens used", f"{r['tokens']} / {budget}")
        c3.metric("LLM calls", len(r["calls"]))
        c4.metric("LLM time", f"{r['llm_seconds']:.1f} s")
        st.subheader("Final solution")
        st.code(r["answer"], language="python")
        with st.expander("Token accounting per call"):
            st.dataframe(r["calls"], use_container_width=True)

with tab_results:
    path = "results/local/summary.json"
    if not os.path.exists(path):
        st.info("Run `python -m mascg.evaluate` and `python -m mascg.analyze` first.")
    else:
        s = json.load(open(path))
        st.caption(f"Model: {s['meta'].get('model')} · tasks: {s['n_tasks']} · "
                   f"max budget: {s['meta'].get('budget')} tokens")
        rows = []
        for k in SYSTEMS:
            d = s["summary"][f"All/{k}"]
            rows.append({"System": NAMES[k],
                         "HumanEval pass@1": round(s["summary"][f"HumanEval/{k}"]["pass"], 1),
                         "MBPP pass@1": round(s["summary"][f"MBPP/{k}"]["pass"], 1),
                         "Overall pass@1": round(d["pass"], 1),
                         "Mean tokens": round(d["tokens"]),
                         "Mean LLM calls": round(d["calls"], 2),
                         "Escalation %": round(d["escalation"], 1)})
        st.dataframe(rows, use_container_width=True)
        for f in ("budget_curves.png", "cost_accuracy.png", "role_tokens.png"):
            p = os.path.join("paper", "figures", f)
            if os.path.exists(p):
                st.image(p)
