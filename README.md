# Is Collaboration Worth the Cost? A Retrieval-Augmented, Cost-Aware Planner–Coder–Tester Multi-Agent Framework for Code Generation under a Shared Configured Token Budget

**Course-End Project: Generative AI (23ITE301), M.Tech (AI & Robotics), III Semester, CBIT**

A working LLM + RAG application in which three role-specialised agents
(**Planner**, **Coder**, **Tester**) work together in a **LangGraph** pipeline to write
Python code. They share a **FAISS vector memory** of solved problems (RAG). A
**cost-aware router** calls the team only when a cheap single-agent attempt fails.

All systems are compared under a **shared configured token budget** on **HumanEval** and
**MBPP**. Everything runs on a **CPU-only laptop** with a local open model
(Qwen2.5-Coder-1.5B-Instruct, GGUF, via llama.cpp). Any OpenAI-compatible API
(Gemini, Groq, Ollama) can be used instead.

---

## 1. Research questions

| RQ | Question |
|---|---|
| RQ1 | Does a role-specialised Planner–Coder–Tester team beat a single self-repairing agent **when both get the same token budget**? |
| RQ2 | Does a RAG **shared agent memory** (retrieved solved problems plus the team's own experience) improve the team? |
| RQ3 | Can **cost-aware orchestration** (single first, escalate on failure) keep the team's accuracy at a lower cost? |

## 2. Systems compared

| System | Pipeline (LangGraph) |
|---|---|
| `single` | Agent → run visible tests → self-repair from the error → … |
| `multi` | **Planner** → **Coder** → **Tester** (runs tests and writes a diagnosis) → Coder → … |
| `multi_rag` | **Retriever** (FAISS) → Planner → Coder → Tester → … |
| `router` (ours) | cheap single attempt → *if visible tests fail* → Retriever → Planner → Coder ⇄ Tester |

```
                ┌───────────┐  pass   ┌─────┐
   task ──────▶ │ cheap try │───────▶ │ END │
                └─────┬─────┘         └─────┘
                fail  ▼                  ▲ pass / budget spent
 ┌───────────┐   ┌─────────┐   ┌───────┐ │  ┌────────┐
 │ Retriever │──▶│ Planner │──▶│ Coder │─┴─▶│ Tester │──┐
 │  (FAISS)  │   └─────────┘   └───────┘    └────────┘  │
 └───────────┘                     ▲      diagnosis     │
       ▲  shared memory            └────────────────────┘
       └── solved tasks are written back (experience)
```

**Fair evaluation protocol**
- *Shared configured budget:* every LLM call of every agent is charged to one per-task budget
  (prompt + completion tokens). The budget is checked at the *start* of each call, so it is a
  soft limit: the last call can overshoot it. In the reported run, 75 of 320 runs used more
  than 4,000 tokens (max 5,361); all reported token numbers are actual consumption.
- *Visible vs hidden tests:* agents only see the docstring examples (HumanEval)
  or the single example assert in the prompt (MBPP). pass@1 is scored on the
  **hidden official tests**, which no agent ever sees.
- *No leakage:* the RAG memory is seeded from the MBPP train, validation and prompt
  splits, which are disjoint from every evaluated task.
- *Budget replay:* every candidate program is logged with the token count at
  which it was produced. One run at 4,000 tokens therefore gives results
  for every smaller configured budget (500 … 4,000).
- *Statistics:* exact McNemar test on paired task outcomes.

## 3. Repository layout

```
Gen_AI_project/
├── app.py                 Streamlit demo application
├── mascg/
│   ├── llm.py             local (llama.cpp) and OpenAI-compatible backends, token budget
│   ├── agents.py          Planner / Coder / Tester / Retriever / Router: LangGraph graphs
│   ├── memory.py          FAISS + MiniLM shared agent memory (RAG)
│   ├── sandbox.py         subprocess test execution, code extraction
│   ├── data.py            HumanEval and MBPP loaders (visible vs hidden tests)
│   ├── evaluate.py        experiment runner (resumable)
│   └── analyze.py         tables, figures, McNemar tests, LaTeX macros
├── scripts/               run_local.sh, screenshots, paper builders
├── results/local/         raw runs (JSONL) and summary.json
├── docs/screenshots/      application screenshots
└── paper/                 IEEE paper: LaTeX source, figures, PDF, DOCX
```

## 4. Setup

```bash
git clone https://github.com/Archana519/Gen_AI_project.git
cd Gen_AI_project
pip install -r requirements.txt
pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
python scripts/download_model.py        # ~1 GB GGUF model + datasets
```

Optional, to use a free API instead of the local model:

```bash
export MASCG_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
export MASCG_API_KEY=your_gemini_key
export MASCG_MODEL=gemini-2.0-flash
```

## 5. Run

**Demo app**
```bash
streamlit run app.py
```

**Experiments** (CPU, resumable; about 4 hours for 80 tasks × 4 systems)
```bash
./scripts/run_local.sh
python -m mascg.analyze --runs results/local --paper paper
```

**Same experiment with an API model**
```bash
python -m mascg.evaluate --backend openai --n 40 --budget 4000 --out results/gemini
```

**Build the paper**
```bash
python -m mascg.analyze --runs results/local --paper paper   # tables, macros, figures
./scripts/build_paper.sh      # PDF (pdflatex + bibtex), DOCX (pandoc) and LaTeX ZIP
```
Requires TeX Live (IEEEtran) and pandoc.

**Demo for presentations:** step-by-step guide, talking points and screenshot list in [docs/DEMO.md](docs/DEMO.md).

## 6. Results

Qwen2.5-Coder-1.5B-Instruct (4-bit, CPU). The run covers 80 paired tasks (40 HumanEval + 40 MBPP),
with a maximum budget of 4,000 tokens per task:

| System | Passed / 80 | HumanEval | MBPP | Overall pass@1 | Mean tokens | LLM calls | LLM time (s) | Wall time (s) | Escalated |
|---|---|---|---|---|---|---|---|---|---|
| Single agent (self-repair) | 56 | 75.0 | 65.0 | **70.00** | **786.50** | 1.86 | 18.60 | 18.73 | – |
| Planner–Coder–Tester (PCT) | 47 | 60.0 | 57.5 | 58.75 | 1847.15 | 3.86 | 42.17 | 42.30 | – |
| PCT + RAG memory | 37 | 50.0 | 42.5 | 46.25 | 2751.03 | 4.21 | 55.63 | 56.42 | – |
| Cost-aware router | 55 | 75.0 | 62.5 | 68.75 | 1116.10 | 1.99 | 25.59 | 25.71 | 21.25% |

Exact McNemar tests (two-sided, α = 0.05):

| Comparison | A only | B only | p |
|---|---|---|---|
| Single vs PCT | 15 | 6 | 0.078 (not significant) |
| PCT vs PCT+RAG | 20 | 10 | 0.099 (not significant) |
| Single vs Router | 1 | 0 | 1.000 (not significant) |
| PCT+RAG vs Router | 3 | 21 | 0.00028 (significant) |

**Findings.**
- The single agent had the highest pass@1. The PCT team used 2.35× the tokens and
  scored lower, but the difference is not statistically significant.
- Adding RAG memory lowered pass@1 further (not significant vs. PCT).
- The router reached 68.75%, close to the single agent, with 40% fewer tokens than PCT
  and 59% fewer than PCT+RAG; it is significantly better than always running PCT+RAG.
- Costs: all runs were local CPU inference (no API spend). The paper's API cost column is
  a hypothetical estimate at Gemini 2.0 Flash list prices.

The full analysis is in `results/local/summary.json` and in the paper; all 320 runs
(80 tasks × 4 systems) are in `results/local/runs.jsonl`. The runner is resumable: if a
run is interrupted, `./scripts/run_local.sh` continues where it stopped.

![Budget curves](paper/figures/budget_curves.png)

## 7. Screenshots

| Agents solving a task live | Benchmark results tab |
|---|---|
| ![](docs/screenshots/app_run.png) | ![](docs/screenshots/app_results.png) |

## 8. Limitations and future work
- Subset of 40 HumanEval and 40 MBPP tasks with one small 1.5B model, because of CPU-only compute.
- SWE-bench Lite and repository-level tasks need Docker-based evaluation; they are left as future work.
- The shared memory learns only from tasks the agents believe they solved (visible tests), so wrong "experience" can be stored.

## 9. Reproducibility checklist
- [ ] Python dependencies installed from `requirements.txt`.
- [ ] Model and datasets downloaded with `python scripts/download_model.py`.
- [ ] Random seed 42; greedy decoding with temperature 0.
- [ ] Shared configured token budget of 4000 per task.
- [ ] Run the experiments: `./scripts/run_local.sh`.
- [ ] Build the tables and figures: `python -m mascg.analyze --runs results/local --paper paper`.
- [ ] Build the paper: `./scripts/build_paper.sh`.

## License
MIT
