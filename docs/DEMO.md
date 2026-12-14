# Demo guide: Multi-Agent Code Generator

A step-by-step guide for presenting the Streamlit demo (`app.py`) to faculty.
Estimated time: 10 to 12 minutes, plus questions.

---

## 1. Before the presentation

### Option A: Local machine (CPU)

```bash
cd Gen_AI_project
pip install -r requirements.txt
streamlit run app.py
```

The default model is `/root/models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf`.
To use a different GGUF file, set the `MASCG_GGUF` environment variable to its path:

```bash
MASCG_GGUF=/path/to/model.gguf streamlit run app.py
```

Streamlit opens at `http://localhost:8501`.

### Option B: Google Colab, shared through a Cloudflare tunnel

1. Start the app in the background:

   ```bash
   MASCG_GGUF=/content/models/Qwen2.5-Coder-1.5B-Instruct-Q4_K_M.gguf nohup streamlit run app.py --server.port 8501 --server.headless true > st.log 2>&1 &
   ```

2. Download cloudflared:

   ```bash
   curl -L -o cloudflared https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64
   chmod +x cloudflared
   ```

   The download comes from `https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64`.

3. Open the tunnel:

   ```bash
   ./cloudflared tunnel --url http://127.0.0.1:8501
   ```

4. Copy the printed `https://….trycloudflare.com` link and open it in a browser on the presentation laptop.

### Checklist (5 minutes before)

- [ ] The app loads in the browser, and the sidebar is visible.
- [ ] One test run of the custom problem finishes (the first call loads the model, so it is slower).
- [ ] The browser window is zoomed so the metrics and the token table are readable from the back of the room.
- [ ] Screenshots are ready (see section 6).

---

## 2. Layout of the app

**Sidebar (Settings)**

- **LLM backend**: `local` (Qwen2.5-Coder-1.5B on CPU, no key needed) or `openai` (any OpenAI-compatible API).
- **System** (4 options, shown with these labels):
  1. "Cost-aware router (single first, escalate to team)"
  2. "Planner–Coder–Tester + RAG memory"
  3. "Planner–Coder–Tester"
  4. "Single agent with self-repair"
- **Token budget per task** slider, default **4000**. All agents share this budget (prompt + completion tokens).

**Tab "Solve a task"**

- **Problem source**: "Benchmark task" or "Write your own".
- The default custom problem is `second_largest(nums)`, which returns the second largest distinct number, or None if it does not exist. Its tests are:
  ```python
  assert second_largest([3, 1, 4, 4]) == 3
  assert second_largest([5]) is None
  ```
- Click **Run agents**. The page shows the live messages of the agents (Retriever, Planner, Coder, Tester, Router), then the metrics:
  - Hidden tests: PASS or FAIL
  - Tokens used
  - LLM calls
  - LLM time
  - Final solution
  - Token accounting table

**Tab "Benchmark results"**

- The table of results for the 80 benchmark tasks, plus the figures.

---

## 3. Demo script (step by step)

### Step 1: Introduce the problem (1 min)

Say: "The task is to write a Python function. The system is three agents, a Planner, a Coder and a Tester, that run in a LangGraph pipeline. The Tester runs the tests and sends a diagnosis back to the Coder."

Point at the sidebar. Say: "Every system gets the same token budget, 4000 by default."

### Step 2: Single agent on the custom problem (2 min)

1. In **System**, select **Single agent with self-repair**.
2. Keep **Problem source** on "Write your own" and the default `second_largest` problem.
3. Click **Run agents**.

Expected result (verified run on CPU): **PASS**, **226 tokens**, **1 LLM call**, about **9 s**.

Say: "One call was enough. The agent ran the visible tests, and it would have repaired the code from the error if the tests had failed."

### Step 3: Planner–Coder–Tester on the same problem (2 min)

1. Select **Planner–Coder–Tester**.
2. Click **Run agents**.

Expected result: the Planner speaks first, then the Coder. **PASS**, **486 tokens**, **2 LLM calls**, about **16 s**.

Say: "The team needs more tokens than the single agent, because the Planner writes a plan first. On this simple task that extra work is not needed, but the cost is visible in the token table."

### Step 4: Planner–Coder–Tester + RAG memory (2 min)

1. Select **Planner–Coder–Tester + RAG memory**.
2. Click **Run agents**.

Expected result: the Retriever runs first, then the Planner, then five Coder/Tester rounds. **FAIL**, **4363 tokens**, **12 LLM calls**, about **73 s**.

Say (be honest here): "This is a failure, and I want to show it. The RAG memory starts empty in the app, so the Retriever has no solved problems to draw on. The team uses many more tokens and still fails on this task."

### Step 5: Cost-aware router on the custom problem (1.5 min)

1. Select **Cost-aware router (single first, escalate to team)**.
2. Click **Run agents**.

Expected result: the cheap single attempt passes, so the team is never called. **PASS**, **226 tokens**, **1 LLM call**.

Say: "The router tries the cheap single agent first. It only escalates to the team when the visible tests fail. Here it did not need to."

### Step 6: Router on a benchmark task that needs escalation (2.5 min)

1. Keep **Cost-aware router** selected.
2. Set **Problem source** to "Benchmark task".
3. Choose task **MBPP/388** in the task list.
4. Click **Run agents**. This run takes about 100 s, so narrate while it runs.

Expected result: the Coder makes a cheap attempt, the Router escalates, then the Retriever, the Planner, and the Coder ⇄ Tester loop run. **FAIL**, **4054 tokens**, **6 LLM calls**, about **103 s**.

Say: "This shows escalation working. The router spent the cheap attempt, then called the team, and the team still did not solve this task within the budget. Failures like this are part of the honest evaluation."

### Step 7: Benchmark results tab (2 min)

1. Open the **Benchmark results** tab.
2. Walk through the table of the 80 tasks, then the figures.

Say: "This is the full experiment: 80 tasks, with every system given the same configured token budget."

### Step 8: Questions (remaining time)

Use the notes in section 5 for common questions.

---

## 4. "What to say" talking points per system

| System | One-line description | Talking point |
|---|---|---|
| Single agent with self-repair | One agent that runs the visible tests and repairs its own code from the error. | "The baseline. It is cheap, and it is often enough." |
| Planner–Coder–Tester | Three specialised roles. The Tester writes a diagnosis for the Coder. | "Roles separate planning, coding and testing. The cost is more tokens and more calls." |
| Planner–Coder–Tester + RAG memory | The team also retrieves solved problems from a FAISS memory. | "Memory is only useful if it contains good experience. In the live app it starts empty, so it does not help here." |
| Cost-aware router | Single attempt first. The team is called only if the visible tests fail. | "The idea behind the research question: keep the team's benefit at a lower cost, by paying for the team only when needed." |

---

## 5. Notes and likely questions

- **Hidden tests for custom problems.** For a custom problem, the "hidden tests" are the same assert statements that you typed in the tests box. For benchmark tasks, the hidden tests are the official tests, which no agent sees.
- **Tokens can exceed the budget slightly.** The budget is checked at the start of each LLM call, so the last call can go over it. This is why some runs show more than 4000 tokens.
- **Live results can differ from the benchmark table.** The app's RAG memory starts empty, so live RAG results can differ from the benchmark results.
- **Timings depend on the hardware.** The times in section 3 come from a CPU run. Your times will differ.
- **Other models.** The **openai** backend works with any OpenAI-compatible API, such as Gemini, Groq or Ollama.

---

## 6. Screenshots to capture

Capture these before the presentation, and save them in `docs/screenshots/`.

1. The sidebar with the four **System** options and the token budget slider (`app_home.png`).
2. The **Solve a task** tab with the live agent messages of a Planner–Coder–Tester run (`app_run.png`).
3. The metrics and the token accounting table after a run, for example the router on MBPP/388.
4. The **Benchmark results** tab with the table and figures (`app_results.png`).
5. The router's single-attempt PASS on the custom problem (226 tokens).
