# SWE-bench Lite (repository-level) evaluation

`mascg/swe.py` ports the Planner-Coder-Tester study to repository-level bug fixing in the
Agentless style (no tool use, no agent loop over a shell): cheap retrieval localisation, then
the LLM only edits code. Everything runs on CPU with the same local GGUF models and the same
`Budget` token accounting as the HumanEval/MBPP experiments.

## Pipeline
1. **Data.** `princeton-nlp/SWE-bench_Lite` (test split, 300 instances) via `datasets`.
2. **Subset (20 instances, `data/swe_subset.json`).** Candidates are Lite instances from
   psf/requests, pallets/flask, mwaskom/seaborn, pylint-dev/pylint, pytest-dev/pytest,
   sphinx-doc/sphinx whose gold patch edits exactly one file and has <= 30 lines. Candidates
   per repo are sorted by id, shuffled with `random.Random(42)`, and repos are taken round-robin
   until 20 are chosen. (No flask instance passes the <=30-line filter, so flask is absent; the subset is 4 instances from each of the other 5 repos.) Regenerate: `python -m mascg.swe select`.
3. **Checkout.** `git init` + shallow `git fetch --depth 1 origin <base_commit>` into
   `/root/swe_repos/<instance_id>` (cached; reset with `git checkout . && git clean -fd` before each run).
4. **Localisation (no LLM).** BM25 (`rank_bm25`, identifier-splitting tokenizer) of the issue text
   over all non-test `.py` files -> top-3 files; function-level chunks (`ast`) of those files are
   ranked by BM25 and packed into a ~6000-char (~1.8k token) context.
5. **Edit format.** SEARCH/REPLACE blocks:
   `<<<<<<< SEARCH path` / exact lines / `=======` / new lines / `>>>>>>> REPLACE`. Parsing
   tolerates code fences, missing/placeholder paths (falls back to the top file) and the
   applier falls back to whitespace-insensitive line matching with re-indentation. An edit
   "fails" if: no block found, SEARCH text not found, file missing, `py_compile` fails, or the
   edit changes nothing.
6. **Systems** (shared per-instance budget, default 8000 tokens; caps: plan 300, edit 700,
   diagnosis 200 completion tokens; max 5 edit rounds):
   * `single`: Coder edit; on failure, self-repair with the error message.
   * `multi`: Planner (which function, what is wrong, in words) -> Coder -> Tester (diagnoses a failed
     apply/compile) -> Coder ...
   * `router`: one cheap single attempt; if it fails, escalate to `multi` (budget is shared).
   (`multi_rag` has no repo-level analogue and is not implemented.)
7. **Output.** `model_patch` = `git diff` after a successful edit (empty string if the edit never
   applied+compiled). `results/swe/<model>/<system>/preds.jsonl` (official format:
   `instance_id, model_name_or_path, model_patch`) and `log.jsonl` (tokens, calls, call_log,
   llm_seconds, wall_seconds, applied, compiled, rounds, escalated, last_error).

**Visible signal (important).** Agents never see hidden/repo tests. The only feedback is
"the edit applies cleanly and the touched files compile". A patch that applies+compiles can
still be wrong; "resolved" comes only from the official harness afterwards.

## Commands
```bash
pip install "swebench==4.1.0" rank_bm25     # 5.x expects a newer dataset schema (KeyError 'image')
python -m mascg.swe select                  # data/swe_subset.json
python -m mascg.swe run --system single --threads 4 --n 20 [--model GGUF] [--budget 8000]
python -m mascg.swe eval --preds results/swe/<model>/single/preds.jsonl --run_id my_run [--ids a,b]
scripts/run_swe.sh [MODEL_GGUF] [THREADS]   # full 20 x {single,multi,router} + harness
```
`eval` wraps `python -m swebench.harness.run_evaluation --dataset_name princeton-nlp/SWE-bench_Lite
--predictions_path ... --max_workers 1 --run_id ... --cache_level env --clean False --namespace none`.

## Environment notes (this machine)
* Docker Hub returned **429 Too Many Requests** (shared egress IP), so prebuilt
  `swebench/sweb.eval.*` images cannot be pulled; images are **built locally** (`--namespace none`).
* Build containers do not trust the sandbox's TLS-intercepting proxy, so `wget https://repo.anaconda.com`
  failed. Workaround (one-off, already done): `/etc/docker/daemon.json` with
  `{"registry-mirrors":["https://mirror.gcr.io"]}`, and a local `ubuntu:22.04` image rebuilt from
  `mirror.gcr.io/library/ubuntu:22.04` with `/root/.ccr/ca-bundle.crt` installed
  (`update-ca-certificates`) and `SSL_CERT_FILE/REQUESTS_CA_BUNDLE/PIP_CERT` set. The harness base
  image is `FROM ubuntu:22.04`, so it inherits this. Not needed on a normal network.

## Validation of the harness with GOLD patches
`results/swe/gold/preds.jsonl`, reports in `results/swe/reports/gold_*.json`:
* `pytest-dev__pytest-5221`: **resolved**.
* `mwaskom__seaborn-3407`: **resolved**.
* `psf__requests-2674`: **not resolved** with the gold patch (6 failures in `test_requests.py`,
  e.g. `AttributeError: 'ConnectionError' object has no attribute 'message'`, network-dependent
  tests). This is an environment/Python-version issue of that instance, not of the pipeline; it is
  in the subset because selection was done before running the harness. Treat it as unresolvable
  (it caps the achievable score at 19/20) or swap it out.

## Measured cost (4 CPU cores shared with another benchmark; 1.5B Q4 model, 2 threads)
* Inference, `single`: 68-145 s/instance wall (1-5 calls, 2.3k-9.5k tokens; ~60-100 s of that is the
  first call's prompt processing of ~2k tokens). `multi` on one instance: 265 s (5 calls).
  Expect roughly 2-3x faster with all 4 cores free. Localisation (BM25) < 5 s; clone of a shallow
  commit ~5-20 s.
* Harness eval, `--max_workers 1`: first instance of a new environment 200-300 s (builds env image
  with conda + pip installs, then instance image + tests); further instances reusing that env image
  ~100-150 s (instance image build + test run; `psf__requests` ~100 s of tests).
* Disk: base image 2.2 GB (once); **each distinct env image 4.0-4.7 GB** (3 built so far:
  4.02, 4.04, 4.66 GB); instance images are removed per run (`--cache_level env`). A full 20-instance
  run touches many envs (one per repo version), so `scripts/run_swe.sh` evaluates repo by repo and
  deletes `sweb.env.*` images afterwards. Roughly 35 GB free is enough with that loop.
* Repo clones: ~10-30 MB each.

## Smoke test
`single`, Qwen2.5-Coder-1.5B, threads=2, instance `mwaskom__seaborn-3407`: applied=True,
compiled=True after 1 call (2316 tokens, 68 s); harness evaluation (151 s): **unresolved**
(patch is a plausible but wrong guard in `PairGrid`). `psf__requests-2674` did not produce an
applying edit within the 8000-token budget (5 calls). `multi` on `pylint-dev__pylint-7993`
ran end to end (planner/coder/tester/coder/tester) but the SEARCH text never matched, so the
patch was empty. Expect low absolute resolve rates (a few percent at best) from 1.5B/3B models.

## Function-level edit format (`--edit-format function`)
Motivation: with 1.5B/3B models the dominant failure is "SEARCH text not found" (the model cannot
copy source lines verbatim). The `function` format never asks for verbatim copying of the old code.
* Select with `python -m mascg.swe run --system single --edit-format function ...`
  (default `searchreplace` is unchanged). Output goes to `results/swe/<model>/<system>_func/`
  (`preds.jsonl`, `log.jsonl`); `model_name_or_path` is `<model>-<system>_func`.
* Context: same BM25 localisation, but each function/method chunk is headed
  `### FILE: src/_pytest/foo.py  FUNCTION: Class.method  (lines 120-158)` (qualified name via `ast`,
  decorators included in the range) followed by its full source.
* Answer format (one or more blocks):
  ```
  <<<<<<< FUNCTION path/to/file.py::Class.method
  <complete new source of the function incl. decorators and def line>
  >>>>>>> END
  ```
* Applier (`apply_function_edits`): parses the file with `ast`, finds the node by qualified name
  (nested `Class.method` ok; a bare unique method name is also accepted), replaces lines
  first-decorator..`end_lineno` with the dedented model text re-indented to the original def indent.
  Rejected (and fed back to the Coder/Tester) if the name is unknown (error lists the valid names
  from the context), the file does not `py_compile`, or the diff is empty. A new function can be
  added with `path::NEW_FUNCTION_AFTER::ExistingName`. Parsing tolerates code fences, a missing
  `END`, `./`/`a/`/`b/` path prefixes and a wrong directory when the basename is unique.
* The Planner is asked to name `path::QualifiedName`; Budget, systems, round limits and
  Planner/Tester roles are unchanged.
* Unit tests: `python -m pytest -q tests/test_swe_function_edit.py`.
