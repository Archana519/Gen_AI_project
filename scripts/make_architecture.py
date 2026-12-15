"""Architecture figure: (a) system block diagram, (b) per-task pipeline.
python scripts/make_architecture.py -> paper/figures/architecture.{pdf,png}"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 9})
fig = plt.figure(figsize=(11.5, 5.6))
A = fig.add_axes([0.0, 0.0, 0.62, 1.0]); B = fig.add_axes([0.63, 0.0, 0.37, 1.0])
for ax, w in ((A, 12.4), (B, 7.4)):
    ax.set_xlim(0, w); ax.set_ylim(0, 11.2); ax.axis("off")


def box(ax, x, y, w, h, text, ls="-", lw=1.1, fs=9, rnd=0.12, fc="white"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={rnd}",
                                fc=fc, ec="black", lw=lw, ls=ls))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, linespacing=1.35)


def arr(ax, p, q, ls="-", both=False, label=None, lxy=None, ha="center", rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="<|-|>" if both else "-|>", mutation_scale=10,
                                 lw=1.0, ls=ls, color="black", shrinkA=0, shrinkB=0,
                                 connectionstyle=f"arc3,rad={rad}"))
    if label:
        ax.text(*lxy, label, fontsize=8, ha=ha, va="center", linespacing=1.25)


# ---------------------------------------------------------------- (a)
A.text(0.15, 10.95, "(a)", fontsize=11)
A.add_patch(FancyBboxPatch((0.3, 0.3), 11.9, 10.2, boxstyle="round,pad=0,rounding_size=0.15",
                           fill=False, ls=(0, (4, 3)), lw=1.0))
A.text(0.55, 10.15, "Implemented system: LangGraph agents, local CPU inference", style="italic", fontsize=9.5)

box(A, 0.7, 7.9, 2.9, 1.6, "Task input\nHumanEval / MBPP\n(+ visible tests),\nSWE-bench issue")
box(A, 4.6, 7.9, 3.2, 1.6, "Cost-aware router\ncheap single-Coder\nattempt", lw=1.6, fc="#eeeeee")
box(A, 8.9, 7.9, 2.9, 1.6, "Answer / patch\n(program or\ngit diff)")
box(A, 0.7, 4.75, 2.9, 1.9, "Retriever\nFAISS memory,\nall-MiniLM-L6-v2,\ntop-k (k = 2)", fc="#eeeeee")
box(A, 4.6, 5.25, 3.2, 1.3, "Planner\nplan, no code")
box(A, 4.6, 3.1, 3.2, 1.3, "Coder\nprogram or function edit")
box(A, 8.9, 3.1, 2.9, 1.3, "Tester\nruns visible tests,\nwrites diagnosis", fc="#eeeeee")
box(A, 0.7, 0.75, 2.9, 1.4, "Shared token\nbudget B\n(soft limit)", ls=(0, (1, 1.5)))
box(A, 4.6, 0.75, 3.2, 1.4, "LLM backend\nQwen2.5-Coder 1.5B / 3B,\n4-bit GGUF, llama.cpp,\nCPU, greedy decoding")
# legend
A.plot([8.9, 11.8, 11.8, 8.9, 8.9], [0.75, 0.75, 2.15, 2.15, 0.75], lw=0.8, color="black")
for i, (ls, t) in enumerate((("-", "data"), ((0, (5, 3)), "control"), ((0, (1, 1.5)), "token accounting"))):
    y = 1.85 - i * 0.42
    A.plot([9.1, 9.9], [y, y], ls=ls, color="black", lw=1.1); A.text(10.05, y, t, va="center", fontsize=8)

arr(A, (3.6, 8.7), (4.6, 8.7))
arr(A, (7.8, 8.7), (8.9, 8.7), label="pass", lxy=(8.35, 8.95))
arr(A, (6.2, 7.9), (6.2, 6.55), ls=(0, (5, 3)), label="fail: escalate", lxy=(6.3, 7.2), ha="left")
arr(A, (3.6, 5.9), (4.6, 5.9), label="examples", lxy=(4.1, 6.15))
arr(A, (6.2, 5.25), (6.2, 4.4), label="plan", lxy=(6.3, 4.82), ha="left")
arr(A, (7.8, 3.95), (8.9, 3.95), label="program", lxy=(8.35, 4.2))
arr(A, (8.9, 3.4), (7.8, 3.4), label="diagnosis", lxy=(8.35, 3.15))
arr(A, (10.35, 4.4), (10.35, 7.9), label="pass", lxy=(10.45, 6.9), ha="left")
arr(A, (2.15, 3.75), (2.15, 4.75), label="solved tasks\nwritten back", lxy=(0.8, 4.25), ha="left")
A.plot([4.6, 2.15, 2.15], [3.75, 3.75, 3.76], lw=1.0, color="black")
for x in (2.15, 6.2):                      # agents <-> backend
    pass
arr(A, (6.2, 3.1), (6.2, 2.15), both=True, label="all agent calls", lxy=(6.3, 2.62), ha="left")
A.plot([3.6, 4.6], [1.45, 1.45], ls=(0, (1, 1.5)), lw=1.1, color="black")
A.text(4.1, 1.75, "tokens\nper call", fontsize=7.5, ha="center", va="center")

# ---------------------------------------------------------------- (b)
B.text(0.1, 10.95, "(b)", fontsize=11)
steps = ["1  Cheap attempt (single Coder)", "2  Run visible tests", "3  Escalate if a test fails",
         "4  Retrieve k examples (FAISS)", "5  Plan (Planner)", "6  Code (Coder)",
         "7  Test and diagnose (Tester)", "8  Write solved task to memory", "9  Hidden-test / harness evaluation"]
x0, w, h, top, gap = 1.6, 5.2, 0.72, 10.2, 1.0
ys = [top - i * gap for i in range(len(steps))]
for y, s in zip(ys, steps):
    box(B, x0, y, w, h, s, fs=8.8)
for a, b in zip(ys, ys[1:]):
    arr(B, (x0 + w / 2, a), (x0 + w / 2, b + h))
# pass shortcut 2 -> 9 on the right, repair loop 7 -> 6 on the left
xr = x0 + w + 0.3
B.plot([x0 + w, xr, xr], [ys[1] + h / 2, ys[1] + h / 2, ys[8] + h / 2], lw=1.0, color="black")
arr(B, (xr, ys[8] + h / 2), (x0 + w, ys[8] + h / 2))
B.text(xr + 0.1, (ys[1] + ys[8]) / 2 + 0.4, "pass: skip\nthe team", rotation=90, fontsize=8, va="center")
xl = x0 - 0.45
B.plot([x0, xl, xl], [ys[6] + h / 2, ys[6] + h / 2, ys[5] + h / 2], lw=1.0, color="black")
arr(B, (xl, ys[5] + h / 2), (x0, ys[5] + h / 2))
B.text(xl - 0.12, ys[5] + 0.1, "repair\nwhile\nbudget\nremains", fontsize=7.5, ha="right", va="center")
box(B, 0.9, 0.12, 6.2, 1.0, "Stop rules, checked before each call:\nvisible tests pass, or budget B spent\n"
    "(B = 4000 tokens; 8000 for SWE-bench)", ls=(0, (4, 3)), fs=8.2)
arr(B, (x0 + w / 2, ys[8]), (x0 + w / 2, 1.12))

fig.savefig("paper/figures/architecture.pdf", bbox_inches="tight")
fig.savefig("paper/figures/architecture.png", dpi=220, bbox_inches="tight")
