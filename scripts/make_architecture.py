"""Architecture figure (layered style): python scripts/make_architecture.py -> paper/figures/architecture.{pdf,png}"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

W, H = 21.6, 13.4
fig, ax = plt.subplots(figsize=(W / 1.6, H / 1.6))
ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
GREY = "#e6e6e6"
COLX = [0.3, 5.6, 10.9, 16.2]; CW = 5.0; BW = 4.2
ROWY = [7.45, 5.0, 2.55]; BH = 1.9

def col(i, title):
    ax.add_patch(FancyBboxPatch((COLX[i], 2.05), CW, 9.0, boxstyle="round,pad=0,rounding_size=0.35",
                                fill=False, ls=(0, (4, 3)), lw=1.6))
    ax.text(COLX[i] + CW / 2, 10.2, title, ha="center", va="center", fontsize=12.5, fontweight="bold",
            linespacing=1.5)

def box(i, r, title, body, grey=False):
    x, y = COLX[i] + (CW - BW) / 2, ROWY[r]
    ax.add_patch(FancyBboxPatch((x, y), BW, BH - 0.0, boxstyle="round,pad=0,rounding_size=0.18",
                                fc=GREY if grey else "white", ec="black", lw=1.8))
    ax.text(x + BW / 2, y + BH - 0.42, title, ha="center", va="center", fontsize=11, fontweight="bold")
    ax.text(x + BW / 2, y + 0.72, body, ha="center", va="center", fontsize=9.6, linespacing=1.45)
    return x, y

def arrow(p, q, ls="-", label=None, lxy=None, **kw):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=14, lw=1.6, ls=ls,
                                 color="black", shrinkA=0, shrinkB=0, **kw))
    if label:
        ax.text(*lxy, label, fontsize=9, style="italic", ha="center", va="center")

col(0, "Layer 1\nInputs"); col(1, "Layer 2\nRouting and context")
col(2, "Layer 3\nAgent team (LangGraph)"); col(3, "Layer 4\nEvaluation and outputs")

box(0, 0, "Task", "HumanEval / MBPP prompt\n+ visible tests")
box(0, 1, "Repository issue", "SWE-bench Lite issue\n+ repository snapshot")
box(0, 2, "Seed memory", "170 solved problems\n(all-MiniLM-L6-v2)")
box(1, 0, "Cost-aware router", "cheap single-Coder attempt;\nescalate on visible-test fail", grey=True)
box(1, 1, "Code localisation", "BM25: files, then\nfunction chunks")
box(1, 2, "Retriever", "FAISS shared memory,\ntop-k examples (k = 2)", grey=True)
box(2, 0, "Planner", "step-by-step plan\n(no code)")
box(2, 1, "Coder", "program or function-level\nedit, from the plan")
box(2, 2, "Tester", "run visible tests;\ndiagnosis back to Coder", grey=True)
box(3, 0, "Metrics and report", "pass@1, resolved rate,\ntokens, cost per task")
box(3, 1, "Evaluation", "hidden tests; official\nSWE-bench harness")
box(3, 2, "Answer / patch", "final program\nor git diff")

L, R = lambda i: COLX[i] + (CW - BW) / 2, lambda i: COLX[i] + (CW + BW) / 2
mid = lambda r: ROWY[r] + BH / 2
for r in range(3):                      # Layer 1 -> Layer 2
    arrow((R(0), mid(r)), (L(1), mid(r)))
arrow((R(1), mid(0)), (L(2), mid(0)), label="fail", lxy=((R(1) + L(2)) / 2, mid(0) + 0.3))
arrow((R(1), mid(1)), (L(2), mid(1)))
arrow((R(1), ROWY[2] + BH - 0.2), (L(2), ROWY[0] + 0.2))   # retrieved examples -> Planner
cx = COLX[2] + CW / 2
arrow((cx, ROWY[0]), (cx, ROWY[1] + BH)); arrow((cx, ROWY[1]), (cx, ROWY[2] + BH))
arrow((R(2), mid(2)), (L(3), mid(2)), label="pass", lxy=((R(2) + L(3)) / 2, mid(2) + 0.3))
cx4 = COLX[3] + CW / 2
arrow((cx4, ROWY[2] + BH), (cx4, ROWY[1])); arrow((cx4, ROWY[1] + BH), (cx4, ROWY[0]))

# dashed feedback loops
xa, xb = COLX[1] + CW / 2, COLX[3] + CW / 2
ax.plot([xa, xa, xb, xb], [11.05, 11.75, 11.75, 11.05], ls=(0, (4, 3)), lw=1.8, color="black")
ax.annotate("", xy=(xb, 11.05), xytext=(xb, 11.4), arrowprops=dict(arrowstyle="-|>", lw=1.6, ls="--"))
ax.text((xa + xb) / 2, 12.15, "cheap attempt passes its visible tests: answer returned without the team",
        ha="center", fontsize=10.5, style="italic")
ya = 2.05
ax.plot([xb, xb, xa, xa], [ya, 1.3, 1.3, ya - 0.3], ls=(0, (4, 3)), lw=1.8, color="black")
ax.annotate("", xy=(xa, ya), xytext=(xa, ya - 0.4), arrowprops=dict(arrowstyle="-|>", lw=1.6))
ax.text((xa + xb) / 2, 0.95, "solved tasks written back to the shared memory (online experience)",
        ha="center", fontsize=10.5, style="italic")
ax.text(W / 2, 0.3, "Shared token budget B per task: prompt + completion tokens of every call, "
        "checked at the start of each call", ha="center", fontsize=10.5, fontweight="bold")
fig.tight_layout(pad=0.2)
for ext in ("pdf", "png"):
    fig.savefig(f"paper/figures/architecture.{ext}", dpi=200)
