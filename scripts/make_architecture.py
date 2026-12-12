"""Draw the architecture figure (paper/figures/architecture.pdf)."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

out = os.path.join(os.path.dirname(__file__), "..", "paper", "figures")
os.makedirs(out, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.size": 9})
fig, ax = plt.subplots(figsize=(7.0, 3.0))
ax.set_xlim(0, 10); ax.set_ylim(0, 7.3); ax.axis("off")

def box(x, y, w, h, text, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.2",
                                fc=fc, ec="#333", lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center")

def arrow(a, b, text="", style="-|>", rad=0.0, dy=0.18):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=8, lw=0.8,
                                 color="#333", connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + dy, text, ha="center", fontsize=8,
                style="italic")

box(0.1, 5.7, 1.6, 0.9, "Task", "#eeeeee")
box(2.6, 5.7, 2.6, 0.9, "Cheap attempt\n(single Coder)", "#dce6f2")
box(7.6, 5.7, 2.2, 0.9, "Answer", "#e2f0d9")
box(0.1, 3.2, 2.2, 1.1, "Retriever\n(FAISS memory)", "#fff2cc")
box(2.9, 3.2, 1.9, 1.1, "Planner", "#fbe5d6")
box(5.4, 3.2, 1.7, 1.1, "Coder", "#e2f0d9")
box(7.7, 3.2, 2.1, 1.1, "Tester\n(run + diagnose)", "#f4cccc")
box(1.4, 0.2, 7.2, 1.0, "Shared token budget  B  (prompt + completion tokens of every call)",
    "#f2f2f2")
arrow((1.7, 6.15), (2.6, 6.15))
arrow((5.2, 6.15), (7.6, 6.15), "visible tests pass")
arrow((3.9, 5.7), (1.2, 4.3), "fail: escalate", rad=0.15, dy=0.1)
arrow((2.3, 3.75), (2.9, 3.75))
arrow((4.8, 3.75), (5.4, 3.75))
arrow((7.1, 3.95), (7.7, 3.95), "fail", dy=0.12)
arrow((7.7, 3.45), (7.1, 3.45), "diagnosis", dy=-0.42)
arrow((6.25, 4.3), (8.3, 5.7), "pass", rad=-0.2, dy=0.0)
arrow((6.25, 3.2), (1.2, 3.2), "", rad=-0.3)
ax.text(3.9, 1.95, "solved tasks written back (experience)", ha="center", fontsize=8,
        style="italic")
fig.tight_layout(pad=0.1)
fig.savefig(os.path.join(out, "architecture.pdf"))
fig.savefig(os.path.join(out, "architecture.png"), dpi=220)
