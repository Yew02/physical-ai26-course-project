"""Figures for the report: training loss (from W&B history saved in figures/train_history.json) and
success rate by start condition. Numbers come from outputs/eval and outputs/analysis (see report text)."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

F = Path(__file__).resolve().parents[1] / "figures"
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
BLUE, ORANGE = "#257de0", "#f47230"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})

# 1. training loss
h = json.loads((F / "train_history.json").read_text())
fig, ax = plt.subplots(figsize=(5.2, 2.6))
for name, color, label in [("cutlery_arrangement_act_v1_s1000_20261204-1301", ORANGE, "ACT on v1 (50k steps)"),
                               ("cutlery_arrangement_act_v2_s1000_20261213-2022", BLUE, "ACT on v2 (100k steps)")]:
    pts = sorted((s, l) for s, l in h[name]["loss"] if s is not None and l is not None)
    xs, ys = [s / 1000 for s, _ in pts], [l for _, l in pts]
    ax.plot(xs, ys, color=color, lw=1.6, label=label)
ax.legend(loc="upper right", fontsize=8, frameon=False)
ax.set_yscale("log"); ax.set_xlabel("training step (thousands)"); ax.set_ylabel("training loss (log)")
ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig(F / "train_loss.pdf"); fig.savefig(F / "train_loss.png", dpi=110); plt.close(fig)

# Diffusion predicts noise, so its loss needs its own axis.
pts = h["cutlery_diffusion_v2_381eps_20261217_222437"]["loss"]
xs, ys = zip(*[(step / 1000, loss) for step, loss in pts])
fig, ax = plt.subplots(figsize=(5.2, 2.6))
ax.plot(xs, ys, color=ORANGE, lw=1.6, label="Diffusion Policy on v2 (100k steps)")
ax.set_yscale("log")
ax.set_xlabel("training step (thousands)")
ax.set_ylabel("noise-prediction MSE (log)")
ax.grid(True, color=GRID, lw=0.6)
ax.set_axisbelow(True)
ax.legend(loc="upper right", fontsize=8, frameon=False)
fig.tight_layout()
fig.savefig(F / "diffusion_loss.pdf")
fig.savefig(F / "diffusion_loss.png", dpi=150)
plt.close(fig)

# 2. generalization test: success rate per group (outputs/eval/<run>/<label>/gen/rollout.jsonl).
# Add a policy by adding its (successes, runs) per group; colours follow the policy, in this fixed order.
GROUPS = ["Control: official eval", "G1 near (0.5-4 cm beyond)", "G2 far (4-8 cm beyond)",
          "G3 lighting beyond", "G4 knife/fork swapped"]
POLICIES = {  # name -> colour, results per group (None = not run yet)
    "ACT v2": (BLUE, [(49, 50), (25, 30), (7, 30), (10, 10), (0, 10)]),
    "Diffusion v2": (ORANGE, [(18, 50), (2, 30), (4, 30), (2, 10), (0, 10)]),
}
shown = [(n, c, r) for n, (c, r) in POLICIES.items() if r is not None]
fig, ax = plt.subplots(figsize=(5.4, 0.45 * len(GROUPS) * max(1, len(shown)) + 0.8))
h = 0.7 / len(shown)
for k, (name, color, res) in enumerate(shown):
    for g, (s_, n) in enumerate(res):
        y = len(GROUPS) - 1 - g + (len(shown) - 1 - 2 * k) * h / 2
        ax.barh(y, s_ / n * 100, height=h * 0.9, color=color, label=name if g == 0 else None)
        ax.text(s_ / n * 100 + 1.5, y, f"{s_}/{n}", va="center", fontsize=8, color=INK)
ax.set_yticks(range(len(GROUPS))[::-1], GROUPS); ax.set_xlim(0, 112); ax.set_xlabel("success rate (%)")
ax.grid(True, axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
if len(shown) > 1:
    ax.legend(frameon=False, fontsize=8, loc="lower right")
fig.tight_layout(); fig.savefig(F / "generalization.pdf"); fig.savefig(F / "generalization.png", dpi=110); plt.close(fig)
print("ok")
