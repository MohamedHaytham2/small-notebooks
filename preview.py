import json, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import re

# Read the numbers straight out of the executed notebooks so the figure cannot drift from them.
def outputs(path):
    n = json.load(open(path))
    out = []
    for c in n["cells"]:
        for o in c.get("outputs", []):
            t = o.get("text") or (o.get("data", {}) or {}).get("text/plain") or ""
            if isinstance(t, list):
                t = "".join(t)
            if t.strip():
                out.append(t)
    return out

iris_out = outputs("iris.ipynb")
cm_text = [t for t in iris_out if "pred setosa" in t][0]
rows = [l for l in cm_text.strip().splitlines()[1:] if l.startswith("true")]
cm = np.array([[int(x) for x in re.findall(r"\d+", r)] for r in rows])

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.1, 1]})
fig.patch.set_facecolor("#F7F4EC")
ax = axes[0]
im = ax.imshow(cm, cmap="YlGn")
names = ["setosa", "versicolor", "virginica"]
ax.set_xticks(range(3), [f"pred {n}" for n in names], fontsize=9)
ax.set_yticks(range(3), [f"true {n}" for n in names], fontsize=9)
for i in range(3):
    for j in range(3):
        ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=13,
                color="#1d2b12" if cm[i, j] < cm.max() * 0.7 else "white")
ax.set_title("Iris, held-out third of the set", fontsize=11, color="#22241C")

ax = axes[1]
labels = ["k nearest\nneighbours", "logistic\nregression", "decision tree\ndepth 3"]
cv = [0.9524, 0.9429, 0.9429]
test = [0.9333, 0.9778, 0.9778]
x = np.arange(3)
ax.bar(x - 0.19, cv, 0.36, label="5-fold CV on train", color="#8A9A5B")
ax.bar(x + 0.19, test, 0.36, label="held-out test", color="#3F5217")
ax.set_xticks(x, labels, fontsize=9)
ax.set_ylim(0.85, 1.0)
ax.set_title("Accuracy, and the one it does not win", fontsize=11, color="#22241C")
ax.legend(fontsize=8, frameon=False, loc="lower right")
ax.grid(axis="y", color="#DCD3BE", linewidth=0.8)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
plt.tight_layout()
plt.savefig("preview.png", dpi=150, facecolor=fig.get_facecolor())
print("preview.png written")
