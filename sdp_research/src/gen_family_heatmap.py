"""Generate a family-aggregated performance heatmap (6 rows × 5 columns).

Replaces the 64-row per-project heatmap with a compact summary suitable
for single-column conference figures.
"""
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path

# Paths
ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results" / "tables"
PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "results" / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

# Load data
wp = pd.read_csv(RESULTS / "wp_results_summary.csv")
inv = pd.read_csv(PROCESSED / "data_inventory.csv")

# Normalise family names from inventory
family_map = dict(zip(inv["dataset_name"], inv["source"]))

# Simplify family labels
FAMILY_SHORT = {
    "Jureczko (TeraPromise CK)": "Jureczko",
    "AEEEM (D'Ambros et al.)": "AEEEM",
    "NASA (PROMISE)": "NASA",
    "MJ12A (Madeyski-Jureczko, 2015)": "MJ12A",
    "BugHunter (Ferenc, SQJ 2020)": "BugHunter",
    "Liu GHPR (JIT, ISSTA 2021)": "JIT",
}

# Filter to ALL feature group, exclude TabPFN (size-gated)
df = wp[(wp["feature_group"] == "ALL") & (wp["model"] != "TabPFN")].copy()

# Map dataset → family
df["family"] = df["dataset"].map(family_map)
# Apply short names
df["family"] = df["family"].map(lambda x: FAMILY_SHORT.get(x, x))

# Drop any unmapped
df = df.dropna(subset=["family"])

# Aggregate: mean AUC-PR per family × model
agg = df.groupby(["family", "model"])["auc_pr_mean"].mean().reset_index()
pivot = agg.pivot_table(index="family", columns="model", values="auc_pr_mean")

# Order families by the paper's convention
family_order = ["Jureczko", "AEEEM", "NASA", "MJ12A", "BugHunter", "JIT"]
family_order = [f for f in family_order if f in pivot.index]
pivot = pivot.loc[family_order]

# Order models by mean rank
model_order = pivot.mean().sort_values(ascending=False).index.tolist()
pivot = pivot[model_order]

print("Family-aggregated AUC-PR (ALL features):")
print(pivot.round(3).to_string())
print(f"\nShape: {pivot.shape[0]} families × {pivot.shape[1]} models")

# Plot
fig, ax = plt.subplots(figsize=(5.5, 3.2))
sns.heatmap(
    pivot,
    annot=True,
    fmt=".3f",
    cmap="RdYlGn",
    ax=ax,
    linewidths=0.8,
    vmin=0.3,
    vmax=0.8,
    cbar_kws={"label": "Mean AUC-PR", "shrink": 0.8},
    annot_kws={"size": 9},
)
ax.set_ylabel("")
ax.set_xlabel("")
ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=9)
ax.set_xticklabels(ax.get_xticklabels(), fontsize=9)

plt.tight_layout()

fname = "heatmap_performance_family_ALL_auc_pr"
plt.savefig(FIGURES / f"{fname}.pdf", bbox_inches="tight")
plt.savefig(FIGURES / f"{fname}.png", dpi=200, bbox_inches="tight")
plt.close()
print(f"\nSaved: {FIGURES / fname}.pdf")
