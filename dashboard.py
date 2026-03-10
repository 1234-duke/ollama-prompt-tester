import pandas as pd
import matplotlib.pyplot as plt
import glob

# Load latest scored file
files = glob.glob("results/scored_*.csv")
latest = max(files)
print(f"Loading: {latest}")
df = pd.read_csv(latest)

# Convert types
df["response_time"] = df["response_time"].astype(float)
df["output_length"] = df["output_length"].astype(int)
df["similarity_score"] = df["similarity_score"].astype(float)

# Average metrics per model
summary = df.groupby("model").agg({
    "response_time": "mean",
    "output_length": "mean",
    "similarity_score": "mean"
}).round(3)

MODELS = ["llama3.2", "mistral", "phi3"]
COLORS = ["#4e79a7", "#f28e2b", "#59a14f"]

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle("Prompt Engineering Playground — Model Comparison", 
             fontsize=14, fontweight="bold")

# Chart 1 — Response Time
axes[0].bar(MODELS, [summary.loc[m, "response_time"] for m in MODELS], color=COLORS)
axes[0].set_title("Avg Response Time (seconds)")
axes[0].set_ylabel("Seconds")

# Chart 2 — Output Length
axes[1].bar(MODELS, [summary.loc[m, "output_length"] for m in MODELS], color=COLORS)
axes[1].set_title("Avg Output Length (words)")
axes[1].set_ylabel("Words")

# Chart 3 — Similarity Score
axes[2].bar(MODELS, [summary.loc[m, "similarity_score"] for m in MODELS], color=COLORS)
axes[2].set_title("Avg Similarity Score")
axes[2].set_ylabel("Score (0-1)")
axes[2].set_ylim(0, 1)

plt.tight_layout()
plt.savefig("results/dashboard.png", dpi=150)
plt.show()
print("Dashboard saved to results/dashboard.png")