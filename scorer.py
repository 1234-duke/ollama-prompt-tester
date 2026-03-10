import csv
import glob
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

model = SentenceTransformer('all-MiniLM-L6-v2')

# Load latest results file
files = glob.glob("results/results_*.csv")
latest = max(files)
print(f"Loading: {latest}")

with open(latest, newline="") as f:
    rows = list(csv.DictReader(f))

# For each topic+prompt, use llama3.2 as the gold standard
scored = []
for row in rows:
    # Find gold standard (llama3.2 response for same prompt)
    gold = next((r["response_text"] for r in rows 
                 if r["prompt"] == row["prompt"] 
                 and r["model"] == "llama3.2"), None)
    
    if gold:
        emb1 = model.encode([gold])
        emb2 = model.encode([row["response_text"]])
        score = cosine_similarity(emb1, emb2)[0][0]
        row["similarity_score"] = round(float(score), 4)
    else:
        row["similarity_score"] = 1.0

    scored.append(row)

# Save new CSV with similarity scores
output = latest.replace("results_", "scored_")
keys = scored[0].keys()
with open(output, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=keys)
    writer.writeheader()
    writer.writerows(scored)

print(f"Done! Saved to {output}")

# Print a quick summary
print("\n--- Similarity Summary ---")
for m in ["llama3.2", "mistral", "phi3"]:
    scores = [float(r["similarity_score"]) for r in scored if r["model"] == m]
    avg = round(np.mean(scores), 4)
    print(f"{m}: avg similarity = {avg}")