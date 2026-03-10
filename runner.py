import requests
import json
import time
import csv
from datetime import datetime

MODELS = ["llama3.2", "mistral", "phi3"]
OLLAMA_URL = "http://localhost:11434/api/generate"

def query_model(model, prompt):
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False
    }
    start = time.time()
    response = requests.post(OLLAMA_URL, json=payload)
    elapsed = round(time.time() - start, 2)

    data = response.json()
    text = data.get("response", "")

    return {
        "response_text": text,
        "response_time": elapsed,
        "output_length": len(text.split())
    }

def run_all():
    with open("prompts.json") as f:
        topics = json.load(f)

    results = []

    for topic, prompts in topics.items():
        for prompt in prompts:
            for model in MODELS:
                print(f"Running: [{model}] {prompt[:40]}...")
                result = query_model(model, prompt)
                results.append({
                    "topic": topic,
                    "prompt": prompt,
                    "model": model,
                    **result
                })

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"results/results_{timestamp}.csv"
    keys = results[0].keys()
    with open(filename, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(results)

    print(f"\nDone! Results saved to {filename}")

if __name__ == "__main__":
    run_all()