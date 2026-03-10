# 🧪 ollama-prompt-tester

> Test how prompt changes affect output quality across Llama, Mistral and Phi3 — fully local, no API keys

---

## 📌 What This Project Does

- Runs 3 local AI models on identical prompt variations
- Measures response time, output length, and semantic similarity per model
- Produces a visual comparison dashboard with 3 charts
- Documents real tradeoffs to guide model and prompt selection

---

## 🤖 Models Tested

| Model | Size | Parameters |
|-------|------|------------|
| Llama 3.2 | 2.0 GB | 3B |
| Mistral | 4.1 GB | 7B |
| Phi3 Mini | 2.3 GB | 3.8B |

---

## 📊 Results

| Model | Avg Response Time | Avg Output Length | Similarity Score |
|-------|------------------|-------------------|-----------------|
| llama3.2 | ~52s | ~365 words | 1.0 (baseline) |
| mistral | ~64s | ~220 words | 0.8064 |
| phi3 | ~69s | ~335 words | 0.8319 |

**Key findings:**
- **Llama3.2** is the fastest and most verbose
- **Mistral** gives the most concise responses
- **Phi3** punches above its weight — closest to Llama's quality at a smaller size

---

## 🛠️ Tech Stack

- [Ollama](https://ollama.com) — local LLM runner
- Python — runner, scorer, and dashboard scripts
- `sentence-transformers` — semantic similarity scoring
- `matplotlib` + `pandas` — visualization

---

## 🚀 How to Run

### 1. Install Ollama and pull models
```bash
ollama pull llama3.2
ollama pull mistral
ollama pull phi3
```

### 2. Install Python dependencies
```bash
pip install requests sentence-transformers matplotlib pandas
```

### 3. Run all prompt/model combinations
```bash
python runner.py
```

### 4. Score semantic similarity
```bash
python scorer.py
```

### 5. Generate the dashboard
```bash
python dashboard.py
```

---

## 📁 Project Structure

```
ollama-prompt-tester/
├── runner.py        # Queries all models with all prompts
├── scorer.py        # Adds semantic similarity scores
├── dashboard.py     # Generates visual comparison charts
├── prompts.json     # Test prompts organized by topic
├── results/         # Output CSVs and dashboard PNG
└── .gitignore
```

---

## 💡 Example Prompts

```
Explain recursion
Explain recursion like I'm 5
Explain recursion with an example
Explain recursion step by step
```

---

## ⚙️ Requirements

- ~10 GB free disk space
- 8 GB RAM minimum (16 GB recommended)
- Ollama running in the background
