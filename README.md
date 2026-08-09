# Story AI System

A three-part AI system built on the [FareedKhan/1k_stories_100_genre](https://huggingface.co/datasets/FareedKhan/1k_stories_100_genre) dataset (1,000 short stories, 99 genres):

1. **Task 1** — A chatbot that answers questions about any story (by ID, title, genre, or open-ended question)
2. **Task 2** — A genre classifier built on top of the same model, without affecting the chatbot
3. **Task 3** — Both quantized and benchmarked to run efficiently on CPU

Full write-up with reasoning, trade-offs, and results: see [`Story_AI_System_Documentation.md`](./Story_AI_System_Documentation.md)

---

## What's in this repo

```
story-ai-system/
├── Task1/                  # Retrieval chatbot
│   ├── loading_data.py     # Explore the dataset
│   ├── build_index.py      # Build the search index
│   ├── router.py           # Exact-match query routing
│   ├── chat.py             # Main chatbot (router + retrieval + LLM)
│   ├── evaluate_qa.py      # Runs example queries, records latency/memory
│   ├── verify_no_forgetting.py   # Proves Task 2 didn't break Task 1
│   └── make_chart.py       # Generates the latency chart
│
├── Task2/                  # Genre classifier
│   ├── extract_features.py       # LLM reads every story → feature vectors
│   ├── train_classifier.py       # Trains + evaluates the classifier
│   ├── compare_classifiers.py    # Tests alternative classifiers
│   └── classify_via_reasoning.py # Alternative two-stage approach (tested, not used)
│
├── Task3/                  # CPU deployment
│   ├── quantize_embedder.py      # Shrinks the embedder for CPU
│   └── benchmark_embedder.py     # Measures speed/size/quality trade-off
│
└── requirements.txt
```

**Note:** model files, the search index, and extracted features are **not** included in this repo (they're large binary files — a 2.3GB model, etc.). Instructions to regenerate them are below.

---

## Setup

```bash
python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

Log in to Hugging Face (needed to download the model and dataset):
```bash
hf auth login
```

---

## Download the model

```bash
cd Task1
hf download bartowski/microsoft_Phi-4-mini-instruct-GGUF --include "microsoft_Phi-4-mini-instruct-Q4_K_M.gguf" --local-dir ./models
```

---

## Run Task 1 — the chatbot

Build the search index first (only needs to be done once):
```bash
cd Task1
python build_index.py
```

Then chat:
```bash
python chat.py
```
Ask it things like:
- `What is the story with ID <a real id> about?`
- `Tell me about stories in the Science Fiction genre`
- `Find me a story about adventure and friendship`

To reproduce the example results and latency chart:
```bash
python evaluate_qa.py
python make_chart.py
```

---

## Run Task 2 — the genre classifier

Extract features first — **this step takes several hours on CPU**, since the LLM reads all 1,000 stories:
```bash
cd Task2
python extract_features.py
```

Then train and evaluate the classifier (this part is fast — seconds):
```bash
python train_classifier.py
```

This produces the confusion matrix, classification report, and the trained classifier, all in `Task2/results/`.

To verify Task 1 wasn't affected by any of this:
```bash
cd ../Task1
python verify_no_forgetting.py
```

---

## Run Task 3 — CPU quantization

The LLM is already used in its quantized (Q4_K_M) form throughout Task 1 and 2. To quantize and benchmark the embedder as well:
```bash
cd Task3
python quantize_embedder.py
python benchmark_embedder.py
```

---

## Results summary

| | Result |
|---|---|
| Task 1 | Working chatbot, handles ID/title/genre/semantic queries, grounded answers, no hallucination on invalid input |
| Task 2 | Genre classifier, macro-F1 0.470 (5-fold CV) — ~50× the random baseline for 99 classes |
| Task 3 | LLM: 7.67GB → 2.31GB (Q4_K_M). Embedder: 133.6MB → 33.7MB (INT8), 1.19× faster, 0.97 similarity retained |

See [`Story_AI_System_Documentation.md`](./Story_AI_System_Documentation.md) for the full reasoning behind every decision, every alternative that was tried, and the bugs found and fixed along the way.
