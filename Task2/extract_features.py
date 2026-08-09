"""
Task 2, step 1: extract hidden-state features from Phi-4-mini for every
story, using the same model as Task 1 (per project requirement).

Runtime note: on CPU, expect several hours for all 1,000 stories, based
on measured Task 1 prompt-eval speed. This script saves progress every
50 stories so an interruption doesn't lose completed work -- just re-run
it and it will pick up where it left off.
"""

import os
import numpy as np
from tqdm import tqdm
from datasets import load_dataset
from llama_cpp import Llama, LLAMA_POOLING_TYPE_MEAN

MODEL_PATH = "../Task1/models/microsoft_Phi-4-mini-instruct-Q4_K_M.gguf"
CHECKPOINT_EVERY = 50
DATA_DIR = "data"

os.makedirs(DATA_DIR, exist_ok=True)
FEATURES_PATH = f"{DATA_DIR}/story_features.npy"
LABELS_PATH = f"{DATA_DIR}/story_labels.npy"
GENRE_MAP_PATH = f"{DATA_DIR}/genre_map.npy"
PROGRESS_PATH = f"{DATA_DIR}/progress.txt"

print("Loading dataset...")
ds = load_dataset("FareedKhan/1k_stories_100_genre", split="train")

genres = sorted(set(ds["genre"]))
genre_to_idx = {g: i for i, g in enumerate(genres)}
np.save(GENRE_MAP_PATH, np.array(genres))

print("Loading Phi-4-mini in embedding mode...")
llm = Llama(
    model_path=MODEL_PATH,
    n_ctx=8192,
    n_threads=8,
    embedding=True,
    n_batch=8192,
    pooling_type=LLAMA_POOLING_TYPE_MEAN,
)

# Resume support: check how far a previous run got
start_idx = 0
if os.path.exists(PROGRESS_PATH):
    with open(PROGRESS_PATH) as f:
        start_idx = int(f.read().strip())
    print(f"Resuming from story {start_idx} (found existing progress file)")

features = list(np.load(FEATURES_PATH)) if os.path.exists(FEATURES_PATH) else []
labels = list(np.load(LABELS_PATH)) if os.path.exists(LABELS_PATH) else []

for i in tqdm(range(start_idx, len(ds)), initial=start_idx, total=len(ds), desc="Extracting hidden states"):
    row = ds[i]
    vec = llm.embed(row["story"])
    features.append(vec)
    labels.append(genre_to_idx[row["genre"]])

    if (i + 1) % CHECKPOINT_EVERY == 0:
        np.save(FEATURES_PATH, np.array(features))
        np.save(LABELS_PATH, np.array(labels))
        with open(PROGRESS_PATH, "w") as f:
            f.write(str(i + 1))

# Final save
np.save(FEATURES_PATH, np.array(features))
np.save(LABELS_PATH, np.array(labels))
if os.path.exists(PROGRESS_PATH):
    os.remove(PROGRESS_PATH)  # done -- clean up so a future run doesn't think it's resuming

print(f"Done. {len(features)} feature vectors saved, {len(genres)} genre classes.")