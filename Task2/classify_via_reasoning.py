"""
Direct LLM-based genre classification: instead of pooling hidden states
into a vector and training a separate classifier, ask Phi-4-mini to
reason about the genre directly, given a curated shortlist of the most
plausible candidates.

Why this could outperform the embedding approach: mean-pooling discards
most of the model's actual reasoning about plot, tone, and vocabulary,
compressing everything into one blurry average vector. This approach
uses that reasoning directly, unpooled and unlost.

Two-stage design, since asking the model to pick from 99 options at
once is unreliable:
  Stage 1: use the already-computed Phi-4-mini hidden-state embeddings
           (from extract_features.py) purely to narrow 99 genres down
           to a shortlist of ~5 plausible candidates (fast, cheap).
  Stage 2: ask the model directly, in natural language, to pick the
           correct genre from that shortlist -- this is where the
           model's real reasoning gets used, not just a pooled vector.
"""

import numpy as np
from datasets import load_dataset
from llama_cpp import Llama
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
from sklearn.linear_model import LogisticRegression

MODEL_PATH = "../Task1/models/microsoft_Phi-4-mini-instruct-Q4_K_M.gguf"
SHORTLIST_SIZE = 5

ds = load_dataset("FareedKhan/1k_stories_100_genre", split="train")
stories = list(ds["story"])
genre_labels = list(ds["genre"])
genres = sorted(set(genre_labels))
genre_to_idx = {g: i for i, g in enumerate(genres)}
y = np.array([genre_to_idx[g] for g in genre_labels])

X = np.load("data/story_features.npy")  # already-computed Phi-4-mini embeddings

print("Loading Phi-4-mini for reasoning stage...")
llm = Llama(model_path=MODEL_PATH, n_ctx=4096, n_threads=8)


def get_shortlist(clf, x_vec, k=SHORTLIST_SIZE):
    """Stage 1: narrow 99 genres down to the k most plausible, using
    the classifier's own confidence scores -- not a hard prediction."""
    probs = clf.predict_proba([x_vec])[0]
    top_k_idx = np.argsort(probs)[::-1][:k]
    return [genres[i] for i in top_k_idx]


def ask_llm_to_choose(story_text, shortlist):
    """Stage 2: the model reasons in natural language about which
    shortlisted genre actually fits, using its full understanding of
    the text -- not a pooled/averaged version of it."""
    options = ", ".join(shortlist)
    prompt = (
        f"Read this story and decide which ONE genre from this exact list "
        f"fits best: {options}\n\n"
        f"Story:\n{story_text[:2000]}\n\n"
        f"Reply with ONLY the genre name, exactly as written in the list above."
    )
    output = llm.create_chat_completion(
        messages=[{"role": "user", "content": prompt}],
        max_tokens=20,
        temperature=0.0,
    )
    reply = output["choices"][0]["message"]["content"].strip()
    # Match reply back to a valid shortlist option, fallback to top-1 if unclear
    for g in shortlist:
        if g.lower() in reply.lower():
            return g
    return shortlist[0]


skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
fold_scores = []

for fold, (train_idx, test_idx) in enumerate(skf.split(X, y)):
    clf = LogisticRegression(max_iter=2000, C=5.0, class_weight="balanced")
    clf.fit(X[train_idx], y[train_idx])

    preds = []
    for i in test_idx:
        shortlist = get_shortlist(clf, X[i])
        chosen_genre = ask_llm_to_choose(stories[i], shortlist)
        preds.append(genre_to_idx[chosen_genre])

    score = f1_score(y[test_idx], preds, average="macro", zero_division=0)
    fold_scores.append(score)
    print(f"Fold {fold}: macro-F1 = {score:.3f}")

print(f"\nMean macro-F1: {np.mean(fold_scores):.3f} (+/- {np.std(fold_scores):.3f})")
print("\nCompare against:")
print("  LogisticRegression alone (C=5.0): 0.470")