# # """
# # Broader classifier sweep across the same frozen Phi-4-mini features.
# # Includes methods specifically designed for small-sample, high-dimension
# # data (Nearest Centroid, shrinkage LDA, Naive Bayes), plus ensemble and
# # boosting methods for completeness.
# # """
# # import numpy as np
# # from sklearn.model_selection import StratifiedKFold
# # from sklearn.linear_model import LogisticRegression, RidgeClassifier
# # from sklearn.neighbors import NearestCentroid, KNeighborsClassifier
# # from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
# # from sklearn.naive_bayes import GaussianNB
# # from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
# # from sklearn.metrics import f1_score
# # import warnings
# # warnings.filterwarnings("ignore")

# # X = np.load("data/story_features.npy")
# # y = np.load("data/story_labels.npy")

# # skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# # classifiers = {
# #     "LogisticRegression (C=5)": LogisticRegression(max_iter=2000, C=5.0, class_weight="balanced"),
# #     "RidgeClassifier": RidgeClassifier(class_weight="balanced"),
# #     "NearestCentroid": NearestCentroid(),
# #     "LDA (shrinkage)": LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
# #     "GaussianNB": GaussianNB(),
# #     "KNN (k=5)": KNeighborsClassifier(n_neighbors=5),
# #     "KNN (k=3)": KNeighborsClassifier(n_neighbors=3),
# #     "RandomForest": RandomForestClassifier(n_estimators=300, random_state=42, class_weight="balanced"),
# #     "GradientBoosting": GradientBoostingClassifier(n_estimators=100, random_state=42),
# # }

# # results = {}
# # for name, clf in classifiers.items():
# #     f1s = []
# #     for train_idx, test_idx in skf.split(X, y):
# #         clf.fit(X[train_idx], y[train_idx])
# #         pred = clf.predict(X[test_idx])
# #         f1s.append(f1_score(y[test_idx], pred, average="macro"))
# #     results[name] = (np.mean(f1s), np.std(f1s))
# #     print(f"{name}: macro-F1 = {np.mean(f1s):.3f} (+/- {np.std(f1s):.3f})")

# # print("\n=== Ranked ===")
# # for name, (mean, std) in sorted(results.items(), key=lambda x: -x[1][0]):
# #     print(f"{mean:.3f}  {name}")



# """
# A deeper neural network with real regularization (dropout, weight
# decay, early stopping) -- the most rigorous fair test possible.

# Expectation, based on prior evidence: MLPClassifier (sklearn default)
# already scored 0.415, below Logistic Regression's 0.463. This script
# adds proper regularization to see if that closes the gap -- but with
# only ~8 training examples per class per fold, don't expect this to
# beat 0.47-0.50 by a wide margin. If it doesn't, that's a real finding,
# not a failed experiment.
# """

# import numpy as np
# import torch
# import torch.nn as nn
# from torch.utils.data import DataLoader, TensorDataset
# from sklearn.model_selection import StratifiedKFold, train_test_split
# from sklearn.metrics import f1_score

# X = np.load("data/story_features.npy").astype(np.float32)
# y = np.load("data/story_labels.npy").astype(np.int64)
# n_classes = len(set(y))
# n_features = X.shape[1]

# device = torch.device("cpu")  # confirmed earlier: no CUDA available


# class GenreClassifier(nn.Module):
#     def __init__(self, in_dim, n_classes, hidden=256, dropout=0.5):
#         super().__init__()
#         self.net = nn.Sequential(
#             nn.Linear(in_dim, hidden),
#             nn.BatchNorm1d(hidden),
#             nn.ReLU(),
#             nn.Dropout(dropout),
#             nn.Linear(hidden, hidden // 2),
#             nn.BatchNorm1d(hidden // 2),
#             nn.ReLU(),
#             nn.Dropout(dropout),
#             nn.Linear(hidden // 2, n_classes),
#         )

#     def forward(self, x):
#         return self.net(x)


# def train_fold(X_train, y_train, X_test, y_test, max_epochs=200, patience=15):
#     # Split off a validation set from training data, for early stopping
#     X_tr, X_val, y_tr, y_val = train_test_split(
#         X_train, y_train, test_size=0.15, stratify=y_train, random_state=42
#     )

#     train_ds = TensorDataset(torch.tensor(X_tr), torch.tensor(y_tr))
#     train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)

#     model = GenreClassifier(n_features, n_classes).to(device)
#     optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
#     criterion = nn.CrossEntropyLoss()

#     best_val_f1 = 0
#     best_state = None
#     epochs_no_improve = 0

#     for epoch in range(max_epochs):
#         model.train()
#         for xb, yb in train_loader:
#             optimizer.zero_grad()
#             loss = criterion(model(xb), yb)
#             loss.backward()
#             optimizer.step()

#         model.eval()
#         with torch.no_grad():
#             val_pred = model(torch.tensor(X_val)).argmax(dim=1).numpy()
#         val_f1 = f1_score(y_val, val_pred, average="macro", zero_division=0)

#         if val_f1 > best_val_f1:
#             best_val_f1 = val_f1
#             best_state = {k: v.clone() for k, v in model.state_dict().items()}
#             epochs_no_improve = 0
#         else:
#             epochs_no_improve += 1
#             if epochs_no_improve >= patience:
#                 break  # early stopping -- val performance stopped improving

#     model.load_state_dict(best_state)
#     model.eval()
#     with torch.no_grad():
#         test_pred = model(torch.tensor(X_test)).argmax(dim=1).numpy()
#     return f1_score(y_test, test_pred, average="macro", zero_division=0)


# skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
# fold_scores = []

# for fold, (train_idx, test_idx) in enumerate(skf.split(X, y)):
#     score = train_fold(X[train_idx], y[train_idx], X[test_idx], y[test_idx])
#     fold_scores.append(score)
#     print(f"Fold {fold}: macro-F1 = {score:.3f}")

# print(f"\nMean macro-F1: {np.mean(fold_scores):.3f} (+/- {np.std(fold_scores):.3f})")
# print("\nCompare against:")
# print("  LogisticRegression (C=5.0): 0.470")
# print("  MLPClassifier (sklearn):    0.415")


"""
Contrastive fine-tuning of BGE-small for genre classification,
without the setfit library -- built directly on sentence-transformers,
which is already installed and working in this environment.

Same underlying technique setfit implements (contrastive pairs +
classification head), no new dependency risk.
"""
import numpy as np
from datasets import load_dataset
from sentence_transformers import SentenceTransformer, InputExample, losses
from torch.utils.data import DataLoader
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
import random

ds = load_dataset("FareedKhan/1k_stories_100_genre", split="train")
stories = list(ds["story"])
genre_labels = list(ds["genre"])
genres = sorted(set(genre_labels))
genre_to_idx = {g: i for i, g in enumerate(genres)}
y = np.array([genre_to_idx[g] for g in genre_labels])

def make_pairs(train_idx, y_train_local):
    """Build positive (same genre) and negative (different genre) pairs."""
    by_genre = {}
    for local_i, global_i in enumerate(train_idx):
        by_genre.setdefault(y_train_local[local_i], []).append(global_i)

    examples = []
    for genre_id, idxs in by_genre.items():
        for i in range(len(idxs)):
            for j in range(i + 1, len(idxs)):
                examples.append(InputExample(texts=[stories[idxs[i]], stories[idxs[j]]], label=1.0))
    # negatives: random cross-genre pairs, same count as positives
    all_ids = list(train_idx)
    for _ in range(len(examples)):
        a, b = random.sample(all_ids, 2)
        if y[a] != y[b]:
            examples.append(InputExample(texts=[stories[a], stories[b]], label=0.0))
    return examples

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
fold_scores = []

for fold, (train_idx, test_idx) in enumerate(skf.split(np.arange(len(stories)), y)):
    print(f"\n--- Fold {fold} ---")
    model = SentenceTransformer("BAAI/bge-small-en-v1.5")

    y_train_local = y[train_idx]
    train_examples = make_pairs(train_idx, y_train_local)
    train_loader = DataLoader(train_examples, shuffle=True, batch_size=16)
    train_loss = losses.ContrastiveLoss(model=model)

    model.fit(
        train_objectives=[(train_loader, train_loss)],
        epochs=1,
        warmup_steps=10,
        show_progress_bar=True,
    )

    # Re-embed with the fine-tuned model, train a classifier head on top
    train_vecs = model.encode([stories[i] for i in train_idx], normalize_embeddings=True)
    test_vecs = model.encode([stories[i] for i in test_idx], normalize_embeddings=True)

    clf = LogisticRegression(max_iter=2000, class_weight="balanced")
    clf.fit(train_vecs, y[train_idx])
    preds = clf.predict(test_vecs)

    score = f1_score(y[test_idx], preds, average="macro", zero_division=0)
    fold_scores.append(score)
    print(f"Fold {fold}: macro-F1 = {score:.3f}")

print(f"\nMean macro-F1: {np.mean(fold_scores):.3f} (+/- {np.std(fold_scores):.3f})")
print("\nCompare against:")
print("  LogisticRegression (C=5.0) on Phi-4-mini features: 0.470")
print("  Regularized MLP:                                    0.412")