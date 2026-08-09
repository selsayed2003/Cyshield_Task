"""
Task 2, step 2: train and evaluate the classifier head.

Input:  data/story_features.npy (1000, 3072) -- pooled hidden states from Phi-4-mini
        data/story_labels.npy   (1000,)      -- genre index per story
        data/genre_map.npy      (99,)        -- genre names, index-aligned to labels

Output: results/task2_fold_metrics.csv        -- per-fold accuracy/F1/precision/recall
        results/task2_classification_report.txt -- per-genre breakdown
        results/task2_confusion_matrix.png     -- visual confusion matrix
        results/genre_classifier_head.joblib   -- the trained classifier, ready for inference

Method: Logistic Regression on frozen features -- the LLM itself is never
trained or modified, only this small linear model learns anything.

Stratified 5-fold CV, not a single train/test split: with ~10 examples
per genre across 99 classes, one split would leave only 1-2 test
examples per class -- too noisy to trust as a single number.

Macro-F1 reported alongside accuracy: with ~99 classes, accuracy alone
can look fine while quietly failing on specific genres. Macro-F1 treats
every genre equally, so per-class failures don't hide.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    confusion_matrix, classification_report,
)

DATA_DIR = "data"
RESULTS_DIR = "results"
N_FOLDS = 5

os.makedirs(RESULTS_DIR, exist_ok=True)

print("Loading extracted features...")
X = np.load(f"{DATA_DIR}/story_features.npy")
y = np.load(f"{DATA_DIR}/story_labels.npy")
genres = np.load(f"{DATA_DIR}/genre_map.npy", allow_pickle=True)
print(f"X: {X.shape}, y: {y.shape}, genres: {len(genres)}")

skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)

fold_metrics = []
all_true, all_pred = [], []

print(f"\nRunning {N_FOLDS}-fold stratified cross-validation...")
for fold, (train_idx, test_idx) in enumerate(skf.split(X, y)):
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    clf = LogisticRegression(max_iter=2000, C=5.0, class_weight="balanced")
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    fold_metrics.append({
        "fold": fold,
        "accuracy": accuracy_score(y_test, y_pred),
        "macro_f1": f1_score(y_test, y_pred, average="macro"),
        "macro_precision": precision_score(y_test, y_pred, average="macro", zero_division=0),
        "macro_recall": recall_score(y_test, y_pred, average="macro", zero_division=0),
    })
    all_true.extend(y_test)
    all_pred.extend(y_pred)
    print(f"  Fold {fold}: accuracy={fold_metrics[-1]['accuracy']:.3f}, macro_f1={fold_metrics[-1]['macro_f1']:.3f}")

metrics_df = pd.DataFrame(fold_metrics)
print("\n=== Per-fold metrics ===")
print(metrics_df.to_string(index=False))
print("\n=== Mean across folds ===")
print(metrics_df.mean(numeric_only=True))
metrics_df.to_csv(f"{RESULTS_DIR}/task2_fold_metrics.csv", index=False)

print("\n=== Full classification report (all folds combined) ===")
report = classification_report(all_true, all_pred, target_names=genres, zero_division=0)
print(report)
with open(f"{RESULTS_DIR}/task2_classification_report.txt", "w") as f:
    f.write(report)

print("\nBuilding confusion matrix...")
cm = confusion_matrix(all_true, all_pred)
plt.figure(figsize=(22, 20))
sns.heatmap(cm, xticklabels=genres, yticklabels=genres, cmap="viridis")
plt.title("Genre Classification Confusion Matrix (all folds combined)")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.xticks(fontsize=6)
plt.yticks(fontsize=6)
plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/task2_confusion_matrix.png", dpi=150)
print(f"Saved: {RESULTS_DIR}/task2_confusion_matrix.png")

print("\nTraining final classifier on all data for deployment...")
final_clf = LogisticRegression(max_iter=2000, C=5.0, class_weight="balanced")
final_clf.fit(X, y)
joblib.dump(final_clf, f"{RESULTS_DIR}/genre_classifier_head.joblib")
print(f"Saved: {RESULTS_DIR}/genre_classifier_head.joblib")