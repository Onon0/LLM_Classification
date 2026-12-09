# decision_tree.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    roc_auc_score, f1_score
)

# ---- 1. Load features (already extracted from PCAPs) ----
df = pd.read_csv("deepseek_http/session_features.csv")
FEATURES = [c for c in df.columns if c not in ("label", "source_file")]

X = df[FEATURES].values
y = df["label"].values

print(f"Dataset: {X.shape[0]} sessions, {X.shape[1]} features")
print(f"  Human (0): {(y==0).sum()}")
print(f"  Bot   (1): {(y==1).sum()}")

# ---- 2. Train / test split (stratified) ----
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# ---- 3. Train a SHALLOW decision tree ----
clf = DecisionTreeClassifier(
    max_depth=3,              # shallow = interpretable + less overfit
    class_weight="balanced",  # critical for your 2-vs-21 imbalance
    criterion="gini",         # or "entropy"
    random_state=42,
)
clf.fit(X_train, y_train)

# ---- 4. Evaluate ----
y_pred = clf.predict(X_test)
y_proba = clf.predict_proba(X_test)[:, 1]

print("\n===== RESULTS =====")
print(f"Accuracy : {accuracy_score(y_test, y_pred):.4f}")
print(f"Macro F1 : {f1_score(y_test, y_pred, average='macro', zero_division=0):.4f}")
print(f"ROC-AUC  : {roc_auc_score(y_test, y_proba):.4f}")
print()
print(classification_report(
    y_test, y_pred,
    target_names=["human", "bot"],
    zero_division=0,
))

# ---- 5. Cross-validation (honest estimate) ----
n_splits = min(5, min(np.bincount(y)))
if n_splits >= 2:
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    cv_f1 = cross_val_score(
        clf, X, y, cv=cv,
        scoring="f1_macro"
    )
    print(f"{n_splits}-fold CV macro-F1: "
          f"{cv_f1.mean():.4f} ± {cv_f1.std():.4f}")

# ---- 6. Print the rules as text ----
print("\n===== DECISION TREE RULES =====")
rules = export_text(clf, feature_names=FEATURES)
print(rules)

# ---- 7. Save the visual tree ----
plt.figure(figsize=(20, 10))
plot_tree(
    clf,
    feature_names=FEATURES,
    class_names=["human", "bot"],
    filled=True,
    rounded=True,
    fontsize=9,
    max_depth=3,
)
plt.title("Decision Tree: Human vs Deepseek")
plt.tight_layout()
plt.savefig("decision_tree.png", dpi=130, bbox_inches="tight")
plt.show()
print("[✓] Saved decision_tree.png")

# ---- 8. Save the tree as a .dot file (optional, for Graphviz) ----
from sklearn.tree import export_graphviz
export_graphviz(
    clf,
    out_file="decision_tree.dot",
    feature_names=FEATURES,
    class_names=["human", "bot"],
    filled=True,
    rounded=True,
)
print("[✓] Saved decision_tree.dot")