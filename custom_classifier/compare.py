import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import make_scorer, f1_score, roc_auc_score, accuracy_score

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier, ExtraTreesClassifier,
    GradientBoostingClassifier, HistGradientBoostingClassifier,
)
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
import sys
# ---- load your previously saved features ----
csv_path = f"{sys.argv[1]}/session_features.csv"
df = pd.read_csv(csv_path)
FEATURES = [c for c in df.columns if c not in ("label", "source_file")]
X = df[FEATURES].values
y = df["label"].values

# ---- candidate models ----
models = {
    "LogReg": Pipeline([
        ("sc", StandardScaler()),
        ("clf", LogisticRegression(class_weight="balanced",
                                   max_iter=2000, random_state=42)),
    ]),
    "SVM-RBF": Pipeline([
        ("sc", StandardScaler()),
        ("clf", SVC(kernel="rbf", class_weight="balanced",
                    probability=True, random_state=42)),
    ]),
    "KNN-5": Pipeline([
        ("sc", StandardScaler()),
        ("clf", KNeighborsClassifier(n_neighbors=5)),
    ]),
    "DecisionTree": DecisionTreeClassifier(
        max_depth=3, class_weight="balanced", random_state=42),
    "ExtraTrees": ExtraTreesClassifier(
        n_estimators=300, class_weight="balanced", random_state=42, n_jobs=-1),
    "RandomForest": RandomForestClassifier(
        n_estimators=300, class_weight="balanced", random_state=42, n_jobs=-1),
    "GradientBoosting": GradientBoostingClassifier(
        n_estimators=100, max_depth=2, learning_rate=0.1, random_state=42),
    "HistGBM": HistGradientBoostingClassifier(
        max_depth=3, learning_rate=0.1, max_iter=200, random_state=42),
    "GaussianNB": GaussianNB(),
}

# ---- scoring ----
scoring = {
    "acc": "accuracy",
    "f1_bot": make_scorer(f1_score, pos_label=1, zero_division=0),
    "f1_macro": make_scorer(f1_score, average="macro", zero_division=0),
    "auc": "roc_auc",   # requires predict_proba
}

# ---- 5-fold (or fewer if minority too small) ----
n_min = min(np.bincount(y))
n_splits = min(5, n_min)
print(f"Using {n_splits}-fold CV (min class size = {n_min})")
if n_splits < 2:
    raise SystemExit("Not enough samples per class for CV. Collect more data.")

cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

rows = []
for name, model in models.items():
    try:
        res = cross_validate(model, X, y, cv=cv, scoring=scoring, n_jobs=-1)
        rows.append({
            "Model": name,
            "Accuracy": res["test_acc"].mean(),
            "F1 (bot)": res["test_f1_bot"].mean(),
            "F1 (macro)": res["test_f1_macro"].mean(),
            "ROC-AUC": res["test_auc"].mean(),
            "AUC std": res["test_auc"].std(),
        })
    except Exception as e:
        rows.append({"Model": name, "Accuracy": np.nan,
                     "F1 (bot)": np.nan, "F1 (macro)": np.nan,
                     "ROC-AUC": np.nan, "AUC std": np.nan})
        print(f"[!] {name} failed: {e}")

results = pd.DataFrame(rows).sort_values("F1 (macro)", ascending=False)
print("\n===== CLASSIFIER COMPARISON =====")
print(sys.argv[1])
print(results.to_string(index=False, float_format="%.3f"))